import os
import sqlite3
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import server
import job_history
import i18n
from jobs import initialize_jobs, enqueue_job
from test_cloud_session import NoRedirect


class HistoryClearTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.config = Path(directory.name)
        self.database = self.config/'subsynq.db'
        initialize_jobs(self.database)
        with sqlite3.connect(self.database) as db:
            db.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)')
            db.executemany('INSERT INTO metadata VALUES (?, ?)', [('instance_id', 'test'), ('created_at', '2026-01-01T00:00:00+00:00'),
                                                                   ('library_scan', '{"items":[]}')])
        for name, value in [('CONFIG', self.config), ('DATABASE', self.database)]:
            context = patch.object(server, name, value)
            context.start()
            self.addCleanup(context.stop)
        self.httpd = ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f'http://127.0.0.1:{self.httpd.server_port}'

    def job(self, name, status):
        job_id = enqueue_job(self.database, f'/movies/{name}.mkv', f'{name}.mkv')
        with sqlite3.connect(self.database) as db:
            db.execute('UPDATE subtitle_jobs SET status=? WHERE id=?', (status, job_id))
        return job_id

    def rows(self):
        with sqlite3.connect(self.database) as db:
            return db.execute('SELECT id, status FROM subtitle_jobs ORDER BY id').fetchall()

    def page(self):
        return urllib.request.urlopen(self.base+'/queue', timeout=10).read().decode()

    def post(self, path, token=None):
        body = urllib.parse.urlencode({'token': token or server.SCAN_TOKEN}).encode()
        try:
            urllib.request.build_opener(NoRedirect).open(urllib.request.Request(self.base+path, body), timeout=10)
        except urllib.error.HTTPError as answer:
            return answer.code, answer.headers.get('Location')
        self.fail('expected a redirect or an error')

    def test_clearing_hides_every_finished_job_but_never_an_active_or_queued_one_and_deletes_nothing(self):
        for name, status in (('Klar', 'completed'), ('Miss', 'failed'), ('Stopp', 'quality_failed'), ('Avbruten', 'cancelled')):
            self.job(name, status)
        self.job('Pagar', 'transcribing')
        self.job('Koad', 'queued')
        before = self.rows()
        page = self.page()
        for name in ('Klar', 'Miss', 'Stopp', 'Avbruten'):
            self.assertIn(f'{name}.mkv', page)
        self.assertIn('Rensa listan', page)
        self.assertEqual(self.post('/jobs/history/clear'), (303, '/queue'))
        page = self.page()
        for name in ('Klar', 'Miss', 'Stopp', 'Avbruten'):
            self.assertNotIn(f'{name}.mkv', page)
        for name in ('Pagar', 'Koad'):
            self.assertIn(f'{name}.mkv', page)
        self.assertIn('4 tidigare händelser är dolda', page)
        self.assertEqual(self.rows(), before)

    def test_a_job_that_finishes_after_the_clear_and_every_new_job_shows_up(self):
        running = self.job('Pagar', 'transcribing')
        self.job('Gammal', 'failed')
        self.post('/jobs/history/clear')
        self.assertNotIn('Gammal.mkv', self.page())
        with sqlite3.connect(self.database) as db:
            db.execute("UPDATE subtitle_jobs SET status='completed' WHERE id=?", (running,))
        self.assertIn('Pagar.mkv', self.page())
        self.job('Ny', 'failed')
        self.assertIn('Ny.mkv', self.page())
        self.assertIn('1 tidigare händelser är dolda', self.page())

    def test_show_brings_everything_back_and_clearing_twice_is_harmless(self):
        self.job('Klar', 'completed')
        self.post('/jobs/history/clear')
        self.post('/jobs/history/clear')
        self.assertNotIn('Klar.mkv', self.page())
        self.assertEqual(self.post('/jobs/history/show'), (303, '/queue'))
        page = self.page()
        self.assertIn('Klar.mkv', page)
        self.assertNotIn('tidigare händelser är dolda', page)

    def test_the_button_is_only_offered_when_there_is_something_to_clear(self):
        self.job('Koad', 'queued')
        self.assertNotIn('Rensa listan', self.page())
        self.job('Klar', 'completed')
        self.assertIn('Rensa listan', self.page())
        self.post('/jobs/history/clear')
        page = self.page()
        self.assertNotIn('Rensa listan', page)
        self.assertIn('Visa', page)

    def test_both_actions_need_the_token_and_exist_only_as_post(self):
        self.job('Klar', 'completed')
        for path in ('/jobs/history/clear', '/jobs/history/show'):
            self.assertEqual(self.post(path, token='wrong')[0], 403)
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(self.base+path, timeout=10)
            self.assertIn(caught.exception.code, (404, 405))
        self.assertIn('Klar.mkv', self.page())


class ModuleTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database = Path(directory.name)/'db.sqlite'
        with sqlite3.connect(self.database) as db:
            db.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)')

    def test_hidden_ids_survive_and_bad_stored_values_are_ignored(self):
        self.assertEqual(job_history.hidden_ids(self.database), frozenset())
        job_history.hide(self.database, [3, 5])
        job_history.hide(self.database, [5, 8])
        self.assertEqual(job_history.hidden_ids(self.database), frozenset({3, 5, 8}))
        with sqlite3.connect(self.database) as db:
            db.execute("UPDATE metadata SET value='[1, \"x\", null, 2.5, true, 7]' WHERE key=?", (job_history.KEY,))
        self.assertEqual(job_history.hidden_ids(self.database), frozenset({1, 7}))
        with sqlite3.connect(self.database) as db:
            db.execute("UPDATE metadata SET value='{broken' WHERE key=?", (job_history.KEY,))
        self.assertEqual(job_history.hidden_ids(self.database), frozenset())
        self.assertEqual(job_history.hidden_ids(Path('/definitely/missing.db')), frozenset())

    def test_show_all_forgets_every_hidden_id_and_the_list_is_bounded(self):
        job_history.hide(self.database, range(10_000))
        self.assertLessEqual(len(job_history.hidden_ids(self.database)), job_history.MAXIMUM)
        self.assertIn(9_999, job_history.hidden_ids(self.database))
        job_history.show_all(self.database)
        self.assertEqual(job_history.hidden_ids(self.database), frozenset())

    def test_the_texts_exist_in_both_languages(self):
        for key in ('history_clear', 'history_clear_hint', 'history_hidden_note', 'history_show', 'history_cleared_empty'):
            for lang in ('sv', 'en'):
                self.assertTrue(i18n.t(key, lang), (key, lang))
        self.assertIn('{n}', i18n.t('history_hidden_note', 'sv'))
