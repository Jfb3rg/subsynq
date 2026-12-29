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
import cloud_session
import job_execution
import worker
from jobs import initialize_jobs
from test_cloud_session import NoRedirect


class JobExecutionRouteTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.config = Path(directory.name)
        self.database = self.config / 'subsynq.db'
        initialize_jobs(self.database)
        with sqlite3.connect(self.database) as db:
            db.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)')
            db.executemany('INSERT INTO metadata VALUES (?, ?)', [('instance_id', 'test'),
                           ('created_at', '2026-01-01T00:00:00+00:00'),
                           ('library_scan', '{"items":[]}')])
        for name, value in [('CONFIG', self.config), ('DATABASE', self.database)]:
            context = patch.object(server, name, value)
            context.start()
            self.addCleanup(context.stop)
        context = patch.dict(os.environ, {'SUBSYNQ_PIPELINE': 'standard'})
        context.start()
        self.addCleanup(context.stop)
        initialize_jobs(self.database)
        self.httpd = ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f'http://127.0.0.1:{self.httpd.server_port}'

    def post(self, mode, token=None, return_to='/library?kind=episode'):
        body = urllib.parse.urlencode({'execution_mode': mode, 'token': token or server.SCAN_TOKEN,
                                       'return': return_to}).encode()
        request = urllib.request.Request(self.base + '/jobs/execution', body)
        try:
            urllib.request.build_opener(NoRedirect).open(request, timeout=10)
        except urllib.error.HTTPError as answer:
            return answer.code, answer.headers.get('Location')
        self.fail('Expected redirect or error')

    def test_the_overview_has_no_separate_execution_card_and_keeps_the_device_choice_with_its_names(self):
        page = urllib.request.urlopen(self.base + '/', timeout=10).read().decode()
        self.assertNotIn('Kör nya undertextjobb på', page)
        self.assertNotIn('execution_mode', page)
        self.assertIn('Önskad enhet', page)
        self.assertIn('name="preference"', page)
        self.assertLess(page.index('<section class="hardware"'), page.index("<div class='stat-grid'"))
        self.assertLess(page.index('<section class="hardware"'), page.index('Molnsession'))
        for other in ('/library?kind=episode', '/queue', '/settings'):
            self.assertNotIn('Kör nya undertextjobb på', urllib.request.urlopen(self.base + other, timeout=10).read().decode(), other)

    def test_the_saved_job_choice_route_still_works_without_a_card(self):
        self.assertEqual(self.post('cpu'), (303, '/library?kind=episode'))
        self.assertEqual(job_execution.load(self.database), 'cpu')

    def test_auto_shows_cloud_startup_immediately_and_returns_to_local_on_stop(self):
        cloud_session.request(self.database, 'start')
        data = server.status()
        self.assertEqual(data['hardware_preference'], 'auto')
        self.assertTrue(data['hardware']['auto_cloud_starting'])
        self.assertIsNone(data['hardware']['auto_cloud_device'])
        page = urllib.request.urlopen(self.base + '/', timeout=10).read().decode()
        self.assertIn('Automatiskt (Moln-GPU startar)', page)
        self.assertIn('Automatiska jobb väntar i kön', page)

        cloud_session.request(self.database, 'stop', reset_cloud_default=True)
        data = server.status()
        self.assertFalse(data['hardware']['auto_cloud_starting'])
        page = urllib.request.urlopen(self.base + '/', timeout=10).read().decode()
        self.assertNotIn('Automatiskt (Moln-GPU startar)', page)
        self.assertEqual(job_execution.load(self.database), 'auto')

    def hardware(self, preference):
        body = urllib.parse.urlencode({'preference': preference, 'token': server.SCAN_TOKEN}).encode()
        request = urllib.request.Request(self.base + '/hardware', body)
        try:
            urllib.request.build_opener(NoRedirect).open(request, timeout=10)
        except urllib.error.HTTPError as answer:
            return answer.code
        self.fail('Expected redirect or error')

    def test_visible_auto_overrides_the_removed_cards_stale_cloud_choice_in_a_real_new_job(self):
        item = {'path':'/tv/example.mkv', 'name':'example', 'kind':'episode'}
        with sqlite3.connect(self.database) as db:
            db.executemany('INSERT OR REPLACE INTO metadata VALUES (?, ?)',
                           [('job_execution_mode', 'cloud-gpu'), ('hardware_preference', 'auto'),
                            ('library_scan', __import__('json').dumps({'items':[item]}))])
        page = urllib.request.urlopen(self.base + '/', timeout=10).read().decode()
        self.assertIn('value="auto" selected', page)
        self.enterContext(patch.object(server.publication, 'disk_view', return_value='shown'))
        body = urllib.parse.urlencode({'token':server.SCAN_TOKEN, 'media_path':item['path'], 'view_version':'shown'}).encode()
        request = urllib.request.Request(self.base + '/jobs/start', body)
        with self.assertRaises(urllib.error.HTTPError) as response:
            urllib.request.build_opener(NoRedirect).open(request, timeout=10)
        self.assertEqual(response.exception.code, 303)
        with sqlite3.connect(self.database) as db:
            db.row_factory = sqlite3.Row
            job = dict(db.execute('SELECT * FROM subtitle_jobs').fetchone())
        self.assertEqual(job['execution_mode'], 'auto')
        with patch.object(worker, 'DATABASE', self.database), patch.object(worker, 'STANDARD_PIPELINE', True), \
                patch.object(worker, 'NATIVE_CUDA_ENABLED', False), \
                patch.object(worker, 'gpu_health', return_value=None), \
                patch.object(worker, 'verified_amd_configured', return_value=False), \
                patch.object(worker, 'rent_cloud_chain') as rent:
            selected = worker.job_hardware_preference('auto', job)
            self.assertEqual(selected, 'auto')
            self.assertEqual(worker.select_job_hardware(job, selected), (None, False))
        rent.assert_not_called()

    def test_visible_cpu_is_saved_to_the_same_job_setting_and_does_not_request_cloud(self):
        self.assertEqual(self.hardware('cpu'), 303)
        with sqlite3.connect(self.database) as db:
            values = dict(db.execute('SELECT key,value FROM metadata'))
        self.assertEqual(values['hardware_preference'], 'cpu')
        self.assertEqual(values['job_execution_mode'], 'cpu')
        self.assertNotIn('cloud_session_request', values)

    def test_invalid_choice_or_token_cannot_change_the_saved_mode(self):
        job_execution.save(self.database, 'cpu')
        self.assertEqual(self.post('cloud-gpu', token='wrong')[0], 403)
        self.assertEqual(self.post('unknown')[0], 400)
        self.assertEqual(job_execution.load(self.database), 'cpu')

    def test_save_cannot_redirect_to_an_external_site(self):
        self.assertEqual(self.post('auto', return_to='//example.invalid'), (303, '/'))

    def test_saving_the_choice_does_not_start_or_request_a_cloud_session(self):
        self.assertEqual(self.post('cloud-gpu')[0], 303)
        with sqlite3.connect(self.database) as db:
            self.assertIsNone(db.execute("SELECT value FROM metadata WHERE key='cloud_session_request'").fetchone())
