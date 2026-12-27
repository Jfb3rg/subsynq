"""The local engine's hold: a locked queue database, a failed unload before optional review, a changed address.
Disposable databases and synthetic rows. Nothing here reaches an engine."""
import contextlib
import inspect
import io
import json
import sqlite3
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from threading import local
from unittest.mock import Mock, patch

import quality_notes
import job_attempts
import job_execution
import jobs
import local_engine_guard as guard
import review_recovery
import worker as w

URL = 'http://engine.invalid:11434/api/generate'
CLOUD = 'https://203.0.113.5:8443/token/ollama/api/generate'
MODEL, OTHER = 'gemma4:12b', 'reviewer:1b'


def reply(value):
    return io.BytesIO(json.dumps(value).encode())


def unloaded(model):
    return dict(model=model, done=True, done_reason='unload')


class Base(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.folder/'queue.db'
        jobs.initialize_jobs(self.path)
        self.db = self.enterContext(contextlib.closing(sqlite3.connect(self.path)))
        with self.db:
            self.db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)')
        self.asked = []
        self.answers = {}
        self.enterContext(patch.object(guard.transport, 'open_request', side_effect=self.engine))

    def engine(self, request, **kwargs):
        """Answers per address; `loaded` shrinks on an acknowledged unload."""
        url = request if isinstance(request, str) else request.full_url
        self.asked.append(url)
        answer = self.answers.get(url, ConnectionRefusedError())
        answer = answer() if callable(answer) else answer
        if isinstance(answer, BaseException):
            raise answer
        return reply(answer)

    def held(self):
        row = self.db.execute('SELECT value FROM metadata WHERE key=?', (guard.KEY,)).fetchone()
        return row and row[0]

    @contextlib.contextmanager
    def locked(self, seconds=None):
        """Another connection holds the whole database, for `seconds` or until the block ends."""
        ready, done = threading.Event(), threading.Event()

        def hold():
            with contextlib.closing(sqlite3.connect(self.path, isolation_level=None)) as db:
                db.execute('BEGIN EXCLUSIVE')
                ready.set()
                done.wait(seconds)
                db.execute('ROLLBACK')
        thread = threading.Thread(target=hold)
        thread.start()
        ready.wait()
        try:
            yield
        finally:
            done.set()
            thread.join()


class Lock(Base):
    def test_short_lock_is_waited_out(self):
        for options in ({}, dict(check=Mock(), deadline=time.monotonic()+20)):
            with self.db:
                self.db.execute('DELETE FROM metadata')
            with self.subTest(options=options), self.locked(1.6):
                guard.mark(self.path, URL, MODEL, **options)
            self.assertEqual(self.held(), guard.snapshot(URL, MODEL))
        self.assertGreater(options['check'].call_count, 2)

    def test_long_lock_ends_at_the_deadline_without_a_record(self):
        start = time.monotonic()
        with self.locked(), self.assertRaises(guard.StorageBusy) as raised:
            guard.mark(self.path, URL, MODEL, deadline=start+.6)
        self.assertLess(time.monotonic()-start, 3)
        self.assertIsInstance(raised.exception.__cause__, sqlite3.OperationalError)
        self.assertIsNone(self.held())
        with self.assertRaises(guard.StorageBusy):
            guard.mark(self.path, URL, MODEL, deadline=time.monotonic()-1)
        self.assertIsNone(self.held())

    def test_check_stops_the_wait_and_keeps_its_own_error(self):
        for error in (w.JobCancelled('stop'), w.JobSuperseded('new'), RuntimeError('paused'), ValueError('settings')):
            check = Mock(side_effect=[None, None, error])
            start = time.monotonic()
            with self.subTest(error=error), self.locked(), self.assertRaises(type(error)) as raised:
                guard.mark(self.path, URL, MODEL, check=check, deadline=start+20)
            self.assertIs(raised.exception, error)
            self.assertLess(time.monotonic()-start, 5)
            self.assertIsNone(self.held())

    def test_check_runs_again_after_the_record_is_stored(self):
        seen = []

        def check():
            seen.append(self.held())
            if seen[-1]:
                raise w.JobCancelled('late')
        with self.assertRaises(w.JobCancelled):
            guard.mark(self.path, URL, MODEL, check=check)
        self.assertEqual(seen, [None, guard.snapshot(URL, MODEL)])
        self.assertIsNotNone(self.held())       # an idle probe removes it once the engine is proved empty
        self.answers[URL[:-8]+'ps'] = dict(models=[])
        self.assertFalse(guard.waiting(self.path, URL, local()))
        self.assertIsNone(self.held())

    def test_a_check_that_meets_the_lock_is_never_taken_as_passed(self):
        busy = sqlite3.OperationalError('database is locked')
        check = Mock(side_effect=[busy, None, busy, None])
        guard.mark(self.path, URL, MODEL, check=check)
        self.assertEqual(check.call_count, 4)
        with self.assertRaises(guard.StorageBusy):
            guard.mark(self.path, URL, MODEL, check=Mock(side_effect=busy), deadline=time.monotonic()+.3)

    def test_other_database_errors_are_not_repeated(self):
        with self.db:
            self.db.execute('DROP TABLE metadata')
        check = Mock()
        with self.assertRaisesRegex(sqlite3.OperationalError, 'no such table'):
            guard.mark(self.path, URL, MODEL, check=check)
        self.assertEqual(check.call_count, 1)

    def test_record_for_another_model_blocks_and_same_is_accepted(self):
        guard.mark(self.path, URL, MODEL)
        guard.mark(self.path, URL, MODEL)
        for url, model in ((URL, OTHER), (guard.DEFAULT_URL, MODEL)):
            with self.assertRaisesRegex(RuntimeError, guard.WAITING):
                guard.mark(self.path, url, model)
        self.assertEqual(self.held(), guard.snapshot(URL, MODEL))

    def test_confirmed_unload_survives_a_short_lock(self):
        guard.mark(self.path, URL, MODEL)
        self.answers = {URL: unloaded(MODEL), URL[:-8]+'ps': dict(models=[])}
        with self.locked(1.3):
            guard.release(self.path, URL, MODEL, time.monotonic()+10)
        self.assertIsNone(self.held())


class Address(Base):
    PS, OLD_PS = URL[:-8]+'ps', guard.DEFAULT_URL[:-8]+'ps'

    def test_default_is_the_workers_own(self):
        self.assertIn(f"os.environ.get('SUBSYNQ_TRANSLATE_URL', '{guard.DEFAULT_URL}')", inspect.getsource(w))

    def test_unknown_former_address_is_never_asked(self):
        guard.mark(self.path, 'http://former.invalid/api/generate', MODEL)
        self.answers = {self.PS: dict(models=[]), self.OLD_PS: dict(models=[])}
        self.assertEqual(guard.waiting(self.path, URL, local()), 'address')
        self.assertEqual(self.asked, [])
        self.assertIsNotNone(self.held())
        # Going back to that address settles it.
        self.answers = {'http://former.invalid/api/ps': dict(models=[])}
        self.assertFalse(guard.waiting(self.path, 'http://former.invalid/api/generate', local()))
        self.assertIsNone(self.held())

    def test_built_in_address_needs_proof_from_that_engine(self):
        guard.mark(self.path, guard.DEFAULT_URL, MODEL)
        self.answers[self.PS] = dict(models=[])         # an empty new engine proves nothing
        for bad in (ConnectionRefusedError(), TimeoutError(), {}, dict(models=[], error='x'), dict(models=[dict(model=OTHER)]),
                    dict(models=[dict(model=MODEL), dict(model=OTHER)])):
            self.answers[self.OLD_PS] = bad
            with self.subTest(bad=bad):
                self.assertEqual(guard.waiting(self.path, URL, local()), 'address')
                self.assertIsNotNone(self.held())
        self.assertEqual(set(self.asked), {self.OLD_PS})
        self.answers[self.OLD_PS] = dict(models=[])
        self.assertFalse(guard.waiting(self.path, URL, local()))
        self.assertIsNone(self.held())

    def test_built_in_address_unloads_only_the_recorded_model(self):
        guard.mark(self.path, guard.DEFAULT_URL, MODEL)
        loaded = [dict(model=MODEL)]

        def unload():
            loaded.clear()
            return unloaded(MODEL)
        self.answers = {self.OLD_PS: lambda: dict(models=list(loaded)), guard.DEFAULT_URL: unload}
        self.assertFalse(guard.waiting(self.path, URL, local()))
        self.assertEqual(self.asked, [self.OLD_PS, guard.DEFAULT_URL, self.OLD_PS])
        self.assertIsNone(self.held())

    def test_no_cloud_address_is_marked_or_asked(self):
        for action in (lambda: guard.mark(self.path, CLOUD, MODEL), lambda: guard.resident(CLOUD, time.monotonic()+1),
                       lambda: guard.release(self.path, CLOUD, MODEL, time.monotonic()+1)):
            with self.assertRaises(guard.EngineHeld):
                action()
        with self.db:
            self.db.execute('INSERT INTO metadata VALUES (?,?)', (guard.KEY, guard.snapshot(CLOUD, MODEL)))
        for url in (CLOUD, URL):
            self.assertTrue(guard.waiting(self.path, url, local()))
        self.assertEqual(self.asked, [])
        self.assertIsNotNone(self.held())

    def test_unreadable_record_blocks_without_a_request(self):
        for value in ('', 'null', '[]', '["x",""]', '["x",3]', '["http://former.invalid/api/generate","m"]'):
            with self.db:
                self.db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', (guard.KEY, value))
            with self.subTest(value=value):
                self.assertTrue(guard.waiting(self.path, URL, local()))
        self.assertEqual(self.asked, [])

    def test_queue_names_the_reason_and_still_takes_deletions(self):
        with patch.multiple(w, DATABASE=self.path, STANDARD_PIPELINE=True, _CONTROL=None, _KEPT_CLOUD=None):
            with self.db:
                job_execution.save_preference(self.db, 'cpu')
            number = jobs.enqueue_job(self.path, '/tv/a.mkv', 'a')
            for mode, text in guard.MESSAGES.items():
                self.assertIsNone(w.claim_job(wait_local=mode))
                self.assertEqual(self.db.execute('SELECT status,message FROM subtitle_jobs').fetchone(), ('queued', text))
            jobs.enqueue_delete(self.path, '/tv/b.mkv', 'b', '/tv/b.ai.sv.srt')
            self.assertEqual(w.claim_job(wait_local='address')['media_path'], '/tv/b.mkv')
            self.assertEqual(w.claim_job()['id'], number)


class Worker(Base):
    def setUp(self):
        super().setUp()
        self.state = local()
        self.state.device, self.state.job_id, self.state.guard_local = 'cpu', 1, True
        self.assertEqual(jobs.enqueue_job(self.path, '/tv/a.mkv', 'a'), 1)
        with self.db:
            self.db.execute("UPDATE subtitle_jobs SET status='translating'")
            self.owner = job_attempts.claim(self.db, 1)
        claims = {(str(self.path), 1): self.owner}
        for name, value in dict(DATABASE=self.path, TRANSLATE_URL=URL, MODEL_JOB=self.state, STANDARD_PIPELINE=True, _CONTROL=None,
                                _CLAIMS=claims, QUALITY_REPORTS=self.folder, FOCUSED_REVIEW=True, require_text_model=Mock(),
                                require_standard_device=Mock(), log_model_timing=Mock(), shown_model_name=lambda name: name,
                                block_release_due=lambda: False).items():
            self.enterContext(patch.object(w, name, value))
        self.sent = self.enterContext(patch.object(w.urllib.request, 'urlopen', side_effect=self.answer))

    def answer(self, request, **kwargs):
        body = json.loads(request.data)
        self.assertEqual(self.held(), guard.snapshot(URL, body['model']))      # stored before the engine hears anything
        return reply(dict(model=body['model'], done=True, done_reason='stop', response='Se på himlen.'))

    def ask(self, model=MODEL):
        return w._send_ollama(dict(model=model, prompt='Look at the sky.', stream=False))

    def optional(self):
        return w.optional_review_transport(review_recovery.Recovery())

    def test_short_lock_before_the_first_question(self):
        real, held = guard.mark, self.enterContext(contextlib.ExitStack())

        def late(*args, **values):      # the earlier checks of the same call would otherwise wait it out
            held.enter_context(self.locked(1.6))
            return real(*args, **values)
        with patch.object(guard, 'mark', side_effect=late):
            self.assertEqual(self.ask()['response'], 'Se på himlen.')
        self.assertEqual(self.sent.call_count, 1)

    def test_long_lock_sends_nothing(self):
        with patch.object(guard, 'BUSY_SECONDS', .5), patch.object(w, 'check_cancelled'):
            with self.locked(), self.assertRaises(guard.StorageBusy):
                self.ask()
            with self.locked(), self.assertRaises(w.ReviewEngineHeld), self.optional():
                self.ask()
        self.sent.assert_not_called()
        self.assertIsNone(self.held())

    def test_cancel_pause_and_new_owner_during_the_lock(self):
        def cancel():
            self.db.execute("UPDATE subtitle_jobs SET status='cancel_requested'")

        def take_over():
            self.db.execute("UPDATE subtitle_jobs SET status='translating'")
            job_attempts.claim(self.db, 1)
        real = guard.mark
        for change, expected in ((cancel, w.JobCancelled), (take_over, w.JobSuperseded)):
            def late(*args, **values):
                with self.db:
                    change()
                return real(*args, **values)
            # Also inside optional review: never turned into a missing review.
            for scope in (contextlib.nullcontext, self.optional):
                with self.subTest(expected=expected), patch.object(guard, 'mark', side_effect=late), \
                        self.assertRaises(expected) as raised, scope():
                    with self.db:
                        self.db.execute("UPDATE subtitle_jobs SET status='translating'")
                    self.ask()
                self.assertIs(type(raised.exception), expected)
        w.require_text_model.side_effect = [None, ValueError('settings')]
        with self.assertRaisesRegex(ValueError, 'settings'), self.optional():
            w._CLAIMS.clear()
            self.ask()
        self.sent.assert_not_called()
        self.assertIsNone(self.held())

    def failures(self):
        return dict(refused=urllib.error.URLError(ConnectionRefusedError()), timeout=TimeoutError(),
                    late=urllib.error.URLError(TimeoutError()),
                    http=urllib.error.HTTPError(URL, 500, 'private', {}, io.BytesIO(b'{}')),
                    unconfirmed=dict(model=OTHER, done=False, done_reason='unload'))

    def test_failed_switch_ends_only_the_optional_review(self):
        for name, failure in self.failures().items():
            with self.db:
                self.db.execute('DELETE FROM metadata')
            guard.mark(self.path, URL, OTHER)
            self.state.active_model, self.state.used = OTHER, True
            self.answers = {URL: failure}
            self.asked.clear()
            rows = [dict(id=i, start=i*3., end=i*3.+2., source=f'We leave at gate {i}.', sv=f'Vi går vid port {i}.') for i in range(60)]
            job = dict(id=1, reading_context=dict(duration=185))
            media = self.folder/'video.mkv'
            media.touch()
            with self.subTest(failure=name), patch.object(w, 'save_doubtful_report'), patch.object(w, 'update_job'), \
                    patch.object(w, '_describe_written'), patch.object(w, 'note_report_error'), \
                    patch.object(w.publication, 'publish') as publish, patch.object(quality_notes, 'require_clean', wraps=quality_notes.require_clean) as gate, \
                    patch.object(w, 'checked_translation_repair', side_effect=AssertionError('no inference')):
                w.review_light(job, rows, 'once')
                counts = job['review_counts']['sv']
                self.assertEqual((counts['reviewed'], counts['missing_reasons']), (0, {'transport': 60}))
                self.assertTrue(gate.called)
                w.write_srt(job, media, rows)
                publish.assert_called_once()
            self.assertEqual(self.asked, [URL])         # one unload attempt, no question on top of it
            self.sent.assert_not_called()
            self.assertEqual((self.held(), self.state.active_model), (guard.snapshot(URL, OTHER), OTHER))

    def test_failed_switch_stops_mandatory_work(self):
        for name, failure in self.failures().items():
            with self.db:
                self.db.execute('DELETE FROM metadata')
            guard.mark(self.path, URL, OTHER)
            self.state.active_model = OTHER
            self.answers = {URL: failure}
            with self.subTest(failure=name), self.assertRaises((RuntimeError, OSError)) as raised:
                self.ask()
            self.assertNotIsInstance(raised.exception, w.ReviewTransportError)
            self.assertEqual(self.held(), guard.snapshot(URL, OTHER))
        self.sent.assert_not_called()

    def test_cancel_wins_over_a_failed_unload(self):
        guard.mark(self.path, URL, OTHER)
        self.state.active_model = OTHER

        def cancelled_meanwhile():
            with self.db:
                self.db.execute("UPDATE subtitle_jobs SET status='cancel_requested'")
            return ConnectionRefusedError()
        self.answers = {URL: cancelled_meanwhile}
        with self.assertRaises(w.JobCancelled), self.optional():
            self.ask()
        self.assertIsNotNone(self.held())

    def test_real_database_fault_is_not_a_missing_review(self):
        self.state.active_model = OTHER
        self.answers = {URL: unloaded(OTHER), URL[:-8]+'ps': dict(models=[])}
        with patch.object(guard, 'clear', side_effect=sqlite3.DatabaseError('malformed')), \
                self.assertRaisesRegex(sqlite3.DatabaseError, 'malformed'), self.optional():
            self.ask()
        self.sent.assert_not_called()

    def test_confirmed_switch_continues(self):
        guard.mark(self.path, URL, OTHER)
        self.state.active_model = OTHER
        self.answers = {URL: unloaded(OTHER), URL[:-8]+'ps': dict(models=[])}
        with self.optional():
            self.ask()
        self.assertEqual((self.held(), self.state.active_model), (guard.snapshot(URL, MODEL), MODEL))

    def test_cloud_question_never_touches_the_hold(self):
        guard.mark(self.path, URL, OTHER)
        self.state.device = 'cloud-vast'
        with patch.object(w, 'TRANSLATE_URL', CLOUD), patch('gpu_policy.require_cloud_gpu', side_effect=lambda u, r, *a, **k: r), \
                patch.object(guard, 'mark') as mark, patch.object(guard, 'release') as release:
            self.sent.side_effect = lambda *a, **k: reply(dict(model=MODEL, done=True, done_reason='stop', response='Ja.'))
            self.ask()
        mark.assert_not_called()
        release.assert_not_called()
        self.assertEqual(self.held(), guard.snapshot(URL, OTHER))


if __name__ == '__main__':
    unittest.main()
