"""588, D5 and D6: a returned server with an earlier failed check, and resumable model transfers that can be stopped.

Temporary databases and files, a simulated provider and a test server on the loopback address. No rental, model or outside network."""
import contextlib
import hashlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'app'), str(ROOT / 'ai')]
import cloud_control
import cloud_cpu_service as gateway
import cloud_full_track
import cloud_lease
import cloud_operation
import cloud_runtime
from cloud_runtime_gateway import install_runtime_gateway

TOKEN = 'T' * 24


class Cancelled(RuntimeError):
    pass


class Inline:
    """The supervisor's pool, run at once so that each step is visible."""
    def submit(self, fn, *args):
        fn(*args)


class ReturnedServer(unittest.TestCase):
    """D5."""
    def setUp(self):
        self.enterContext(patch.object(cloud_control.api, '_call', side_effect=AssertionError('network')))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = root / 'queue.db'
        self.db = self.enterContext(contextlib.closing(sqlite3.connect(self.path)))
        self.db.executescript('CREATE TABLE metadata(key PRIMARY KEY,value); CREATE TABLE subtitle_jobs(id INTEGER PRIMARY KEY);')
        cloud_lease.initialize(self.path)
        plan = dict(provider='vast', limit='0.5', key_version=cloud_lease.fingerprint('synthetic'))
        self.now = time.time()
        with self.db as db:
            self.gen = db.execute(
                """INSERT INTO cloud_leases(nonce,plan,phase,started,ready,activity,job,health_error,last_checked)
                   VALUES ('n',?,'leased',?,?,?,7,?,?)""",
                (json.dumps(plan), self.now - 900, self.now - 800, self.now - 700, self.now - 40, self.now - 10)).lastrowid
            db.execute("""INSERT INTO cloud_orders(label,generation,provider,key_version,phase,sent,api)
                          VALUES ('synthetic',?,'vast',?,'accepted',?,'v0+list-v1')""", (self.gen, plan['key_version'], self.now - 900))
            db.execute("""INSERT INTO cloud_instances(provider,key_version,remote_id,label,phase,price,created,due)
                          VALUES ('vast',?,'81','synthetic','verified','0.4',?,?)""", (plan['key_version'], self.now - 900, self.now + 9999))
            cloud_lease.put(db, 'cloud_heartbeat', str(self.now))
            cloud_lease.put(db, cloud_lease.KEY, json.dumps(dict(price=.4, quoted_price=.4)))
        self.control = cloud_control.Supervisor(self.path, root)
        self.control.last_probe = self.now      # the ordinary interval would wait another 30 s
        self.control.server = dict(provider='vast', generation=self.gen, base_url='https://lease.invalid/x', expires=self.now + 7200,
                                   plan=plan, tls_context=None, instance_id='81', label='synthetic', offer=dict(price=.4))
        self.price, self.health, self.during = .4, dict(status='ready', device='cuda'), lambda: None
        self.asked = 0
        self.enterContext(patch.object(cloud_control.cloud_market, 'load_keys', return_value={'vast': 'synthetic'}))
        self.enterContext(patch.object(cloud_control.api, 'instance_status', side_effect=self.status))
        self.enterContext(patch.object(cloud_control.urllib.request, 'HTTPSHandler'))
        self.enterContext(patch.object(cloud_control.urllib.request, 'build_opener', return_value=SimpleNamespace(open=self.answer)))
        self.offset = 0
        clock, steady = time.time, time.monotonic
        self.enterContext(patch('time.time', side_effect=lambda: clock() + self.offset))
        self.enterContext(patch('time.monotonic', side_effect=lambda: steady() + self.offset))

    def status(self, *args, **kwargs):
        self.asked += 1
        self.during()
        if isinstance(self.price, Exception):
            raise self.price
        return {'dph_total': self.price}

    def answer(self, *args, **kwargs):
        if isinstance(self.health, Exception):
            raise self.health
        return io.BytesIO(json.dumps(self.health).encode())

    def lease(self):
        with cloud_lease.write(self.path) as db:
            row = db.execute('SELECT * FROM cloud_leases').fetchone()
            return dict(row, available=cloud_lease.available(db, self.gen))

    def back(self, reusable=True):
        self.control.give_back(self.gen, 7, reusable, used=True)
        return self.lease()

    def tick(self, seconds=2):
        self.offset += seconds
        self.control.tick(Inline())
        return self.lease()

    def test_a_server_that_answers_again_becomes_ready_for_the_next_job(self):
        held = self.back()
        # Nothing is certified yet: no job can take the server and nothing has been closed.
        self.assertEqual((held['phase'], held['job'], held['stop'], held['available'], self.asked), ('leased', 7, 0, False, 0))
        self.tick()
        after = self.tick()
        self.assertEqual((after['phase'], after['job'], after['stop'], after['health_error']), ('ready', None, 0, None))
        self.assertTrue(after['available'])
        self.assertEqual((after['generation'], self.asked), (self.gen, 1))
        self.assertLess(abs(after['activity'] - self.now), 1)       # the wait does not postpone the idle limit
        self.assertTrue(self.control.flush_returns())

    def test_a_loan_without_an_earlier_fault_is_returned_without_a_question(self):
        with self.db as db:
            db.execute('UPDATE cloud_leases SET health_error=NULL')
        self.assertEqual(self.back()['phase'], 'ready')
        self.assertEqual(self.asked, 0)

    def test_the_fault_must_be_answered_by_both_the_provider_and_the_server(self):
        down = cloud_control.api.ProviderError('synthetic')
        for name, price, health in (('provider silent', down, None), ('price unknown', None, None),
                                    ('server loading', .4, dict(status='loading', device='cuda')), ('server silent', .4, OSError()),
                                    ('both', down, OSError())):
            with self.subTest(name):
                self.doCleanups()
                self.setUp()
                self.price, self.health = price, health or self.health
                self.back()
                phases = []
                for _ in range(40):
                    row = self.tick()
                    phases.append(row['phase'])
                    self.assertFalse(row['available'])
                    if row['phase'] != 'leased':
                        break
                self.assertEqual((phases[-1], row['stop'], row['job']), ('closing', 1, None))
                self.assertNotIn('ready', phases)
                self.assertLessEqual(self.offset, cloud_control.RETURN_CHECK_SECONDS + 4)
                self.assertTrue(2 <= self.asked <= 7, self.asked)

    def test_a_later_check_within_the_limit_is_enough(self):
        self.health = dict(status='loading', device='cuda')
        self.back()
        self.assertEqual(self.tick()['phase'], 'leased')
        self.health = dict(status='ready', device='cuda')
        self.assertEqual(self.tick(12)['phase'], 'leased')
        self.assertEqual(self.tick()['phase'], 'ready')

    def test_a_higher_price_or_a_lost_server_closes_at_once(self):
        for name, change in (('price', dict(price=.51)), ('identity', dict(price=ValueError())), ('device', dict(health=dict(status='ready', device='cpu')))):
            with self.subTest(name):
                self.doCleanups()
                self.setUp()
                vars(self).update(change)
                self.back()
                row = self.tick()
                self.assertEqual((row['phase'], row['stop'], self.asked), ('closing', 1, 1))
                self.assertTrue(self.control.unsafe.is_set())

    def stop(self):
        with contextlib.closing(sqlite3.connect(self.path, timeout=1)) as other, other:
            other.execute('UPDATE cloud_leases SET stop=1')

    def test_a_stop_wins_before_during_and_after_the_check(self):
        for moment in ('before the return', 'before the check', 'during the check', 'after the check'):
            with self.subTest(moment):
                self.doCleanups()
                self.setUp()
                if moment == 'before the return':
                    self.stop()
                    self.assertEqual(self.back()['phase'], 'closing')
                    self.assertEqual(self.asked, 0)
                    continue
                self.back()
                if moment == 'before the check':
                    self.stop()
                    self.assertEqual(self.tick()['phase'], 'closing')
                    self.assertEqual(self.asked, 0)
                    continue
                if moment == 'during the check':
                    self.during = self.stop         # the check itself then succeeds
                self.tick()
                if moment == 'after the check':
                    self.stop()
                row = self.tick()
                self.assertEqual((row['phase'], row['available']), ('closing', False))

    def test_uncertain_cleanup_is_never_helped_by_a_new_check(self):
        for reason in ('not reusable', 'unsafe', 'other generation', 'no server'):
            with self.subTest(reason):
                self.doCleanups()
                self.setUp()
                if reason == 'unsafe':
                    self.control.unsafe.set()
                elif reason == 'other generation':
                    self.control.server['generation'] += 1
                elif reason == 'no server':
                    self.control.server = None
                self.assertEqual(self.back(reusable=reason != 'not reusable')['phase'], 'closing')
                self.assertEqual(self.asked, 0)

    def test_the_first_decision_stands_while_the_check_runs(self):
        self.back()
        self.assertEqual(self.back(reusable=False)['phase'], 'leased')
        self.tick()
        self.assertEqual(self.tick()['phase'], 'ready')

    def test_the_providers_own_waiting_time_is_respected(self):
        self.price = cloud_control.api.ProviderError('slow down', status=429, retry_after=150)
        self.back()
        while (row := self.tick(5))['phase'] == 'leased':
            pass
        self.assertEqual((row['phase'], self.asked), ('closing', 1))

    def test_a_restart_or_shutdown_during_the_check_closes(self):
        self.back()
        cloud_lease.recover(self.path, 'policy')
        self.assertEqual(self.lease()['phase'], 'closing')
        self.assertEqual(self.tick()['phase'], 'closing')
        self.doCleanups()
        self.setUp()
        self.back()
        self.control.retire(self.gen)
        self.assertEqual(self.tick()['phase'], 'closing')
        self.assertTrue(self.control.flush_returns())

    def test_other_callers_of_the_journal_still_close(self):
        self.assertTrue(cloud_lease.release(self.path, 7, True, generation=self.gen))
        self.assertEqual(self.lease()['phase'], 'closing')

    def test_the_real_supervisor_thread_settles_the_loan(self):
        thread = threading.Thread(target=self.control.loop, daemon=True)
        entered, leave = threading.Event(), threading.Event()

        def slow():
            entered.set()
            leave.wait(10)
        self.during = slow
        thread.start()
        try:
            started = time.monotonic()
            self.control.give_back(self.gen, 7, True, used=True)
            self.assertLess(time.monotonic() - started, 2)          # the job's own thread never waits for the provider
            self.assertTrue(entered.wait(10))
            self.assertEqual(self.lease()['phase'], 'leased')       # and the check holds no database lock
            leave.set()
            limit = time.monotonic() + 10
            while self.lease()['phase'] == 'leased' and time.monotonic() < limit:
                time.sleep(.01)
            self.assertEqual(self.lease()['phase'], 'ready')
        finally:
            leave.set()
            self.control.halt.set()
            self.control.wake.set()
            thread.join(10)
        self.assertFalse(thread.is_alive())

    def test_a_health_answer_in_drops_or_without_end_is_a_failed_check(self):
        def drip(size):
            self.offset += 6
            return b' '
        self.enterContext(patch.object(cloud_control.urllib.request, 'build_opener', return_value=SimpleNamespace(
            open=lambda *a, **k: contextlib.nullcontext(SimpleNamespace(read1=drip)))))
        self.control.probe(self.control.server)
        self.assertLess(self.offset, 40)
        self.assertIsNotNone(self.lease()['health_error'])
        with self.assertRaises(ValueError):
            cloud_control.read_health(io.BytesIO(b' ' * (cloud_control.HEALTH_BYTES + 1)))


class Transfer(unittest.TestCase):
    """D6: the real client against the real gateway code."""
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.local = self.root / 'local'
        self.local.mkdir()
        self.data = {'config.json': b'{}', 'model.bin': os.urandom(1024) * 4096, 'vocabulary.json': b'["synthetic"]'}
        for name, content in self.data.items():
            (self.local / name).write_bytes(content)
        self.record = {'local_path': str(self.local), 'revision': 'pinned', 'files': self.specs(self.data)}
        self.manifest = self.root / 'manifest.json'
        self.manifest.write_text(json.dumps({'reader': self.record}))
        self.enterContext(patch.object(cloud_runtime, 'reader_records', side_effect=lambda: {'reader': self.record}))
        self.enterContext(patch.object(cloud_full_track, 'MANIFEST', self.manifest))
        self.enterContext(patch.object(gateway, 'TOKEN', TOKEN))
        self.enterContext(patch.dict(os.environ, {'SUBSYNQ_CLOUD_RUNTIME_SHA256': 'synthetic'}))
        self.slept, steady = 0, time.monotonic      # waiting takes no real time
        self.enterContext(patch.object(cloud_operation, '_sleep', side_effect=self.sleep))
        self.enterContext(patch.object(cloud_operation, '_clock', side_effect=lambda: steady() + self.slept))
        self.sent, self.asked, self.faults = [], 0, {}
        self.finished = threading.Condition()
        self.open = 0
        self.base = self.rent('first')

    def sleep(self, seconds):
        self.slept += seconds

    @staticmethod
    def specs(data):
        return {name: {'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()} for name, content in data.items()}

    def rent(self, name):
        """Another server: an empty disk and an address of its own."""
        self.store = self.root / name
        self.store.mkdir()
        self.enterContext(patch.object(cloud_full_track, 'ROOT', self.store))
        (self.store / 'subsynq-runtime.sha256').write_text('synthetic')
        test = self

        class Handler(gateway.Handler):
            pass
        install_runtime_gateway(dict(vars(gateway), Handler=Handler, DEVICE='cuda'), root=self.store)
        service = Handler.do_POST

        def post(handler):
            if handler.path.endswith('/full/models'):
                test.asked += 1
                return service(handler)
            file = handler.path.rsplit('/', 1)[-1]
            test.sent.append(file)
            with test.finished:
                test.open += 1
            try:
                fault = test.faults.get(file)
                if fault is None or not fault(handler, service):
                    service(handler)
            finally:
                with test.finished:
                    test.open -= 1
                    test.finished.notify_all()
        Handler.do_POST = post
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        server.daemon_threads = True
        server.handle_error = lambda *args: None        # a broken connection is what these tests are about
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
        thread.start()

        def close():
            server.shutdown()
            server.server_close()
            thread.join(5)
        self.addCleanup(close)
        return f'http://127.0.0.1:{server.server_port}/{TOKEN}'

    def broken(self, times, *, after=False):
        """Lose the connection before the file is stored, or `after`: only the answer is lost."""
        left = [times]

        def fault(handler, service):
            if not left[0]:
                return False
            left[0] -= 1
            if after:
                handler.respond = lambda *args, **kwargs: None
                service(handler)
            handler.close_connection = True
            return True
        return fault

    def quiet(self):
        with self.finished:
            self.assertTrue(self.finished.wait_for(lambda: not self.open, 10))

    def stored(self):
        self.quiet()
        folder = self.store / 'reader'
        return {path.name for path in folder.iterdir()} if folder.is_dir() else set()

    def complete(self):
        self.assertEqual(self.stored(), {name + end for name in self.data for end in ('', '.sha256')})
        for name, content in self.data.items():
            self.assertEqual((self.store / 'reader' / name).read_bytes(), content)
        self.assertTrue(cloud_full_track.ready('reader'))

    def prepare(self, **options):
        return cloud_runtime.prepare_reader(self.base, 'reader', **options)

    def test_a_fault_on_the_last_file_does_not_send_the_weights_again(self):
        self.faults['vocabulary.json'] = self.broken(1)
        self.prepare()
        self.assertEqual(self.sent, ['config.json', 'model.bin', 'vocabulary.json', 'vocabulary.json'])
        self.complete()

    def test_a_file_whose_answer_was_lost_is_not_sent_again(self):
        self.faults['model.bin'] = self.broken(1, after=True)
        self.prepare()
        self.assertEqual(self.sent, ['config.json', 'model.bin', 'vocabulary.json'])
        self.complete()

    def test_attempts_are_limited_and_the_next_job_continues(self):
        self.faults['vocabulary.json'] = self.broken(99)
        with self.assertRaises(cloud_runtime.CloudRequestError):
            self.prepare()
        self.assertEqual((self.sent.count('vocabulary.json'), self.sent.count('model.bin'), self.asked), (3, 1, 3))
        self.assertFalse(cloud_full_track.ready('reader'))
        self.faults.clear()
        self.sent.clear()
        self.prepare()
        self.assertEqual(self.sent, ['vocabulary.json'])
        self.complete()

    def test_the_limit_covers_all_files_together(self):
        self.faults = {name: self.broken(1) for name in self.data}
        with self.assertRaises(cloud_runtime.CloudRequestError):
            self.prepare()
        self.assertEqual(len(self.sent), 5)         # three failures, two files stored

    def test_another_checksum_is_neither_reused_nor_repeated(self):
        self.prepare()
        self.sent.clear()
        changed = b'["another revision"]'
        self.record = dict(self.record, revision='next', files=self.specs(dict(self.data, **{'vocabulary.json': changed})))
        # Altered in the plan only: nothing is sent, neither from the wrong local file nor by trusting the server's old copy.
        self.manifest.write_text(json.dumps({'reader': self.record}))
        with self.assertRaisesRegex(RuntimeError, 'vocabulary.json'):
            self.prepare()
        self.assertEqual(self.sent, [])
        (self.local / 'vocabulary.json').write_bytes(changed)
        self.prepare()
        self.assertEqual(self.sent, ['vocabulary.json'])
        self.data['vocabulary.json'] = changed
        self.complete()

    def test_a_server_with_another_plan_refuses_once(self):
        other = dict(self.record, files=self.specs(dict(self.data, **{'vocabulary.json': b'["different"]!'})))
        self.manifest.write_text(json.dumps({'reader': other}))
        self.assertEqual(other['files']['vocabulary.json']['bytes'], 14)
        self.data['vocabulary.json'] = b'["synthetic."]'
        (self.local / 'vocabulary.json').write_bytes(self.data['vocabulary.json'])
        self.record = dict(self.record, files=self.specs(self.data))
        with self.assertRaisesRegex(cloud_runtime.CloudRequestError, 'SHA256'):
            self.prepare()
        self.assertEqual(self.sent.count('vocabulary.json'), 1)
        self.assertEqual({name for name in self.stored() if name.startswith('vocab')}, set())

    def test_another_server_gets_every_file(self):
        self.faults['vocabulary.json'] = self.broken(99)
        with self.assertRaises(cloud_runtime.CloudRequestError):
            self.prepare()
        self.faults.clear()
        self.sent.clear()
        self.base = self.rent('second')
        self.prepare()
        self.assertEqual(self.sent, list(self.data))
        self.complete()

    def test_a_server_that_only_reports_whole_readers_still_works(self):
        with patch.object(cloud_full_track, 'verified_files', side_effect=lambda reader: {}):
            self.prepare()
        self.assertEqual(self.sent, list(self.data))
        self.prepare()
        self.assertEqual(self.sent, list(self.data))

    def stopping(self, reached, error=None):
        """A check that raises once `reached()` is true, asked at every block instead of once a second."""
        ticks = iter(range(10**9))
        self.enterContext(patch.object(cloud_operation, '_clock', side_effect=lambda: next(ticks)))

        self.enterContext(patch.object(cloud_operation, 'transfer_seconds', return_value=10**9))
        self.checks = 0

        def check():
            self.checks += 1
            if reached():
                raise error or Cancelled('stopped by the user')
        return check

    def test_a_stop_in_the_middle_of_a_large_file(self):
        middle = lambda: 'model.bin' in self.sent and self.checks > 60
        for error in (Cancelled('stopped by the user'), TimeoutError('looks like a network error')):
            for through_watch in (False, True):
                with self.subTest(error=type(error).__name__, watch=through_watch):
                    self.doCleanups()
                    self.setUp()
                    check = self.stopping(middle, error)
                    with self.assertRaises(type(error)) as caught:
                        if through_watch:
                            with cloud_operation.watch(check=check):
                                self.prepare()
                        else:
                            self.prepare(check=check)
                    self.assertIs(caught.exception, error)
                    self.assertEqual(self.sent, ['config.json', 'model.bin'])       # not sent again, and nothing after it
                    self.assertEqual(self.asked, 1)
                    self.assertEqual(self.stored(), {'config.json', 'config.json.sha256'})
                    self.assertLess(self.checks, 4 * 1024 * 1024 // 8192)

    def test_a_stop_between_files_and_before_the_first_question(self):
        with self.assertRaises(Cancelled):
            self.prepare(check=self.stopping(lambda: 'config.json' in self.sent))
        self.assertEqual(self.sent, ['config.json'])
        self.doCleanups()
        self.setUp()
        with self.assertRaises(Cancelled):
            self.prepare(check=self.stopping(lambda: True))
        self.assertEqual((self.sent, self.asked), ([], 0))

    def test_a_stop_while_waiting_for_the_next_attempt(self):
        self.faults['config.json'] = self.broken(99)

        def check():
            if self.slept:
                raise Cancelled()
        with self.assertRaises(Cancelled):
            self.prepare(check=check)
        self.assertEqual((self.sent, self.asked), (['config.json'], 1))

    def test_the_check_is_asked_about_once_a_second_during_a_transfer(self):
        check = Mock()
        self.prepare(check=check)
        self.assertLess(check.call_count, 20)       # 512 blocks in the weights alone
        self.assertGreaterEqual(check.call_count, 4)

    def test_a_receiver_that_stops_reading_ends_within_the_transfer_limit(self):
        release = threading.Event()
        self.addCleanup(release.set)
        self.data['model.bin'] = bytes(24 * 1024 * 1024)
        (self.local / 'model.bin').write_bytes(self.data['model.bin'])
        self.record = dict(self.record, files=self.specs(self.data))
        self.faults['model.bin'] = lambda handler, service: release.wait(20) or True
        started = time.monotonic()
        with patch.object(cloud_operation.Upload, 'timeout', .2), self.assertRaises(cloud_runtime.CloudRequestError):
            self.prepare()
        self.assertLess(time.monotonic() - started, 10)
        self.assertEqual(self.sent.count('model.bin'), 3)

    def test_lost_initial_manifest_reply_is_retried_before_upload(self):
        real = cloud_runtime.request
        calls = []
        def drop_first(*args, **kwargs):
            calls.append(args[1])
            if len(calls) == 1:
                raise cloud_runtime.CloudRequestError('lost')
            return real(*args, **kwargs)
        with patch.object(cloud_runtime, 'request', side_effect=drop_first):
            self.prepare()
        self.assertEqual(calls[:2], ['/full/models'] * 2)
        self.assertEqual(self.sent, list(self.data))
        self.complete()

    def test_manifest_and_file_transfers_get_shorter_limits(self):
        seen = []

        def opener(request, timeout):
            seen.append(timeout)
            return io.BytesIO(b'{"status":"ok"}')
        for body in (b'', cloud_operation.Upload(io.BytesIO(), lambda: None)):
            cloud_runtime.request('http://127.0.0.1', '/x', body, opener=opener)
        cloud_runtime.request('http://127.0.0.1', '/x', b'', timeout=5, opener=opener)
        cloud_runtime.request('http://127.0.0.1', '/full/models', b'', opener=opener)
        self.assertEqual(seen, [900, cloud_operation.TRANSFER_TIMEOUT, 5, cloud_operation.STATUS_TIMEOUT])


class Receiver(unittest.TestCase):
    """D6 on the server: what an interrupted transfer leaves behind."""
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'reader'
        self.target = self.folder / 'model.bin'
        self.data = os.urandom(3 * 1024 * 1024)
        self.spec = {'bytes': len(self.data), 'sha256': hashlib.sha256(self.data).hexdigest()}

    def handler(self, data=None, read=None):
        source = io.BytesIO(self.data if data is None else data)
        return SimpleNamespace(headers={'Content-Length': str(len(self.data))}, connection=Mock(),
                               rfile=SimpleNamespace(read=lambda size: read(source, size) if read else source.read(size)))

    def files(self):
        return {path.name for path in self.folder.iterdir()}

    def test_an_incomplete_or_altered_file_never_gets_the_name(self):
        for data in (self.data[:-1], bytes([self.data[0] ^ 1]) + self.data[1:]):
            with self.assertRaises(ValueError):
                cloud_full_track.receive_model(self.handler(data), self.target, self.spec)
            self.assertEqual(self.files(), set())
        self.assertEqual(cloud_full_track.UPLOADS, {})

    def test_a_silent_client_cannot_hold_the_transfer_for_ever(self):
        def silent(source, size):
            raise TimeoutError()
        handler = self.handler(read=silent)
        with self.assertRaises(TimeoutError):
            cloud_full_track.receive_model(handler, self.target, self.spec)
        handler.connection.settimeout.assert_called_once_with(cloud_full_track.UPLOAD_STALL_SECONDS)
        self.assertEqual(self.files(), set())

    def test_a_new_attempt_replaces_the_old_one_and_clears_leftovers(self):
        self.folder.mkdir()
        for name in ('model.bin.partial', 'model.bin.0123.partial', 'other.bin.partial'):
            (self.folder / name).write_bytes(b'left by a stopped process')
        inner = []

        def overtaken(source, size):
            if not inner:
                inner.append(1)
                cloud_full_track.receive_model(self.handler(), self.target, self.spec)
            return source.read(size)
        with self.assertRaisesRegex(ValueError, 'ersatts'):
            cloud_full_track.receive_model(self.handler(read=overtaken), self.target, self.spec)
        self.assertEqual(self.files(), {'model.bin', 'model.bin.sha256', 'other.bin.partial'})
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertEqual(cloud_full_track.UPLOADS, {})


if __name__ == '__main__':
    unittest.main()
