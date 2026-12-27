"""585: a passing health fault on the rented GPU. Real journal and supervisor code on a temporary database; no provider, network or model."""
import contextlib
import io
import json
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'app'), str(ROOT / 'ai')]
import cloud_control
import cloud_lease
import translation_lease as tl

URL = 'https://lease.invalid/secret'


class Cancelled(RuntimeError):
    pass


class LeaseTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(contextlib.ExitStack())
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.path = root / 'queue.db'
        self.db = stack.enter_context(contextlib.closing(sqlite3.connect(self.path)))
        self.db.executescript('CREATE TABLE metadata(key PRIMARY KEY,value); CREATE TABLE subtitle_jobs(id INTEGER PRIMARY KEY);')
        cloud_lease.initialize(self.path)
        self.plan = dict(provider='vast', limit='0.5', key_version=cloud_lease.fingerprint('synthetic'))
        now = time.time()
        with self.db as db:
            self.generation = db.execute(
                "INSERT INTO cloud_leases(nonce,plan,phase,started,job,last_checked) VALUES ('n',?,'leased',?,7,?)",
                (json.dumps(self.plan), now - 100, now - 50)).lastrowid
            cloud_lease.put(db, 'cloud_heartbeat', str(now))
            cloud_lease.put(db, cloud_lease.KEY, json.dumps(dict(price=.4, quoted_price=.4)))
        self.control = cloud_control.Supervisor(self.path, root)
        self.control.server = dict(provider='vast', generation=self.generation, base_url=URL, expires=now + 3600, plan=self.plan,
                                   tls_context=None, instance_id='1', label='synthetic', offer=dict(price=.4))
        self.worker = SimpleNamespace(DATABASE=self.path, _CONTROL=self.control, cloud_lease=cloud_lease, cloud_base_url=lambda: URL)
        self.job = dict(id=7, _cloud_generation=self.generation)
        self.checks = 0
        self.during = {}                # number of the check -> what happens meanwhile
        stack.enter_context(patch.object(tl, 'STEP_SECONDS', .001))

    def lease(self, **values):
        with self.db as db:
            for column, value in values.items():
                db.execute(f'UPDATE cloud_leases SET {column}=?', (value,))

    def meta(self, key, value):
        with self.db as db:
            cloud_lease.put(db, key, value)

    def fault(self):
        now = time.time() - 40
        self.lease(health_error=now, last_checked=now)

    def heal(self):
        self.lease(health_error=None, last_checked=time.time())

    def check(self):
        self.checks += 1
        self.during.get(self.checks, lambda: None)()

    def verify(self, **options):
        options.setdefault('deadline', time.monotonic() + 5)
        return tl.verify(self.worker, self.job, 'cloud-vast', self.check, **options)

    def refused(self, reason, **options):
        with self.assertRaisesRegex(RuntimeError, 'Molnsessionen') as caught:
            self.verify(**options)
        self.assertIsInstance(caught.exception, tl.LeaseError)
        self.assertEqual(caught.exception.reason, reason)

    def test_healthy_lease_returns_without_waiting(self):
        self.verify()
        self.verify(deadline=None)
        self.assertEqual(self.checks, 0)

    def test_local_and_unmanaged_devices(self):
        self.control.unsafe.set()
        for device in ('cpu', 'cuda'):
            tl.verify(self.worker, self.job, device, self.check)
        self.worker._CONTROL = None
        self.refused('identity')
        self.job = dict(id=7)
        self.verify()

    def test_same_lease_is_used_again_after_a_passing_fault(self):
        self.fault()
        self.during[3] = self.heal
        self.verify()
        self.assertEqual(self.checks, 3)
        self.assertEqual(self.db.execute('SELECT generation,phase,job,stop FROM cloud_leases').fetchall(),
                         [(self.generation, 'leased', 7, 0)])

    def test_waits_without_a_deadline_but_not_for_ever(self):
        self.fault()
        self.during[2] = self.heal
        self.verify(deadline=None)
        self.fault()
        with patch.object(tl, 'WAIT_SECONDS', .05):
            self.refused('timeout', deadline=None)
            self.refused('timeout', deadline=time.monotonic() + 60)

    def test_deadline_ends_the_wait_and_an_expired_one_never_starts_it(self):
        self.fault()
        started = time.monotonic()
        self.refused('timeout', deadline=started + .05)
        self.assertLess(time.monotonic() - started, 2)
        self.checks = 0
        self.refused('timeout', deadline=time.monotonic() - 1)
        self.heal()
        self.refused('timeout', deadline=time.monotonic() - 1)
        self.assertEqual(self.checks, 0)

    def test_recovery_after_the_deadline_is_too_late(self):
        self.fault()
        end = time.monotonic() + .05

        def late():
            time.sleep(max(0, end - time.monotonic()) + .01)
            self.heal()
        self.during[1] = late
        self.refused('timeout', deadline=end)

    def test_cleared_fault_needs_a_new_supervisor_reading(self):
        self.fault()
        self.during[1] = lambda: self.lease(health_error=None)
        self.refused('timeout', deadline=time.monotonic() + .05)
        self.fault()
        self.checks = 0
        self.during = {1: lambda: self.lease(health_error=None), 4: self.heal}
        self.verify()
        self.assertEqual(self.checks, 4)

    def test_untrustworthy_fault_is_refused_at_once(self):
        for value in ('failed', '', 0, -1, time.time() + 3600, float('inf'), b'1'):
            with self.subTest(value=value):
                self.lease(health_error=value)
                self.refused('health')
        self.assertEqual(self.checks, 0)

    def changes(self):
        lease, meta, server = self.lease, self.meta, self.control.server
        price = lambda **values: meta(cloud_lease.KEY, json.dumps(dict(dict(price=.4, quoted_price=.4), **values)))
        return [
            ('identity', lambda: lease(generation=self.generation + 1)),
            ('identity', lambda: lease(job=8)),
            ('identity', lambda: lease(job=None)),
            ('identity', lambda: lease(phase='ready')),
            ('identity', lambda: lease(phase='closed')),
            ('identity', lambda: lease(plan='broken')),
            ('identity', lambda: lease(plan=json.dumps(dict(self.plan, provider='runpod')))),
            ('identity', lambda: self.job.pop('_cloud_generation')),
            ('identity', lambda: server.update(generation=self.generation + 1)),
            ('identity', lambda: server.update(provider='runpod')),
            ('identity', lambda: server.update(base_url='https://other.invalid')),
            ('identity', lambda: server.pop('expires')),
            ('identity', lambda: setattr(self.control, 'server', None)),
            ('stopped', lambda: lease(stop=1)),
            ('stopped', self.control.unsafe.set),
            ('stopped', lambda: meta('cloud_disabled', 'image')),
            ('stopped', lambda: meta('cloud_key_change', 'vast')),
            ('price', lambda: price(price=.51)),
            ('price', lambda: price(quoted_price=.51)),
            ('price', lambda: price(price=None)),
            ('price', lambda: meta(cloud_lease.KEY, 'broken')),
            ('price', lambda: lease(plan=json.dumps(dict(self.plan, limit=None)))),
            ('expired', lambda: server.update(expires=time.time() + 59)),
            ('supervision', lambda: meta('cloud_heartbeat', str(time.time() - 60))),
        ]

    def test_hard_stops_before_and_during_a_wait(self):
        for index in range(len(self.changes())):
            for waiting in (False, True):
                with self.subTest(change=index, waiting=waiting):
                    self.doCleanups()
                    self.setUp()
                    reason, change = self.changes()[index]
                    if waiting:
                        self.fault()
                        # Even health confirmed at the same moment must not hide the loss.
                        self.during[2] = lambda: (self.heal(), change())
                    else:
                        change()
                    self.refused(reason)
                    self.assertEqual(self.checks, 2 if waiting else 0)

    def test_replaced_server_or_control_is_never_adopted(self):
        def server():
            self.control.server = dict(self.control.server)

        def control():
            self.worker._CONTROL = SimpleNamespace(server=self.control.server, unsafe=threading.Event())
        for swap in (server, control):
            with self.subTest(swap=swap.__name__):
                self.fault()
                self.checks = 0
                self.during[1] = lambda: (self.heal(), swap())
                self.refused('identity')
                self.worker._CONTROL = self.control

    def test_cancellation_is_passed_on_and_holds_no_database_lock(self):
        self.fault()

        def cancel():
            with contextlib.closing(sqlite3.connect(self.path, timeout=0)) as other, other:
                other.execute('BEGIN EXCLUSIVE')
            raise Cancelled('stopped by the user')
        self.during[2] = cancel
        with self.assertRaisesRegex(Cancelled, 'stopped by the user'):
            self.verify()
        self.assertEqual(self.checks, 2)

    def test_cancellation_wins_over_a_recovered_lease(self):
        self.fault()

        def both():
            self.heal()
            raise Cancelled()
        self.during[1] = both
        with self.assertRaises(Cancelled):
            self.verify()

    def test_stop_wakes_a_sleeping_wait(self):
        self.fault()
        timer = threading.Timer(.05, self.control.unsafe.set)
        self.addCleanup(timer.join)
        started = time.monotonic()
        with patch.object(tl, 'STEP_SECONDS', 30):
            timer.start()
            self.refused('stopped', deadline=started + 60)
        self.assertLess(time.monotonic() - started, 10)

    def probe(self, *, price=.4, provider_down=False, health='ready'):
        """One real supervisor round with simulated answers."""
        def status(*args, **kwargs):
            if provider_down:
                raise cloud_control.api.ProviderError('synthetic')
            return {}
        reply = SimpleNamespace(open=lambda *a, **k: io.BytesIO(json.dumps(dict(status=health, device='cuda')).encode()))
        with (patch.object(cloud_control.cloud_market, 'load_keys', return_value={'vast': 'synthetic'}),
              patch.object(cloud_control.api, 'instance_status', side_effect=status),
              patch.object(cloud_control.api, 'rate', side_effect=lambda provider, info: cloud_lease.amount(price)),
              patch.object(cloud_control.urllib.request, 'HTTPSHandler'),
              patch.object(cloud_control.urllib.request, 'build_opener', return_value=reply)):
            self.control.probe(self.control.server)

    def test_real_supervisor_confirms_health_and_price_together(self):
        self.probe(provider_down=True)
        self.assertIsNotNone(self.db.execute('SELECT health_error FROM cloud_leases').fetchone()[0])
        self.during = {1: lambda: self.probe(provider_down=True), 2: lambda: self.probe(health='starting'), 3: self.probe}
        self.verify()
        self.assertEqual(self.checks, 3)

    def test_real_supervisor_finds_a_higher_price(self):
        self.probe(provider_down=True)
        self.during[1] = lambda: self.probe(price=.51)
        self.refused('stopped')
        self.assertEqual(self.checks, 1)

    def test_reading_changes_nothing_and_calls_no_provider(self):
        with (patch.object(cloud_control.api, '_call', side_effect=AssertionError),
              patch.object(cloud_control.urllib.request, 'urlopen', side_effect=AssertionError)):
            for prepare, reason in ((lambda: None, None), (self.fault, 'timeout'), (lambda: self.lease(stop=1), 'stopped')):
                prepare()
                before = list(self.db.iterdump())
                if reason:
                    self.refused(reason, deadline=time.monotonic() + .02)
                else:
                    self.verify()
                self.assertEqual(list(self.db.iterdump()), before)
        self.assertFalse(self.control.wake.is_set())


if __name__ == '__main__':
    unittest.main()
