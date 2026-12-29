"""Only disposable queues, controlled time and simulated services."""
import json
import os
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cloud_lease as ledger
import cloud_session
import hardware
import test_579_lease as rentals
import test_585_lease as checks
import translation_lease
import worker as w


class Handoff(unittest.TestCase):
    def setUp(self):
        c = self.c = rentals.LeaseTests()
        self.addCleanup(c.doCleanups)
        c.setUp()
        server = c.ready()
        server['expires'] = time.time() + 7200
        self.enterContext(patch.multiple(w, DATABASE=c.path, _CONTROL=c.control,
                                        _KEPT_CLOUD=server, STANDARD_PIPELINE=True, _CLAIMS={}))
        self.unload = self.enterContext(patch.object(w, 'unload_cloud_models', return_value=False))
        self.enterContext(patch.object(w, 'cloud_server_is_ready', return_value=True))
        with ledger.write(c.path) as db:
            db.executemany("""INSERT INTO subtitle_jobs(id,media_path,media_name,status,created_at,
                              updated_at,execution_mode) VALUES(?,?,'test','queued','now','now',?)""",
                           [(7,'first','cloud-gpu'),(8,'next','cloud-gpu'),(9,'local','cpu')])
        self.job = w.claim_job()
        self.assertEqual(self.job['id'], 7)

    def state(self):
        with ledger.write(self.c.path) as db:
            return ledger.current(db)

    def finish_locked(self):
        with patch.object(ledger, 'release', side_effect=sqlite3.OperationalError('database is locked')):
            w.finish_cloud_chain(self.job, 'vast', 'cuda', 81, 'unused', None, True)

    def test_real_writer_lock_with_simulated_delays(self):
        # Hold a real writer, shorten SQLite's busy timeout and advance only
        # the simulated supervisor clock. No waiting a minute per test.
        connect = sqlite3.connect
        for seconds in (1, 11, 60):
            for unloaded in (False, True):
                with self.subTest(seconds=seconds, unloaded=unloaded):
                    self.doCleanups()
                    self.setUp()
                    self.unload.return_value = unloaded
                    end = time.time()
                    with ledger.write(self.c.path), patch('sqlite3.connect',
                            side_effect=lambda path, **kw: connect(path, timeout=.005)):
                        w.finish_cloud_chain(self.job, 'vast', 'cuda', 81, 'unused', None, True)
                        self.assertFalse(self.c.control.flush_returns())
                    with patch('time.time', return_value=end+seconds):
                        w.release_lease(self.job)
                        state = self.state()
                        self.assertEqual(state['phase'], 'ready' if unloaded else 'closing')
                        self.assertIsNone(state['job'])
                        if unloaded:
                            self.assertLess(abs(state['activity']-end), 1)

    def test_price_fails_closed_before_assignment(self):
        w.release_lease(self.job)
        with ledger.write(self.c.path) as db:
            ledger.put(db,ledger.KEY,json.dumps(dict(price=1,quoted_price=.2)))
        self.assertEqual(w.claim_job()['id'],9)

    def test_short_lock_never_loses_negative_decision(self):
        self.finish_locked()
        w.release_lease(self.job)
        self.assertEqual(self.state()['phase'], 'closing')
        self.assertEqual(w.claim_job()['id'], 9)
        self.unload.assert_called_once()

    def test_stop_and_delayed_retry_in_supervisor(self):
        self.finish_locked()
        with patch.object(ledger, 'release', side_effect=sqlite3.OperationalError('locked')):
            w.release_lease(self.job)
        self.assertEqual(self.state()['job'], 7)
        self.assertEqual(w.claim_job()['id'], 9)
        cloud_session.request(self.c.path, 'stop')
        pool = Mock()
        self.c.control.tick(pool)
        self.assertEqual(self.state()['phase'], 'closing')
        self.assertIsNone(self.state()['job'])
        self.assertTrue(pool.submit.called)
        self.assertIsNone(w.claim_job())

    def test_delayed_success_uses_end_time_even_after_long_job(self):
        self.unload.return_value = True
        now = time.time()
        with ledger.write(self.c.path) as db:
            db.execute('UPDATE cloud_leases SET activity=?', (now-7200,))
        self.finish_locked()
        with patch('time.time', return_value=now+11):
            w.release_lease(self.job)
        self.assertLess(abs(self.state()['activity']-now), 2)
        self.assertEqual(w.claim_job()['id'], 8)

    def test_generation_change_and_unused_loan(self):
        before = self.state()['activity']
        w.release_lease(self.job)
        self.assertEqual(self.state()['activity'], before)
        self.assertEqual(w.claim_job()['id'], 8)
        ledger.release(self.c.path, 8, False, generation=self.c.gen+1)
        self.assertEqual(self.state()['job'], 8)

    def test_lost_health_overrides_positive_result(self):
        self.unload.return_value = True
        self.finish_locked()
        self.c.control.unsafe.set()
        w.release_lease(self.job)
        self.assertEqual(self.state()['phase'], 'closing')

    def test_restart_closes_unreturned_lease(self):
        self.finish_locked()
        ledger.recover(self.c.path,'policy')
        self.assertEqual(self.state()['phase'], 'closing')

    def test_stale_health_blocks_claim_even_with_heartbeat(self):
        w.release_lease(self.job)
        with ledger.write(self.c.path) as db:
            db.execute('UPDATE cloud_leases SET last_checked=?',(time.time()-3600,))
            self.assertFalse(ledger.claim(db,8))
        self.assertEqual(w.claim_job()['id'],9)


class Freshness(unittest.TestCase):
    def test_check_is_independent_of_heartbeat(self):
        c = checks.LeaseTests()
        self.addCleanup(c.doCleanups)
        c.setUp()
        for provider in ('vast','runpod'):
            c.plan['provider'] = c.control.server['provider'] = provider
            for stamp in (None, time.time()-3600, time.time()+900):
                c.lease(last_checked=stamp,plan=json.dumps(c.plan))
                with self.assertRaises(translation_lease.LeaseError):
                    translation_lease.verify(c.worker,c.job,'cloud-'+provider,c.check,
                                             deadline=time.monotonic()+.02)
            c.lease(last_checked=time.time()-3600)
            c.during[c.checks+1] = c.heal
            translation_lease.verify(c.worker,c.job,'cloud-'+provider,c.check,
                                     deadline=time.monotonic()+1)


class HardwareDisplay(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root/'hardware-status.json'
        self.path.write_text('{}')
        self.enterContext(patch.multiple(w,HARDWARE=self.path,GPU_ASR_ENABLED=False,
                                        NATIVE_CUDA_ENABLED=False,hardware_preference=lambda:'cpu'))
        self.enterContext(patch.object(w,'resource_usage',return_value=dict(cpu_percent=10,ram_used_gb=1,ram_total_gb=2)))

    def test_status_write_is_optional_and_recovers(self):
        with patch.object(os,'replace',side_effect=OSError(28,'full')):
            w.refresh_resource_usage()
            w.set_hardware(False)
        w.set_hardware(False)
        w.refresh_resource_usage()
        self.assertEqual(hardware.load_hardware(self.root)['resources']['cpu_percent'],10)
        old = time.time()-180
        os.utime(self.path,(old,old))
        self.assertIsNone(hardware.load_hardware(self.root)['resources'])

    def test_update_loop_continues_after_bad_sample(self):
        with patch.object(w,'refresh_resource_usage',side_effect=[OSError(),None]) as refresh, \
             patch('time.sleep',side_effect=[None,StopIteration()]), self.assertRaises(StopIteration):
            w.resource_refresh_loop()
        self.assertEqual(refresh.call_count,2)

    def test_bad_status_does_not_stop_update(self):
        for body in ('[]','{"available":[null]}','not JSON'):
            self.path.write_text(body)
            w.refresh_resource_usage()
            w.set_hardware(False)
            self.assertIsInstance(json.loads(self.path.read_text()),dict)
