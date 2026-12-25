import json
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import ANY, patch

import cloud_cost
import cloud_lease as ledger
import cloud_market
import cloud_provider as api
import cloud_session as session
from cloud_control import Supervisor
from jobs import initialize_jobs
import worker


class LeaseTests(unittest.TestCase):
    key = 'example-key'
    offer = {'id': 42, 'gpu': 'RTX 4090', 'price': 0.2}

    def setUp(self):
        self.enterContext(patch.object(api, '_call', side_effect=AssertionError('network')))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / 'test.db'
        self.control = Supervisor(self.path, self.root)
        with ledger.write(self.path) as db:
            db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT)")
        initialize_jobs(self.path)
        for provider in ('vast', 'runpod'):
            cloud_market.save_key(self.root, provider, self.key)
        self.profile()
        ledger.recover(self.path, 'policy')

    def profile(self, provider='vast', cap=0.25, gpu='RTX 4090'):
        with ledger.write(self.path) as db:
            ledger.put(
                db,
                'cloud_cost_profile',
                json.dumps(dict(cloud_cost.DEFAULT_PROFILE, provider=provider, max_hourly=cap, gpu=gpu)),
            )

    def state(self):
        return session.load(self.path)

    def start(self):
        token = self.state()['approval']['token']
        session.request(self.path, 'start', plan_version=token)
        session.request(self.path, 'start', plan_version=token)
        with ledger.write(self.path) as db:
            self.gen, self.plan = ledger.take(db)
            self.assertIsNone(ledger.take(db))
        self.control.generation, self.control.plan = self.gen, self.plan

    def order(self, result=(81, 0.21)):
        with patch.object(api, 'create', return_value=result) as create:
            label, raw, cost = self.control.order(self.gen, self.plan, self.key, self.offer, 'script')
            create.assert_called_once()
        return label, raw, cost

    def ready(self):
        self.start()
        label, raw, cost = self.order()
        server = dict(
            plan=self.plan,
            label=label,
            instance_id=raw,
            offer=self.offer.copy(),
            provider='vast',
            generation=self.gen,
            mode='cuda',
            session=True,
        )
        with patch.object(api, 'instance_status', side_effect=[{'dph_total': 0.21}, {'dph_total': '0.23'}]):
            self.control.check_price(self.gen, self.plan, self.key, label, raw, cost)
            self.control.check_price_before_ready(server)
        ledger.ready(self.path, self.gen, label, server['offer'])
        self.control.server = server
        return server

    def work(self):
        with ledger.write(self.path) as db:
            return ledger.due_work(db, time.time() + 1)

    def reconcile(self):
        items = self.work()
        self.assertEqual(len(items), 1)
        ledger.reconcile(self.path, self.root, *items[0])

    def test_limit_is_frozen_and_price_is_reverified(self):
        self.ready()
        self.assertEqual(self.state()['price'], 0.23)
        self.assertEqual(self.state()['quoted_price'], 0.2)
        self.assertFalse(self.state()['plan_changed'])
        self.profile(gpu='RTX 5090')
        self.assertTrue(self.state()['plan_changed'])
        self.assertEqual(self.state()['gpu'], 'RTX 4090')
        session.request(self.path, 'stop')
        self.assertEqual(self.state()['state'], 'closing')
        self.control.retire(self.gen)
        with patch.object(api, 'destroy', return_value=False):
            self.reconcile()
        self.assertEqual(self.state()['state'], 'closing')
        self.assertFalse(self.work())
        session.request(self.path, 'check')
        with patch.object(api, 'destroy', return_value=True):
            self.reconcile()
        self.assertEqual(self.state()['state'], 'off')
        self.assertIn('closed_at', self.state())

    def test_invalid_profiles_cannot_purchase(self):
        token = self.state()['approval']['token']
        for cap in (0, -1, True, float('nan'), 'inf', 'x', [], {}):
            self.profile(cap=cap)
            self.assertNotIn('approval', self.state())
            with self.assertRaises(ledger.Blocked):
                session.request(self.path, 'start', plan_version=token)
        for cap in (None, '', 5):
            self.profile(cap=cap)
            self.assertEqual(self.state()['approval']['limit'], 2)
        self.profile('runpod')
        with self.assertRaises(ledger.Blocked):
            session.request(self.path, 'start', plan_version=token)
        self.start()
        self.profile(cap=1.6)
        with patch.object(api, 'create') as create, self.assertRaises(ledger.Blocked):
            self.control.order(self.gen, self.plan, self.key, dict(self.offer, price=1.6), '')
        create.assert_not_called()

    def test_status_price_blocks_overcharge_and_missing_rate(self):
        self.start()
        label, raw, _ = self.order()
        for value in (9, '9.00', '0.25000000001', None):
            with patch.object(api, 'instance_status', return_value={'dph_total': value}), patch(
                'cloud_control.time.sleep'
            ), self.assertRaises(ledger.Blocked):
                self.control.check_price(self.gen, self.plan, self.key, label, raw, 0.2)
            with self.assertRaises(ledger.Blocked):
                ledger.ready(self.path, self.gen, label, self.offer)
        with patch.object(api, 'instance_status', return_value={'dph_total': '0.25'}):
            self.assertEqual(self.control.check_price(self.gen, self.plan, self.key, label, raw, 0.2), 0.25)

    def test_stop_during_create_registers_id_for_cleanup_only(self):
        self.start()

        def late(*args, **kwargs):
            session.request(self.path, 'stop')
            return 82, 0.2

        with patch.object(api, 'create', side_effect=late), self.assertRaises(ledger.Blocked):
            self.control.order(self.gen, self.plan, self.key, self.offer, '')
        self.control.retire(self.gen)
        with patch.object(api, 'destroy', return_value=True) as destroy:
            self.reconcile()
            destroy.assert_called_once_with('vast', self.key, 82, account_verified=True, expected_label=ANY)
        self.assertEqual(self.state()['state'], 'off')

    def test_stop_after_refusal_prevents_second_order(self):
        self.start()
        with patch.object(api, 'create', side_effect=api.Refused('busy')) as create:
            with self.assertRaises(api.Refused):
                self.control.order(self.gen, self.plan, self.key, self.offer, '')
            session.request(self.path, 'stop')
            with self.assertRaises(ledger.Blocked):
                self.control.order(self.gen, self.plan, self.key, self.offer, '')
            create.assert_called_once()

    def test_lost_receipt_then_restart_and_ambiguous_search(self):
        self.start()
        with patch.object(api, 'create', side_effect=TimeoutError), self.assertRaises(TimeoutError):
            self.control.order(self.gen, self.plan, self.key, self.offer, '')
        ledger.recover(self.path, 'policy')
        self.profile('runpod')
        with self.assertRaises(ledger.Blocked):
            session.request(self.path, 'start', plan_version='another')
        with patch.object(api, 'discover', return_value=[]):
            self.reconcile()
        self.assertEqual(self.state()['state'], 'unknown')
        session.request(self.path, 'check')
        with patch.object(api, 'discover', return_value=[81, 82]):
            self.reconcile()
        self.assertEqual(self.state()['state'], 'blocked')
        self.assertEqual(self.state()['pending_count'], 2)
        self.assertFalse(self.work())

    def test_db_failure_after_creation_leaves_recoverable_attempt(self):
        self.start()
        with patch.object(ledger, 'register', side_effect=sqlite3.OperationalError()), patch.object(
            api, 'destroy', return_value=False
        ) as destroy, self.assertRaises(sqlite3.Error):
            self.order()
        destroy.assert_called_once()
        self.assertEqual(self.state()['state'], 'unknown')
        with patch.object(api, 'discover', return_value=[81]), patch.object(api, 'verify', return_value=True):
            self.reconcile()
        self.assertEqual(self.state()['state'], 'closing')
        self.assertEqual(len(self.work()), 1)
        self.assertFalse(self.work())

    def test_manual_evidence_binds_exact_account_and_attempt(self):
        self.start()
        label = ledger.send(self.path, self.gen, self.plan, self.key, self.offer)
        ledger.recover(self.path, 'policy')
        with self.assertRaises(ledger.Blocked):
            ledger.record_evidence(self.path, 'vast', label, 'case-previous', 'wrong')
        ledger.record_evidence(self.path, 'vast', label, 'case-closed', self.plan['key_version'])
        self.assertEqual(self.state()['state'], 'off')

    def test_key_guard_and_verified_recovery(self):
        for bad in ('', 'invalid', 'bad key example'):
            with self.assertRaises(ValueError):
                ledger.change_key(self.path, self.root, 'vast', bad)
        self.ready()
        for replacement in (None, 'another-key'):
            with self.assertRaises(ledger.Blocked):
                ledger.change_key(self.path, self.root, 'vast', replacement)
        self.control.retire(self.gen)
        with patch.object(api, 'verify', return_value=False), self.assertRaises(ledger.Blocked):
            ledger.recover_key(self.path, self.root, 'vast', 'wrong-key')
        self.assertEqual(cloud_market.load_keys(self.root)['vast'], self.key)
        with patch.object(api, 'verify', return_value=True):
            ledger.recover_key(self.path, self.root, 'vast', 'verified-key')
        with patch.object(api, 'destroy', return_value=True) as destroy:
            self.reconcile()
            destroy.assert_called_once_with(
                'vast', 'verified-key', 81, account_verified=True, expected_label=ANY
            )
        ledger.change_key(self.path, self.root, 'vast', None)
        self.assertNotIn('approval', self.state())

    def test_queue_claim_and_stop_while_loaned(self):
        server = self.ready()
        with ledger.write(self.path) as db:
            db.execute(
                """INSERT INTO subtitle_jobs(id,media_path,media_name,status,created_at,updated_at,execution_mode)
                        VALUES(1,'synthetic','test','queued','now','now','cloud-gpu')"""
            )
            ledger.expire(db, time.time() + 3601, False)
        with patch.multiple(
            worker, DATABASE=self.path, _CONTROL=self.control, _KEPT_CLOUD=server, STANDARD_PIPELINE=True
        ):
            job = worker.claim_job(wait_local=True)
            self.assertEqual(job['_cloud_generation'], self.gen)
        session.request(self.path, 'stop')
        with ledger.write(self.path) as db:
            ledger.expire(db, time.time() + 7200, True)
            self.assertEqual(ledger.current(db)['job'], 1)
            self.assertFalse(ledger.claim(db, 2))
        self.assertFalse(self.work())
        ledger.release(self.path, 1, True)
        self.assertEqual(len(self.work()), 1)

    def test_idle_deadline_even_during_local_work(self):
        self.ready()
        with ledger.write(self.path) as db:
            start = ledger.current(db)['activity']
            for seconds in (120, 3599):
                ledger.expire(db, start + seconds, True)
                self.assertEqual(ledger.current(db)['phase'], 'ready')
            ledger.expire(db, start + 3600, True)
            self.assertEqual(ledger.current(db)['phase'], 'closing')

    def test_no_start_when_supervisor_or_environment_unavailable(self):
        token = self.state()['approval']['token']
        for setting, value in [('cloud_heartbeat', '0'), ('cloud_disabled', 'image')]:
            ledger.recover(self.path, 'policy')
            with ledger.write(self.path) as db:
                ledger.put(db, setting, value)
            with self.assertRaises(ledger.Blocked):
                session.request(self.path, 'start', plan_version=token)

    def test_startup_error_is_recoverable(self):
        session.request(self.path, 'start', plan_version=self.state()['approval']['token'])
        with patch.multiple(worker, DATABASE=self.path, _CONTROL=self.control), patch.object(
            worker, 'require_active_model', side_effect=RuntimeError('sensitive')
        ):
            worker.start_approved_session()
        self.assertEqual(self.state()['state'], 'failed')
        self.assertNotIn('sensitive', str(self.state()))
        self.start()

    def test_migration_tracks_writing_job_and_pending_only_once(self):
        path = self.root / 'legacy.db'
        initialize_jobs(path)
        with ledger.write(path) as db:
            db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)")
            ledger.put(db, 'cloud_pending_destroy', '[{"id":42},{"id":"runpod:abc"}]')
            ledger.put(db, 'cloud_kept_server', '42')
            db.execute(
                """INSERT INTO subtitle_jobs(media_path,media_name,status,created_at,updated_at,cloud_instance_id)
                        VALUES('synthetic','test','writing','now','now',42)"""
            )
        ledger.recover(path, 'policy')
        ledger.recover(path, 'policy')
        self.assertEqual(session.load(path)['pending_count'], 2)
        with ledger.write(path) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM cloud_orders').fetchone()[0], 2)
            self.assertIn(
                'job-1', db.execute("SELECT origin FROM cloud_instances WHERE provider='vast'").fetchone()[0]
            )
            self.assertFalse(ledger.due_work(db, time.time()))

    def test_expired_certificate_prevents_a_new_loan(self):
        server = self.ready()
        server['expires'] = time.time() + 800
        with ledger.write(self.path) as db:
            db.execute(
                """INSERT INTO subtitle_jobs(id,media_path,media_name,status,created_at,updated_at,execution_mode)
                        VALUES(1,'synthetic','test','queued','now','now','cloud-gpu')"""
            )
        with patch.multiple(
            worker, DATABASE=self.path, _CONTROL=self.control, _KEPT_CLOUD=server, STANDARD_PIPELINE=True
        ):
            self.assertIsNone(worker.claim_job())
        self.assertEqual(self.state()['state'], 'closing')

    def test_no_idle_extension_for_an_unused_loan(self):
        self.ready()
        before = self.state()['last_activity']
        with ledger.write(self.path) as db:
            self.assertTrue(ledger.claim(db, 1))
        ledger.release(self.path, 1, True, used=False)
        self.assertEqual(self.state()['last_activity'], before)

    def test_temporary_lookup_error_allows_retry_and_verified_key_replacement(self):
        self.start()
        ledger.send(self.path, self.gen, self.plan, self.key, self.offer)
        ledger.recover(self.path, 'policy')
        with patch.object(api, 'discover', return_value=[81]), patch.object(
            api, 'verify', side_effect=api.ProviderError('offline')
        ):
            self.reconcile()
        self.assertEqual(self.state()['state'], 'unknown')
        with patch.object(api, 'discover', return_value=[81]), patch.object(api, 'verify', return_value=True):
            ledger.recover_key(self.path, self.root, 'vast', 'verified-key')
        self.assertEqual(self.state()['state'], 'closing')
        self.assertEqual(cloud_market.load_keys(self.root)['vast'], 'verified-key')

    def test_retry_after_survives_a_check_and_restart(self):
        self.ready()
        self.control.retire(self.gen)
        with patch.object(api, 'destroy', side_effect=api.ProviderError('slow', status=429, retry_after=150)):
            self.reconcile()
        session.request(self.path, 'check')
        ledger.recover(self.path, 'policy')
        self.assertFalse(self.work())
        self.assertGreater(self.state()['next_retry'], time.time() + 140)

    def test_wrong_identity_cannot_trigger_a_delete(self):
        self.ready()
        self.control.retire(self.gen)
        with patch.object(api, 'instance_status', side_effect=ValueError('label mismatch')), patch.object(
            api, '_read'
        ) as read:
            self.reconcile()
        read.assert_not_called()
        self.assertEqual(self.state()['state'], 'blocked')

    def test_loss_of_identity_is_fatal_even_with_a_healthy_endpoint(self):
        import io

        server = self.ready()
        server.update(expires=time.time() + 18000, base_url='https://invalid', tls_context=None)
        with patch.object(api, 'instance_status', side_effect=ValueError('mismatch')), patch(
            'urllib.request.build_opener'
        ) as opener:
            opener.return_value.open.return_value = io.BytesIO(b'{"status":"ready","device":"cuda"}')
            self.control.probe(server)
        self.assertTrue(self.control.unsafe.is_set())
        self.assertEqual(self.state()['state'], 'closing')

    def test_competing_processes_cannot_create_two_orders(self):
        import subprocess, sys, os

        self.start()
        script = """import cloud_lease as j,sys,json
with j.write(sys.argv[1]) as db:
    lease=j.current(db)
try:
    j.send(sys.argv[1],lease['generation'],json.loads(lease['plan']),'example-key',{'id':42,'price':.22})
except j.Blocked:
    sys.exit(7)
"""
        env = dict(os.environ, PYTHONPATH=str(Path(ledger.__file__).parent))
        procs = [
            subprocess.Popen([sys.executable, '-B', '-c', script, str(self.path)], env=env) for _ in range(2)
        ]
        self.assertEqual(sorted(p.wait(10) for p in procs), [0, 7])
        ledger.recover(self.path, 'policy')
        self.assertEqual(self.state()['state'], 'unknown')
        self.assertEqual(len(self.work()), 1)

    def test_crash_and_shutdown_retain_the_start_record(self):
        self.start()
        ledger.send(self.path, self.gen, self.plan, self.key, self.offer)
        self.control.abandoned.add(self.gen)
        from concurrent.futures import ThreadPoolExecutor

        with patch.object(api, 'discover', return_value=[]), ThreadPoolExecutor(1) as pool:
            self.control.tick(pool)
        self.assertFalse(self.control.abandoned)
        self.assertEqual(self.state()['state'], 'unknown')
        self.assertGreater(self.state()['next_retry'], time.time())

    def test_subcent_offer_is_never_rounded_down_at_the_limit(self):
        actual = cloud_market.normalize_vast(
            {'offers': [dict(id=123, gpu_name='RTX 4090', dph_total='0.250001')]}
        )[0]
        self.start()
        with patch.object(api, 'create') as create, self.assertRaises(ledger.Blocked):
            self.control.order(self.gen, self.plan, self.key, actual, '')
        create.assert_not_called()

    def test_actual_dispatch_and_controlled_shutdown_for_both_providers(self):
        import io
        from contextlib import ExitStack
        import cloud_runtime

        for provider in ('vast', 'runpod'):
            self.profile(provider)
            session.request(self.path, 'start', plan_version=self.state()['approval']['token'])
            with self.subTest(provider=provider), ExitStack() as stack:

                def mock(obj, name, **kw):
                    return stack.enter_context(patch.object(obj, name, **kw))

                stack.enter_context(
                    patch.multiple(
                        worker,
                        DATABASE=self.path,
                        CONFIG=self.root,
                        _CONTROL=self.control,
                        _KEPT_CLOUD=None,
                        STANDARD_PIPELINE=True,
                        LANGUAGE_READERS=True,
                    )
                )
                for name in ('require_active_model', 'install_tls_opener', 'reset_opener'):
                    mock(worker, name)
                mock(worker, 'cloud_model_plan', return_value=(['sample', 'sample'], {}, None))
                mock(worker, 'cloud_optional_models', return_value=[])
                mock(worker, 'make_chain_certificate', return_value=('cert', 'key'))
                mock(worker, 'pinned_tls_context', return_value=None)
                mock(worker.cloud_gpu, 'build_chain_onstart_script', return_value='boot')
                mock(worker.cloud_gpu, 'chain_service_url', return_value='https://invalid')
                mock(worker, 'cloud_address_status', return_value='ready')
                mock(cloud_runtime, 'install')
                mock(cloud_runtime, 'package', return_value={'sha256': 'test-only'})
                mock(worker.time, 'sleep')
                mock(
                    worker.urllib.request,
                    'urlopen',
                    side_effect=lambda *a, **kw: io.BytesIO(
                        b'{"status":"ready","device":"cuda","runtime_sha256":"test-only"}'
                    ),
                )
                original = Path.read_text

                def local(path, *args, **kwargs):
                    if path.parent == Path('/ai'):
                        return 'synthetic'
                    return original(path, *args, **kwargs)

                stack.enter_context(patch.object(Path, 'read_text', local))
                mock(
                    worker,
                    'fetch_vast_chain_gpu_offers' if provider == 'vast' else 'fetch_runpod_chain_offers',
                    return_value=[dict(self.offer, vram_gb=24)],
                )
                create = mock(api, 'create', return_value=(71 if provider == 'vast' else 'pod71', 0.2))
                mock(api, 'instance_status', return_value={'dph_total': 0.22, 'costPerHr': 0.22})
                worker.start_approved_session()
                self.assertEqual(self.state()['state'], 'ready', self.state())
                self.assertEqual(self.state()['price'], 0.22)
                worker.start_approved_session()
                create.assert_called_once()
                self.control.retire(self.control.generation)
                with patch.object(api, 'destroy', return_value=True):
                    self.reconcile()
                self.assertEqual(self.state()['state'], 'off')
