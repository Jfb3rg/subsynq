from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import cloud_session
import worker
import job_execution
from jobs import enqueue_job, enqueue_restart, initialize_jobs
from test_cloud_session import make_database, kept_server


class ManualCloudRoutingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.database = make_database(self.root)
        for name, value in [('DATABASE', self.database), ('STANDARD_PIPELINE', True),
                            ('_KEPT_CLOUD', None), ('_SESSION_IN_USE', False), ('MODEL_JOB', SimpleNamespace())]:
            context = patch.object(worker, name, value)
            context.start()
            self.addCleanup(context.stop)

    def test_saved_cloud_choice_without_manual_session_runs_locally(self):
        for state in ['off', 'failed']:
            cloud_session.save(self.database, {'state': state})
            with patch.object(worker, 'gpu_health', return_value=None), \
                    patch.object(worker, 'NATIVE_CUDA_ENABLED', False), \
                    patch.object(worker, 'verified_amd_configured', return_value=False), \
                    patch.object(worker, 'rent_cloud_chain') as rent:
                preference = worker.job_hardware_preference('cloud-vast')
                self.assertEqual(preference, 'auto')
                self.assertEqual(worker.select_job_hardware({}, preference), (None, False))
            rent.assert_not_called()

    def test_explicit_cpu_stays_local_even_with_a_ready_cloud_session(self):
        cloud_session.save(self.database, {'state': 'ready'})
        worker._KEPT_CLOUD = kept_server()
        self.assertEqual(worker.job_hardware_preference('cloud-vast', {'execution_mode': 'cpu'}), 'cpu')

    def test_explicit_cloud_never_silently_changes_to_local(self):
        with self.assertRaisesRegex(RuntimeError, 'ingen manuellt startad'):
            worker.job_hardware_preference('cpu', {'execution_mode': 'cloud-gpu'})

    def test_explicit_local_gpu_never_uses_cloud_or_silent_cpu(self):
        with patch.object(worker, 'NATIVE_CUDA_ENABLED', False), self.assertRaisesRegex(RuntimeError, 'Ingen lokal GPU'):
            worker.job_hardware_preference('cloud-vast', {'execution_mode': 'local-gpu'})
        cloud_session.save(self.database, {'state': 'ready'})
        worker._KEPT_CLOUD = kept_server()
        with patch.object(worker, 'NATIVE_CUDA_ENABLED', True):
            self.assertEqual(worker.job_hardware_preference('cloud-vast', {'execution_mode': 'local-gpu'}), 'nvidia-cuda')

    def test_new_jobs_keep_the_visible_choice_when_the_default_is_changed(self):
        database = self.root / 'new-jobs.db'
        initialize_jobs(database)
        with sqlite3.connect(database) as db:
            db.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)')
        with patch.dict(worker.os.environ, {'SUBSYNQ_PIPELINE': 'standard'}):
            initialize_jobs(database)
            job_execution.save(database, 'cpu')
            queued = enqueue_job(database, '/tv/new.mkv', 'new')
            job_execution.save(database, 'cloud-gpu')
            restarted = enqueue_restart(database, '/tv/another.mkv', 'another', '/tv/another.ai.preview.sv.srt')
        with sqlite3.connect(database) as db:
            modes = dict(db.execute('SELECT id, execution_mode FROM subtitle_jobs'))
        self.assertEqual(modes[queued], 'cpu')
        self.assertEqual(modes[restarted], 'cloud-gpu')
        self.assertEqual(worker.job_hardware_preference('cloud-vast', {'execution_mode': modes[queued]}), 'cpu')

    def test_without_cloud_an_available_local_nvidia_is_used(self):
        health = {'status': 'ready', 'device': 'NVIDIA CUDA'}
        with patch.object(worker, 'NATIVE_CUDA_ENABLED', True), \
                patch.object(worker, 'gpu_health', return_value=health):
            preference = worker.job_hardware_preference('cloud-vast')
            self.assertEqual(worker.select_job_hardware({}, preference), (health, True))
            worker.require_standard_device('nvidia-cuda')
        self.assertEqual(worker.job_hardware_preference('cpu', {'execution_mode': 'cpu'}), 'cpu')

    def test_ready_manual_session_is_used_even_when_saved_local_preference_differs(self):
        cloud_session.save(self.database, {'state': 'ready'})
        worker._KEPT_CLOUD = kept_server()
        self.assertEqual(worker.job_hardware_preference('cpu'), 'cloud-vast')
        with patch.object(worker, 'cloud_server_is_ready', return_value=True), \
                patch.object(worker, 'cloud_wanted_gpu', return_value='RTX 4090'), \
                patch.object(worker, 'rent_cloud_chain') as rent:
            result = worker.acquire_cloud_chain({'id': 1}, 'vast', 'cuda')
        self.assertEqual(result[1], 555)
        rent.assert_not_called()

    def test_unready_or_lost_manual_session_does_not_fall_back_to_cpu(self):
        for state in ['starting', 'ready']:
            cloud_session.save(self.database, {'state': state})
            with self.assertRaises(RuntimeError):
                worker.job_hardware_preference('cloud-vast')

    def test_job_acquisition_can_never_rent_without_manual_ready_session(self):
        for state, kept in [('off', None), ('failed', None), ('starting', None),
                            ('ready', None), ('ready', kept_server(session=False))]:
            cloud_session.save(self.database, {'state': state})
            worker._KEPT_CLOUD = kept
            with patch.object(worker, 'rent_cloud_chain') as rent, self.assertRaises(RuntimeError):
                worker.acquire_cloud_chain({'id': 1}, 'vast', 'cuda')
            rent.assert_not_called()

    def test_lost_ready_server_is_closed_without_new_rental_or_cpu_fallback(self):
        cloud_session.save(self.database, {'state': 'ready'})
        worker._KEPT_CLOUD = kept_server()
        with patch.object(worker, 'cloud_server_is_ready', return_value=False), \
                patch.object(worker, 'cloud_wanted_gpu', return_value='RTX 4090'), \
                patch.object(worker, 'destroy_cloud_gpu') as destroy, \
                patch.object(worker, 'rent_cloud_chain') as rent, self.assertRaises(RuntimeError):
            worker.acquire_cloud_chain({'id': 1}, 'vast', 'cuda')
        destroy.assert_called_once_with('vast', 555)
        rent.assert_not_called()
        self.assertIsNone(worker._KEPT_CLOUD)
        self.assertEqual(cloud_session.load(self.database)['state'], 'off')

    def test_stopped_session_does_not_route_new_jobs_to_cloud(self):
        cloud_session.save(self.database, {'state': 'ready', 'stop_requested': True})
        worker._KEPT_CLOUD = kept_server()
        self.assertEqual(worker.job_hardware_preference('cloud-vast'), 'auto')

    def test_cpu_is_available_and_recommended_in_real_hardware_status(self):
        path = self.root / 'hardware.json'
        path.write_text(json.dumps({'available': [{'id': 'cpu', 'available': False}]}))
        with patch.object(worker, 'HARDWARE', path), \
                patch.object(worker, 'hardware_preference', return_value='cloud-vast'), \
                patch.object(worker, 'NATIVE_CUDA_ENABLED', False), \
                patch.object(worker, 'resource_usage', return_value=None):
            worker.set_hardware(False)
        status = json.loads(path.read_text())
        self.assertTrue(status['available'][0]['available'])
        self.assertEqual(status['recommended'], 'cpu')
        self.assertNotIn('endast moln', status['asr_model'])

    def test_failed_preflight_precedes_model_and_session_acquisition(self):
        for mode in ('cpu', 'cloud-gpu'):
            with self.subTest(mode=mode), ExitStack() as stack:
                self.queue([(mode, 'queued')])
                job = {'id': 1, 'status': 'queued', 'execution_mode': mode,
                       'media_path': str(self.root / 'missing.mkv')}
                stack.enter_context(patch.object(worker, 'claim_job', side_effect=[job, KeyboardInterrupt()]))
                stack.enter_context(patch.object(worker, 'ALLOWED_ROOTS', [self.root]))
                stack.enter_context(patch.object(worker.threading, 'Thread'))
                stack.enter_context(patch.dict(worker.os.environ, SUBSYNQ_MODEL_AUTODOWNLOAD='0'))
                calls = {name: stack.enter_context(patch.object(worker, name)) for name in (
                    'wait_for_database', 'gpu_health', 'set_hardware', 'recover_interrupted_jobs',
                    'cleanup_orphaned_cloud_instances', 'retry_pending_cloud_destroys',
                    'reset_cloud_session_after_restart', 'prepare_asr_job', 'run_cloud_session',
                    'expire_kept_cloud_server', 'finish_model_job', 'update_job', 'emergency_subtitle',
                    'rent_cloud_chain', 'acquire_cloud_chain', 'WhisperModel')}
                with self.assertRaises(KeyboardInterrupt):
                    worker.main()
                self.assertEqual(calls['update_job'].call_args.args[1], 'failed')
                for name in ('prepare_asr_job', 'WhisperModel', 'rent_cloud_chain', 'acquire_cloud_chain'):
                    calls[name].assert_not_called()
                worker.DATABASE.unlink()

    def test_real_dispatcher_uses_cpu_for_saved_cloud_choice_and_off_session(self):
        self.queue([('auto', 'queued')])
        job = worker.claim_job()
        mocks = {name: Mock() for name in (
            'wait_for_database', 'gpu_health', 'set_hardware', 'recover_interrupted_jobs',
            'cleanup_orphaned_cloud_instances', 'retry_pending_cloud_destroys',
            'reset_cloud_session_after_restart', 'preflight_job', 'prepare_asr_job', 'run_cloud_session',
            'expire_kept_cloud_server', 'finish_model_job', 'work_with_swedish_safety_net',
            'rent_cloud_chain', 'acquire_cloud_chain', 'WhisperModel')}
        mocks.update(claim_job=Mock(side_effect=[job, KeyboardInterrupt()]),
                     hardware_preference=Mock(return_value='cloud-vast'),
                     gpu_health=Mock(return_value=None),
                     verified_amd_configured=Mock(return_value=False))
        with ExitStack() as stack:
            for name, value in mocks.items():
                stack.enter_context(patch.object(worker, name, value))
            stack.enter_context(patch.object(worker, 'MODEL_JOB', SimpleNamespace()))
            stack.enter_context(patch.object(worker, 'NATIVE_CUDA_ENABLED', False))
            stack.enter_context(patch.object(worker.threading, 'Thread'))
            stack.enter_context(patch.dict(worker.os.environ, {'SUBSYNQ_MODEL_AUTODOWNLOAD': '0'}))
            def run(*args):
                self.assertEqual(args[2], 'cpu')
                self.assertEqual(worker.MODEL_JOB.device, 'cpu')
            mocks['work_with_swedish_safety_net'].side_effect = run
            with self.assertRaises(KeyboardInterrupt):
                worker.main()
        mocks['preflight_job'].assert_called_once_with(job)
        mocks['work_with_swedish_safety_net'].assert_called_once()
        mocks['rent_cloud_chain'].assert_not_called()
        mocks['acquire_cloud_chain'].assert_not_called()
        self.assertEqual(mocks['WhisperModel'].call_args.kwargs['device'], 'cpu')
        self.assertEqual(cloud_session.load(self.database)['state'], 'off')

    def queue(self, modes):
        database = self.root / 'queue.db'
        initialize_jobs(database)
        with sqlite3.connect(database) as db:
            db.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)')
            for index, (mode, status) in enumerate(modes, 1):
                db.execute('INSERT INTO subtitle_jobs (id,media_path,media_name,status,execution_mode,message,created_at,updated_at) '
                           'VALUES (?,?,?,?,?,?,?,?)', (index,f'/tv/{index}.mkv',str(index),status,mode,'original','test','test'))
        worker.DATABASE = database
        return database

    def test_cloud_queue_waits_without_failing_and_cpu_jobs_can_run(self):
        database = self.queue([('cloud-gpu','queued'),('cloud-gpu','restart_queued'),
                               ('cpu','queued'),('cloud-gpu','failed')])
        with patch.object(worker, 'rent_cloud_chain') as rent:
            self.assertEqual(worker.claim_job()['id'],3)
            self.assertIsNone(worker.claim_job())
        with sqlite3.connect(database) as db:
            records = db.execute('SELECT id,status,message FROM subtitle_jobs ORDER BY id').fetchall()
        self.assertEqual([r[1] for r in records],['queued','restart_queued','transcribing','failed'])
        self.assertIn('Väntar i kön',records[0][2])
        self.assertEqual(records[3][2],'original')
        rent.assert_not_called()

    def test_waiting_cloud_restarts_are_not_deleted_and_manual_ready_resumes_in_order(self):
        database = self.queue([('cloud-gpu','restart_queued'),('cloud-gpu','queued')])
        self.assertIsNone(worker.claim_job())
        cloud_session.save(database,{'state':'ready'})
        worker._KEPT_CLOUD = kept_server()
        self.assertEqual(worker.claim_job()['id'],1)
        self.assertEqual(worker.claim_job()['id'],2)

    def test_deletes_can_run_while_cloud_waits_and_only_deletes_never_claims_audio(self):
        self.queue([('cloud-gpu','queued'),('cloud-gpu','delete_queued'),('cpu','queued')])
        self.assertEqual(worker.claim_job(only_deletes=True)['id'],2)
        self.assertIsNone(worker.claim_job(only_deletes=True))

    def test_auto_waits_during_manual_start_and_explicit_cpu_can_run(self):
        database = self.queue([('auto','queued'),('cloud-gpu','queued'),('cpu','queued')])
        cloud_session.save(database,{'state':'starting'})
        self.assertEqual(worker.claim_job()['id'],3)
        self.assertIsNone(worker.claim_job())
        cloud_session.save(database,{'state':'off'})
        self.assertEqual(worker.claim_job()['id'],1)

    def test_stopping_cloud_restores_auto_without_blocking_behind_a_cloud_restart(self):
        database = self.queue([('cloud-gpu', 'restart_queued'), ('', 'queued')])
        job_execution.save(database, 'cloud-gpu')
        cloud_session.save(database, {'state': 'ready', 'provider': 'vast'})
        cloud_session.request(database, 'stop', reset_cloud_default=True)
        self.assertEqual(job_execution.load(database), 'auto')
        next_job = worker.claim_job()
        self.assertEqual(next_job['id'], 2)
        self.assertEqual(worker.job_hardware_preference('auto', next_job), 'auto')
        self.assertIsNone(worker.claim_job())

    def test_ending_cloud_preserves_cpu_and_clears_a_legacy_cloud_default_on_restart(self):
        job_execution.save(self.database, 'cpu')
        worker.save_cloud_session({'state': 'off'})
        self.assertEqual(job_execution.load(self.database), 'cpu')
        job_execution.save(self.database, 'cloud-gpu')
        worker.reset_cloud_session_after_restart()
        self.assertEqual(job_execution.load(self.database), 'auto')

    def test_legacy_empty_mode_obeys_visible_default_without_cpu_fallback(self):
        database = self.queue([('','queued')])
        job_execution.save(database,'cloud-gpu')
        self.assertIsNone(worker.claim_job())
        cloud_session.save(database,{'state':'ready'})
        worker._KEPT_CLOUD = kept_server()
        self.assertEqual(worker.claim_job()['id'],1)

    def test_stopped_or_missing_ready_server_keeps_explicit_cloud_jobs_queued(self):
        database = self.queue([('cloud-gpu','queued')])
        for state,kept in [({'state':'ready'},None),
                           ({'state':'ready','stop_requested':True},kept_server()),
                           ({'state':'failed'},None)]:
            cloud_session.save(database,state)
            worker._KEPT_CLOUD = kept
            self.assertIsNone(worker.claim_job())
        with sqlite3.connect(database) as db:
            self.assertEqual(db.execute('SELECT status FROM subtitle_jobs').fetchone()[0],'queued')

    def test_dispatcher_preserves_healthy_manual_session_after_job_exception(self):
        jobs = [{'id':1,'status':'queued','execution_mode':'cloud-gpu'},
                {'id':2,'status':'queued','execution_mode':'cloud-gpu'}]
        cloud_session.save(self.database,{'state':'ready'})
        worker._KEPT_CLOUD = kept_server()
        mocks = {name:Mock() for name in (
            'wait_for_database','gpu_health','set_hardware','recover_interrupted_jobs',
            'cleanup_orphaned_cloud_instances','retry_pending_cloud_destroys',
            'reset_cloud_session_after_restart','preflight_job','prepare_asr_job','run_cloud_session',
            'expire_kept_cloud_server','finish_model_job','emergency_subtitle','update_job',
            'destroy_cloud_gpu','rent_cloud_chain')}
        mocks.update(claim_job=Mock(side_effect=[*jobs,KeyboardInterrupt()]),
                     hardware_preference=Mock(return_value='cloud-vast'),
                     cloud_server_is_ready=Mock(return_value=True),
                     cloud_wanted_gpu=Mock(return_value='RTX 4090'),
                     unload_cloud_models=Mock(return_value=True),
                     cloud_chain_endpoints=Mock(side_effect=lambda *args:nullcontext()),
                     vram_recorder=Mock(side_effect=lambda *args:nullcontext()),
                     work=Mock(side_effect=[ValueError('invalid timing'),None]))
        with ExitStack() as stack:
            for name,value in mocks.items():stack.enter_context(patch.object(worker,name,value))
            stack.enter_context(patch.object(worker.threading,'Thread'))
            stack.enter_context(patch.dict(worker.os.environ,{'SUBSYNQ_MODEL_AUTODOWNLOAD':'0'}))
            with self.assertRaises(KeyboardInterrupt):worker.main()
        self.assertEqual(mocks['work'].call_count,2)
        self.assertEqual(mocks['unload_cloud_models'].call_count,2)
        self.assertEqual(cloud_session.load(self.database)['state'],'ready')
        self.assertEqual(worker._KEPT_CLOUD['instance_id'],555)
        mocks['destroy_cloud_gpu'].assert_not_called()
        mocks['rent_cloud_chain'].assert_not_called()

    def test_idle_healthy_manual_server_is_kept_after_a_job(self):
        database = self.queue([('cloud-gpu', 'transcribing')])
        cloud_session.save(database, {'state': 'ready'})
        worker._SESSION_IN_USE = True
        with patch.object(worker, 'destroy_cloud_gpu') as destroy, \
                patch.object(worker, 'unload_cloud_models', return_value=True), \
                patch.object(worker, 'cloud_server_is_ready', return_value=True), \
                patch.object(worker, 'cloud_wanted_gpu', return_value='RTX 3090'):
            worker.finish_cloud_chain({'id': 1}, 'vast', 'cuda', 555, 'u', 'ctx', True)
        destroy.assert_not_called()
        self.assertEqual(worker._KEPT_CLOUD['instance_id'], 555)
        self.assertEqual(cloud_session.load(database)['state'], 'ready')
