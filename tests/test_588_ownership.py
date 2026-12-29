"""Cross-job safety checks using only synthetic audio and in-process endpoints."""
import io
import json
import ssl
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import worker as w
import cloud_cpu_service as gateway


class Ownership(unittest.TestCase):
    def setUp(self):
        for key, value in dict(MODEL_JOB=SimpleNamespace(), ASR_JOB=SimpleNamespace(),
                               STANDARD_PIPELINE=True, LANGUAGE_READERS=True,
                               QWEN_ASR_URL='http://local.invalid', _CONTROL=None).items():
            self.enterContext(patch.object(w, key, value))
        self.open = self.enterContext(patch.object(w.urllib.request, 'urlopen', side_effect=AssertionError('network')))
        self.base = 'https://remote.invalid/test'
        self.context = ssl.create_default_context()
        self.enterContext(patch.object(w.urllib.request, '_opener'))

    def test_parallel_sync_uses_its_own_audio_path(self):
        self.enterContext(patch.object(w, 'require_active_model'))
        self.enterContext(patch.object(w, 'probe_media', return_value={'audio':[{'index':0}], 'duration_seconds':400}))
        self.enterContext(patch('language_readers.choose_full_audio_track', return_value={'index':0}))
        self.enterContext(patch('subtitle_sync.windows_for', return_value=[(0,1)]))
        self.enterContext(patch.object(w.subprocess, 'run', return_value=SimpleNamespace(stdout=bytes(32000))))
        local = self.enterContext(patch.object(w, 'local_speech_timestamps', return_value=[]))
        remote = self.enterContext(patch('vad_router.cloud_speech_timestamps', return_value=[]))
        with ThreadPoolExecutor(1) as pool:
            pool.submit(w.speech_for_sync, 'synthetic').result()
            with w.cloud_chain_endpoints(self.base, self.context):
                pool.submit(w.speech_for_sync, 'synthetic').result()
                w.get_speech_timestamps([0])
            pool.submit(w.speech_for_sync, 'synthetic').result()
        self.assertEqual(local.call_count, 3)
        remote.assert_called_once()
        self.assertEqual(remote.call_args.args[0], self.base)

    def test_cloud_cleanup_is_confined_to_one_acquisition(self):
        prior = w.SequentialASRModels(None)
        prior.qwen_pending = True
        w.ASR_JOB.pending = prior
        w.MODEL_JOB.device = 'cloud-vast'
        with patch.object(w, 'qwen_unload', side_effect=RuntimeError('unconfirmed')) as unload:
            w.prepare_asr_job()
            unload.assert_not_called()
            with w.cloud_chain_endpoints(self.base, self.context):
                cloud = w.SequentialASRModels(None)
                w.ASR_JOB.pending = cloud
                cloud.qwen_pending = True
                with self.assertRaises(RuntimeError):
                    cloud.close()
            self.assertIs(w.ASR_JOB.pending, prior)
            self.assertTrue(w.MODEL_JOB.asr_uncertain)
            c = Mock()
            c.unsafe.is_set.return_value = False
            with patch.object(w, '_CONTROL', c), patch.object(w, 'unload_cloud_models', return_value=True), \
                    patch.object(w, 'cloud_server_is_ready', return_value=True):
                w.finish_cloud_chain({'id':5,'_cloud_generation':2}, 'x', 'cuda', 9, self.base, self.context, True)
            c.give_back.assert_called_once_with(2, 5, False, used=True)
            with w.cloud_chain_endpoints(self.base, self.context):
                with self.assertRaisesRegex(RuntimeError, 'annan anslutning'):
                    cloud.close()
            unload.assert_called_once()
        w.MODEL_JOB.device = 'cpu'
        with patch.object(w, 'qwen_unload') as local:
            w.prepare_asr_job()
        local.assert_called_once()
        self.assertIsNone(w.ASR_JOB.pending)

    def test_return_requires_idle_not_merely_ready(self):
        with patch.object(w, 'LANGUAGE_READERS', False):
            for idle in (None, False, True):
                self.open.side_effect = [io.BytesIO(json.dumps(dict(status='ready', asr_idle=idle)).encode())]
                self.assertEqual(w.cloud_server_is_ready(self.base, self.context, returning=True), idle is True)

    def test_no_confirmation_on_failed_or_missing_receipt(self):
        for response in ({'whisper':True, 'qwen':None}, {'whisper':True,'qwen':False,'whisper_error':True},
                         {'whisper':False,'qwen':True}):
            with w.cloud_chain_endpoints(self.base, self.context), patch.object(w,'wait_for_cloud_qwen',return_value=False):
                self.open.side_effect = [io.BytesIO(json.dumps(response).encode())]
                w.release_cloud_gpu_memory()
                self.assertTrue(w.MODEL_JOB.asr_uncertain)

    def test_slow_device_query_does_not_reject_or_accept_a_rental(self):
        with patch.object(gateway, 'DEVICE', 'cuda'), patch.object(gateway, 'read_states', return_value=None), \
                patch.object(gateway, 'local_json', return_value=None), \
                patch.object(gateway.subprocess, 'run', side_effect=gateway.subprocess.TimeoutExpired('nvidia-smi', 3)):
            self.assertEqual(gateway.health_report()['status'], 'loading')

    def test_gateway_checks_residency_of_both_services(self):
        with patch.object(gateway, 'DEVICE','cpu'), patch.object(gateway, 'read_states',return_value=None), \
                patch.object(gateway, 'whisper_state', {'status':'ready','error':None}):
            for loaded, whisper, idle in ((False,None,True),(True,None,False),(False,Mock(),False),(None,None,False)):
                with patch.object(gateway, 'whisper',whisper), patch.object(gateway,'local_json',
                        return_value={'status':'ready','model_loaded':loaded}):
                    self.assertIs(gateway.health_report()['asr_idle'],idle)

    def test_early_stop_and_normal_transfer_have_exactly_one_owner(self):
        for backend in ('cpu', 'nvidia-cuda'):
            w.MODEL_JOB.device = backend
            for error in (w.JobCancelled('stop'), RuntimeError('media changed'), None):
                model = w.own_eager(Mock())
                try:
                    if error:
                        raise error
                    with patch.object(w, '_transcribe', return_value=[]):
                        w.transcribe({'id':1}, None, model, backend)
                except RuntimeError as caught:
                    self.assertIs(caught, error)
                finally:
                    w.close_unclaimed_primary()
                model.model.unload_model.assert_called_once()
                self.assertIsNone(w.ASR_JOB.pending)

    def test_failed_early_release_remains_pending(self):
        model = w.own_eager(Mock())
        model.model.unload_model.side_effect = [RuntimeError(), None]
        with self.assertRaises(RuntimeError):
            w.close_unclaimed_primary()
        self.assertIs(w.ASR_JOB.pending.active, model)
        w.prepare_asr_job()
        self.assertIsNone(w.ASR_JOB.pending)

    def test_guarded_availability_resets_even_without_job_id(self):
        w.MODEL_JOB = SimpleNamespace(guard_local=True, device='cpu', job_id=1, used=True,
                                     active_model='sample', speed_tracker=Mock())
        monitor = Mock(lock=w.threading.RLock())
        with patch.object(w.performance,'pressure',return_value=monitor), patch.object(w,'check_cancelled'), \
                patch.object(w.pipeline_text_speed,'engine_released') as reset, \
                patch.object(w.local_engine_guard,'release',return_value={'done_reason':'unload','done':True}):
            w.release_language_model_before_asr()
        reset.assert_called_once_with(w.MODEL_JOB,'sample',confirmed=True)
        w.MODEL_JOB.speed_tracker.engine_released.assert_called_once_with('sample',confirmed=True)
        monitor.trend.reset.assert_called_once()
        self.assertFalse(w.MODEL_JOB.used)

    def test_isolated_opener_preserves_body_method_and_timeout(self):
        import opensubtitles
        opener = w.urllib.request.build_opener()
        seen = []

        def capture(req, data):
            seen.append((req.get_method(), req.data, req.timeout))
            response = io.BytesIO(b'{"link":"https://download.invalid/file"}' if len(seen) == 1 else b'content')
            response.code, response.msg, response.info = 200, 'OK', dict
            return response

        client = opensubtitles.Client({'api_key':'test'}, 'test', opener=opener.open)
        with patch.object(opener, '_open', side_effect=capture):
            self.assertEqual(client.download(42), (b'content', None))
        self.assertEqual(json.loads(seen[0][1]), {'file_id':42, 'sub_format':'srt'})
        self.assertEqual((seen[0][0], seen[0][2]), ('POST', 30))
        self.assertEqual(seen[1], ('GET', None, 60))

    def test_stop_releases_before_return_and_keeps_cancellation(self):
        for receipt, uncertain in [(b'{"whisper":true,"qwen":false}', False), (b'{}', True)]:
            with patch('translation_recovery.open_request', return_value=io.BytesIO(receipt)) as send:
                before = w.time.monotonic()
                with self.assertRaises(w.JobCancelled), w.cloud_chain_endpoints(self.base, self.context):
                    raise w.JobCancelled('stop')
                self.assertEqual(w.MODEL_JOB.asr_uncertain, uncertain)
                self.assertEqual(send.call_args.args[0].full_url, self.base+'/release')
                self.assertTrue(before + 20 <= send.call_args.kwargs['deadline'] <= w.time.monotonic()+20)

    def test_only_a_transient_failure_can_recover_in_the_same_scope(self):
        for error, sticky in [(TimeoutError(), False), (io.BytesIO(b'{"whisper_error":true}'), True)]:
            with w.cloud_chain_endpoints(self.base, self.context):
                self.open.side_effect = [error, io.BytesIO(b'{"whisper":false,"qwen":false}')]
                w.release_cloud_gpu_memory()
                self.assertTrue(w.MODEL_JOB.asr_uncertain)
                w.release_cloud_gpu_memory()
                self.assertEqual(w.MODEL_JOB.asr_uncertain, sticky)

    def test_diagnostics_share_one_budget_and_yield_to_unsafe(self):
        with patch.object(w, 'record_cloud_vram') as vram, patch.object(w, 'record_cloud_logs') as logs:
            with w.vram_recorder({'id':1}, self.base):
                pass
            self.assertEqual(vram.call_args.kwargs['deadline'], logs.call_args.kwargs['deadline'])
            ctrl = Mock()
            ctrl.unsafe.is_set.return_value = True
            with patch.object(w, '_CONTROL', ctrl), w.vram_recorder({'id':2}, self.base):
                pass
            vram.assert_called_once()
            logs.assert_called_once()

    def test_quality_failure_and_stop_never_override_unsafe(self):
        ctrl = Mock()
        with patch.object(w, '_CONTROL', ctrl), patch.object(w, 'LANGUAGE_READERS', False), \
                patch.object(w, 'release_cloud_gpu_memory') as release:
            for unsafe in (False, True):
                ctrl.unsafe.is_set.return_value = unsafe
                for reason in (w.SourceQualityError, w.JobCancelled):
                    release.reset_mock()
                    with self.assertRaises(reason), w.cloud_chain_endpoints(self.base, self.context):
                        raise reason('stop')
                    self.assertEqual(release.call_count, int(not unsafe))

    def test_restart_cannot_extend_the_last_fraction_of_a_second(self):
        now = [10.]
        def sleep(delay):
            now[0] += delay
        with patch.object(w.time, 'monotonic', side_effect=lambda: now[0]), patch.object(w.time, 'sleep', side_effect=sleep), \
                patch('translation_recovery.open_request', side_effect=TimeoutError()) as request:
            self.assertFalse(w.wait_for_cloud_qwen(self.base, deadline=11.75))
        request.assert_called_once()
        self.assertEqual(now[0], 11.75)
