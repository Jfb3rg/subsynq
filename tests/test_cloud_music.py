import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import cloud_full_track
import cloud_mrx
import cloud_runtime
import dev1_music_check
from mrx_audio import MODEL_SHA256


class CudaTests(unittest.TestCase):
    def test_cuda_only_kernels_and_fixed_shape(self):
        ort = Mock()
        session = ort.InferenceSession.return_value
        session.get_providers.return_value = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.assertIs(cloud_mrx.cuda_session(ort, Path('mrx.onnx'), 650), session)
        opts = ort.SessionOptions.return_value
        opts.add_session_config_entry.assert_called_once_with('session.disable_cpu_ep_fallback', '1')
        opts.add_free_dimension_override_by_name.assert_any_call('B', 1)
        opts.add_free_dimension_override_by_name.assert_any_call('T', 650)
        self.assertEqual(ort.InferenceSession.call_args.kwargs['providers'][0][0], 'CUDAExecutionProvider')
        session.disable_fallback.assert_called_once()
        session.get_providers.return_value = ['CPUExecutionProvider']
        with self.assertRaisesRegex(RuntimeError, 'CUDA'):
            cloud_mrx.cuda_session(ort, Path('mrx.onnx'), 650)

    def test_cloud_endpoint_refuses_cpu_before_model_or_audio(self):
        handler = Mock()
        with patch.object(cloud_mrx, 'run') as run:
            cloud_full_track.handle(handler, '/full/music', {'DEVICE': 'cpu'})
            run.assert_not_called()
        handler.read_body.assert_not_called()
        self.assertEqual(handler.respond.call_args.args[0], 500)
        self.assertIn('CUDA', handler.respond.call_args.args[1]['error'])

    def test_cloud_payload_requires_original_bytes_and_valid_bounds(self):
        pcm = bytes(32000)
        clip = {'audio': base64.b64encode(pcm).decode(), 'sha256': hashlib.sha256(pcm).hexdigest(),
                'start': 0, 'end': 16000}
        self.assertEqual(list(cloud_mrx.decode(json.dumps({'clips': [clip]})))[0][:3], (pcm, 0, 16000))
        for bad in ({'sha256': 'wrong'}, {'end': 16001}, {'start': True}):
            with self.assertRaises(ValueError):
                list(cloud_mrx.decode(json.dumps({'clips': [{**clip, **bad}]})))

    def test_client_rejects_cpu_wrong_sha_and_incomplete_batches(self):
        pcm = bytes(32000)
        row = {'sha256': hashlib.sha256(pcm).hexdigest(), 'start': 0, 'end': 16000,
               'music': .9, 'dialogue_db': -41.0}
        good = {'device': 'cuda', 'model_sha256': MODEL_SHA256, 'scores': [row]}
        with patch.object(cloud_runtime, 'prepare_reader'), patch.object(cloud_runtime, 'request') as remote:
            for updates in ({'device': 'cpu'}, {'model_sha256': 'different'}, {'scores': []},
                            {'scores': [{**row, 'sha256': 'wrong'}]}, {'scores': [{**row, 'end': 5}]}):
                remote.return_value = {**good, **updates}
                with self.assertRaises(cloud_runtime.CloudRequestError):
                    cloud_runtime.music_measurements('https://gpu', [(pcm, 0, 16000)])


class SharedDecisionTests(unittest.TestCase):
    def test_cloud_uses_remote_measurements_for_both_windows_and_never_opens_cpu_ort(self):
        unit = {'status': 'unresolved', 'start': 1., 'end': 5., 'vad_speech': False, 'strict_vad_speech': False,
                'word_evidence': {'witness': {'qwen': 'unclear reading', 'v2': 'other words'}}}
        worker = Mock()
        worker.JobCancelled = type('JobCancelled', (Exception,), {})
        remote = Mock(base_url='https://gpu')
        with tempfile.TemporaryDirectory() as work:
            audio = Path(work) / 'sound.wav'
            with wave.open(str(audio), 'wb') as sound:
                sound.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                sound.writeframes(bytes(8 * 32000))
            with patch.object(cloud_runtime, 'music_measurements', return_value=[{'music': .95, 'dialogue_db': -44.}] * 2) as request, \
                    patch('onnxruntime.InferenceSession') as cpu:
                result, details = dev1_music_check.check(worker, {'id': 42}, audio, [unit], remote=remote)
                self.assertEqual(result[0]['status'], 'no_identified_speech')
                self.assertEqual(details['device'], 'cuda')
                remote.ensure_runtime.assert_called_once()
                self.assertEqual(len(request.call_args.args[1]), 2)
                cpu.assert_not_called()
            with patch.object(cloud_runtime, 'music_measurements', side_effect=cloud_runtime.CloudRequestError('ingen CUDA')), \
                    patch('onnxruntime.InferenceSession') as cpu:
                with self.assertRaises(cloud_runtime.CloudRequestError):
                    dev1_music_check.check(worker, {'id': 42}, audio, [unit], remote=remote)
                cpu.assert_not_called()
