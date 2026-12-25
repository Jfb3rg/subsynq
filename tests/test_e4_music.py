import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import cloud_mrx
import cloud_runtime
import music_check as music
import model_pause
import worker
from test_music_dialogue_check import undecided


class Music(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.audio = folder/'track.wav'
        self.model = folder/'fake.onnx'
        self.model.write_bytes(b'fake')
        self.enterContext(patch.object(music, 'MODEL_SHA256', hashlib.sha256(b'fake').hexdigest()))
        self.worker = Mock(JobCancelled=worker.JobCancelled)
        self.cpu = self.enterContext(patch('onnxruntime.InferenceSession'))
        self.gpu = self.enterContext(patch.object(cloud_mrx, 'run'))
        self.request = self.enterContext(patch.object(cloud_runtime, 'request'))
        self.enterContext(patch.object(cloud_runtime, 'prepare_reader'))
        self.units = [undecided()]
        self.write(16000)

    def write(self, rate):
        with wave.open(str(self.audio), 'wb') as out:
            out.setparams((1,2,rate,0,'NONE',''))
            out.writeframes(bytes(rate*16))

    def check(self, device):
        return music.check(self.worker, {'id':1}, self.audio, self.units, path=self.model,
                           device=device, remote=Mock() if device.startswith('cloud-') else None)

    def test_paired_windows_match_on_all_devices(self):
        score = dict(music=.8, dialogue_db=-44.)
        def response(body):
            return dict(device='cuda', model_sha256=cloud_mrx.MODEL_SHA256,
                        scores=[dict(sha256=digest, start=a, end=b, **score)
                                for _,a,b,digest in cloud_mrx.decode(body)])
        self.gpu.side_effect = lambda path, body, local: response(body)
        self.request.side_effect = lambda base, route, body, headers: response(body)
        with patch.object(music, 'measures', return_value=score):
            result, _ = self.check('cpu')
        self.assertEqual(result[0]['status'], 'no_identified_speech')
        self.cpu.reset_mock()
        for device in ('nvidia-cuda', 'cloud-test'):
            actual, details = self.check(device)
            self.assertEqual(actual, result)
            self.assertEqual(details['device'], 'cuda')
        self.assertTrue(self.gpu.call_args.kwargs['local'])
        self.assertEqual(self.gpu.call_args.args[1], self.request.call_args.args[2])
        self.cpu.assert_not_called()

    def test_invalid_audio_pause_and_cancellation(self):
        self.write(8000)
        for device in ('cpu', 'nvidia-cuda', 'cloud-test'):
            self.worker.require_active_model.side_effect = None
            self.assertEqual(self.check(device)[1]['reason'], 'invalid_pcm')
            self.worker.require_active_model.side_effect = model_pause.ModelPaused()
            self.assertEqual(self.check(device)[1]['reason'], 'paused')
            self.worker.check_cancelled.side_effect = worker.JobCancelled()
            with self.assertRaises(worker.JobCancelled):
                self.check(device)
            self.worker.check_cancelled.side_effect = None
        for service in (self.cpu, self.gpu, self.request):
            service.assert_not_called()

    def test_absence_or_transport_failure_never_changes_decision_or_uses_cpu(self):
        self.gpu.return_value = {'device':'cpu'}
        self.assertEqual(self.check('nvidia-cuda')[1]['reason'], 'measurement_failed')
        self.model.unlink()
        for device in ('cpu','nvidia-cuda'):
            self.assertEqual(self.check(device)[1]['reason'], 'missing_model')
        self.request.side_effect = ConnectionError('lost')
        with self.assertRaises(cloud_runtime.CloudRequestError):
            self.check('cloud-test')
        self.cpu.assert_not_called()

    def test_no_candidate_no_requests(self):
        self.units = []
        self.assertEqual(self.check('nvidia-cuda')[1]['reason'], 'no_candidates')
        self.worker.require_active_model.assert_not_called()
        self.gpu.assert_not_called()
