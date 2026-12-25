import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import music_check as music
from language_regions import UNVERIFIED_DIALOGUE


def undecided(start=1., end=5., **extra):
    return {'status': 'unresolved', 'start': start, 'end': end, 'vad_speech': False,
            'strict_vad_speech': False, 'word_evidence': {'witness': {'qwen': 'unclear reading', 'v2': 'other words'}},
            **extra}


class CandidateTests(unittest.TestCase):
    def test_only_unresolved_units_with_both_vads_negative_and_word_checks_are_selected(self):
        unit = undecided()
        self.assertTrue(music.candidate(unit))
        for updates in ({'status': 'candidate'}, {'strict_vad_speech': True}, {'vad_speech': None},
                        {'word_evidence': {}}, {'end': 2.}, {'end': 18.}):
            self.assertFalse(music.candidate({**unit, **updates}))

    def test_matching_local_phrase_protects_short_dialogue_despite_other_differences(self):
        witness = {'qwen': 'Free tickets tonight', 'v2': 'Free tickets for everyone'}
        self.assertFalse(music.candidate(undecided(word_evidence={'witness': witness})))


class CheckTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        folder = Path(self.temp)
        self.model = folder / 'model.onnx'
        self.model.write_bytes(b'fake weights')
        self.enterContext(patch.object(music, 'MODEL_SHA256', hashlib.sha256(b'fake weights').hexdigest()))
        self.enterContext(patch('onnxruntime.InferenceSession'))
        self.audio = folder / 'sound.wav'
        with wave.open(str(self.audio), 'wb') as sound:
            sound.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            sound.writeframes(bytes(8 * 32000))
        self.worker = Mock()
        self.worker.JobCancelled = type('JobCancelled', (Exception,), {})

    def test_both_windows_must_support_music_and_lack_dialogue(self):
        song = {'music': .90, 'dialogue_db': -41.0}
        quiet_talk = {'music': .95, 'dialogue_db': -24.0}
        units = [undecided(), undecided(5., 8.)]
        with patch.object(music, 'measures', side_effect=[song, song, quiet_talk, song]):
            revised, evidence = music.check(self.worker, {'id': 42}, self.audio, units, path=self.model)
        self.assertEqual(evidence['recognized'], 1)
        self.assertEqual(len(evidence['checked']), 2)
        self.assertEqual(revised[0]['basis'], UNVERIFIED_DIALOGUE)
        self.assertEqual(revised[0]['status'], 'no_identified_speech')
        self.assertEqual(revised[1], units[1])
        self.assertEqual(units[0]['status'], 'unresolved')

    def test_failed_decoding_never_changes_language_evidence(self):
        unit = undecided()
        with patch.object(music, 'measures', side_effect=ValueError):
            result, evidence = music.check(self.worker, {'id': 42}, self.audio, [unit], path=self.model)
        self.assertEqual(result, [unit])
        self.assertEqual(evidence['recognized'], 0)
        self.assertEqual(evidence['error'], 'ValueError')

    def test_cancelled_jobs_stop_without_running_more_audio(self):
        self.worker.check_cancelled.side_effect = self.worker.JobCancelled
        with patch.object(music, 'measures') as infer, self.assertRaises(self.worker.JobCancelled):
            music.check(self.worker, {'id': 42}, self.audio, [undecided()], path=self.model)
        infer.assert_not_called()


class MusicRoutingTests(unittest.TestCase):
    def test_speech_gap_checks_still_run_after_music_on_both_devices(self):
        from types import SimpleNamespace
        import region_routing as routing
        from language_inventory import METHOD

        for device in ('cpu', 'nvidia-cuda', 'cloud-vast'):
            with self.subTest(device=device), tempfile.TemporaryDirectory() as work:
                source = Path(work) / 'whole-selected-track.wav'
                with wave.open(str(source), 'wb') as sound:
                    sound.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                    sound.writeframes(bytes(40 * 32000))
                inventory = {'method': METHOD, 'status': 'complete', 'generator_exhausted': True,
                             'transcribe_calls': 1, 'duration_seconds': 40.,
                             'audio_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
                clip = {'start': 29., 'end': 31., 'context_start': 28.5, 'context_end': 31.5,
                        'vad_speech': True, 'strict_vad_speech': False, 'gap_speech_candidate': True}
                uncertain = undecided(0., 20., context_start=0., context_end=20.)
                known = {**undecided(22., 26., context_start=22., context_end=26.),
                         'status': 'candidate', 'language': 'en'}
                worker = Mock(STANDARD_PIPELINE=False, GENERALIST_FALLBACK_ENABLED=True,
                              LANGUAGE_UNIT_CACHE_DIR=None, native_whisper=SimpleNamespace(DEVICE_ID='nvidia-cuda'))
                models = Mock(remote=Mock() if device.startswith('cloud-') else None)
                models.qwen.side_effect = lambda method, paths, *a: [{'language': 'en'} for _ in paths]
                worker.whisper_language_batch.side_effect = lambda m, d, paths, **k: [
                    {'language': 'en', 'probability': .97} for _ in paths]
                worker.routing_speech_spans.return_value = []
                job = {'id': 42}

                def decide(item, qwen, whisper):
                    return {**item, 'qwen': qwen, 'whisper': whisper}
                def evidence(_, active_job, *args):
                    active_job['language_routing']['word_evidence'] = {'checked': 1}
                expected_device = device
                def reviewed(worker_arg, job_arg, audio_arg, units_arg, *, remote, device):
                    self.assertEqual(device, expected_device)
                    self.assertIs(remote, models.remote)
                    return [{**uncertain, 'status': 'no_identified_speech', 'basis': UNVERIFIED_DIALOGUE}, known], {'recognized': 1}

                with patch.object(routing, 'units', return_value=[uncertain, known]), \
                        patch.object(routing, 'decide', side_effect=decide), \
                        patch.object(routing, 'decide_third', side_effect=lambda item, answer: item), \
                        patch('reader_language_evidence.resolve', side_effect=evidence), \
                        patch.object(music, 'check', side_effect=reviewed) as music_check, \
                        patch.object(routing, 'gap_units', return_value=[clip]), \
                        patch('language_packs.load', return_value={}):
                    plan, _ = routing.route(worker, job, Path('original'), models, device, inventory, Path(work))
                music_check.assert_called_once()
                self.assertEqual(job['language_routing']['status'], 'complete')
                self.assertEqual(job['language_routing']['gap_check']['confirmed'], 1)
                self.assertTrue(any(r['owner_start'] == 29. and r['language'] == 'en' for r in plan))
