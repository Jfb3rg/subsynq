import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
sys.path[:0] = ['/app', '/ai']
import language_map
import language_routing
import language_readers
import worker


def mapping(text='Diagnostic words', word=None):
    observations = [dict(start=2., end=4., detected_language='es', language_probability=.95,
                         text=text, words=[] if word is None else [word], no_speech_prob=.01, avg_logprob=-.1),
                    dict(start=12., end=14., detected_language='fr', language_probability=.96,
                         text='', words=[], no_speech_prob=.01, avg_logprob=-.1)]
    return {**language_map.summarize(20., observations), 'generator_exhausted': True}


class WhisperOnlyRoutingTests(unittest.TestCase):
    def test_words_are_not_routing_evidence_and_all_audio_reaches_specialists(self):
        mapped = mapping(); original = copy.deepcopy(mapped)
        result = language_routing.whisper_only_map(mapped)
        other = language_routing.whisper_only_map(mapping('', {'text':'wrong', 'start':0., 'end':0.}))
        self.assertEqual(result, other)
        self.assertEqual(mapped, original)
        self.assertEqual([(r['start'], r['end'], r['language']) for r in result['regions']],
                         [(0., 8., 'es'), (8., 20., 'fr')])
        self.assertEqual([r['reader']['id'] for r in language_readers.plan(result)],
                         ['whisper-spanish', 'whisper-french'])
        self.assertTrue(all('speech_spans' not in r for r in result['regions']))
        self.assertFalse(result['confirmed'])

    def test_cpu_and_gpu_mapping_never_invokes_qwen_or_silero(self):
        for device in ('cpu', 'nvidia-cuda', 'cloud-vast'):
            job = {'id':-123};models = Mock()
            with patch.object(worker, 'routing_speech_spans', side_effect=AssertionError('VAD')) as vad, \
                    patch.object(worker, 'identify_routing_unit', side_effect=AssertionError('Qwen')) as identify, \
                    patch.object(worker, 'save_asr_trace'):
                result = worker.resolve_language_routing(job, Path('original'), models, device, 20., '.', mapping())
            self.assertEqual(result['language_models'], ['Whisper large-v3'])
            vad.assert_not_called();identify.assert_not_called();models.qwen.assert_not_called()

    def test_eof_remains_required(self):
        mapped = mapping(); mapped['generator_exhausted'] = False
        with self.assertRaises(ValueError): language_routing.whisper_only_map(mapped)

    def test_silent_specialist_window_is_empty_but_untimed_actual_words_still_fail(self):
        region = language_readers.plan(language_routing.whisper_only_map(mapping()))[0]
        self.assertEqual(language_readers.timed_rows({'text':'','items':[]},region), [])
        with self.assertRaises(ValueError):
            language_readers.timed_rows({'text':'Bonjour','items':[]},region)

    def test_unknown_language_is_not_replaced_with_an_installed_reader(self):
        mapped = mapping()
        for item in mapped['readings']: item.update(language='ar', detected_language='ar')
        with self.assertRaisesRegex(ValueError, 'specialistval|Specialistval'):
            language_readers.plan(language_routing.whisper_only_map(mapped))
