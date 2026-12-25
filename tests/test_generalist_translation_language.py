import hashlib
import json
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import generalist_reader
import worker
from language_readers import GENERALIST


def row(i, source, language, reader):
    return {'id': i, 'start': 10. + i, 'end': 11. + i, 'source': source, 'source_language': language, 'source_reader': reader,
            'asr_source_sha256': hashlib.sha256(source.encode()).hexdigest()}


class TranslationLanguageTests(unittest.TestCase):
    def translate(self, rows, *, identified='unknown'):
        asked = []

        def call(request):
            prompt = request.get('system', '')
            if prompt.startswith('Identify the language'):
                asked.append(json.loads(request['prompt'])['source'])
                return {'done_reason': 'stop', 'response': json.dumps({'language': identified})}
            return {'done_reason': 'stop', 'response': 'Översatt.'}
        with patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'call_ollama', side_effect=call), patch.object(worker, 'check_cancelled'):
            result = worker.translate_specialist({'id': -770}, rows)
        return result, asked

    def test_a_row_the_generalist_read_is_translated_from_the_language_it_was_decoded_in_and_nobody_guesses_it(self):
        rows = [row(0, 'Hello there.', 'en', 'parakeet-en-v2'), row(1, 'Pergeno 8.', 'en', GENERALIST['id']), row(2, 'Avance.', 'fr', GENERALIST['id'])]
        result, asked = self.translate(rows)
        self.assertEqual(asked, [])
        self.assertEqual(len(result), 3)
        self.assertTrue(all(r.get('sv') for r in result))

    def test_a_generalist_row_whose_text_was_changed_since_it_was_read_is_identified_as_before(self):
        stale = row(1, 'Pergeno 8.', 'en', GENERALIST['id'])
        stale['source'] = 'Something else.'
        with self.assertRaises(ValueError):
            self.translate([stale])
        result, asked = self.translate([stale], identified='en')
        self.assertEqual(asked, ['Something else.'])

    def test_a_generalist_row_in_a_language_the_translator_does_not_know_is_not_trusted(self):
        odd = row(1, 'Bună ziua.', 'ro', GENERALIST['id'])
        with self.assertRaisesRegex(ValueError, 'från ro till sv'):
            self.translate([odd], identified='en')            # the exact reason; a guess never replaces the language that was heard

    def test_other_rows_without_evidence_are_still_identified_by_the_judgment_model(self):
        plain = {'id': 5, 'start': 1., 'end': 2., 'source': 'Hallo.'}
        result, asked = self.translate([plain], identified='de')
        self.assertEqual(asked, ['Hallo.'])


class GeneralistLanguageTests(unittest.TestCase):
    def read(self, language, probability=.9, allowed=None):
        def word(text, a, b):
            return SimpleNamespace(word=f' {text}', start=a, end=b, probability=.9)
        segment = SimpleNamespace(start=4.2, end=5., text=' Bună ziua', language=language, language_probability=probability, words=[word('Bună', 4.2, 4.6), word('ziua.', 4.6, 5.)])
        model = Mock()
        model.transcribe.return_value = (iter([segment]), SimpleNamespace())
        models = Mock()
        models.create_whisper.return_value = model
        models.active = model
        import tempfile, wave
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / 'whole.wav'
            with wave.open(str(audio), 'wb') as handle:
                handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                handle.writeframes(b'\xe8\x03' * 16000 * 30)
            region = {'start': 10., 'end': 12., 'language': 'en', 'reader': dict(GENERALIST), **({'allowed_languages': allowed} if allowed else {})}
            with patch.object(worker, 'require_active_model'), patch.object(generalist_reader, 'capture_segment_languages', side_effect=lambda m: nullcontext()), patch.object(generalist_reader, 'CONTEXT_SECONDS', 4.):
                return generalist_reader.read(worker, {'id': -1}, Path('m'), models, 'cpu', region, Path(folder) / 'c.wav', audio)['items']

    def test_a_known_language_is_a_reading_without_a_translation_route_but_an_unknown_code_is_not(self):
        self.assertEqual([i['language'] for i in self.read('ro')], ['ro', 'ro'])
        self.assertEqual(self.read('ro', .5, ['en']), [])              # the certainty filter for a foreign language is unchanged
        self.assertEqual(self.read('ceb', .95), [])
        self.assertEqual(len(self.read('fr')), 2)
        self.assertEqual(self.read('nn')[0]['language'], 'nn')


if __name__ == '__main__':
    unittest.main()
