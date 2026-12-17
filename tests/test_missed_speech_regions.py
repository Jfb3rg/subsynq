import sys
import tempfile
import unittest
import wave
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import generalist_reader
import language_evidence as le
import language_regions
import worker
from language_readers import GENERALIST, READERS


def unit(start, end, language='no', status='candidate', **extra):
    return {'start': start, 'end': end, 'status': status, 'language': language, 'strict_vad_speech': True, 'confirmed_source_words': False, **extra}


class MarkTests(unittest.TestCase):
    NORWEGIAN = dict(strict_vad_speech=False, status='unresolved', language=None, qwen={'language': 'en'}, whisper={'language': 'no', 'probability': .97}, third={'language': 'no', 'probability': .93})
    SPEECH = {'qwen': 'Riza.', 'v2': 'Ryza, du kommer ikke til å tro det!', 'v2_no_speech_prob': .05, 'v2_language': 'no'}

    def test_a_clip_settled_although_the_detector_heard_nothing_is_marked(self):
        result = le.decide_evidence({'start': 1., 'end': 3., 'confirmed_source_words': False, **self.NORWEGIAN}, {}, witness=self.SPEECH, qwenless=frozenset({'no'}))
        self.assertEqual(result['status'], 'candidate')
        self.assertTrue(result['vad_missed'])

    def test_word_evidence_on_a_clip_the_detector_missed_is_marked_too(self):
        good = {'specialist': 'Nous partons.', 'qwen': 'Nous partons.', 'v2': 'Nous partons.'}
        quiet = {'start': 1., 'end': 3., 'status': 'unresolved', 'strict_vad_speech': False, 'confirmed_source_words': False, 'qwen': {'language': 'fr'}, 'whisper': {'language': 'fr', 'probability': .4}}
        self.assertTrue(le.decide_evidence(quiet, {'fr': good}, witness={'qwen': '', 'v2': ''})['vad_missed'])

    def test_a_clip_the_detector_heard_is_never_marked(self):
        loud = {'start': 1., 'end': 3., 'status': 'unresolved', 'strict_vad_speech': True, 'confirmed_source_words': False, 'qwen': {'language': 'fr'}, 'whisper': {'language': 'fr', 'probability': .4}}
        good = {'specialist': 'Nous partons.', 'qwen': 'Nous partons.', 'v2': 'Nous partons.'}
        self.assertNotIn('vad_missed', le.decide_evidence(loud, {'fr': good}, witness={'qwen': '', 'v2': ''}))


class RegionTests(unittest.TestCase):
    def test_such_a_clip_is_its_own_region_that_is_read_without_the_speech_filter_and_never_merged(self):
        units = [unit(0, 40), unit(42.5, 51.2, vad_missed=True), unit(73., 75.4, vad_missed=True), unit(77.2, 79.1, vad_missed=True), unit(81.4, 89.4)]
        result = language_regions.regions(units, 120.)
        self.assertEqual([bool(r.get('no_vad')) for r in result], [False, True, True, True, False])
        self.assertEqual({r['language'] for r in result}, {'no'})
        first, second = result[0], result[1]
        self.assertLessEqual(first['end'], (40 + 42.5) / 2 + 1e-4)
        self.assertGreaterEqual(second['owner_start'], (40 + 42.5) / 2 - 1e-4)
        self.assertEqual(second['reader']['id'], READERS['no']['id'])

    def test_ordinary_regions_are_unchanged(self):
        result = language_regions.regions([unit(0, 4), unit(5, 8), unit(20, 25, 'fr')], 30.)
        self.assertEqual([r['language'] for r in result], ['no', 'fr'])
        self.assertTrue(all('no_vad' not in r for r in result))


def wav(path, seconds):
    with wave.open(str(path), 'wb') as handle:
        handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        handle.writeframes(b'\xe8\x03' * round(seconds * 16000))


class ReadTests(unittest.TestCase):
    def specialist(self, region):
        model = Mock()
        model.transcribe.return_value = (iter([SimpleNamespace(start=.2, end=.6, text='Hei.', words=[SimpleNamespace(word='Hei.', start=.2, end=.6)])]), SimpleNamespace(language='no'))
        models = Mock()
        models.create_whisper.return_value = model
        models.active = model
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / 'whole.wav'
            wav(audio, 30.)
            with patch.object(worker, 'require_standard_device'), patch.object(worker, 'require_active_model'):
                worker.read_language_region({}, Path('m'), models, 'cpu', region, Path(folder) / 'clip.wav', pcm_source=audio)
        return model.transcribe.call_args.kwargs

    def region(self, **extra):
        return {'start': 10., 'end': 12., 'owner_start': 10., 'owner_end': 12., 'language': 'no', 'reader': dict(READERS['no']), 'allow_empty_specialist': True, **extra}

    def test_the_specialist_uses_the_speech_filter_as_before_except_for_a_clip_the_detector_missed(self):
        self.assertTrue(self.specialist(self.region())['vad_filter'])
        self.assertFalse(self.specialist(self.region(no_vad=True))['vad_filter'])


class GeneralistTests(unittest.TestCase):
    def test_the_generalist_reads_without_the_speech_filter(self):
        model = Mock()
        model.transcribe.return_value = (iter([]), SimpleNamespace())
        models = Mock()
        models.create_whisper.return_value = model
        models.active = model
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / 'whole.wav'
            wav(audio, 30.)
            with patch.object(worker, 'require_active_model'), patch.object(generalist_reader, 'capture_segment_languages', side_effect=lambda m: nullcontext()), patch.object(generalist_reader, 'CONTEXT_SECONDS', 4.):
                generalist_reader.read(worker, {'id': -1}, Path('m'), models, 'cpu', {'start': 10., 'end': 12., 'language': 'no', 'reader': dict(GENERALIST)}, Path(folder) / 'c.wav', audio)
        self.assertFalse(model.transcribe.call_args.kwargs['vad_filter'])


class UnreliableLanguageTests(unittest.TestCase):
    def read(self, first, second, *, allowed=('no',), language='no'):
        def word(text, a, b):
            return SimpleNamespace(word=f' {text}', start=a, end=b, probability=.9)

        def segment(texts, code, probability):
            words = [word(t, 4.2 + i * .4, 4.5 + i * .4) for i, t in enumerate(texts)]
            return SimpleNamespace(start=4.2, end=words[-1].end, text=' '.join(texts), language=code, language_probability=probability, words=words)
        answers = [(iter([segment(*first)] if first else []), SimpleNamespace()), (iter([segment(*second)] if second else []), SimpleNamespace(language=language))]
        model = Mock()
        model.transcribe.side_effect = lambda *a, **k: answers.pop(0)
        models = Mock()
        models.create_whisper.return_value = model
        models.active = model
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / 'whole.wav'
            wav(audio, 30.)
            region = {'start': 10., 'end': 12., 'language': language, 'reader': dict(GENERALIST), 'allowed_languages': list(allowed)}
            with patch.object(worker, 'require_active_model'), patch.object(generalist_reader, 'capture_segment_languages', side_effect=lambda m: nullcontext()), patch.object(generalist_reader, 'CONTEXT_SECONDS', 4.):
                result = generalist_reader.read(worker, {'id': -1}, Path('m'), models, 'cpu', region, Path(folder) / 'c.wav', audio)
        return result['items'], model.transcribe.call_args_list

    def test_a_guess_of_a_language_the_file_does_not_have_is_read_again_with_the_neighbours_language(self):
        items, calls = self.read((['Én...', 'to...'], 'ko', .3), (['Én...', 'to...', 'tre!'], 'no', .9))
        self.assertEqual([i['text'] for i in items], ['Én...', 'to...', 'tre!'])
        self.assertEqual({i['language'] for i in items}, {'no'})
        self.assertEqual(len(calls), 2)
        self.assertIsNone(calls[0].kwargs['language'])
        self.assertTrue(calls[0].kwargs['multilingual'])
        self.assertEqual(calls[1].kwargs['language'], 'no')
        self.assertNotIn('multilingual', calls[1].kwargs)
        self.assertFalse(calls[1].kwargs['vad_filter'])

    def test_what_the_second_reading_gives_passes_the_same_guards(self):
        items, _ = self.read((['Én...'], 'ko', .3), (['Thank', 'you', 'for', 'watching!'], 'no', .9))
        self.assertEqual(items, [])

    def test_a_clip_with_no_segments_at_all_is_not_read_again_so_music_is_not_forced_into_words(self):
        items, calls = self.read(None, (['Hei.'], 'no', .9))
        self.assertEqual(items, [])
        self.assertEqual(len(calls), 1)

    def test_a_clip_that_gave_words_the_first_time_is_not_read_again(self):
        items, calls = self.read((['Hei', 'der.'], 'no', .9), (['Annet.'], 'no', .9))
        self.assertEqual([i['text'] for i in items], ['Hei', 'der.'])
        self.assertEqual(len(calls), 1)

    def test_without_a_language_list_nothing_is_read_twice(self):
        items, calls = self.read((['Én...', 'to...'], 'ko', .3), (['Én...', 'to...'], 'no', .9), allowed=())
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(items), 2)


class SegmentGuardTests(unittest.TestCase):
    def read(self, texts, *, nsp=None, lp=None, probability=.9, code='no'):
        def word(text, a, b):
            return SimpleNamespace(word=f' {text}', start=a, end=b, probability=.9)
        words = [word(t, 4.2 + i * .4, 4.5 + i * .4) for i, t in enumerate(texts)]
        segment = SimpleNamespace(start=4.2, end=words[-1].end, text=' '.join(texts), language=code, language_probability=probability, words=words, no_speech_prob=nsp, avg_logprob=lp)
        model = Mock()
        model.transcribe.return_value = (iter([segment]), SimpleNamespace())
        models = Mock()
        models.create_whisper.return_value = model
        models.active = model
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / 'whole.wav'
            wav(audio, 30.)
            region = {'start': 10., 'end': 12., 'language': 'no', 'reader': dict(GENERALIST), 'allowed_languages': ['no']}
            with patch.object(worker, 'require_active_model'), patch.object(generalist_reader, 'capture_segment_languages', side_effect=lambda m: nullcontext()), patch.object(generalist_reader, 'CONTEXT_SECONDS', 4.):
                return generalist_reader.read(worker, {'id': -1}, Path('m'), models, 'cpu', region, Path(folder) / 'c.wav', audio)['items']

    def test_a_real_word_of_two_letters_is_kept(self):
        self.assertEqual([i['text'] for i in self.read(['Én...'], nsp=.15, lp=-.63, probability=.85)], ['Én...'])
        self.assertEqual([i['text'] for i in self.read(['Ja.'], nsp=.1, lp=-.4)], ['Ja.'])

    def test_a_segment_whisper_itself_calls_no_speech_or_a_failed_decoding_is_dropped(self):
        self.assertEqual(self.read(['Hei', 'der.'], nsp=.7, lp=-.5), [])
        self.assertEqual(self.read(['Tida!'], nsp=.24, lp=-1.04), [])
        self.assertEqual(len(self.read(['Hei', 'der.'], nsp=.59, lp=-.99)), 2)
        self.assertEqual(len(self.read(['Hei', 'der.'])), 2)

    def test_a_single_stock_word_or_a_loop_is_still_no_reading(self):
        self.assertEqual(self.read(['Thank', 'you', 'for', 'watching!'], nsp=.1, lp=-.3), [])
        self.assertEqual(self.read(['a'], nsp=.1, lp=-.3), [])


class NoteTests(unittest.TestCase):
    def test_the_note_counts_rows_and_never_points_to_a_report_that_does_not_exist(self):
        job = {'language_routing': {'units': [{'start': 20., 'end': 21., 'status': 'generalist'}, {'start': 30., 'end': 31., 'status': 'generalist'}]}}
        rows = [{'id': 1, 'start': 20.1, 'end': 20.8, 'source': 'Oui.', 'sv': 'Ja.', 'source_reader': GENERALIST['id']}]
        self.assertIn('1 rad', worker.generalist_note(job, rows))
        self.assertIn('se rapporten', worker.generalist_note(job, rows))
        empty = worker.generalist_note(job, [])
        self.assertIn('2 korta stycken', empty)
        self.assertNotIn('rapporten', empty)
        self.assertEqual(worker.generalist_note({}, rows), '')


if __name__ == '__main__':
    unittest.main()
