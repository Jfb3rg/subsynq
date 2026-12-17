import hashlib
import sys
import tempfile
import unittest
import wave
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import generalist_reader
import language_readers
import reader_timing
import language_regions
import worker
from language_readers import GENERALIST, READERS, timed_rows


def unit(start, end, status='candidate', language='en', **extra):
    return {'start': start, 'end': end, 'status': status, 'language': language if status == 'candidate' else None, 'strict_vad_speech': True,
            'confirmed_source_words': False, **extra}


class FallbackTests(TestCase):
    def test_a_clip_nobody_could_settle_gets_the_language_of_its_nearest_decided_neighbour(self):
        units = [unit(0, 10), unit(11, 12.5, 'unresolved'), unit(13, 20, language='fr'), unit(25, 26, 'unresolved')]
        result, info = language_regions.generalist_fallback(units, 60.)
        self.assertEqual([r['status'] for r in result], ['candidate', 'generalist', 'candidate', 'generalist'])
        self.assertEqual([r['language'] for r in result], ['en', 'fr', 'fr', 'fr'])
        self.assertEqual({r['basis'] for r in result if r['status'] == 'generalist'}, {'generalist_fallback'})
        self.assertEqual((info['clips'], info['seconds']), (2, 2.5))
        self.assertNotIn('refused', info)

    def test_decided_clips_are_untouched_and_nothing_is_done_without_unresolved_clips(self):
        units = [unit(0, 10), unit(11, 12, 'no_identified_speech')]
        result, info = language_regions.generalist_fallback(units, 60.)
        self.assertEqual(result, units)
        self.assertEqual(info['clips'], 0)

    def test_it_is_refused_when_the_unresolved_clips_are_too_large_a_part_of_the_audio_or_nothing_is_decided(self):
        result, info = language_regions.generalist_fallback([unit(0, 10), unit(11, 41, 'unresolved')], 300.)
        self.assertEqual((result[1]['status'], info['refused']), ('unresolved', 'too_much_audio'))
        result, info = language_regions.generalist_fallback([unit(0, 2, 'unresolved')], 600.)
        self.assertEqual((result[0]['status'], info['refused']), ('unresolved', 'no_verified_language'))
        result, _ = language_regions.generalist_fallback([unit(0, 10), unit(11, 31, 'unresolved')], 300.)
        self.assertEqual(result[1]['status'], 'generalist')

    def test_a_short_file_may_always_have_fifteen_seconds_read_by_the_generalist(self):
        result, info = language_regions.generalist_fallback([unit(0, 30), unit(35, 46.7, 'unresolved')], 120.)
        self.assertEqual((result[1]['status'], info.get('refused')), ('generalist', None))
        result, info = language_regions.generalist_fallback([unit(0, 30), unit(35, 55, 'unresolved')], 120.)
        self.assertEqual(info['refused'], 'too_much_audio')

    def test_the_limits_are_eight_percent_and_fifteen_seconds(self):
        self.assertEqual((language_regions.GENERALIST_MAXIMUM_SHARE, language_regions.GENERALIST_MINIMUM_SECONDS), (.08, 15.))


class RegionTests(TestCase):
    def test_a_generalist_clip_is_its_own_region_with_tight_bounds_and_is_never_merged_with_a_specialist_region(self):
        units = [unit(0, 4), unit(4.5, 5.5, 'generalist', language='en', basis='generalist_fallback'), unit(6, 10)]
        units[1]['language'] = 'en'
        result = language_regions.regions(units, 12.)
        self.assertEqual(len(result), 3)
        first, middle, last = result
        self.assertTrue(middle['generalist'])
        self.assertEqual((middle['start'], middle['end'], middle['owner_start'], middle['owner_end']), (4.5, 5.5, 4.5, 5.5))
        self.assertEqual((middle['reader']['id'], middle['language'], middle['allow_empty_specialist'], middle['align_language']), (GENERALIST['id'], 'en', True, False))
        self.assertNotIn('generalist', first)
        self.assertLessEqual(first['end'], 4.25 + 1e-4)
        self.assertGreaterEqual(last['start'], 5.75 - 1e-4)
        self.assertNotIn('alternative_only', middle)
        self.assertEqual(middle['allowed_languages'], ['en'])

    def test_two_generalist_clips_stay_two_regions_and_a_file_of_only_generalist_clips_is_refused(self):
        units = [unit(0, 4), unit(5, 6, 'generalist', language='en'), unit(7, 8, 'generalist', language='en')]
        units[1]['language'] = units[2]['language'] = 'en'
        self.assertEqual([bool(r.get('generalist')) for r in language_regions.regions(units, 12.)], [False, True, True])
        only = [unit(5, 6, 'generalist', language='en')]
        only[0]['language'] = 'en'
        with self.assertRaises(ValueError):
            language_regions.regions(only, 12.)

    def test_the_old_regions_are_unchanged(self):
        result = language_regions.regions([unit(0, 4), unit(5, 8), unit(20, 25, language='fr')], 30.)
        self.assertEqual([r['language'] for r in result], ['en', 'fr'])
        self.assertTrue(all('generalist' not in r for r in result))


class GeneralistRowTests(TestCase):
    READING = {'text': 'Hey, Guillaume. Oui.', 'generalist_language_items': True,
               'items': [{'text': 'Hey,', 'start': 0., 'end': .3, 'language': 'en'}, {'text': 'Guillaume.', 'start': .3, 'end': .9, 'language': 'en'},
                         {'text': 'Oui.', 'start': 1., 'end': 1.3, 'language': 'fr'}]}
    REGION = {'start': 10., 'end': 12., 'language': 'en', 'reader': dict(GENERALIST), 'allow_empty_specialist': True, 'generalist': True}

    def test_every_word_keeps_the_language_the_generalist_heard_and_a_language_change_starts_a_new_row(self):
        rows = timed_rows(self.READING, self.REGION)
        self.assertEqual([(r['source'], r['source_language'], r['source_reader']) for r in rows],
                         [('Hey, Guillaume.', 'en', GENERALIST['id']), ('Oui.', 'fr', GENERALIST['id'])])
        self.assertEqual((rows[0]['start'], rows[1]['start'], rows[1]['end']), (10., 11., 11.3))
        self.assertEqual(rows[0]['asr_source_sha256'], hashlib.sha256(b'Hey, Guillaume.').hexdigest())

    def test_a_word_without_a_language_is_refused_and_an_empty_reading_gives_no_rows(self):
        bad = {**self.READING, 'items': [{'text': 'Hey,', 'start': 0., 'end': .3}], 'text': 'Hey,'}
        with self.assertRaises(ValueError):
            timed_rows(bad, self.REGION)
        self.assertEqual(timed_rows({'text': '', 'items': [], 'generalist_language_items': True}, self.REGION), [])

    def test_specialist_readings_do_not_need_a_language_per_word(self):
        reading = {'text': 'Hello there.', 'items': [{'text': 'Hello', 'start': 0., 'end': .4}, {'text': 'there.', 'start': .4, 'end': .8}]}
        rows = timed_rows(reading, {'start': 1., 'end': 3., 'language': 'en', 'reader': dict(READERS['en'])})
        self.assertEqual((rows[0]['source'], rows[0]['source_language']), ('Hello there.', 'en'))

    def test_the_generalist_is_never_a_specialist(self):
        self.assertNotIn(GENERALIST['id'], [reader['id'] for reader in READERS.values()])
        self.assertIsNone(language_readers.reader_for('en', GENERALIST['id']))
        for reader in READERS.values():
            self.assertNotIn(reader['name'], ('large-v3', 'large-v2'))

    def test_the_timing_step_leaves_a_generalist_reading_alone(self):
        reading = dict(self.READING)
        self.assertIs(reader_timing.align_result(Mock(), {}, Mock(), 'cpu', {**self.REGION, 'language': 'fr'}, Path('x.wav'), reading), reading)


def word(text, start, end):
    return SimpleNamespace(word=f' {text}', start=start, end=end, probability=.9)


def segment(words, language='en', probability=None):
    return SimpleNamespace(start=words[0].start, end=words[-1].end, text=''.join(w.word for w in words), language=language, language_probability=probability, words=words)


def wav(path, seconds):
    with wave.open(str(path), 'wb') as handle:
        handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        handle.writeframes(b'\xe8\x03' * round(seconds * 16000))


class ReadTests(TestCase):
    def read(self, segments, *, start=10., end=12., device='cpu', total=30., language='en', context=4.):
        model = Mock()
        model.window_seconds = None

        def transcribe(window, **options):
            with wave.open(window) as handle:
                model.window_seconds = handle.getnframes() / 16000
            return iter(segments), SimpleNamespace(language='en')
        model.transcribe.side_effect = transcribe
        models = Mock()
        models.create_whisper.return_value = model
        models.active = model
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / 'whole.wav'
            wav(audio, total)
            region = {'start': start, 'end': end, 'language': language, 'reader': dict(GENERALIST)}
            with patch.object(worker, 'require_active_model'), patch.object(generalist_reader, 'capture_segment_languages', side_effect=lambda m: nullcontext()), \
                    patch.object(generalist_reader, 'CONTEXT_SECONDS', generalist_reader.CONTEXT_SECONDS if context is None else context):
                result = generalist_reader.read(worker, {'id': -1}, Path('media.mkv'), models, device, region, Path(folder) / 'clip.wav', audio)
            return result, model, models

    SEGMENTS = [segment([word('Before', 3.5, 3.9), word('Hey,', 4.2, 4.5), word('Guillaume.', 4.5, 5.2)]),
                segment([word('Oui.', 5.4, 5.7), word('cut', 5.9, 6.3), word('After', 6.4, 6.8)], 'fr')]

    def test_only_the_words_inside_the_clip_are_kept_with_the_language_of_their_segment(self):
        result, _, _ = self.read(self.SEGMENTS)
        self.assertEqual([(i['text'], i['language']) for i in result['items']], [('Hey,', 'en'), ('Guillaume.', 'en'), ('Oui.', 'fr')])
        self.assertEqual(result['text'], 'Hey, Guillaume. Oui.')
        self.assertTrue(result['generalist_language_items'])
        self.assertAlmostEqual(result['items'][0]['start'], .2, places=3)
        self.assertAlmostEqual(result['items'][2]['end'], 1.7, places=3)
        self.assertTrue(all(0 <= i['start'] < i['end'] <= 2.00001 for i in result['items']))

    def test_the_window_has_speech_around_the_clip_and_the_language_is_detected_not_forced(self):
        _, model, _ = self.read(self.SEGMENTS, context=None)
        options = model.transcribe.call_args.kwargs
        self.assertIsNone(options['language'])
        self.assertTrue(options['multilingual'] and options['word_timestamps'])
        self.assertFalse(options['condition_on_previous_text'])
        self.assertAlmostEqual(model.window_seconds, 18.0, places=2)

    def test_the_context_is_eight_seconds(self):
        self.assertEqual(generalist_reader.CONTEXT_SECONDS, 8.)

    def test_the_window_stops_at_the_ends_of_the_file(self):
        _, model, _ = self.read([segment([word('Hi.', .3, .6)])], start=1., end=2., total=3.)
        self.assertAlmostEqual(model.window_seconds, 3.0, places=2)

    def test_the_local_cpu_loads_the_model_by_name_and_a_rented_gpu_asks_the_server_for_it(self):
        _, _, models = self.read(self.SEGMENTS)
        self.assertEqual(models.create_whisper.call_args.args[0], 'large-v3')
        self.assertEqual(models.create_whisper.call_args.kwargs['device'], 'cpu')
        _, _, models = self.read(self.SEGMENTS, device='cloud-vast')
        models.create_whisper.assert_called_once_with('large-v3')

    def test_a_segment_without_a_known_language_gets_the_language_of_the_neighbours(self):
        result, _, _ = self.read([segment([word('Hey.', 4.2, 4.6)], language=None)], language='fr')
        self.assertEqual(result['items'][0]['language'], 'fr')
        result, _, _ = self.read([segment([word('Hei.', 4.2, 4.6)], language='nb')])
        self.assertEqual(result['items'][0]['language'], 'no')

    def test_nothing_inside_the_clip_or_only_stock_phrases_and_loops_gives_an_empty_reading(self):
        credit = [segment([word('Sous-titrage', 4.2, 4.6), word('Société', 4.6, 5.0), word('Radio-Canada', 5.0, 5.4)], 'fr')]
        loop = [segment([word('Thank' if i % 2 == 0 else 'you.', 4.0 + i * .2, 4.2 + i * .2) for i in range(8)])]
        for segments in ([segment([word('Before', 3.0, 3.5)])], credit, loop):
            with self.subTest(text=' '.join(w.word.strip() for s in segments for w in s.words)):
                result, _, _ = self.read(segments)
                self.assertEqual((result['text'], result['items']), ('', []))

    def test_a_language_nothing_else_in_the_file_is_in_is_kept_only_when_whisper_was_sure(self):
        def read(probability, allowed):
            models = Mock()
            model = Mock()
            model.transcribe.return_value = (iter([segment([word('Здесь', 4.2, 4.5), word('сладко.', 4.5, 5.0)], 'ru', probability)]), SimpleNamespace())
            models.create_whisper.return_value = model
            models.active = model
            with tempfile.TemporaryDirectory() as folder:
                audio = Path(folder) / 'whole.wav'
                wav(audio, 30.)
                region = {'start': 10., 'end': 12., 'language': 'en', 'reader': dict(GENERALIST), **({'allowed_languages': allowed} if allowed else {})}
                with patch.object(worker, 'require_active_model'), patch.object(generalist_reader, 'capture_segment_languages', side_effect=lambda m: nullcontext()), patch.object(generalist_reader, 'CONTEXT_SECONDS', 4.):
                    return generalist_reader.read(worker, {'id': -1}, Path('m'), models, 'cpu', region, Path(folder) / 'c.wav', audio)['items']
        self.assertEqual(read(.5, ['en', 'fr']), [])
        self.assertEqual(read(None, ['en', 'fr']), [])
        self.assertEqual(len(read(.9, ['en', 'fr'])), 2)
        self.assertEqual(len(read(.5, ['en', 'ru'])), 2)
        self.assertEqual(len(read(.5, None)), 2)

    def test_tokens_of_one_written_word_are_joined_like_whisper_writes_them(self):
        def raw(text, a, b):
            return SimpleNamespace(word=text, start=a, end=b, probability=.9)
        words = [raw(' C', 4.2, 4.3), raw("'est", 4.3, 4.5), raw(' pas', 4.5, 4.7), raw(' si', 4.7, 4.8), raw(' haut.', 4.8, 5.2), raw(' Est', 5.3, 5.4), raw('-ce', 5.4, 5.5), raw(' que', 5.5, 5.7)]
        result, _, _ = self.read([segment(words, 'fr')], language='fr')
        self.assertEqual([i['text'] for i in result['items']], ["C'est", 'pas', 'si', 'haut.', 'Est-ce', 'que'])
        self.assertEqual(result['text'], "C'est pas si haut. Est-ce que")
        self.assertAlmostEqual(result['items'][0]['start'], .2, places=3)
        self.assertAlmostEqual(result['items'][0]['end'], .5, places=3)

    def test_a_continuation_outside_the_clip_is_not_attached_to_a_word_inside_it(self):
        def raw(text, a, b):
            return SimpleNamespace(word=text, start=a, end=b, probability=.9)
        words = [raw(' Hej', 3.0, 3.4), raw('da', 3.4, 3.6), raw(' pa', 4.2, 4.5), raw(' dig.', 4.5, 5.0)]
        result, _, _ = self.read([segment(words, 'fr')], language='fr')
        self.assertEqual([i['text'] for i in result['items']], ['pa', 'dig.'])

    def test_a_cancelled_job_is_not_swallowed(self):
        models = Mock()
        models.create_whisper.side_effect = worker.JobCancelled('Pausad.')
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / 'whole.wav'
            wav(audio, 30.)
            with patch.object(worker, 'require_active_model'), self.assertRaises(worker.JobCancelled):
                generalist_reader.read(worker, {'id': -1}, Path('m'), models, 'cpu', {'start': 10., 'end': 12., 'language': 'en', 'reader': dict(GENERALIST)}, Path(folder) / 'c.wav', audio)


class WorkerTests(TestCase):
    def test_a_generalist_region_is_dispatched_to_the_generalist_reader(self):
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / 'whole.wav'
            wav(audio, 30.)
            region = {'start': 10., 'end': 12., 'language': 'en', 'reader': dict(GENERALIST), 'generalist': True}
            with patch.object(worker, 'require_standard_device'), patch.object(worker, 'require_active_model'), \
                    patch.object(generalist_reader, 'read', return_value={'text': '', 'items': []}) as read:
                result = worker.read_language_region({}, Path('media'), Mock(), 'cpu', region, Path(folder) / 'clip.wav', pcm_source=audio)
            self.assertEqual(result, {'text': '', 'items': []})
            self.assertEqual(read.call_args.args[6], Path(folder) / 'clip.wav')

    def test_rows_read_by_the_generalist_are_listed_as_uncertain_language(self):
        rows = [{'id': 1, 'start': 5., 'end': 6., 'source': 'Hello.', 'sv': 'Hej.', 'source_reader': 'parakeet-en-v2'},
                {'id': 2, 'start': 10., 'end': 11., 'source': 'Oui.', 'sv': 'Ja.', 'source_reader': GENERALIST['id']},
                {'id': 3, 'start': 20.1, 'end': 20.6, 'source': 'Yeah.', 'sv': 'Ja.'}]
        job = {'language_routing': {'units': [{'start': 20., 'end': 21., 'status': 'generalist'}, {'start': 5., 'end': 6., 'status': 'candidate'}]}}
        listed = worker.generalist_doubtful_rows(job, rows, {2})
        self.assertEqual([r['id'] for r in listed], [3])
        self.assertIn('Whisper large-v3', listed[0]['reason'])
        self.assertEqual(worker.generalist_doubtful_rows(job, rows, set())[0]['id'], 2)
        self.assertEqual(worker.generalist_doubtful_rows({}, rows, set())[0]['id'], 2)


if __name__ == '__main__':
    unittest.main()
