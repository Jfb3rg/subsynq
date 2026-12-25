import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import unread_speech
import worker as real_worker
from language_readers import GENERALIST, READERS
from language_regions import fitting_rows, unread_speech_regions


def unit(start, end, language='fr', status='candidate'):
    return {'start': start, 'end': end, 'language': language, 'status': status, 'basis': 'independent_language_agreement'}


def row(start, end, text='Hello.'):
    return {'start': start, 'end': end, 'source': text}


class RegionTests(unittest.TestCase):
    ROWS = [row(748.4, 749.7), row(828.4, 828.8), row(830.2, 830.4), row(832.0, 833.4), row(839.5, 842.0), row(904.3, 906.7)]
    UNITS = [unit(750.0, 751.1, 'en'), unit(826.2, 827.3), unit(837.0, 838.1), unit(904.8, 908.3, 'en'), unit(909.6, 911.6, 'en')]

    def test_the_two_places_the_user_found_are_read_again(self):
        regions = unread_speech_regions(self.UNITS, self.ROWS, 3566.)
        self.assertIn((826.2, 827.3), [(r['owner_start'], r['owner_end']) for r in regions])
        self.assertIn((837.0, 838.1), [(r['owner_start'], r['owner_end']) for r in regions])

    def test_a_stretch_that_has_its_row_is_left_alone(self):
        regions = unread_speech_regions(self.UNITS, self.ROWS, 3566.)
        self.assertNotIn(904.8, [round(r['start'], 1) for r in regions])

    def test_only_stretches_judged_to_be_speech_are_read(self):
        units = [unit(10., 12., status='no_identified_speech'), unit(20., 22., status='unresolved'), unit(30., 32., status='generalist'), unit(40., 40.2)]
        regions = unread_speech_regions(units, [], 100.)
        self.assertEqual([(r['start'], r['end']) for r in regions], [(30.0, 32.0)])

    def test_neighbours_with_nothing_between_them_are_read_as_one(self):
        regions = unread_speech_regions([unit(907.2, 908.0, 'en'), unit(908.3, 910.0, 'en'), unit(930., 932., 'en')], [], 1000.)
        self.assertEqual([(r['owner_start'], r['owner_end']) for r in regions], [(907.2, 910.0), (930.0, 932.0)])

    def test_english_returns_to_parakeet_without_crossing_french(self):
        units = [unit(9., 9.9), unit(10., 11., 'en'), unit(11.1, 11.3), unit(11.4, 12.4, 'en')]
        first, english, last = unread_speech_regions(units, [], 20.)
        self.assertEqual(first['reader'], READERS['fr'])
        self.assertEqual(english['reader'], READERS['en'])
        self.assertEqual((english['start'], english['end']), (9.9, 11.1))
        self.assertEqual((english['owner_start'], english['owner_end']), (10., 11.))
        self.assertNotIn('long_context', english)
        self.assertEqual((last['reader'], last['start']), (READERS['en'], 11.3))

    def test_long_english_window_shifts_toward_available_context(self):
        units = [unit(8., 10.), unit(11., 12., 'en'), unit(20., 21., status='unresolved')]
        english = [r for r in unread_speech_regions(units, [], 25.) if r['language'] == 'en'][0]
        self.assertEqual(english['long_context'], [10., 19.])
        self.assertEqual((english['owner_start'], english['owner_end']), (11., 12.))

    def test_primary_english_regions_stop_on_both_sides_of_an_unconfirmed_gap(self):
        from language_regions import regions
        units = [unit(8., 10., 'en'), unit(10., 11., None, 'unconfirmed_gap'), unit(11.25, 12., 'en')]
        left, right = regions(units, 20.)
        self.assertEqual((left['end'], left['owner_end']), (10., 10.))
        self.assertEqual((right['start'], right['owner_start']), (11., 11.))

    def test_the_region_is_a_generalist_region_in_the_shape_the_readers_expect(self):
        region = unread_speech_regions([unit(826.2, 827.3, status='generalist'), unit(10., 12., 'en'),
                                        unit(30., 32., 'fr')], [row(10., 12.), row(30., 32.)], 3566.)[0]
        self.assertEqual(region['reader']['id'], GENERALIST['id'])
        self.assertTrue(region['generalist'])
        self.assertEqual(region['language'], 'fr')
        self.assertEqual(region['allowed_languages'], ['en', 'fr'])
        self.assertEqual((region['owner_start'], region['owner_end']), (region['start'], region['end']))
        self.assertTrue(region['allow_empty_specialist'])
        self.assertFalse(region['align_language'])
        self.assertEqual(region['status'], 'candidate')
        self.assertEqual(region['start'] * 16000, round(region['start'] * 16000))

    def test_an_episode_without_such_stretches_asks_for_nothing(self):
        self.assertEqual(unread_speech_regions([unit(10., 12.)], [row(10., 12.)], 100.), [])
        self.assertEqual(unread_speech_regions([], [], 100.), [])

    def test_every_registered_language_uses_its_specialist_on_retry(self):
        units = [unit(i*2, i*2+1.9, code) for i,code in enumerate(READERS)]
        retries = unread_speech_regions(units, [], 40.)
        self.assertEqual([r['reader'] for r in retries], list(READERS.values()))
        self.assertTrue(all(left['end'] <= right['owner_start'] and right['start'] >= left['owner_end']
                            for left,right in zip(retries, retries[1:])))

    def test_a_long_run_of_them_is_capped(self):
        units = [unit(i * 10., i * 10. + 2.) for i in range(400)]
        self.assertLessEqual(len(unread_speech_regions(units, [], 5000.)), 150)


class StockPhraseTests(unittest.TestCase):
    def test_the_rest_of_a_french_subtitle_credit_is_no_reading(self):
        from language_evidence import usable
        for text in ('Société Radio', 'Société Radio-Canada', 'société radio canada', 'Sous-titrage Société Radio-Canada'):
            with self.subTest(text=text):
                self.assertFalse(usable(text, 2))

    def test_ordinary_speech_with_those_words_in_it_stays_a_reading_only_when_it_is_not_the_credit(self):
        from language_evidence import usable
        self.assertTrue(usable('Radio, on va rentrer.', 2))
        self.assertTrue(usable('La société est fermée.', 2))


class FitTests(unittest.TestCase):
    def test_rows_that_fit_between_the_others_are_kept(self):
        kept, dropped = fitting_rows([row(826.3, 827.1)], [row(824., 826.2), row(828.4, 828.8)])
        self.assertEqual((len(kept), len(dropped)), (1, 0))

    def test_a_row_that_runs_into_another_is_dropped_never_squeezed(self):
        kept, dropped = fitting_rows([row(826.3, 828.6)], [row(828.4, 828.8)])
        self.assertEqual((len(kept), len(dropped)), (0, 1))

    def test_new_rows_do_not_overlap_each_other_either(self):
        kept, dropped = fitting_rows([row(10., 12.), row(11.5, 13.)], [])
        self.assertEqual([r['start'] for r in kept], [10.])
        self.assertEqual(len(dropped), 1)


class ReadTests(unittest.TestCase):
    def run_read(self, reading, rows_, *, units=None, decoded=None, error=None):
        worker = Mock()
        worker.SourceQualityError = type('SourceQualityError', (Exception,), {})
        worker.read_language_region.return_value = reading
        models = Mock()
        plan = {'readings': []}
        job = {'id': -1}
        units = units if units is not None else [unit(826.2, 827.3)]
        timed = Mock(return_value=decoded if decoded is not None else [])
        if error:
            timed.side_effect = error
        with tempfile.TemporaryDirectory() as folder, patch.object(unread_speech, 'timed_rows', timed), \
                patch.object(unread_speech, 'align_result', side_effect=lambda *args: args[-1]):
            summary = unread_speech.read_unread_speech(worker, job, Path('m.mkv'), models, 'cpu', Path('whole.wav'), units, rows_, plan, folder, 3566.)
        return summary, worker, models, plan

    def test_what_the_generalist_reads_is_added_in_time_order(self):
        rows_ = [row(828.4, 828.8, 'Qu est-ce.'), row(800., 801.)]
        new = {'start': 826.3, 'end': 827.1, 'source': 'Bonjour.', 'source_reader': GENERALIST['id'], 'source_language': 'fr', 'asr_words': []}
        summary, worker, _, plan = self.run_read({'text': 'Bonjour.', 'items': [{}]}, rows_, decoded=[new],
                                                 units=[unit(826.2, 827.3, status='generalist')])
        self.assertIn('Bonjour.', [r['source'] for r in rows_])
        self.assertEqual([r['start'] for r in rows_], sorted(r['start'] for r in rows_))
        self.assertEqual((summary['regions'], summary['rows']), (1, 1))
        self.assertEqual(plan['second_reading'], summary)
        self.assertTrue(plan['readings'][0]['second_reading'])
        self.assertIsInstance(worker.read_language_region.call_args.kwargs['pcm_source'], Path)

    def test_an_empty_reading_adds_nothing_and_stops_nothing(self):
        rows_ = []
        summary, _, _, _ = self.run_read({'text': '', 'items': []}, rows_, decoded=[])
        # E4/A12: the short read and the one longer attempt (now the same for every specialist language) were both empty.
        self.assertEqual((summary['rows'], summary['empty'], summary['long_retries']), (0, 2, 1))
        self.assertEqual(rows_, [])

    def test_empty_french_retry_is_reported_as_french_without_generalist(self):
        summary, worker, _, _ = self.run_read({'text': '', 'items': []}, [])
        self.assertEqual(worker.read_language_region.call_args.args[4]['reader'], READERS['fr'])
        self.assertEqual(summary['english_unread'], [])
        self.assertEqual([clip['language'] for clip in summary['specialist_unread']], ['fr'])

    def test_unread_english_is_reported_without_whisper(self):
        english = [unit(10., 11., 'en')]
        summary, worker, _, _ = self.run_read({'text': '', 'items': []}, [], units=english)
        self.assertEqual([call.args[4]['reader'] for call in worker.read_language_region.call_args_list], [READERS['en']]*2)
        self.assertEqual(summary['long_retries'], 1)
        self.assertEqual(summary['english_unread'], [{'start': 10., 'end': 11., 'kind': 'english_unread'}])

    def test_longer_retry_discards_context_words_and_preserves_a_successful_short_read(self):
        worker = Mock()
        worker.SourceQualityError = type('SourceQualityError', (Exception,), {})
        empty = {'text': '', 'items': []}
        recovered = {'text': 'Earlier. Inside. Later.', 'items': [
            {'text': 'Earlier.', 'start': 1., 'end': 1.4},
            {'text': 'Inside.', 'start': 3., 'end': 3.4},
            {'text': 'Later.', 'start': 6., 'end': 6.4}]}
        short = {'text': 'Good.', 'items': [{'text': 'Good.', 'start': .7, 'end': 1.1}]}
        worker.read_language_region.side_effect = [empty, recovered, short]
        rows = []
        with tempfile.TemporaryDirectory() as folder:
            summary = unread_speech.read_unread_speech(
                worker, {'id': 1}, Path('m'), Mock(), 'cpu', Path('w'),
                [unit(10., 11., 'en'), unit(30., 31., 'en')], rows, {'readings': []}, folder, 60.)
        self.assertEqual([r['source'] for r in rows], ['Inside.', 'Good.'])
        self.assertEqual((summary['long_retries'], summary['long_recovered'], summary['english_unread']), (1, 1, []))

    def test_fragment_retries_and_only_a_measured_continuation_can_replace_it(self):
        good = [('You\'ll', 3., 3.2), ('be', 3.2, 3.3), ('all', 3.3, 3.4), ('right.', 3.4, 3.6)]
        different = [('Beneath', 3., 3.2), ('your', 3.2, 3.3), ('feet.', 3.3, 3.6)]
        for longer, expected in ((good, "You'll be all right."), (different, "you'll")):
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as folder:
                worker = Mock()
                worker.SourceQualityError = real_worker.SourceQualityError
                worker.read_language_region.side_effect = [
                    {'text': "you'll", 'items': [{'text': "you'll", 'start': .83, 'end': 1.03}]},
                    {'text': ' '.join(text for text, _, _ in longer),
                     'items': [{'text': text, 'start': a, 'end': b} for text, a, b in longer]}]
                rows = []
                summary = unread_speech.read_unread_speech(
                    worker, {'id': 1}, Path('m'), Mock(), 'cpu', Path('w'),
                    [unit(10., 11., 'en')], rows, {'readings': []}, folder, 60.)
                self.assertEqual([r['source'] for r in rows], [expected])
                self.assertEqual(summary['long_retries'], 1)
                self.assertEqual(summary['long_recovered'], int(longer is good))
                with patch.object(real_worker, 'STANDARD_PIPELINE', True):
                    report = real_worker.collect_doubtful_rows({}, [{**rows[0], 'id': 0}])
                self.assertEqual([r['source_cut_off'] for r in report], [True] if longer is different else [])

    def test_a_reading_the_timing_rejects_is_noted_and_the_job_goes_on(self):
        rows_ = []
        summary, _, models, plan = self.run_read({'text': 'x', 'items': [{}]}, rows_, error=ValueError('ogiltiga ordtider'))
        self.assertEqual((summary['rows'], summary['rejected']), (0, 2))       # E4/A12: short read and the common longer attempt
        self.assertEqual(plan['readings'][0]['status'], 'rejected')
        models.release_whisper.assert_called()

    def test_a_row_that_overlaps_an_existing_one_is_not_added(self):
        rows_ = [row(824., 825.9)]
        new = {'start': 825.5, 'end': 827.0, 'source': 'Bonjour.', 'asr_words': []}
        summary, _, _, _ = self.run_read({'text': 'Bonjour.', 'items': [{}]}, rows_, decoded=[new])
        self.assertEqual((len(rows_), summary['rows'], summary['dropped_overlapping']), (1, 0, 2))    # both attempts dropped, never squeezed

    def test_a_cancelled_job_is_never_swallowed(self):
        worker = Mock()
        worker.check_cancelled.side_effect = KeyboardInterrupt
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(KeyboardInterrupt):
            unread_speech.read_unread_speech(worker, {'id': 1}, Path('m'), Mock(), 'cpu', Path('w'), [unit(826.2, 827.3)], [], {'readings': []}, folder, 3566.)

    def test_nothing_unread_means_no_reading_at_all(self):
        worker = Mock()
        summary = unread_speech.read_unread_speech(worker, {'id': 1}, Path('m'), Mock(), 'cpu', Path('w'), [unit(1., 2.)], [row(1., 2.)], {'readings': []}, '/tmp', 100.)
        worker.read_language_region.assert_not_called()
        self.assertEqual(summary['regions'], 0)


if __name__ == '__main__':
    unittest.main()
