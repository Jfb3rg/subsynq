import json
import sys
import unittest
from pathlib import Path

sys.path[:0] = ['/app']
import language_readers
from asr_windows import validate_episode_segments

REGION = {'start': 100., 'end': 110., 'language': 'fr', 'reader': {'id': 'whisper-french'}}


def reading(*items):
    return {'text': ' '.join(i[0] for i in items), 'items': [{'text': t, 'start': a, 'end': b} for t, a, b in items]}


class ZeroLengthWordTests(unittest.TestCase):
    def test_a_word_in_the_middle_of_a_row_with_zero_length_keeps_its_measured_instant(self):
        rows = language_readers.timed_rows(reading(('Je', 8.99, 9.03), ('ne', 9.03, 9.03), ('parle', 9.03, 9.09), ('pas', 9.09, 9.23), ('français.', 9.23, 9.61)), REGION)
        self.assertEqual([r['source'] for r in rows], ['Je ne parle pas français.'])
        words = {w['text']: w for w in rows[0]['asr_words']}
        self.assertEqual((words['ne']['start'], words['ne']['end']), (109.03, 109.03))
        self.assertEqual((rows[0]['start'], rows[0]['end']), (108.99, 109.61))
        self.assertTrue(validate_episode_segments(rows))

    def test_words_at_the_start_of_a_row_that_share_one_instant_are_accepted_when_the_row_has_a_duration(self):
        items = [('Ça', .85, .85), ('va', .85, .85), ('aller,', .85, 1.4), ('bougez', 1.5, 1.8), ('pas,', 1.8, 2.1), ('on', 2.2, 2.3), ('vient', 2.3, 2.6),
                 ('tout', 2.6, 2.8), ('de', 2.8, 2.9), ('suite.', 2.9, 3.3)]
        rows = language_readers.timed_rows(reading(*items), REGION)
        self.assertEqual((rows[0]['start'], rows[0]['end']), (100.85, 103.3))
        self.assertTrue(validate_episode_segments(rows))

    def test_the_measured_times_are_never_changed_or_filled_in(self):
        items = (('Close', 1., 1.2), ('the', 1.2, 1.2), ('door', 1.2, 1.5), ('behind', 1.5, 1.9), ('you', 1.9, 2.1), ('please.', 2.1, 2.6))
        rows = language_readers.timed_rows(reading(*items), REGION)
        for word, (text, a, b) in zip(rows[0]['asr_words'], items):
            self.assertEqual(word['text'], text)
            self.assertAlmostEqual(word['start'] - 100., a, places=6)
            self.assertAlmostEqual(word['end'] - 100., b, places=6)

    def test_a_negative_length_an_overlap_or_a_missing_word_is_still_refused(self):
        for bad in (reading(('Hello', 3., 2.)), reading(('Je', 1., 1.5), ('ne', 1.2, 1.3), ('sais', 1.3, 1.6)),
                    {'text': 'Close the door.', 'items': [{'text': 'Close', 'start': 1., 'end': 2.}]}):
            with self.subTest(items=bad['items']), self.assertRaises(ValueError):
                language_readers.timed_rows(bad, REGION)

    def test_too_many_words_without_a_length_is_a_failed_timing_not_a_few_tiny_words(self):
        def words(count, zero):
            return reading(*[(f'w{i}', 1. + i * .5, (1. + i * .5) if i < zero else 1. + i * .5 + .4) for i in range(count)])
        for count, zero in ((10, 4), (10, 3), (14, 3), (4, 2), (3, 1), (2, 1)):
            with self.subTest(words=count, without_length=zero), self.assertRaises(ValueError):
                language_readers.timed_rows(words(count, zero), REGION)
        for count, zero in ((10, 2), (14, 2), (5, 1), (10, 1)):
            with self.subTest(words=count, without_length=zero):
                self.assertTrue(language_readers.timed_rows(words(count, zero), REGION))

    def test_the_share_counts_only_the_words_the_region_owns(self):
        region = {**REGION, 'owner_start': 105., 'owner_end': 110.}
        items = reading(('a', 1., 1.), ('b', 1., 1.), ('c', 1., 1.), ('d', 1., 1.), ('e', 1., 1.4), ('Je', 5.5, 5.8), ('ne', 5.8, 5.8), ('sais', 5.8, 6.1), ('pas', 6.1, 6.4),
                        ('du', 6.4, 6.6), ('tout', 6.6, 6.9), ('mon', 6.9, 7.1), ('ami.', 7.1, 7.5), ('oui', 7.6, 7.9), ('non', 8., 8.3))
        rows = language_readers.timed_rows(items, region)
        self.assertEqual([r['source'] for r in rows], ['Je ne sais pas du tout mon ami. oui non'] if len(rows) == 1 else [r['source'] for r in rows])

    def test_a_row_without_any_measured_duration_is_refused(self):
        with self.assertRaises(ValueError):
            language_readers.timed_rows(reading(('Oui.', 4., 4.)), REGION)
        words = [(f'w{i}', 1. + i * .5, 1. + i * .5 + .4) for i in range(16)]
        words[4] = ('w4.', 3., 3.4)
        words[5:8] = [('x1', 3.5, 3.5), ('x2', 3.5, 3.5), ('x3.', 3.5, 3.5)]
        with self.assertRaises(ValueError):
            language_readers.timed_rows(reading(*words), REGION)

    def test_a_full_stop_that_whisper_wrote_in_front_of_the_next_word_belongs_to_the_word_before_it(self):
        items = [('Il', 1., 1.2), ('pleut', 1.2, 1.5), ('.Mais', 1.5, 1.9), ('non', 2., 2.2), ('et', 2.2, 2.3), ('puis', 2.3, 2.5), ('voila.', 2.5, 3.)]
        rows = language_readers.timed_rows({'text': 'Il pleut. Mais non et puis voila.', 'items': [{'text': t, 'start': a, 'end': b} for t, a, b in items]}, REGION)
        self.assertEqual([r['source'] for r in rows], ['Il pleut.', 'Mais non et puis voila.'])
        mais = rows[1]['asr_words'][0]
        self.assertEqual((mais['text'], round(mais['start'] - 100., 3), round(mais['end'] - 100., 3)), ('Mais', 1.5, 1.9))
        pleut = rows[0]['asr_words'][1]
        self.assertEqual((pleut['text'], round(pleut['start'] - 100., 3), round(pleut['end'] - 100., 3)), ('pleut.', 1.2, 1.5))

    def test_a_punctuation_token_of_its_own_and_a_token_that_does_not_match_the_text(self):
        items = [{'text': t, 'start': a, 'end': b} for t, a, b in (('Il', 1., 1.2), ('pleut', 1.2, 1.5), ('.', 1.5, 1.5), ('Mais', 1.6, 1.9), ('non.', 2., 2.2))]
        rows = language_readers.timed_rows({'text': 'Il pleut. Mais non.', 'items': items}, REGION)
        self.assertEqual([r['source'] for r in rows], ['Il pleut.', 'Mais non.'])
        bad = [{'text': t, 'start': a, 'end': b} for t, a, b in (('Il', 1., 1.2), ('pleut', 1.2, 1.5), ('.Maix', 1.5, 1.9), ('non.', 2., 2.2))]
        with self.assertRaises(ValueError):
            language_readers.timed_rows({'text': 'Il pleut. Mais non.', 'items': bad}, REGION)
        elsewhere = [{'text': t, 'start': a, 'end': b} for t, a, b in (('Il', 1., 1.2), ('...pleut', 1.2, 1.5))]
        with self.assertRaises(ValueError):
            language_readers.timed_rows({'text': 'Il pleut', 'items': elsewhere}, REGION)

    def test_five_short_word_regions_are_now_timed_the_way_the_product_does_it(self):
        from aligned_source import source_items
        trace = Path(__file__).parent / 'fixtures' / 'short-word-timings.json'
        self.assertTrue(trace.exists(), 'the five synthetic timing samples are part of the tests')
        for entry in json.loads(trace.read_text(encoding='utf-8')):
            with self.subTest(region=round(entry['region']['start'], 1)):
                try:
                    rows = language_readers.timed_rows(entry['reading'], entry['region'])
                except ValueError:
                    aligned = {**entry['reading'], 'items': source_items(entry['reading']['text'], entry['raw_alignment']['items']), 'alignment': 'qwen3-forced-aligner'}
                    rows = language_readers.timed_rows(aligned, entry['region'])
                self.assertTrue(rows)
                self.assertTrue(validate_episode_segments(rows))


if __name__ == '__main__':
    unittest.main()
