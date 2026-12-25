import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import e0_harness as e0  # noqa: E402


class UniqueTimeTests(unittest.TestCase):
    def test_overlapping_margins_are_counted_once(self):
        # Review 4.3: two rows with overlapping margins summed to 2.55 s although only 2.30 s was unique.
        rows = [(10.0, 11.40), (11.15, 12.30)]
        self.assertAlmostEqual(e0.summed_seconds(rows), 2.55)
        self.assertAlmostEqual(e0.unique_seconds(rows), 2.30)
        self.assertLess(e0.unique_seconds(rows), 2.50)  # a 2.50 s limit must see the unique time

    def test_disjoint_rows_are_unchanged_negative_control(self):
        rows = [(0.0, 1.0), (2.0, 3.5)]
        self.assertEqual(e0.unique_seconds(rows), e0.summed_seconds(rows))

    def test_subtract_and_intersect(self):
        self.assertEqual(e0.subtract([(0, 10)], [(2, 3), (5, 7)]), [(0, 2), (3, 5), (7, 10)])
        self.assertEqual(e0.intersect([(0, 4), (6, 9)], [(3, 7)]), [(3, 4), (6, 7)])


class CoverageTests(unittest.TestCase):
    speech = [(1, 3), (40, 45), (80, 85)]

    def test_coverage_is_reported_for_start_middle_and_end(self):
        cues = [(1, 3, 'a'), (40, 45, 'b')]
        parts = e0.coverage_by_part(self.speech, cues, 90)
        self.assertEqual(parts['start']['coverage'], 1.0)
        self.assertEqual(parts['middle']['coverage'], 1.0)
        self.assertEqual(parts['end']['coverage'], 0.0)  # negative control: missing ending is visible

    def test_part_without_speech_is_none_not_zero(self):
        parts = e0.coverage_by_part([(1, 2)], [(1, 2, 'a')], 90)
        self.assertIsNone(parts['middle']['coverage'])

    def test_short_unanswered_interval_is_kept(self):

        gaps = e0.unanswered_speech([(0, 2), (2.0, 2.45), (2.45, 4)], [(0, 2, 'a'), (2.45, 4, 'b')])
        self.assertEqual(gaps, [(2.0, 2.45)])

    def test_timed_explanation_answers_speech(self):
        gaps = e0.unanswered_speech([(0, 2), (5, 6)], [(0, 2, 'a')], [{'start': 5, 'end': 6, 'reason': 'music'}])
        self.assertEqual(gaps, [])


class SrtReadingTests(unittest.TestCase):
    def test_own_parser_round_trips(self):
        text = '1\n00:00:01,000 --> 00:00:02,500\nHej\n\n2\n00:01:00,000 --> 00:01:13,000\nEn mycket lång rad\nmed två rader\n'
        cues = e0.parse_srt(text)
        self.assertEqual(cues[0], (1.0, 2.5, 'Hej'))
        self.assertEqual(cues[1][2], 'En mycket lång rad\nmed två rader')

    def test_reading_flags(self):
        cues = [(0, 1, 'Hej'), (1, 14, 'Japansk mening som varar för länge'), (14, 14, 'Noll'),
                (15, 16, 'x' * 40), (15.5, 17, 'överlapp')]
        metrics = e0.reading_metrics(cues)
        reasons = {flag['index']: flag['reasons'] for flag in metrics['flags']}
        self.assertNotIn(1, reasons)  # negative control: a normal cue is not flagged
        self.assertIn('over_max_duration', reasons[2])
        self.assertIn('no_measurable_duration', reasons[3])
        self.assertIn('over_max_cps', reasons[4])
        self.assertIn('overlaps_previous', reasons[5])


class MeaningTests(unittest.TestCase):
    def test_lost_negation_is_detected(self):
        # Sammanställningen: "Det gör jag inte." became "Det gör jag" in Swedish SRT.
        check = e0.meaning_check('Det gör jag inte.', 'Det gör jag.', 'sv')
        self.assertFalse(check['ok'])
        self.assertIn('polarity_changed', check['problems'])

    def test_vote_that_removes_negation_is_detected(self):
        self.assertFalse(e0.meaning_check('Jag vill inte resa', 'Jag vill gärna resa', 'sv')['ok'])

    def test_sign_percent_and_number_changes_are_detected(self):
        self.assertIn('numbers_changed', e0.meaning_check('Det var −15 grader', 'Det var 15 grader', 'sv')['problems'])
        self.assertIn('numbers_changed', e0.meaning_check('50 % kvar', '50 kvar', 'sv')['problems'])
        self.assertIn('numbers_changed', e0.meaning_check('Fünfzehn: 15', 'Fünfzehn: 50', 'de')['problems'])

    def test_genuine_repetition_and_translation_are_kept(self):
        self.assertTrue(e0.meaning_check('Nej, nej.', 'Nej, nej.', 'sv')['ok'])
        self.assertTrue(e0.meaning_check("I don't agree, 50 %.", 'Jag håller inte med, 50 %.', 'en', 'sv')['ok'])
        self.assertTrue(e0.meaning_check('-15 degrees', '−15 grader', 'en', 'sv')['ok'])

    def test_seam_duplicates(self):
        words = [('inte', 9.8, 9.95), ('inte', 10.0, 10.2), ('så', 10.3, 10.4)]
        self.assertEqual(e0.seam_duplicates(words, 10.0), {'inte': 2})
        self.assertEqual(e0.seam_duplicates(words[1:], 10.0), {})  # negative control


class AccountingTests(unittest.TestCase):
    def test_balanced_accounting(self):
        records = [{'id': 1, 'outcome': 'recovered'}, {'id': 2, 'outcome': 'tried'},
                   {'id': 3, 'outcome': 'skipped', 'reason': 'budget'}]
        result = e0.accounting(records)
        self.assertEqual((result['possible'], result['tried'], result['recovered'], result['skipped']), (3, 2, 1, 1))
        self.assertTrue(result['balanced'])
        self.assertEqual(result['unexplained_skips'], [])

    def test_skip_without_reason_and_unknown_outcome_are_reported(self):
        result = e0.accounting([{'id': 'a', 'outcome': 'skipped'}, {'id': 'b', 'outcome': 'lost'}])
        self.assertEqual(result['unexplained_skips'], ['a'])
        self.assertEqual(result['unknown_outcomes'], ['b'])
        self.assertFalse(result['balanced'])


class FixtureTraceTests(unittest.TestCase):
    def test_fixture_digest_is_stable_and_sensitive(self):
        first = e0.fixture_digest()
        self.assertEqual(first, e0.fixture_digest())
        original = e0.SYNTHETIC_ROWS
        try:
            e0.SYNTHETIC_ROWS = original[:-1]
            self.assertNotEqual(first, e0.fixture_digest())
        finally:
            e0.SYNTHETIC_ROWS = original

    def test_synthetic_fixture_contains_no_media_paths(self):
        text = repr((e0.SYNTHETIC_ROWS, e0.SYNTHETIC_SPEECH))
        for marker in ('/media', '/mnt', '.mkv', '.mp4', 'job-', '/config'):
            self.assertNotIn(marker, text)


if __name__ == '__main__':
    unittest.main()
