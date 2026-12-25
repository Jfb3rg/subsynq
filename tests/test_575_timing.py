import math
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import reader_timing as timing
from asr_windows import validate_episode_segments
from language_readers import TimingUnitError, timed_rows, unit_issue


def row(words, reader='r-de', language='de', source=0):
    asr = [dict(text=t, start=a, end=b) for t, a, b in words]
    return dict(start=asr[0]['start'], end=asr[-1]['end'], text=' '.join(t for t, _, _ in words),
                asr_words=asr, source=source, source_reader=reader, source_language=language)


def sequence(lengths_ms, start=0.):
    rows, at = [], start
    for i, ms in enumerate(lengths_ms):
        rows.append(row([(f'w{i}', at, at + ms / 1000)], source=i))
        at += ms / 1000
    return rows, at


REGION = dict(start=0., end=20., language='de', reader=dict(id='r-de'))
SPANS = [dict(start=9.5, end=15.)]


def positive_rows(nein_end=11.10):
    return [row([('Hallo', 10.0, 10.5), ('welt', 10.5, 11.0)], source=0),
            row([('Ja!', 11.0, 11.02)], source=1),
            row([('Nein!', 11.02, nein_end)], source=2),
            row([('Gut', 13.5, 14.0), ('so.', 14.0, 14.5)], source=3)]


def measured(nein_end=11.60, local=10.5, words=('welt', 'Ja!', 'Nein!', 'Gut')):
    times = [(10.5, 11.0), (11.0, 11.30), (11.30, nein_end), (13.5, 14.0)]
    return [dict(text=t, start=a - local, end=b - local) for t, (a, b) in zip(words, times)]


class Detection(unittest.TestCase):
    def test_nine_displays_then_six_words_caught_locally(self):
        rows, at = sequence([600, 460, 320, 240, 420, 280, 180, 20, 80], 10.)
        self.assertEqual(sum(timing._length(r) for r in rows), 2600)
        six = [('a', at, at + .05), ('b', at + .05, at + .05), ('c', at + .05, at + .05),
               ('d', at + .05, at + .1), ('e', at + .1, at + .1), ('f', at + .1, at + .1)]
        rows.append(row(six, source=9))
        t = at + 1.5
        while sum(len(r['asr_words']) for r in rows) < 51:
            rows.append(row([('lang', t, t + .4), ('genug', t + .4, t + .8)], source=len(rows)))
            t += 1.4
        rows.append(row([('slut', t, t + .5)], source=len(rows)))
        units = timing.spoken_units(rows)
        self.assertEqual(len(units), 52)
        self.assertTrue(validate_episode_segments(rows))          # the whole-region check passes ...
        groups = timing.local_groups(rows)                          # ... the local check does not
        self.assertEqual(len(groups), 1)
        g = groups[0]
        self.assertEqual((g['first'], g['last']), (6, 9))
        self.assertEqual(g['signals'], ['adjacent_zero', 'blocked_short', 'dense_run', 'zero_share'])
        self.assertEqual(g['context'], (5, 10))
        zero = [u for u in units if g['first'] <= u['row'] <= g['last'] and timing._ms(u['end']) <= timing._ms(u['start'])]
        self.assertEqual(len(zero), 4)
        self.assertEqual(g['shortest_ms'], 20)

    def test_fast_correct_dialogue_and_calibrated_meters_are_not_flagged(self):
        fast = [row([(f'x{i}', 1 + i * .2, 1 + i * .2 + .18) for i in range(10)])]   # five words per second
        self.assertEqual(timing.local_groups(fast), [])
        chars = [row([(c, 1 + i * .06, 1 + i * .06 + .05) for i, c in enumerate('你好我是')])]
        self.assertEqual(timing.local_groups(chars, 'character'), [])
        self.assertEqual([g['signals'] for g in timing.local_groups(chars, 'word')], [['dense_run']])
        self.assertEqual(timing.granularity({'text': '你好我是'}), 'character')
        self.assertIsNone(timing.granularity({'granularity': 'unknown'}))
        dense = [row([('a', 1, 1.05), ('b', 1.05, 1.1), ('c', 1.1, 1.15)])]
        self.assertEqual(timing.local_groups(dense, None), [])     # unknown granularity: row/display checks only

    def test_punctuation_fillers_and_subtokens_are_not_units(self):
        r = row([('a', 1, 1.0), ('—', 1.0, 1.0), ('b', 1.0, 1.0)])
        r['asr_words'][2]['subtoken'] = True
        self.assertEqual(len(timing.spoken_units([r])), 1)
        self.assertEqual(timing.local_groups([r]), [])

    def test_order_index_kept_with_equal_times_and_across_row_breaks(self):
        rows = [row([('a', 1, 1.06)], source=0), row([('b', 1.06, 1.12), ('c', 1.12, 1.18)], source=1),
                row([('d', 3, 4)], source=2)]
        self.assertEqual([(u['row'], u['order']) for u in timing.spoken_units(rows)], [(0, 0), (1, 0), (1, 1), (2, 0)])
        self.assertEqual([(g['first'], g['last']) for g in timing.local_groups(rows)], [(0, 1)])

    def test_different_owner_is_never_merged(self):
        rows = [row([('a', 1, 1.06)], source=0), row([('b', 1.06, 1.12), ('c', 1.12, 1.18)], 'r-fr', 'fr', 1)]
        groups = timing.local_groups(rows)
        self.assertTrue(all(g['cross_owner'] for g in groups))
        self.assertEqual(timing.select_groups(groups, 2)[0], [])


class Structural(unittest.TestCase):
    def test_codes_are_distinct_from_density(self):
        ok = [dict(start=0, end=.1)]
        self.assertIsNone(unit_issue(ok, 1.))
        self.assertEqual(unit_issue([], 1.)[0], 'empty')
        self.assertEqual(unit_issue(ok, 1., time_unit='ms')[0], 'timebase')
        self.assertEqual(unit_issue([dict(start=0, end=math.inf)], 1.)[0], 'non_finite')
        self.assertEqual(unit_issue([dict(start=0, end=True)], 1.)[0], 'non_finite')
        self.assertEqual(unit_issue([dict(start=.5, end=.4)], 1.)[0], 'backwards')
        self.assertEqual(unit_issue([dict(start=0, end=.5), dict(start=.4, end=.6)], 1.)[0], 'overlap')
        code, index, detail = unit_issue([dict(start=24., end=26.64)], 24.14)
        self.assertEqual((code, index, detail['excess_ms']), ('outside_audio', 0, 2500.0))
        # Checked before rounding: 0.4 ms beyond the clip end is outside although it rounds to the same ms.
        self.assertEqual(unit_issue([dict(start=0, end=1.0004)], 1.)[0], 'outside_audio')

    def test_reader_raises_coded_error_with_unchanged_message(self):
        region = dict(start=0., end=2., language='de')
        for items, code in (([dict(text='a', start=0, end=3.)], 'outside_audio'),
                            ([dict(text='a', start=.5, end=.4)], 'backwards'),
                            ([dict(text='a', start=0, end=float('nan'))], 'non_finite')):
            with self.assertRaises(TimingUnitError) as caught:
                timed_rows(dict(text='a', items=items), region)
            self.assertEqual(caught.exception.code, code)
            self.assertEqual(str(caught.exception), 'Specialisten gav ogiltiga eller överlappande ordtider.')
            self.assertIsInstance(caught.exception, ValueError)
        with self.assertRaises(TimingUnitError) as caught:
            timed_rows(dict(text='a', items=[dict(text='a', start=0, end=.5)], time_unit='ms'), region)
        self.assertEqual(caught.exception.code, 'timebase')


class NarrowAcceptance(unittest.TestCase):
    def accept(self, rows=None, units=None, spans=SPANS, region=REGION):
        rows = rows or positive_rows()
        group = dict(first=1, last=2)
        window, reason = timing.narrow_window(rows, group, region)
        self.assertIsNone(reason)
        return timing.accept_narrow(rows, group, window, units if units is not None else measured(),
                                    region=region, spans=spans, offset=10.5, duration=3.5)

    def test_identical_words_positive_case(self):
        rows = positive_rows()
        new, code = self.accept(rows)
        self.assertIsNone(code)
        self.assertEqual([timing._length(r) for r in new], [300, 300])
        self.assertEqual([w['text'] for r in new for w in r['asr_words']], ['Ja!', 'Nein!'])
        self.assertEqual(rows[0]['asr_words'][1]['end'], 11.0)           # neighbours untouched
        self.assertEqual(new[0]['source'], 1)

    def test_boundary_shift_499_500_501(self):
        for end, ok in ((11.599, True), (11.600, True), (11.601, False)):
            with self.subTest(shift_ms=round((end - 11.10) * 1000)):
                new, code = self.accept(units=measured(end))
                self.assertEqual(new is not None, ok, code)
                if not ok:
                    self.assertEqual(code, 'not_improved')

    def test_refusals(self):
        cases = {
            'empty': [],
            'outside_audio': measured()[:3] + [dict(text='Gut', start=3.0, end=3.6)],     # past the 3.5 s clip
            'different_words': measured(words=('welt', 'Nein!', 'Ja!', 'Gut')),            # same words, other order
        }
        for code, units in cases.items():
            with self.subTest(code=code):
                self.assertEqual(self.accept(units=units), (None, code))
        duplicate = measured() + [dict(text='Gut', start=3.5, end=3.5)]
        self.assertEqual(self.accept(units=duplicate), (None, 'different_words'))
        moved = measured()
        moved[-1].update(start=2.4, end=2.9)
        self.assertEqual(self.accept(units=moved)[1], 'anchor_moved')
        zero = measured()
        zero[1]['end'] = zero[1]['start']
        self.assertEqual(self.accept(units=zero)[1], 'not_positive')

    def test_next_voice_without_text_and_speech_interval_are_protected(self):
        spans = [dict(start=9.5, end=11.7), dict(start=12.2, end=15.)]
        self.assertEqual(self.accept(spans=spans)[1], 'margin')
        self.assertEqual(self.accept(spans=[dict(start=9.5, end=11.4), dict(start=13., end=15.)])[1], 'boundary')

    def test_owner_and_media_edges(self):
        rows = positive_rows()
        self.assertEqual(timing.narrow_window(rows, dict(first=0, last=0), REGION), (None, 'no_anchor'))
        self.assertEqual(timing.narrow_window(rows, dict(first=3, last=3), REGION), (None, 'no_anchor'))  # media end
        other = positive_rows()
        other[3] = row([('Bon', 13.5, 14.0)], 'r-fr', 'fr', 3)
        self.assertEqual(timing.narrow_window(other, dict(first=1, last=2), REGION), (None, 'owner_boundary'))
        self.assertEqual(timing.narrow_window(rows, dict(first=1, last=2), dict(REGION, owner_end=13.9)),
                         (None, 'owner_boundary'))
        self.assertTrue(timing.evidence_matches(dict(language='de', track=1, extra=2), dict(language='de', track=1)))
        self.assertFalse(timing.evidence_matches(dict(language='de', track=2), dict(language='de', track=1)))
        self.assertFalse(timing.evidence_matches(dict(language='de'), dict(language='de', track=1)))

    def test_self_confirmation_is_not_independent(self):
        self.assertFalse(timing.independent(timing.QWEN_ALIGNER, dict(alignment='qwen3-forced-aligner')))
        self.assertFalse(timing.independent(timing.QWEN_ALIGNER, dict(time_source=timing.QWEN_ALIGNER)))
        self.assertTrue(timing.independent(timing.QWEN_ALIGNER, dict()))
        self.assertTrue(timing.independent(timing.QWEN_ALIGNER, dict(alignment='vakyansh-ctc')))


class Selection(unittest.TestCase):
    def test_priority_budget_and_more_than_two_groups(self):
        groups = [dict(start=1., end=2., shortest_ms=80, deficit_ms=2000, first=0),
                  dict(start=5., end=6., shortest_ms=20, deficit_ms=1000, first=4),
                  dict(start=3., end=4., shortest_ms=80, deficit_ms=3000, first=2),
                  dict(start=7., end=8., shortest_ms=80, deficit_ms=3000, first=6)]
        selected, skipped = timing.select_groups(groups, 2)
        self.assertEqual([g['start'] for g in selected], [5., 3.])
        self.assertEqual([(s['start'], s['reason']) for s in skipped], [(1., 'budget'), (7., 'budget')])
        self.assertEqual(timing.select_groups(groups, 0)[0], [])

    def test_report_is_capped_without_quotes(self):
        rows = [row([(f'w{i}', 1 + 3 * (i // 2) + .02 * (i % 2), 1 + 3 * (i // 2) + .02 + .3 * (i % 2))], source=i)
                for i in range(140)]
        report = timing.local_report(rows, dict(text='x'))
        self.assertEqual((report['groups']['total'], report['groups']['dropped']), (70, 6))
        self.assertEqual(len(report['groups']['events']), 64)
        self.assertNotIn('text', report['groups']['events'][0])


class NarrowRemeasure(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(tempfile.TemporaryDirectory())
        self.clip = Path(self.folder) / 'region.wav'
        with wave.open(str(self.clip), 'wb') as out:
            out.setparams((1, 2, 16000, 0, 'NONE', ''))
            out.writeframes(bytes(20 * 32000))
        self.worker = SimpleNamespace(JobCancelled=type('JobCancelled', (Exception,), {}),
                                      check_cancelled=Mock(), update_job=Mock(), release_cloud_gpu_memory=Mock(),
                                      qwen_forced_align=object(), ctc_align_tamil=object())
        self.models = Mock()
        self.models.qwen.return_value = dict(items=measured(local=10.5))
        self.job = dict(id=-1, language_reader_plan={})

    def run_groups(self, rows, groups):
        return timing.narrow_remeasure(self.worker, self.job, self.models, 'cpu', REGION, self.clip,
                                       rows, groups, SPANS, folder=self.folder)

    def group(self, rows, first=1, last=2):
        return dict(first=first, last=last, start=rows[first]['start'], end=rows[last]['end'],
                    shortest_ms=min(timing._length(r) for r in rows[first:last+1]), deficit_ms=2000)

    def test_positive_measurement_on_verified_pcm_subclip(self):
        rows = positive_rows()
        result = self.run_groups(rows, [self.group(rows)])
        self.assertEqual([timing._length(r) for r in result[1:3]], [300, 300])
        self.assertIs(result[0], rows[0])
        fn, part, text, device, language = self.models.qwen.call_args.args
        self.assertEqual((text, device, language), ('welt Ja! Nein! Gut', 'cpu', 'de'))
        record = self.job['language_reader_plan']['alignments'][0]
        self.assertEqual((record['reason'], record['status'], record['applied']), ('short_narrow', 'applied', [(1, 2)]))
        self.assertAlmostEqual(record['start'], 10.5)
        self.models.release_qwen.assert_called()

    def test_budget_counts_failed_calls_and_one_attempt_per_group(self):
        rows = positive_rows()
        self.job['language_reader_plan']['alignments'] = [dict(reason='short_blocked')]
        self.models.qwen.side_effect = ValueError('bad')
        result = self.run_groups(rows, [self.group(rows), self.group(rows, 1, 1), self.group(rows, 2, 2)])
        self.assertEqual(result, rows)
        self.assertEqual(self.models.qwen.call_count, 1)
        plan = self.job['language_reader_plan']
        self.assertEqual([a.get('status') for a in plan['alignments']], [None, 'invalid_measurement'])
        self.assertEqual(len(plan['short_timing_narrow']['skipped']), 2)
        self.assertEqual(self.run_groups(rows, [self.group(rows)]), rows)       # budget exhausted
        self.assertEqual(self.models.qwen.call_count, 1)

    def test_wrong_language_unverified_pcm_and_cancellation(self):
        rows = positive_rows()
        self.models.qwen.return_value = dict(items=measured(), language='fr')
        self.assertEqual(self.run_groups(rows, [self.group(rows)]), rows)
        self.assertEqual(self.job['language_reader_plan']['alignments'][-1]['status'], 'wrong_owner')
        self.job['language_reader_plan'].clear()
        self.clip.write_bytes(b'not pcm')
        self.assertEqual(self.run_groups(rows, [self.group(rows)]), rows)
        self.assertNotIn('alignments', self.job['language_reader_plan'])          # no call, no budget used
        self.assertEqual(self.job['language_reader_plan']['short_timing_narrow']['skipped'][0]['reason'], 'pcm_unverified')
        self.setUp()
        self.models.qwen.side_effect = self.worker.JobCancelled()
        with self.assertRaises(self.worker.JobCancelled):
            self.run_groups(rows, [self.group(rows)])

    def test_ok_response_with_other_words_falls_back_to_one_narrow_attempt(self):
        from unittest.mock import patch
        rows = positive_rows()
        reading = dict(text='Hallo welt Ja! Nein! Gut so.', items=[
            dict(text=w['text'], start=w['start'], end=w['end']) for r in rows for w in r['asr_words']])
        self.worker.QWEN_ASR_URL, self.worker.cloud_base_url = 'http://example.invalid/qwen', lambda: None
        wrong = dict(status='ok', items=[dict(text=t, start=i * .5, end=i * .5 + .4) for i, t in
                                         enumerate(['Hallo', 'Welt', 'ja', 'nein', 'gut', 'so'])])
        self.models.qwen.side_effect = [wrong, dict(items=measured())]
        self.job['language_routing'] = dict(strict_speech=SPANS)
        with patch('model_pause.require'):
            result = timing.check_short_times(self.worker, self.job, self.models, 'cpu', REGION, self.clip, reading, rows)
        plan = self.job['language_reader_plan']
        self.assertEqual([a['reason'] for a in plan['alignments']], ['short_blocked', 'short_narrow'])
        self.assertIn(plan['alignments'][0]['status'], ('invalid_measurement', 'different_words'))   # content check
        self.assertEqual(plan['alignments'][1]['status'], 'applied')
        self.assertEqual([timing._length(r) for r in result], [1000, 300, 300, 1000])
        self.assertEqual(self.models.qwen.call_count, 2)

    def test_cut_is_frame_exact_and_never_extrapolates(self):
        part = Path(self.folder) / 'part.wav'
        offset, duration = timing.cut_pcm(self.clip, 10.5, 14.0, part)
        self.assertEqual((offset, duration), (10.5, 3.5))
        with self.assertRaisesRegex(ValueError, 'outside_audio'):
            timing.cut_pcm(self.clip, 19.5, 20.1, part)


if __name__ == '__main__':
    unittest.main()
