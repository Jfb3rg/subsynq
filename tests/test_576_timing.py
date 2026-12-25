import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import reader_timing as timing
from language_readers import unit_issue


def row(words, reader='r-de', language='de', source=0, **extra):
    asr = [dict(text=t, start=a, end=b) for t, a, b in words]
    return dict(start=asr[0]['start'], end=asr[-1]['end'], text=' '.join(t for t, _, _ in words),
                asr_words=asr, source=source, source_reader=reader, source_language=language, **extra)


def numbered(rows):
    for k, r in enumerate(rows):
        r['source'] = k
    return rows


class Harness(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(tempfile.TemporaryDirectory())
        self.clip = Path(self.folder) / 'region.wav'
        with wave.open(str(self.clip), 'wb') as out:
            out.setparams((1, 2, 16000, 0, 'NONE', ''))
            out.writeframes(bytes(20 * 32000))                       # exactly 20 s of verified PCM
        self.worker = SimpleNamespace(JobCancelled=type('JobCancelled', (Exception,), {}),
                                      check_cancelled=Mock(), update_job=Mock(), release_cloud_gpu_memory=Mock(),
                                      qwen_forced_align=object(), ctc_align_tamil=object(),
                                      QWEN_ASR_URL='http://example.invalid/qwen', cloud_base_url=lambda: None)
        self.models = Mock()
        self.job = dict(id=-1, language_reader_plan={})

    def narrow(self, rows, region, spans, groups=None):
        groups = timing.local_groups(rows) if groups is None else groups
        return timing.narrow_remeasure(self.worker, self.job, self.models, 'cpu', region, self.clip,
                                       rows, groups, spans, folder=self.folder)

    @property
    def report(self):
        return self.job['language_reader_plan'].get('short_timing_576') or {}



def impossible_rows():
    return numbered([row([('davor', 134.0, 135.36)]),
                     row([('a', 135.36, 135.46)]), row([('b', 135.46, 135.48)]),
                     row([('c', 135.48, 135.56)]), row([('d', 135.56, 135.66)]),
                     row([('danach', 135.76, 136.5)])])


IMPOSSIBLE_REGION = dict(start=130., end=140., language='de', reader=dict(id='r-de'))
IMPOSSIBLE_SPANS = [dict(start=130., end=135.748), dict(start=135.76, end=140.)]


class ImpossibleBudget(Harness):
    def test_400_ms_for_four_rows_is_skipped_before_any_measurement(self):
        rows = impossible_rows()
        groups = timing.local_groups(rows)
        self.assertEqual([(g['first'], g['last']) for g in groups], [(1, 4)])
        fit = timing.room(rows, 1, 4, IMPOSSIBLE_REGION, IMPOSSIBLE_SPANS)
        self.assertEqual((fit['available_ms'], fit['required_ms'], fit['feasible']), (388, 1000, False))
        self.assertLessEqual(fit['end_ms'] - fit['start_ms'], 400)
        self.job['language_routing'] = dict(strict_speech=IMPOSSIBLE_SPANS)
        reading = dict(text=' '.join(r['text'] for r in rows))
        with patch('model_pause.require'):
            result = timing.check_short_times(self.worker, self.job, self.models, 'cpu', IMPOSSIBLE_REGION,
                                              self.clip, reading, rows)
        self.assertIs(result, rows)
        self.models.qwen.assert_not_called()
        self.assertEqual(timing._used(self.job['language_reader_plan'], self.job), 0)   # no optional window used
        self.assertEqual((self.report['impossible'], self.report['reasons']['insufficient_room']), (1, 1))
        event = self.report['events'][0]
        self.assertEqual((event['available_ms'], event['required_ms'], event['detail']), (388, 1000, 'no_safe_anchor'))
        self.assertEqual(self.report['version'], '0.8.576')

    def test_249_250_251_ms_requirement(self):
        for length, required in ((249, 250), (250, 250), (251, 251)):
            with self.subTest(length=length):
                rows = numbered([row([('x', 10., 11.)]), row([('a', 11., 11. + length / 1000)]),
                                 row([('y', 12.5, 13.)])])
                fit = timing.room(rows, 1, 1, dict(start=0., end=20.), [dict(start=0., end=20.)])
                self.assertEqual(fit['required_ms'], required)
        rows = numbered([row([('x', 10., 11.)]), *(row([(w, 11. + k * .05, 11.05 + k * .05)]) for k, w in enumerate('abcd')),
                         row([('y', 12., 13.)])])
        spans = [dict(start=0., end=20.)]
        self.assertTrue(timing.room(rows, 1, 4, dict(start=0., end=20.), spans)['feasible'])
        rows[5] = row([('y', 11.999, 13.)], source=5)
        fit = timing.room(rows, 1, 4, dict(start=0., end=20.), spans)
        self.assertEqual((fit['available_ms'], fit['feasible']), (999, False))


def extension_rows(anchor_end=99.0, **middle):
    return numbered([row([('Anker', anchor_end - .5, anchor_end)]),
                     row([('eins', 100.6, 101.1), ('zwei', 101.1, 101.6)], **middle),
                     row([('Ja!', 101.6, 101.62)]), row([('Nein!', 101.62, 101.70)]),
                     row([('weiter', 101.85, 102.5)])])


EXT_REGION = dict(start=90., end=110., language='de', reader=dict(id='r-de'))
EXT_SPANS = [dict(start=98., end=103.)]


class Extension(Harness):
    def test_extension_with_room_is_measured_once_as_a_whole(self):
        rows = extension_rows()
        self.assertFalse(timing.room(rows, 2, 3, EXT_REGION, EXT_SPANS)['feasible'])
        local = 98.5
        units = [('Anker', 98.5, 99.0), ('eins', 100.1, 100.6), ('zwei', 100.6, 101.1), ('Ja!', 101.1, 101.4),
                 ('Nein!', 101.4, 101.70), ('weiter', 101.85, 102.5)]
        self.models.qwen.return_value = dict(items=[dict(text=t, start=a - local, end=b - local) for t, a, b in units])
        result = self.narrow(rows, EXT_REGION, EXT_SPANS)
        self.assertEqual(self.models.qwen.call_count, 1)
        self.assertEqual(self.models.qwen.call_args.args[2], 'Anker eins zwei Ja! Nein! weiter')
        self.assertEqual([timing._length(r) for r in result[1:4]], [1000, 300, 300])
        self.assertIs(result[0], rows[0])
        self.assertIs(result[4], rows[4])
        record = self.job['language_reader_plan']['alignments'][0]
        self.assertEqual((record['status'], record['extended_from'], record['groups']), ('applied', (2, 3), [(1, 3)]))
        self.assertEqual((self.report['extended'], self.report['attempts'], self.report['applied']), (1, 1, 1))

    def test_extension_without_room_uses_no_window(self):
        rows = extension_rows(anchor_end=100.0)
        result = self.narrow(rows, EXT_REGION, EXT_SPANS)
        self.assertEqual(result, rows)
        self.models.qwen.assert_not_called()
        self.assertEqual(self.report['impossible'], 1)
        wider, info = timing.extend(rows, timing.local_groups(rows)[0], EXT_REGION, EXT_SPANS)
        self.assertIsNone(wider)
        self.assertEqual((info['reason'], info['available_ms'], info['required_ms']),
                         ('insufficient_room_extended', 1250, 1500))

    def test_never_through_pause_seam_speaker_owner_or_language(self):
        group = dict(first=2, last=3, signals=['blocked_short'])
        pause = extension_rows()
        pause[1] = row([('eins', 99.5, 100.0)], source=1)                  # 1.6 s before the finding
        speaker = extension_rows()
        speaker[0]['speaker'] = 1                                          # speaker change at the anchor
        other = extension_rows()
        other[0] = row([('uno', 98.5, 99.0)], 'r-es', 'es', 0)             # owner/language change at the anchor
        cases = {'pause': pause, 'unclear_seam': extension_rows(source_unclear=True),
                 'owner_boundary': speaker, 'owner_boundary_language': other}
        for name, rows in cases.items():
            with self.subTest(name):
                wider, info = timing.extend(rows, group, EXT_REGION, EXT_SPANS)
                self.assertIsNone(wider)
                self.assertEqual(info['reason'], name.split('_language')[0])
        # A speaker change right before the finding: never extended through it (only the later side is tried).
        wider, info = timing.extend(extension_rows(speaker=1), group, EXT_REGION, EXT_SPANS)
        self.assertTrue(wider is None or wider['first'] >= 2)
        forbidden = extension_rows()
        wider, info = timing.extend(forbidden, group, EXT_REGION, EXT_SPANS, forbidden=[(100.7, 100.9)])
        self.assertEqual((wider, info['reason']), (None, 'unclear_seam'))

    def test_mirrored_at_the_start(self):
        rows = numbered([row([('Ja!', 50.0, 50.02)]), row([('Nein!', 50.02, 50.10)]),
                         row([('noch', 50.25, 51.25)]), row([('Anker', 52.5, 53.0)])])
        region = dict(start=40., end=60., language='de', reader=dict(id='r-de'))
        spans = [dict(start=50., end=54.)]
        group = timing.local_groups(rows)[0]
        self.assertEqual((group['first'], group['last']), (0, 1))
        self.assertFalse(timing.room(rows, 0, 1, region, spans)['feasible'])
        wider, fit = timing.extend(rows, group, region, spans)
        self.assertEqual((wider['first'], wider['last'], wider['extended_from']), (0, 2, (0, 1)))
        self.assertEqual((fit['available_ms'], fit['required_ms']), (2500, 1500))
        # The start of a reader region is not an edge on its own: one anchor needs a verified opposite edge.
        self.assertEqual(timing.narrow_window(rows, wider, region, timing.track_edges(region)), (None, 'no_anchor'))
        verified = dict(region, verified_owner_edges=dict(start=True))
        window, reason = timing.narrow_window(rows, wider, verified, timing.track_edges(verified))
        self.assertIsNone(reason)
        self.assertEqual((window['start'], window['anchors'][0], window['words'][0]), (40., None, 'Ja!'))


class BothEnds(Harness):
    def test_first_word_at_track_start_with_one_anchor(self):
        rows = numbered([row([('Ja!', .50, .52)]), row([('Nein!', .52, .60)]), row([('Gut', 2.0, 2.5)])])
        region = dict(start=0., end=20., language='de', reader=dict(id='r-de'))
        spans = [dict(start=.2, end=3.)]
        self.models.qwen.return_value = dict(items=[dict(text='Ja!', start=.30, end=.60),
                                                    dict(text='Nein!', start=.60, end=.90),
                                                    dict(text='Gut', start=2.0, end=2.5)])
        result = self.narrow(rows, region, spans)
        self.assertEqual([timing._length(r) for r in result[:2]], [300, 300])
        record = self.job['language_reader_plan']['alignments'][0]
        self.assertEqual((record['anchors'], record['edges'], record['start']), (1, ['start'], 0.))

    def test_last_word_at_track_end_needs_the_routed_track_length(self):
        rows = numbered([row([('Hallo', 15.0, 15.5)]), row([('Ja!', 19.0, 19.02)]), row([('Nein!', 19.02, 19.10)])])
        region = dict(start=0., end=20., language='de', reader=dict(id='r-de'))
        spans = [dict(start=14.5, end=20.)]
        self.assertEqual(self.narrow(rows, region, spans), rows)             # clip end alone is not an edge
        self.models.qwen.assert_not_called()
        self.assertEqual(self.report['reasons'].get('no_anchor'), 1)
        self.job['language_routing'] = dict(duration_seconds=20.)
        self.models.qwen.return_value = dict(items=[dict(text='Hallo', start=0., end=.5),
                                                    dict(text='Ja!', start=4.0, end=4.3),
                                                    dict(text='Nein!', start=4.3, end=4.6)])
        result = self.narrow(rows, region, spans)
        self.assertEqual([timing._length(r) for r in result[1:]], [300, 300])
        self.assertEqual(self.job['language_reader_plan']['alignments'][-1]['edges'], ['end'])

    def test_one_pcm_frame_outside_and_cut_off_edge_row(self):
        part = Path(self.folder) / 'part.wav'
        self.assertEqual(timing.cut_pcm(self.clip, 19., 20., part), (19., 1.))
        with self.assertRaisesRegex(ValueError, 'outside_audio'):
            timing.cut_pcm(self.clip, 19., 20. + 1 / 16000, part)
        self.assertEqual(unit_issue([dict(start=0, end=1. + 1 / 16000)], 1.)[0], 'outside_audio')
        rows = numbered([row([('Ja!', .5, .52)], source_cut_off=True), row([('Gut', 2., 2.5)])])
        edges = timing.track_edges(dict(start=0., end=20.))
        self.assertEqual(timing.narrow_window(rows, dict(first=0, last=0), dict(start=0., end=20.), edges),
                         (None, 'no_anchor'))
        self.assertEqual(timing.narrow_window(rows[:1], dict(first=0, last=0), dict(start=0., end=20.), edges),
                         (None, 'no_anchor'))                                # no word anchor at all

    def test_anchor_inside_another_finding_is_unsafe(self):
        rows = numbered([row([('a', 1., 1.5)]), row([('b', 1.5, 1.52)]), row([('c', 1.52, 1.6)]), row([('d', 3., 3.5)])])
        window, reason = timing.narrow_window(rows, dict(first=2, last=2), dict(start=0., end=20.),
                                              findings=[dict(first=1, last=1), dict(first=2, last=2)])
        self.assertEqual((window, reason), (None, 'unsafe_anchor'))


class Witness(Harness):
    def reading(self, rows, **extra):
        return dict(text=' '.join(r['text'] for r in rows),
                    items=[dict(text=w['text'], start=w['start'], end=w['end']) for r in rows for w in r['asr_words']],
                    **extra)

    def test_own_model_is_no_witness_and_the_finding_stays(self):
        rows = extension_rows()
        self.job['language_routing'] = dict(strict_speech=EXT_SPANS)
        result = timing.check_short_times(self.worker, self.job, self.models, 'cpu', EXT_REGION, self.clip,
                                          self.reading(rows, time_source=timing.QWEN_ALIGNER), rows)
        self.assertIs(result, rows)
        self.models.qwen.assert_not_called()
        event = self.report['events'][0]
        self.assertEqual((event['outcome'], event['detail']), ('no_independent_timer', 'self_timer'))
        self.assertEqual(self.report['findings'], 1)
        self.assertEqual(timing.narrow_remeasure(self.worker, self.job, self.models, 'cpu', EXT_REGION, self.clip,
                                                 rows, timing.local_groups(rows), EXT_SPANS,
                                                 reading=dict(alignment='qwen3-forced-aligner')), rows)
        self.models.qwen.assert_not_called()

    def test_generalist_and_unsupported_language_get_diagnostics_before_the_early_return(self):
        rows = extension_rows()
        for region, outcome, detail in ((dict(EXT_REGION, generalist=True), 'generalist_native', None),
                                        (dict(EXT_REGION, language='sv'), 'no_independent_timer', 'unsupported_language')):
            with self.subTest(outcome):
                self.job['language_reader_plan'] = {}
                self.assertIs(timing.check_short_times(self.worker, self.job, self.models, 'cpu', region,
                                                       self.clip, self.reading(rows), rows), rows)
                self.assertEqual(self.report['reasons'], {outcome: 1})
                self.assertEqual(self.report['events'][0].get('detail'), detail)
        self.models.qwen.assert_not_called()

    def test_unknown_unit_only_row_and_display_checks(self):
        dense = numbered([row([('a', 1., 1.05), ('b', 1.05, 1.1), ('c', 1.1, 1.15)]), row([('d', 3., 4.)])])
        self.assertEqual(timing.check_short_times(self.worker, self.job, self.models, 'cpu', dict(EXT_REGION, generalist=True),
                                                  self.clip, dict(granularity='unknown'), dense), dense)
        self.assertEqual(self.report['findings'], 0)
        self.assertEqual(timing.granularity(dict(granularity='syllable')), 'syllable')
        self.assertEqual(timing.granularity(dict(text='你好')), 'character')

    def test_invalid_answer_15_of_52_is_counted_and_never_becomes_an_anchor(self):
        items = [dict(text=f'w{k}', start=k * .5, end=k * .5 + .4) for k in range(37)]
        items += [dict(text=f'w{k}', start=24.0 + (k - 37) * .1, end=24.2 + (k - 37) * .174) for k in range(37, 52)]
        check = timing.raw_outside(items, 24.14)
        self.assertEqual((check['units'], check['outside'], check['max_end_ms']), (52, 15, 26636))
        self.assertEqual(unit_issue(items, 24.14)[0], 'outside_audio')
        rows = numbered([row([('Hallo', 10.0, 10.5), ('welt', 10.5, 11.0)]), row([('Ja!', 11.0, 11.02)]),
                         row([('Nein!', 11.02, 11.10)]), row([('Gut', 13.5, 14.0), ('so.', 14.0, 14.5)])])
        region = dict(start=0., end=20., language='de', reader=dict(id='r-de'))
        self.job['language_routing'] = dict(strict_speech=[dict(start=9.5, end=15.)])
        outside = dict(items=[dict(text=w['text'], start=w['start'], end=w['end'] + 10.) for r in rows for w in r['asr_words']])
        good = dict(items=[dict(text='welt', start=0., end=.5), dict(text='Ja!', start=.5, end=.8),
                           dict(text='Nein!', start=.8, end=1.1), dict(text='Gut', start=3., end=3.5)])
        self.models.qwen.side_effect = [outside, good]
        with patch('model_pause.require'):
            result = timing.check_short_times(self.worker, self.job, self.models, 'cpu', region, self.clip,
                                              self.reading(rows), rows)
        first, second = self.job['language_reader_plan']['alignments']
        self.assertEqual((first['status'], first['issue'], first['raw_check']['outside']),
                         ('invalid_measurement', 'outside_audio', 6))
        self.assertEqual(self.models.qwen.call_args.args[2], 'welt Ja! Nein! Gut')   # native anchors only
        self.assertEqual(second['status'], 'applied')
        self.assertEqual([timing._length(r) for r in result[1:3]], [300, 300])
        self.assertEqual(self.report['reasons']['invalid_response'], 1)


class Acceptance(unittest.TestCase):
    rows = staticmethod(lambda: numbered([row([('Hallo', 10.0, 10.5), ('welt', 10.5, 11.0)]), row([('Ja!', 11.0, 11.02)]),
                                          row([('Nein!', 11.02, 11.10)]), row([('Gut', 13.5, 14.0)])]))
    region = dict(start=0., end=20., language='de', reader=dict(id='r-de'))
    spans = [dict(start=9.5, end=15.)]

    def accept(self, units, rows=None, mutate=None):
        rows = rows or self.rows()
        group = dict(first=1, last=2)
        window, reason = timing.narrow_window(rows, group, self.region)
        self.assertIsNone(reason)
        if mutate:
            mutate(rows)
        local = 10.5
        return timing.accept_narrow(rows, group, window, [dict(text=t, start=a - local, end=b - local) for t, a, b in units],
                                    region=self.region, spans=self.spans, offset=local, duration=3.5)

    def test_whole_group_or_nothing(self):
        good = [('welt', 10.5, 11.0), ('Ja!', 11.0, 11.3), ('Nein!', 11.3, 11.6), ('Gut', 13.5, 14.0)]
        self.assertIsNone(self.accept(good)[1])
        later = [('welt', 10.5, 11.0), ('Ja!', 11.05, 11.3), ('Nein!', 11.3, 11.6), ('Gut', 13.5, 14.0)]
        self.assertEqual(self.accept(later), (None, 'not_improved'))                 # first row may not start later
        earlier = [('welt', 10.5, 11.0), ('Ja!', 11.0, 11.05), ('Nein!', 11.05, 11.09), ('Gut', 13.5, 14.0)]
        self.assertEqual(self.accept(earlier), (None, 'not_improved'))               # last row may not end earlier
        zero_anchor = [('welt', 10.5, 10.5), ('Ja!', 11.0, 11.3), ('Nein!', 11.3, 11.6), ('Gut', 13.5, 14.0)]
        self.assertEqual(self.accept(zero_anchor), (None, 'not_positive'))
        rounded = [('welt', 10.5, 11.0), ('Ja!', 11.0, 11.0002), ('Nein!', 11.0004, 11.6), ('Gut', 13.5, 14.0)]
        self.assertEqual(self.accept(rounded), (None, 'not_positive'))               # positive before, not after rounding
        changed = lambda rows: rows[2]['asr_words'][0].update(text='Nee!')
        self.assertEqual(self.accept(good, mutate=changed), (None, 'source_changed'))
        moved = lambda rows: rows[3]['asr_words'][0].update(start=13.4)
        self.assertEqual(self.accept(good, mutate=moved), (None, 'source_changed'))  # neighbour edited meanwhile


class BudgetAndReport(Harness):
    def test_late_schedule_checks_ownership_after_seams(self):
        rows = [row([('samma', 1., 1.1)]), row([('samma', 3., 3.1)])]
        inputs = [(dict(start=i*2., end=2.+i*2.),self.clip,{},[r],timing._identity([r],0,0))
                  for i,r in enumerate(rows)]
        self.job['language_routing'] = dict(strict_speech=[dict(start=r['start'],end=r['end']) for r in rows])
        with patch.object(timing,'check_short_times') as check:
            def execute():
                check.reset_mock()
                timing.schedule_after_seams(self.worker,self.job,self.models,'cpu',inputs,rows,4.)
                return [call.args[4]['verified_owner_edges'] for call in check.call_args_list]
            self.assertEqual(execute(),[{'end':True},{'start':True}])
            self.job['language_reader_plan']['seam_joins'] = [{'boundary':2.}]
            self.assertEqual(execute(),[{},{}])
            rows[1]['speaker'] = 0
            self.assertEqual(execute(),[{}])
            rows[0]['asr_words'][0]['start'] += 1/16000
            self.assertEqual(execute(),[])

    def test_budget_is_per_job_and_survives_a_new_plan(self):
        rows = extension_rows()
        self.job['short_timing_budget'] = dict(limit=2, used=2)
        self.assertEqual(timing._used({}, self.job), 2)
        self.assertEqual(self.narrow(rows, EXT_REGION, EXT_SPANS, [timing._span(rows, 1, 3, ['blocked_short'])]), rows)
        self.models.qwen.assert_not_called()
        self.assertEqual(self.report['reasons'].get('budget'), 1)

    def test_failed_call_is_charged_with_purpose(self):
        rows = extension_rows()
        self.models.qwen.side_effect = ValueError('bad')
        self.narrow(rows, EXT_REGION, EXT_SPANS)
        record = self.job['language_reader_plan']['alignments'][0]
        self.assertEqual((record['status'], record['purposes'], record['budget_charged']),
                         ('invalid_measurement', ['short_timing'], 'short_timing'))
        self.assertEqual(self.job['short_timing_budget']['used'], 1)
        self.assertEqual(self.report['reasons']['invalid_response'], 1)

    def test_export_risk_first_and_overlaps_are_covered(self):
        groups = [dict(start=1., end=2., first=0, last=1, shortest_ms=20, deficit_ms=3000),
                  dict(start=5., end=6., first=4, last=5, shortest_ms=150, deficit_ms=100, export_risk=True),
                  dict(start=1.5, end=3., first=1, last=2, shortest_ms=10, deficit_ms=100)]
        selected, skipped = timing.select_groups(groups, 2)
        self.assertEqual([g['first'] for g in selected], [4, 1])
        self.assertEqual([(s['start'], s['reason']) for s in skipped], [(1., 'covered')])
        rows = numbered([row([('a', 1., 1.15)]), row([('b', 1.2, 1.3)]), row([('c', 3., 4.)])])
        self.assertTrue(timing.export_risk(rows, 0, 1))
        self.assertFalse(timing.export_risk(rows, 1, 2))
        self.assertTrue(timing.export_risk(numbered([row([('z', 1., 1.)])]), 0, 0))

    def test_report_is_capped_and_has_no_text(self):
        rows = numbered([row([(f'w{i}', 1 + 3 * (i // 2) + .02 * (i % 2), 1 + 3 * (i // 2) + .02 + .3 * (i % 2))])
                         for i in range(140)])
        timing.check_short_times(self.worker, self.job, self.models, 'cpu', dict(EXT_REGION, generalist=True),
                                 self.clip, dict(text='x'), rows)
        self.assertEqual((self.report['findings'], self.report['events_total'], len(self.report['events']),
                          self.report['events_omitted']), (70, 70, 64, 6))
        self.assertFalse(any('text' in e or 'words' in e for e in self.report['events']))


if __name__ == '__main__':
    unittest.main()
