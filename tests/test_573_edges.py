import copy
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
import boundary_words as bw
import specialist_reread
import source_audit_report as report_io
import source_audit_view as view
from test_572_boundaries import EN, proposal, reading, region, triples, unit

SHIFT = .0413125


def words18():
    return [(f'w{i}', round(.5 + .3 * i, 4), round(.8 + .3 * i, 4)) for i in range(18)]


def neighbour(shift=SHIFT, texts=None, speaker=None, language='en', reader=EN['id'], count=17, zero=None, **extra):
    texts = texts or [f'w{i}' for i in range(count)]
    asr = []
    for i, text in enumerate(texts):
        a, b = 10.5 + .3 * i + shift, 10.8 + .3 * i + shift
        if zero == i:
            b = a
        asr.append({'text': text, 'start': a, 'end': b})
    row = {'start': asr[0]['start'], 'end': asr[-1]['end'], 'source': ' '.join(texts), 'source_reader': reader,
           'source_language': language, 'asr_words': asr, **extra}
    if speaker is not None:
        row['speaker_id'] = speaker
    return row


class NeighbourSequenceTests(unittest.TestCase):
    def run_case(self, other_rows, region_extra=None, items=None, units=None):
        p = proposal('a', reading(*(items or words18())), region(10., 20., 15.5, 20., **(region_extra or {})))
        rows, report = bw.resolve([p], [*p['rows'], *other_rows], units=[unit(10., 20., **(region_extra or {}))] if units is None else units)
        return p, rows, report

    def assert_covered(self, report, rows, others):
        self.assertEqual(report['findings'], [])
        self.assertEqual(report['decisions'][0]['decision'], 'covered_by_neighbor')
        self.assertEqual((report['extended'], report['recovered_words']), (0, 0))
        for other in others:            # the neighbour keeps its exact raw words, speaker and times
            self.assertIn(other, rows)

    def assert_finding(self, report, reason=None):
        self.assertEqual(len(report['findings']), 1, report['decisions'])
        if reason:
            self.assertEqual(report['findings'][0]['reason'], reason)

    def test_false_alarm_before_the_fix_and_covered_after_in_both_directions(self):
        # Left edge: the neighbour before the core timed the run 41.3125 ms later. Right edge (mirror): the neighbour after the core
        # timed it 41.3125 ms earlier. In both, each run word also overlaps the next neighbour word a little.
        right = [(f'w{i}', round(.5 + .3 * i, 4), round(.8 + .3 * i, 4)) for i in range(18)]
        cases = (('prefix', words18(), (15.5, 20.), neighbour(SHIFT)),
                 ('suffix', right, (10., 10.7), neighbour(-SHIFT, texts=[f'w{i}' for i in range(1, 18)])))
        for side, items, (a, b), other in cases:
            other = {**other, 'asr_words': [{**w, 'start': w['start'] + (.3 if side == 'suffix' else 0),
                                              'end': w['end'] + (.3 if side == 'suffix' else 0)} for w in other['asr_words']]}
            other.update(start=other['asr_words'][0]['start'], end=other['asr_words'][-1]['end'])
            with self.subTest(side=side):
                p = proposal('a', reading(*items), region(10., 20., a, b))
                self.assertEqual(len(p['edges'].get(side) or []), 17)
                with patch.object(bw, 'neighbor_sequence', return_value=(None, 'no_neighbor_match')):
                    _, before = bw.resolve([p], [*p['rows'], copy.deepcopy(other)], units=[unit(10., 20.)])
                self.assert_finding(before, 'neighbor_disagrees')
                rows, after = bw.resolve([p], [*p['rows'], other], units=[unit(10., 20.)])
                self.assert_covered(after, rows, [other])
                decision = next(d for d in after['decisions'] if d['side'] == side)
                self.assertEqual(decision['decision'], 'covered_by_neighbor')

    def test_zero_and_exactly_fifty_ms_and_just_above(self):
        _, rows, report = self.run_case([neighbour(0.)])
        self.assertEqual(report['findings'], [])
        self.assertTrue(bw._pair_matches({'text': 'a', 'start': 1.20, 'end': 1.50}, {'text': 'a', 'start': 1.25, 'end': 1.55}))
        self.assertFalse(bw._pair_matches({'text': 'a', 'start': 1.20, 'end': 1.50}, {'text': 'a', 'start': 1.2501, 'end': 1.55}))
        self.assertFalse(bw._pair_matches({'text': 'a', 'start': 1.20, 'end': 1.50}, {'text': 'a', 'start': 1.25, 'end': 1.5501}))
        _, _, report = self.run_case([neighbour(.0501)])
        self.assert_finding(report, 'neighbor_disagrees')

    def test_a_change_at_the_start_middle_or_end_keeps_the_finding(self):
        for index in (0, 8, 16):
            texts = [f'w{i}' for i in range(17)]
            texts[index] = 'other'
            with self.subTest(index=index):
                _, _, report = self.run_case([neighbour(texts=texts)])
                self.assert_finding(report, 'neighbor_disagrees')

    def test_exact_first_word_must_not_hide_later_conflict(self):
        texts = [f'w{i}' for i in range(17)]
        texts[3] = 'different'
        _, _, report = self.run_case([neighbour(0., texts=texts)])
        self.assert_finding(report, 'neighbor_disagrees')

    def test_a_partial_match_never_hides_a_differing_continuation(self):
        _, _, report = self.run_case([neighbour(count=9)])        # covers only the nine earliest; the rest overlaps nothing
        self.assertNotEqual(report['decisions'][0]['decision'], 'covered_by_neighbor')

    def test_real_repetition_two_seconds_later_is_not_a_duplicate(self):
        other = neighbour(2.)
        self.assertIsNone(bw.neighbor_sequence([{'text': 'w0', 'start': 10.5, 'end': 10.8}], region(10., 20.),
                                               bw.TimeIndex([other]), [])[0])

    def test_simultaneous_other_voice_and_other_track_language_reader(self):
        voice = {'start': 12., 'end': 13., 'source': 'hey', 'source_reader': EN['id'], 'source_language': 'en',
                 'asr_words': [{'text': 'hey', 'start': 12., 'end': 13.}]}
        _, _, report = self.run_case([neighbour(), voice])
        self.assert_finding(report)
        for kwargs in (dict(language='de'), dict(reader='other-reader'), dict(audio_stream=2)):
            with self.subTest(**kwargs):
                _, _, report = self.run_case([neighbour(**kwargs)], region_extra={'audio_stream': 1})
                self.assert_finding(report)

    def test_speakers_unknown_on_one_side_conflicting_known_and_speaker_zero(self):
        _, _, report = self.run_case([neighbour(speaker=0)])
        self.assert_finding(report)                                         # unknown on one side only
        _, _, report = self.run_case([neighbour(speaker=1)], region_extra={'speaker_id': 0})
        self.assert_finding(report)
        other = neighbour(speaker=0)
        _, rows, report = self.run_case([other], region_extra={'speaker_id': 0})
        self.assert_covered(report, rows, [other])                          # speaker 0 is a known speaker
        _, rows, report = self.run_case([neighbour()])                      # both unknown: only the covered marking
        self.assertEqual(report['decisions'][0]['decision'], 'covered_by_neighbor')
        self.assertTrue(report['decisions'][0]['checks'][0]['detail']['neighbor_sequence']['speaker_unknown'])

    def test_zero_length_and_forbidden_and_language_barrier(self):
        _, _, report = self.run_case([neighbour(zero=10)])
        self.assert_finding(report)
        p = proposal('a', reading(*words18()), region(10., 20., 15.5, 20.))
        _, report = bw.resolve([p], [*p['rows'], neighbour()], units=[unit(10., 20.)], forbidden=[(12., 12.2)])
        self.assert_finding(report)
        _, _, report = self.run_case([neighbour()], units=[unit(10., 20.), unit(11., 12., language='de')])
        self.assert_finding(report)

    def test_the_same_short_word_twice_is_matched_one_to_one_or_not_at_all(self):
        items = [('no', .5, .8), ('no', .8, 1.1), ('stop', 5.6, 5.9)]
        p = proposal('a', reading(*items), region(10., 20., 15.5, 20.))
        other = {'start': 10.5 + SHIFT, 'end': 11.1 + SHIFT, 'source': 'no no', 'source_reader': EN['id'], 'source_language': 'en',
                 'asr_words': [{'text': 'no', 'start': 10.5 + SHIFT, 'end': 10.8 + SHIFT},
                               {'text': 'no', 'start': 10.8 + SHIFT, 'end': 11.1 + SHIFT}]}
        run = p['edges'].get('prefix') or []
        if run:
            match, _ = bw.neighbor_sequence(run, region(10., 20.), bw.TimeIndex([other]), p['rows'])
            self.assertEqual(match and match['first'], 0)
        single = {**other, 'asr_words': other['asr_words'][1:]}
        self.assertIsNone(bw.neighbor_sequence([{'text': 'no', 'start': 10.5, 'end': 10.8}, {'text': 'no', 'start': 10.8, 'end': 11.1}],
                                               region(10., 20.), bw.TimeIndex([single]), [])[0])

    def test_words_without_spaces_and_combining_marks(self):
        han = [{'text': c, 'start': 10. + .2 * i, 'end': 10.2 + .2 * i} for i, c in enumerate('你好吗')]
        other = {'start': 10.03, 'end': 10.63, 'source': '你好吗', 'source_reader': EN['id'], 'source_language': 'en',
                 'asr_words': [{**w, 'start': w['start'] + .03, 'end': w['end'] + .03} for w in han]}
        match, _ = bw.neighbor_sequence(han, region(10., 20.), bw.TimeIndex([other]), [])
        self.assertIsNotNone(match)
        composed = [{'text': 'café', 'start': 10., 'end': 10.4}]
        other = {'start': 10.02, 'end': 10.42, 'source': 'café', 'source_reader': EN['id'], 'source_language': 'en',
                 'asr_words': [{'text': 'café', 'start': 10.02, 'end': 10.42}]}
        self.assertIsNotNone(bw.neighbor_sequence(composed, region(10., 20.), bw.TimeIndex([other]), [])[0])
        other['asr_words'][0]['text'] = 'cafe'
        self.assertIsNone(bw.neighbor_sequence(composed, region(10., 20.), bw.TimeIndex([other]), [])[0])

    def test_order_of_neighbours_and_proposals_and_repeated_checks_give_one_result(self):
        other, far = neighbour(), neighbour(30.)
        p = proposal('a', reading(*words18()), region(10., 20., 15.5, 20.))
        first = bw.resolve([p], [*p['rows'], other, far], units=[unit(10., 20.)])
        second = bw.resolve([p], [far, other, *p['rows']], units=[unit(10., 20.)])
        self.assertEqual(triples(first[0]), triples(second[0]))
        self.assertEqual(first[1]['decisions'], second[1]['decisions'])
        third = bw.resolve([p], first[0], units=[unit(10., 20.)])
        self.assertEqual((triples(third[0]), third[1]['decisions']), (triples(first[0]), first[1]['decisions']))


def witness(text, language='en'):
    return {'text': text, 'language': language, 'validation': {'status': 'valid', 'audio_sha256': 'a' * 64}, 'clip_sha256': 'a' * 64}


def record(row, specialist='we go', v2='we go', qwen='we go', **extra):
    rec = {'id': row['id'], 'current': row['source'], 'reader': row['source_reader'], 'readings': [{'text': specialist}],
           'vote': {'verified_support': {'rejected': {}, 'would_apply': True}}}
    if v2 is not None:
        rec['second_reader'] = witness(v2)
    if qwen is not None:
        rec['qwen_reader'] = witness(qwen)
    rec.update(extra)
    return rec


class SupportTests(unittest.TestCase):
    row = {'id': 7, 'source': 'we go', 'source_language': 'en', 'source_reader': EN['id']}

    def code(self, rec):
        with patch.object(specialist_reread, 'specialist_evidence', return_value=True):
            return specialist_reread.support(self.row, rec)

    def test_classes(self):
        self.assertEqual(self.code(record(self.row))['code'], 'support_three')
        self.assertEqual(self.code(record(self.row, qwen='we do'))['code'], 'support_two_one')
        self.assertEqual(self.code(record(self.row, v2='we do', qwen='we do'))['code'], 'support_two_change')
        self.assertEqual(self.code(record(self.row, v2='we do', qwen='me so'))['code'], 'support_split')
        self.assertEqual(self.code(record(self.row, qwen=None))['missing'], ['qwen3-asr'])

    def test_a_valid_differing_specialist_reading_is_not_a_technical_error(self):
        result = self.code(record(self.row, specialist='we do'))
        self.assertEqual(result['code'], 'support_two_one')
        self.assertNotIn('specialist', result['missing'])
        self.assertEqual(self.code(record(self.row, error='boom', qwen=None))['code'], 'support_error')

    def test_paused_unverified_language_and_stale_text(self):
        rec = record(self.row)
        rec['qwen_reader'] = {'skipped': 'paused', 'skip_status': 'paused'}
        self.assertEqual(self.code(rec)['code'], 'support_paused')
        rec = record(self.row)
        rec['vote']['verified_support']['rejected'] = {'qwen3-asr': 'language_conflict'}
        self.assertEqual(self.code(rec)['families'], 2)
        rec = record(self.row)
        rec['second_reader']['language'] = None
        self.assertIn('language', self.code(rec)['missing'])
        stale = record(self.row, current='we went')
        self.assertIn('specialist', self.code(stale)['missing'])

    def test_two_readings_of_one_family_are_one_voice(self):
        row = {**self.row, 'source_reader': 'whisper-large-v2'}
        with patch.object(specialist_reread, 'specialist_evidence', return_value=True):
            result = specialist_reread.support(row, {**record(row), 'reader': 'whisper-large-v2'})
        self.assertEqual(result['families'], 2)
        self.assertIn('family', result['missing'])

    def test_codes_match_the_report_lists(self):
        self.assertEqual(specialist_reread.SUPPORT_CODES, report_io.SUPPORT_REASONS)
        self.assertEqual(specialist_reread.EDGE_CODES, report_io.EDGE_REASONS)
        for code in (*report_io.SUPPORT_REASONS, *report_io.EDGE_REASONS):
            self.assertTrue(report_io.CODE.fullmatch(code))


def open_(i, kind, reason, side=None):
    return {'id': i, 'kind': kind, 'reason': reason, 'status': 'open', **({'side': side} if side else {})}


class LimitTests(unittest.TestCase):
    def test_table_with_four_source_ids(self):
        base = [open_(1, 'conflict', 'support_two_one'), open_(2, 'conflict', 'support_two_one'),
                open_(3, 'boundary', 'edge_start_unsupported', 'start'), open_(3, 'boundary', 'edge_end_unsupported', 'end')]
        self.assertEqual((len(specialist_reread.remaining_ids(base)), specialist_reread.limit_refuses(base, 4)), (3, True))
        covered = specialist_reread.close_finding(base, base[3], 'edge_end_covered')
        self.assertEqual((len(specialist_reread.remaining_ids(covered)), specialist_reread.limit_refuses(covered, 4)), (3, True))
        both = specialist_reread.close_finding(covered, base[2], 'edge_start_supported')
        self.assertEqual((len(specialist_reread.remaining_ids(both)), specialist_reread.limit_refuses(both, 4)), (2, True))
        one = specialist_reread.close_finding(both, base[0], 'support_three')
        self.assertEqual((len(specialist_reread.remaining_ids(one)), specialist_reread.limit_refuses(one, 4)), (1, False))

    def test_exactly_one_third_passes_and_a_fix_closes_only_its_own_finding(self):
        findings = [open_(1, 'conflict', 'support_two_one'), *(dict(open_(i, 'text', 'x'), status='closed') for i in (2, 3))]
        self.assertFalse(specialist_reread.limit_refuses(findings, 3))
        double = [open_(1, 'conflict', 'support_two_one'), open_(1, 'text', 'meaning')]
        closed = specialist_reread.close_finding(double, double[0], 'support_three')
        self.assertEqual([f['status'] for f in closed], ['closed', 'open'])
        self.assertEqual(specialist_reread.remaining_ids(closed), {1})

    def test_edge_findings_keep_start_and_end_apart(self):
        row = {'id': 4, 'start': 1., 'end': 2., 'asr_source_sha256': 'b' * 64}
        start = specialist_reread.edge_finding(row, 'start', 'refused')
        end = specialist_reread.edge_finding(row, 'end', 'covered_by_neighbor')
        self.assertEqual((start['reason'], start['status'], end['reason'], end['status']),
                         ('edge_start_unsupported', 'open', 'edge_end_covered', 'closed'))
        self.assertIsNone(specialist_reread.edge_finding(row, 'end', 'accepted'))
        with self.assertRaises(ValueError):
            specialist_reread.edge_finding(row, 'middle', 'refused')


class ReportViewTests(unittest.TestCase):
    def build(self, findings):
        state = {'run': 'c' * 32, 'instance': 'pipeline', 'job_id': 1, 'attempt': 1, 'sequence': 1, 'version': '0.8.573',
                 'device': 'cpu', 'started_at': '2026-12-20T00:00:00.000000Z', 'stages': []}
        job = {'source_audit_findings': findings, 'source_reread': {'still_unclear': [1, 2, 3]}}
        rows = [{'id': i, 'source': f'line {i}'} for i in range(1, 5)]
        return report_io.validate(report_io.build(job, rows, state, 'final', 'quality_failed'))

    def test_reasons_are_strict_codes_and_the_view_names_the_missing_support(self):
        report = self.build([open_(1, 'conflict', 'support_two_one'), open_(3, 'boundary', 'edge_start_unsupported'),
                             dict(open_(3, 'boundary', 'edge_end_covered'), status='closed')])
        self.assertEqual(set(report['counts']), report_io.COUNTS)          # no new fields: older readers still validate
        self.assertTrue(report['limit']['refused'])
        line = view.summary(report, None, 'sv')
        self.assertIn('två mot en (oenighet) 1', line)
        self.assertIn('början utan stöd 1', line)
        self.assertNotIn('slutet redan täckt', line)
        self.assertIn('two against one', view.summary(report, None, 'en'))

    def test_older_report_without_new_codes_renders_unchanged(self):
        report = self.build([open_(1, 'text', 'meaning')])
        self.assertNotIn('orsaker', view.summary(report, None, 'sv'))
        self.assertIn('<small', view.render(report, None, 'sv'))


if __name__ == '__main__':
    unittest.main()
