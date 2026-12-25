import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import boundary_words
import language_readers
import unread_speech
import source_units
from language_readers import READERS, offsets_hold, refresh_text_offsets, text_offsets, timed_rows

EN = READERS['en']


def reading(*items, **extra):
    text = extra.pop('text', None) or ' '.join(t for t, _, _ in items)
    return {'text': text, 'items': [{'text': t, 'start': a, 'end': b} for t, a, b in items], **extra}


def region(start, end, owner_start=None, owner_end=None, language='en', reader=EN, **extra):
    return {'start': start, 'end': end, 'owner_start': start if owner_start is None else owner_start,
            'owner_end': end if owner_end is None else owner_end, 'language': language, 'reader': dict(reader), **extra}


def unit(start, end, language='en', status='candidate', **extra):
    return {'start': start, 'end': end, 'language': language, 'status': status, 'basis': 'independent_language_agreement', **extra}


def proposal(key, reading_, region_):
    edges = {}
    rows = timed_rows(reading_, region_, edges=edges)
    return {'key': key, 'region': region_, 'reading': reading_, 'edges': edges, 'rows': rows}


def triples(rows):
    return [(w['text'], w['start'], w['end']) for row in rows for w in row['asr_words']]


# Four contiguous measured words; only the last has its midpoint inside the owned core (left edge), and the mirror (right edge).
LEFT = reading(('we', 1.0, 1.5), ('will', 1.6, 2.1), ('go', 2.2, 2.7), ('home', 2.8, 3.4))
LEFT_REGION = region(10., 20., 13., 20.)
RIGHT = reading(('we', 6.6, 7.2), ('will', 7.3, 7.8), ('go', 7.9, 8.4), ('home', 8.5, 9.0))
RIGHT_REGION = region(10., 20., 10., 17.)


class OffsetTests(unittest.TestCase):
    def assert_offsets(self, rows):
        for row in rows:
            self.assertTrue(offsets_hold(row), row)
            for word in row['asr_words']:
                self.assertEqual(row['source'][word['source_start']:word['source_end']], word['text'])
            # The coordinator's own reconstruction (app/source_units.spans) agrees with every attached offset.
            self.assertEqual(source_units.spans(row), [(w['source_start'], w['source_end']) for w in row['asr_words']])

    def test_latin_words_and_moved_punctuation(self):
        rows = timed_rows(reading(('Il', 0., .2), ('pleut', .2, .5), ('.Mais', .6, .9), ('non.', .9, 1.2),
                                  text='Il pleut. Mais non.'), region(0., 5.))
        self.assertEqual([r['source'] for r in rows], ['Il pleut.', 'Mais non.'])
        self.assert_offsets(rows)

    def test_standalone_punctuation_after_a_space_keeps_exact_offsets(self):
        rows = timed_rows(reading(('Hola', 0., .3), (',', .3, .35), ('amigo.', .4, .8)), region(0., 5.))
        self.assertEqual(rows[0]['source'], 'Hola, amigo.')
        self.assert_offsets(rows)
        self.assertEqual([(w['source_start'], w['source_end']) for w in rows[0]['asr_words']], [(0, 4), (4, 5), (6, 12)])

    def test_joined_native_pieces_are_one_word_with_its_pieces_kept(self):
        rows = timed_rows(reading(("don", 0., .2), ("'t", .2, .3), ('go.', .35, .6), text="don't go."), region(0., 5.))
        self.assertEqual(rows[0]['source'], "don't go.")
        self.assertEqual(rows[0]['asr_words'][0]['text'], "don't")
        self.assertEqual(len(rows[0]['asr_words'][0]['native_pieces']), 2)
        self.assert_offsets(rows)

    def test_chinese_characters_hindi_danda_and_combining_marks(self):
        zh = timed_rows(reading(('今', 0., .2), ('天', .2, .4), ('很', .4, .6), ('好。', .6, .9), text='今天很好。'),
                        region(0., 5., language='zh', reader=READERS['zh']))
        self.assertEqual(zh[0]['source'], '今天很好。')
        self.assert_offsets(zh)
        hi = timed_rows(reading(('मैं', 0., .3), ('घर', .4, .7), ('।', .7, .75), text='मैं घर ।'),
                        region(0., 5., language='hi', reader=READERS['hi']))
        self.assertEqual(hi[0]['source'], 'मैं घर।')
        self.assert_offsets(hi)
        ta = timed_rows(reading(('வணக்கம்', 0., .5), ('நண்பா.', .6, 1.)), region(0., 5., language='ta', reader=READERS['ta']))
        self.assert_offsets(ta)

    def test_offsets_are_python_indices_of_the_stored_text_not_a_normalized_copy(self):
        decomposed = 'Café ouvert.'
        rows = timed_rows(reading(('Café', 0., .4), ('ouvert.', .5, .9), text=decomposed), region(0., 5.))
        self.assertEqual(rows[0]['source'], decomposed)
        self.assertEqual((rows[0]['asr_words'][0]['source_start'], rows[0]['asr_words'][0]['source_end']), (0, 5))

    def test_ambiguous_or_stale_offsets_are_never_kept(self):
        self.assertIsNone(text_offsets('a b', [{'text': 'a'}, {'text': 'c'}]))
        self.assertIsNone(text_offsets('a b c', [{'text': 'a'}, {'text': 'b'}]))           # text left over
        self.assertIsNone(text_offsets('a b', [{'text': ' a'}, {'text': 'b'}]))
        row = timed_rows(reading(('Hello', 0., .4), ('there.', .5, .9)), region(0., 5.))[0]
        changed = {**row, 'source': 'Hallo there.'}
        self.assertFalse(offsets_hold(changed))
        refreshed = refresh_text_offsets(changed)
        self.assertTrue(all('source_start' not in w for w in refreshed['asr_words']))      # 'Hello' no longer reproduces the text
        self.assertEqual(triples([refreshed]), triples([row]))                                # times and words untouched
        renewed = refresh_text_offsets({**row, 'source': 'Hello   there.'})
        self.assertTrue(offsets_hold(renewed))
        self.assertEqual(renewed['asr_words'][1]['source_start'], 8)

    def test_edges_argument_never_changes_the_returned_rows(self):
        for reading_, region_ in ((LEFT, LEFT_REGION), (RIGHT, RIGHT_REGION)):
            self.assertEqual(timed_rows(reading_, region_), timed_rows(reading_, region_, edges={}))


class EdgeRunTests(unittest.TestCase):
    def test_prefix_and_suffix_runs_are_collected_nearest_first(self):
        edges = {}
        rows = timed_rows(LEFT, LEFT_REGION, edges=edges)
        self.assertEqual([r['source'] for r in rows], ['home'])
        self.assertEqual([w['text'] for w in edges['prefix']], ['go', 'will', 'we'])
        self.assertEqual(edges['prefix_stop'], 'reading_edge')
        self.assertEqual(edges['suffix'], [])
        self.assertEqual((edges['prefix'][0]['start'], edges['prefix'][0]['end']), (12.2, 12.7))     # absolute, as measured
        edges = {}
        timed_rows(RIGHT, RIGHT_REGION, edges=edges)
        self.assertEqual([w['text'] for w in edges['suffix']], ['will', 'go', 'home'])

    def test_runs_stop_at_an_utterance_end_a_pause_and_a_zero_length_outer_edge(self):
        cases = {
            'utterance_boundary': reading(('Stop.', 1.0, 1.4), ('we', 1.5, 2.0), ('go', 2.1, 2.6), ('home', 2.8, 3.4)),
            'pause': reading(('we', .1, .4), ('will', .5, .9), ('go', 2.2, 2.7), ('home', 2.8, 3.4)),
            'zero_length_edge': reading(('we', 1.9, 1.9), ('will', 2.0, 2.1), ('go', 2.2, 2.7), ('home', 2.8, 3.4)),
        }
        expected = {'utterance_boundary': ['go', 'we'], 'pause': ['go'], 'zero_length_edge': ['go', 'will']}
        for stop, reading_ in cases.items():
            with self.subTest(stop=stop):
                edges = {}
                timed_rows(reading_, LEFT_REGION, edges=edges)
                self.assertEqual(edges['prefix_stop'], stop)
                self.assertEqual([w['text'] for w in edges['prefix']], expected[stop])

    def test_a_row_ending_a_sentence_has_no_suffix(self):
        edges = {}
        timed_rows(reading(('Done.', 6.6, 7.2), ('next', 7.3, 7.8)), RIGHT_REGION, edges=edges)
        self.assertEqual((edges['suffix'], edges['suffix_stop']), ([], 'utterance_boundary'))

    def test_without_a_core_nothing_is_collected_and_the_reading_still_fails(self):
        edges = {}
        with self.assertRaisesRegex(ValueError, 'utanför eget ljudområde'):
            timed_rows(reading(('we', 1.0, 1.5)), LEFT_REGION, edges=edges)
        self.assertFalse(edges['core'])


class ResolveTests(unittest.TestCase):
    def resolve(self, proposals, rows=None, **kwargs):
        rows = [r for p in proposals for r in p['rows']] if rows is None else rows
        return boundary_words.resolve(proposals, rows, **kwargs)

    def test_free_and_supported_left_side_renders_all_four_words_once(self):
        p = proposal('a', LEFT, LEFT_REGION)
        rows, report = self.resolve([p], units=[unit(10., 13.), unit(13., 20.)])
        self.assertEqual([r['source'] for r in rows], ['we will go home'])
        self.assertEqual(triples(rows), [('we', 11.0, 11.5), ('will', 11.6, 12.1), ('go', 12.2, 12.7), ('home', 12.8, 13.4)])
        self.assertEqual((report['extended'], report['recovered_words'], report['findings']), (1, 3, []))
        self.assertTrue(offsets_hold(rows[0]))
        self.assertEqual(rows[0]['asr_source_sha256'], source_units.digest('we will go home'))

    def test_mirror_right_side(self):
        p = proposal('a', RIGHT, RIGHT_REGION)
        rows, report = self.resolve([p], units=[unit(10., 20.)])
        self.assertEqual([r['source'] for r in rows], ['we will go home'])
        self.assertEqual(report['recovered_words'], 3)

    def test_occupied_or_language_conflicting_side_moves_no_word(self):
        occupied = {'start': 11.4, 'end': 12.8, 'source': 'they left', 'source_reader': EN['id'],
                    'asr_words': [{'text': 'they', 'start': 11.4, 'end': 12.0}, {'text': 'left', 'start': 12.1, 'end': 12.8}]}
        cases = {
            'neighbor_disagrees': dict(units=[unit(10., 20.)], extra=[occupied]),
            'language_barrier': dict(units=[unit(10., 13., 'es'), unit(13., 20.)], extra=[]),
            'native_language_conflict': dict(units=[unit(10., 20., native_observations=[
                {'start': 11.9, 'end': 12.8, 'language': 'de', 'language_probability': .95}])], extra=[]),
            'unverified_language_area': dict(units=[unit(10., 13., None, 'unconfirmed_gap'), unit(13., 20.)], extra=[]),
            'unsupported': dict(units=[unit(13., 20.)], extra=[]),
        }
        for reason, case in cases.items():
            for name, (reading_, region_, side) in {'left': (LEFT, LEFT_REGION, 'prefix'),
                                                    'right': (RIGHT, RIGHT_REGION, 'suffix')}.items():
                if name == 'right':     # mirror the blocking area onto the right edge
                    case = {**case, 'units': [unit(10., 17.)] + [{**u, 'start': 30. - u['end'], 'end': 30. - u['start'],
                                                                   **({'native_observations': [{**o, 'start': 30. - o['end'], 'end': 30. - o['start']}
                                                                                               for o in u['native_observations']]}
                                                                      if u.get('native_observations') else {})}
                                                                 for u in case['units'] if u['start'] < 13.],
                            'extra': [{**r, 'start': 30. - r['end'], 'end': 30. - r['start'],
                                       'asr_words': [{**w, 'start': 30. - w['end'], 'end': 30. - w['start']} for w in r['asr_words']]}
                                      for r in case['extra']]}
                with self.subTest(reason=reason, side=name):
                    p = proposal('a', reading_, region_)
                    before = copy.deepcopy(p['rows'])
                    rows, report = self.resolve([p], rows=[*p['rows'], *case['extra']], units=case['units'])
                    self.assertEqual([r for r in rows if r in before], before)
                    self.assertEqual(report['extended'], 0)
                    self.assertEqual([(f['kind'], f['reason'], f['side']) for f in report['findings']],
                                     [('unresolved_boundary', reason, side)])
                    self.assertFalse(report['findings'][0]['source_words_approved'])

    def test_a_single_lost_piece_is_recovered_at_the_start_and_the_end(self):
        chars = reading(('今', .6, .9), ('天', .9, 1.2), ('很', 1.2, 1.5), ('好', 1.5, 1.8), text='今天很好')
        zh = dict(language='zh', reader=READERS['zh'])
        for owner, side in (((1.0, 10.), 'prefix'), ((0., 1.5), 'suffix')):
            with self.subTest(side=side):
                p = proposal('a', chars, region(0., 10., *owner, **zh))
                self.assertEqual(len(p['edges'][side]), 1)
                rows, report = self.resolve([p], units=[unit(0., 10., 'zh')])
                self.assertEqual([r['source'] for r in rows], ['今天很好'])
                self.assertEqual(report['recovered_words'], 1)

    def test_a_neighbour_that_already_covers_the_words_wins_and_real_repetitions_elsewhere_stay(self):
        p = proposal('a', LEFT, LEFT_REGION)
        neighbour = {'start': 11.0, 'end': 11.5, 'source': 'we', 'source_reader': EN['id'],
                     'asr_words': [{'text': 'we', 'start': 11.0, 'end': 11.5}]}
        repeat = {'start': 40.0, 'end': 41.5, 'source': 'we will go', 'source_reader': EN['id'],
                  'asr_words': [{'text': 'we', 'start': 40.0, 'end': 40.5}, {'text': 'will', 'start': 40.6, 'end': 41.0},
                                {'text': 'go', 'start': 41.0, 'end': 41.5}]}
        rows, report = self.resolve([p], rows=[*p['rows'], neighbour, repeat], units=[unit(10., 20.)])
        self.assertEqual([r['source'] for r in rows], ['we', 'will go home', 'we will go'])
        self.assertEqual(sorted(triples(rows)).count(('we', 11.0, 11.5)), 1)
        self.assertEqual(report['findings'], [])
        fully = {**neighbour, 'end': 12.7, 'source': 'we will go', 'asr_words': [
            {'text': t, 'start': 11.0 + .6 * i, 'end': [11.5, 12.1, 12.7][i]} for i, t in enumerate(('we', 'will', 'go'))]}
        rows, report = self.resolve([p], rows=[*p['rows'], fully], units=[unit(10., 20.)])
        self.assertEqual([r['source'] for r in rows], ['we will go', 'home'])
        self.assertEqual((report['extended'], report['findings']), (0, []))
        self.assertEqual(report['decisions'][0]['decision'], 'covered_by_neighbor')
        # A window seam: the neighbour timed the same word 0.12 s differently. It still renders it; nothing is added or reported.
        shifted = {**neighbour, 'start': 12.08, 'end': 12.82, 'source': 'go.', 'asr_words': [{'text': 'go.', 'start': 12.08, 'end': 12.82}]}
        p = proposal('a', LEFT, LEFT_REGION)
        rows, report = self.resolve([p], rows=[*p['rows'], shifted], units=[unit(10., 20.)])
        self.assertEqual(([r['source'] for r in rows], report['findings']), (['go.', 'home'], []))

    def test_two_claims_on_the_same_audio_never_depend_on_processing_order(self):
        left = reading(('alpha', 4.0, 4.6), ('beta', 5.0, 5.5))
        right_near = reading(('beta', 0., .5), ('gamma', 1.0, 1.5))       # gap 0.5 s, left gap 0.4 s
        right_tie = reading(('beta', 0., .5), ('gamma', .9, 1.4))         # gap 0.4 s: a tie
        for right_reading, expected, reason in ((right_near, ['alpha beta', 'gamma'], None),
                                                (right_tie, ['alpha', 'gamma'], 'competing_identical_claims')):
            outcomes = []
            for order in (0, 1):
                l = proposal('L', left, region(0., 10., 0., 5.))
                r = proposal('R', right_reading, region(5., 15., 6., 15.))
                rows, report = self.resolve([l, r][::1 if order == 0 else -1], units=[unit(0., 15.)])
                outcomes.append(([x['source'] for x in rows], sorted(f['id'] for f in report['findings'])))
                self.assertEqual([x['source'] for x in rows], expected)
                self.assertEqual({f['reason'] for f in report['findings']}, {reason} if reason else set())
            self.assertEqual(outcomes[0], outcomes[1])

    def test_conflicting_claims_keep_the_ordinary_result_on_both_sides(self):
        l = proposal('L', reading(('alpha', 4.0, 4.6), ('beta', 5.0, 5.5)), region(0., 10., 0., 5.))
        r = proposal('R', reading(('bet', 0., .5), ('gamma', 1.0, 1.5)), region(5., 15., 6., 15.))
        rows, report = self.resolve([l, r], units=[unit(0., 15.)])
        self.assertEqual([x['source'] for x in rows], ['alpha', 'gamma'])
        self.assertEqual(sorted((f['reason'], f['side']) for f in report['findings']),
                         [('conflicting_claims', 'prefix'), ('conflicting_claims', 'suffix')])

    def test_speaker_identity_across_a_disputed_edge(self):
        cases = ((None, 1, 'unknown_speaker_at_disputed_edge'), (0, 1, 'other_speaker'), (1, None, 'unknown_speaker_at_disputed_edge'),
                 (0, 0, None))
        for own, other, reason in cases:
            with self.subTest(own=own, other=other):
                region_ = {**LEFT_REGION, **({'speaker': own} if own is not None else {})}
                p = proposal('a', LEFT, region_)
                units = [unit(10., 13., **({'speaker': other} if other is not None else {})), unit(13., 20.)]
                rows, report = self.resolve([p], units=units)
                self.assertEqual([f['reason'] for f in report['findings']], [reason] if reason else [])
                if reason is None:
                    self.assertEqual(rows[0]['speaker'], 0)        # speaker 0 is a speaker
                    self.assertEqual(rows[0]['source'], 'we will go home')

    def test_another_owner_is_compared_same_reader_free_audio_may_be_assigned_other_language_may_not(self):
        p = proposal('a', LEFT, LEFT_REGION)
        rows, report = self.resolve([p], units=[unit(13., 20.)], owners=[region(10., 13.)])
        self.assertEqual(report['findings'][0]['reason'], 'unknown_speaker_at_disputed_edge')
        same = region(10., 13., language='en', speaker=0)
        p = proposal('a', LEFT, dict(LEFT_REGION, speaker=0))
        rows, report = self.resolve([p], units=[unit(13., 20.)], owners=[same])
        self.assertEqual(rows[0]['source'], 'we will go home')
        self.assertEqual(report['decisions'][0]['checks'][0]['detail'][0]['language'], 'en')
        other = region(10., 13., language='de', reader=READERS['de'])
        rows, report = self.resolve([proposal('a', LEFT, LEFT_REGION)], units=[unit(10., 20.)], owners=[other])
        self.assertEqual([f['reason'] for f in report['findings']], ['other_language_owner'])
        self.assertEqual(rows[0]['source'], 'home')

    def test_a_control_clip_never_widens_its_own_evidence(self):
        p = proposal('a', LEFT, {**LEFT_REGION, 'control_clip': True})
        rows, report = self.resolve([p], units=[unit(10., 20.)])
        self.assertEqual(([r['source'] for r in rows], report['findings']), (['home'], []))
        self.assertEqual(report['decisions'][0]['decision'], 'control_clip')

    def test_forbidden_interval_and_failed_validation_keep_the_ordinary_rows(self):
        p = proposal('a', LEFT, LEFT_REGION)
        rows, report = self.resolve([p], units=[unit(10., 20.)], forbidden=[(11.8, 12.0)])
        self.assertEqual(([r['source'] for r in rows], [f['reason'] for f in report['findings']]), (['home'], ['forbidden_interval']))
        p = proposal('a', LEFT, LEFT_REGION)
        rows, report = self.resolve([p], units=[unit(10., 20.)], validate=Mock(side_effect=ValueError('Tiderna är fel.')))
        self.assertEqual([r['source'] for r in rows], ['home'])
        self.assertEqual([f['reason'] for f in report['findings']], ['rerun_rejected'])
        self.assertEqual(report['extended'], 0)

    def test_no_new_overlap_and_no_squeezed_times(self):
        p = proposal('a', LEFT, LEFT_REGION)
        other_speaker = {'start': 10.5, 'end': 11.05, 'source': 'Hi.', 'source_reader': EN['id'], 'asr_words': []}
        rows, report = self.resolve([p], rows=[*p['rows'], other_speaker], units=[unit(10., 20.)])
        self.assertEqual([f['reason'] for f in report['findings']], ['overlaps_existing_rows'])
        self.assertEqual(triples([r for r in rows if r['source'] == 'home']), [('home', 12.8, 13.4)])

    def test_resolution_is_idempotent(self):
        for units in ([unit(10., 20.)], [unit(13., 20.)]):          # once approved, once blocked
            with self.subTest(blocked=len(units) == 1 and units[0]['start'] == 13.):
                p = proposal('a', LEFT, LEFT_REGION)
                rows, report = self.resolve([p], units=units)
                again, report2 = boundary_words.resolve([{**p, 'rows': report['rows_by_key']['a']}], rows, units=units)
                self.assertEqual(again, rows)
                self.assertEqual([f['id'] for f in report2['findings']], [f['id'] for f in report['findings']])
                merged = boundary_words.merge_findings(report['findings'], report2['findings'])
                self.assertEqual(merged, report['findings'])


class UnreadSpeechTests(unittest.TestCase):

    def run_read(self, rows, units, result):
        worker = Mock()
        worker.SourceQualityError = type('SourceQualityError', (Exception,), {})
        worker.read_language_region.return_value = result
        plan = {'readings': []}
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(unread_speech, 'align_result', side_effect=lambda *args: args[-1]):
            summary = unread_speech.read_unread_speech(worker, {'id': 1}, Path('m'), Mock(), 'cpu', Path('w'),
                                                            units, rows, plan, folder, 60.)
        return summary, plan, worker

    # the reread region owns 10-11 and decodes from 9.5; "so we" lies before the owned audio
    RESULT = reading(('so', 0., .15), ('we', .15, .3), ('go', .4, .9), ('now.', 1.0, 1.4))
    HELLO = {'start': 8.0, 'end': 9.0, 'source': 'Hello.', 'source_reader': EN['id'], 'source_language': 'en',
             'asr_words': [{'text': 'Hello.', 'start': 8.0, 'end': 9.0}]}

    def test_free_supported_prefix_is_recovered_once(self):
        rows = [dict(self.HELLO)]
        summary, plan, worker = self.run_read(rows, [unit(8., 10.), unit(10., 11.)], self.RESULT)
        self.assertEqual([r['source'] for r in rows], ['Hello.', 'so we go now.'])
        self.assertEqual(triples(rows[1:]), [('so', 9.5, 9.65), ('we', 9.65, 9.8), ('go', 9.9, 10.4), ('now.', 10.5, 10.9)])
        self.assertEqual((summary['boundary']['extended'], summary['boundary']['recovered_words'], summary['boundary']['unresolved']),
                         (1, 2, 0))
        self.assertEqual(plan['boundary_findings'], [])
        self.assertEqual(worker.read_language_region.call_count, 1)

    def test_blocked_prefix_is_reported_not_recovered(self):
        they = {'start': 9.4, 'end': 9.85, 'source': 'They', 'source_reader': EN['id'], 'source_language': 'en',
                'asr_words': [{'text': 'They', 'start': 9.4, 'end': 9.85}]}
        rows = [dict(self.HELLO), they]
        summary, plan, worker = self.run_read(rows, [unit(8., 10.), unit(10., 11.)], self.RESULT)
        self.assertEqual([r['source'] for r in rows], ['Hello.', 'They', 'go now.'])
        self.assertEqual((summary['boundary']['extended'], summary['boundary']['unresolved']), (0, 1))
        self.assertEqual(summary['long_recovered'], 0)
        self.assertEqual([(f['reason'], f['side'], [w['text'] for w in f['words']]) for f in plan['boundary_findings']],
                         [('neighbor_disagrees', 'prefix', ['we', 'so'])])
        self.assertEqual(worker.read_language_region.call_count, 1)

    def test_no_boundary_run_leaves_the_old_summary_shape(self):
        rows = [dict(self.HELLO)]
        summary, plan, _ = self.run_read(rows, [unit(8., 10.), unit(10., 11.)], reading(('go', .6, .9), ('now.', 1.0, 1.4)))
        self.assertNotIn('boundary', summary)
        self.assertNotIn('boundary_findings', plan)


if __name__ == '__main__':
    unittest.main()
