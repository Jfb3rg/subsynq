import unittest
from unittest.mock import patch

import standard_edges as edges
import specialist_reread
import unread_speech
import language_regions
from asr_windows import validate_episode_segments

READER = 'whisper-es-specialist'
SPANISH = 'whisper-spanish'               # the installed Spanish reader id (language_readers.READERS['es'])


def word(text, start, end):
    return {'text': text, 'start': start, 'end': end}


def row(id_, source, start, end, words, reader=READER, language='es', **extra):
    return {'id': id_, 'source': source, 'start': start, 'end': end, 'asr_words': words,
            'source_reader': reader, 'source_language': language, **extra}


def boundary(id_, side, owner, words, reader=READER, language='es', status='unresolved', reason='disputed'):
    return {'id': id_, 'status': status, 'side': side, 'owner_start': owner[0], 'owner_end': owner[1], 'reader': reader,
            'language': language, 'speaker': None, 'reason': reason, 'words': [dict(w) for w in words]}


def job(findings, duration=120.0, **plan):
    return {'id': 7, 'audio_stream': 0, 'language_reader_plan': {'boundary_findings': findings, **plan},
            'reading_context': {'duration': duration}}


def voice(name, text, role='witness', valid=True, words=(), kind='asr'):
    return {'role': role, 'name': name, 'text': text, 'valid': valid, 'words': list(words), 'kind': kind}


class Worker:
    def __init__(self):
        self.validated = 0

    def validate_episode_segments(self, rows):
        self.validated += 1
        return validate_episode_segments(sorted(rows, key=lambda r: (r['start'], r['end'])))


ROW_WORDS = [word('vamos', 10.0, 10.4), word('a', 10.45, 10.5), word('casa', 10.6, 11.5)]
SOUGHT = [word('ahora', 9.4, 9.9)]
HEARD = [word('ahora', 9.4, 9.9)] + ROW_WORDS


def rows_one(**extra):
    return [row(1, 'vamos a casa', 10.0, 11.5, [dict(w) for w in ROW_WORDS], **extra)]


def run(j, rows, reader=None, **options):
    queue = edges.build_queue(j, rows)
    return edges.run(Worker(), j, rows, read_windows=reader, queue=queue, **options), queue


def recorder(calls, answer=lambda key: []):
    def read(j, rows, requests):
        calls.append(dict(requests))
        return {k: answer(k) for k in requests}
    return read


# ---------------------------------------------------------------------------------------------------------------- small overlaps

def qrow(source, start, end, words, step=.02, origin=0.0, base='track-0', reader=SPANISH):
    out = row(None, source, start, end, words, reader=reader)
    if step is not None:
        out['time_quantization'] = {'step': step, 'origin': origin, 'base': base}
    return out


def neighbour():
    return qrow('uno', 72.9, 73.58, [word('uno', 72.9, 73.58)])            # 73.58 lies on the 20 ms grid from 0


def newcomer(overlap, step=.02, text='dos', **options):
    start = round(73.58 - overlap, 6)
    return qrow(text, start, 74.2, [word(text, start, 74.2)], step=step, origin=start, **options)


class SmallOverlap(unittest.TestCase):
    def fit(self, new, *existing):
        decisions = []
        old = [dict(r, asr_words=[dict(w) for w in r['asr_words']]) for r in existing]
        kept, dropped = language_regions.fitting_rows([new], list(existing), decisions=decisions)
        self.assertEqual(old, list(existing))                     # the neighbour is never moved
        return kept, dropped, decisions

    def test_1_ms_is_the_unchanged_global_tolerance(self):
        new = newcomer(.001, step=None)                           # no declared quantization at all
        kept, dropped, decisions = self.fit(new, neighbour())
        self.assertEqual((len(kept), dropped, decisions), (1, [], []))
        self.assertEqual(kept[0]['start'], 73.579)                # measured times kept

    def test_2_9_10_ms_at_20_ms_step_recheck_on_common_time_base(self):
        for ms in (2, 9, 10):
            new = newcomer(ms / 1000)
            kept, dropped, decisions = self.fit(new, neighbour())
            self.assertEqual((len(kept), dropped), (1, []), ms)
            self.assertEqual(decisions[0]['verdict'], 'recheck_ok')
            self.assertEqual((kept[0]['start'], kept[0]['asr_words'][0]['start']), (73.58, 73.58))
            self.assertEqual(kept[0]['asr_words'][0]['measured_start'], new['start'])    # the measurement stays beside it
            self.assertEqual(kept[0]['asr_words'][0]['text'], 'dos')                      # no word added or changed
            validate_episode_segments([neighbour(), kept[0]])

    def test_11_ms_at_20_ms_step_is_refused(self):
        kept, dropped, decisions = self.fit(newcomer(.011), neighbour())
        self.assertEqual((kept, decisions[0]['verdict']), ([], 'overlap_exceeds_quantization'))

    def test_unknown_resolution_or_other_time_base_gives_no_exception(self):
        unknown = newcomer(.002)
        del unknown['time_quantization']
        self.assertEqual(self.fit(unknown, neighbour())[2][0]['verdict'], 'unknown_resolution')
        other = neighbour()
        other['time_quantization'] = {'step': .02, 'origin': 0.0}             # no base: unknown
        self.assertEqual(self.fit(newcomer(.002), other)[2][0]['verdict'], 'unknown_resolution')
        self.assertEqual(self.fit(newcomer(.002, base='track-1'), neighbour())[2][0]['verdict'], 'no_common_time_base')

    def test_only_the_neighbour_could_make_room_so_it_is_refused(self):
        kept, _, decisions = self.fit(newcomer(.002, step=.001), neighbour())     # our own step is finer than the overlap
        self.assertEqual((kept, decisions[0]['verdict']), ([], 'remaining_overlap'))

    def test_off_grid_measurement_is_no_known_quantization(self):
        new = newcomer(.002)
        new['time_quantization']['origin'] = new['start'] + .007
        self.assertEqual(self.fit(new, neighbour())[2][0]['verdict'], 'off_grid')

    def test_duplicate_is_never_introduced_but_real_repetition_is_kept(self):
        kept, _, decisions = self.fit(newcomer(.005, text='uno'), neighbour())    # same word on the same audio
        self.assertEqual((kept, decisions[0]['verdict']), ([], 'duplicate_word'))
        for overlap in (.051, .302):
            kept, dropped, decisions = self.fit(newcomer(overlap, text='uno'), neighbour())
            self.assertEqual((kept, decisions[0]['verdict']), ([], 'overlap_exceeds_quantization'))
        repeat = qrow('uno', 73.6, 74.0, [word('uno', 73.6, 74.0)])                # its own times after the first one
        kept, dropped, decisions = self.fit(repeat, neighbour())
        self.assertEqual((kept, decisions), ([repeat], []))

    def test_two_sides_each_rechecked_and_containment_refused(self):
        after = qrow('tres', 74.19, 75.0, [word('tres', 74.19, 75.0)], origin=74.19)
        start = 73.578
        middle = qrow('dos', start, 74.198, [word('dos', start, 74.198)], origin=start)
        kept, _, decisions = self.fit(middle, neighbour(), after)
        self.assertEqual([d['verdict'] for d in decisions], ['recheck_ok'])
        self.assertEqual((kept[0]['start'], kept[0]['end']), (73.58, 74.19))
        self.assertEqual((kept[0]['asr_words'][0]['measured_start'], kept[0]['asr_words'][0]['measured_end']), (73.578, 74.198))
        inside = qrow('dos', 73.0, 73.5, [word('dos', 73.0, 73.5)])
        self.assertEqual(self.fit(inside, neighbour())[2][0]['verdict'], 'overlap_exceeds_quantization')

    def test_a_second_word_in_the_overlap_is_a_remaining_overlap(self):
        old = qrow('uno dos', 72.9, 73.58, [word('uno', 72.9, 73.575), word('dos', 73.575, 73.58)])
        new = newcomer(.008, text='tres')
        self.assertEqual(self.fit(new, old)[2][0]['verdict'], 'remaining_overlap')


# ---------------------------------------------------------------------------------------------------------------- the queue

class Registration(unittest.TestCase):
    def test_track_language_owner_boundary_side_position_and_basis_version(self):
        j = job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)])
        placed, unplaced = edges.build_queue(j, rows_one())
        entry = placed[0]
        self.assertEqual((entry['track'], entry['language'], entry['owner_start'], entry['owner_end'], entry['boundary_id'],
                          entry['side'], entry['method']), (0, 'es', 9.0, 11.5, 'b1', 'start', 'edges-576-v1'))
        self.assertEqual(entry['word_position'], {'side': 'start', 'first': -1, 'count': 1, 'relative_to': 'row_words'})
        self.assertEqual((entry['anchor_start'], entry['anchor_end']), (10.0, 10.5))
        moved = job([boundary('b1', 'prefix', (9.0, 11.5), [word('ahora', 9.41, 9.9)])])
        self.assertNotEqual(edges.build_queue(moved, rows_one())[0][0]['basis_version'], entry['basis_version'])
        self.assertEqual(edges.build_queue(j, rows_one())[0][0]['basis_version'], entry['basis_version'])

    def test_unplaced_keeps_its_position_without_a_row_id(self):
        _, unplaced = edges.build_queue(job([boundary('b1', 'prefix', (30.0, 31.0), SOUGHT)]), rows_one())
        self.assertEqual((unplaced[0]['id'], unplaced[0]['placement']), (None, 'no_owner'))
        self.assertEqual(unplaced[0]['word_position']['relative_to'], 'finding')
        self.assertTrue(unplaced[0]['basis_version'])


class Window(unittest.TestCase):
    def test_window_follows_words_and_anchors_never_the_whole_owner(self):
        calls = []
        reader = recorder(calls, lambda k: [voice(READER, 'ahora', role='selected', words=HEARD), voice('qwen3-asr', 'ahora')])
        report, (placed, _) = run(job([boundary('b1', 'prefix', (0.0, 60.0), SOUGHT)]), rows_one(), reader)
        self.assertEqual([list(c)[0][:2] for c in calls], [(7.4, 12.5), (5.4, 14.5)])    # 2 s, then once 4 s per side
        self.assertEqual(report['windows_used'], 2)
        self.assertTrue(placed[0]['expanded'])

    def test_expansion_happens_at_most_once(self):
        calls = []
        reader = recorder(calls, lambda k: [voice(READER, 'nada', role='selected', words=HEARD), voice('qwen3-asr', 'nada')])
        run(job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)]), rows_one(), reader)
        self.assertEqual(len(calls), 2)


class ImpossibleChanges(unittest.TestCase):
    def check(self, rows, finding, reason):
        calls = []
        report, (placed, _) = run(job([finding]), rows, recorder(calls))
        self.assertEqual((calls, placed[0]['unclear_reason'], report['windows_used']), ([], reason, 0))

    def test_no_window_for_a_change_that_could_never_be_applied(self):
        f = boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)
        self.check(rows_one(confirmed_source_words=True), f, 'protected_by_vote')
        self.check(rows_one(punctuated_source='x'), f, 'punctuated_source')
        self.check(rows_one(), boundary('b1', 'prefix', (9.7, 11.5), SOUGHT), 'outside_owner')
        other = row(5, 'hola', 9.3, 9.95, [word('hola', 9.3, 9.95)], reader='parakeet-en-v2', language='en')
        self.check(rows_one() + [other], f, 'neighbor_overlap')
        unmeasured = [row(1, 'vamos a casa', 10.0, 11.5, [word('vamos', 10.0, 10.4), word('casa', 10.6, 11.5)])]
        self.check(unmeasured, f, 'anchor_unmeasured')

    def test_confirmation_of_rendered_words_needs_no_change_and_is_still_read(self):
        rows = [row(1, 'ahora vamos a casa', 9.4, 11.5, [dict(w) for w in HEARD], confirmed_source_words=True)]
        calls = []
        reader = recorder(calls, lambda k: [voice(READER, 'ahora vamos a', role='selected', words=HEARD),
                                            voice('qwen3-asr', 'ahora vamos a')])
        report, (placed, _) = run(job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)]), rows, reader)
        self.assertEqual((len(calls), placed[0]['state']), (1, 'acoustic_confirmed'))


class Budget(unittest.TestCase):
    def test_reserved_before_the_call_shared_with_gap_reads_and_misses_counted(self):
        far = row(2, 'vamos a casa', 70.0, 71.5, [word('vamos', 70.0, 70.4), word('a', 70.45, 70.5), word('casa', 70.6, 71.5)])
        findings = [boundary('b1', 'prefix', (9.0, 11.5), SOUGHT), boundary('b2', 'prefix', (69.0, 71.5), [word('ya', 69.4, 69.9)])]
        j = job(findings, duration=400.0)
        j['_edge_windows_used'] = 11                       # eleven already spent by gap reads in the unread pass
        calls = []
        report, (placed, _) = run(j, rows_one() + [far], recorder(calls, lambda k: [voice(READER, '', role='selected',
                                                                                         valid=False)]))
        self.assertEqual((report['windows_used'], report['window_budget'], len(calls)), (12, 12, 1))
        self.assertEqual(sorted(p['unclear_reason'] for p in placed), ['selected_reader_invalid', 'window_budget_reached'])
        self.assertEqual((j['_edge_window_misses'], report['window_misses']), (1, 1))

    def test_job_cap_is_twelve_including_expansions(self):
        rows, findings = [], []
        for i in range(10):
            t = 30.0 + i * 30
            rows.append(row(i, 'vamos a casa', t, t + 1.5, [word('vamos', t, t + .4), word('a', t + .45, t + .5),
                                                            word('casa', t + .6, t + 1.5)]))
            findings.append(boundary(f'b{i}', 'prefix', (t - 1, t + 1.5), [word('ahora', t - .6, t - .1)]))
        calls = []
        report, (placed, _) = run(job(findings, duration=600.0), rows,
                                  recorder(calls, lambda k: [voice(READER, 'nada', role='selected', words=HEARD)]))
        self.assertEqual((report['window_budget'], report['windows_used']), (12, 12))
        self.assertEqual(sum(len(c) for c in calls), 12)
        self.assertEqual(sum(p.get('expanded', False) for p in placed), 2)


class Voices(unittest.TestCase):
    def test_same_family_is_one_voice_and_two_against_one_disagrees(self):
        f = boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)
        same = lambda k: [voice(READER, 'ahora vamos a', role='selected', words=HEARD),
                          voice('whisper-large-v2', 'ahora vamos a'), voice('whisper-large-v3', 'ahora vamos a')]
        _, (placed, _) = run(job([f]), rows_one(), recorder([], same))
        self.assertEqual(placed[0]['unclear_reason'], 'no_independent_support')
        split = lambda k: [voice(READER, 'ahora vamos a', role='selected', words=HEARD),
                           voice('qwen3-asr', 'pero vamos a')]
        _, (placed, _) = run(job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)]), rows_one(), recorder([], split))
        self.assertEqual(placed[0]['unclear_reason'], 'disagreement')


class Seams(unittest.TestCase):
    def test_184_addition_across_the_seam_is_never_read_or_delivered(self):
        plan = {'seam_joins': [{'start': 112.54, 'end': 112.54, 'status': 'seam_unmatched'}]}
        r = [row(1, 'muy bien', 111.47, 112.33, [word('muy', 111.47, 111.9), word('bien', 111.95, 112.33)])]
        f = boundary('b1', 'suffix', (111.0, 113.5), [word('pues', 112.33, 112.5), word('nada', 112.6, 112.97)])
        calls = []
        report, (placed, _) = run(job([f], **plan), r, recorder(calls))
        self.assertEqual((calls, placed[0]['unclear_reason'], placed[0]['status']), ([], 'blocked_interval', 'open'))

    def test_context_may_cross_a_seam_where_the_words_do_not(self):
        plan = {'seam_joins': [{'start': 9.0, 'end': 9.0, 'status': 'seam_unmatched'}]}
        calls = []
        run(job([boundary('b1', 'prefix', (9.2, 11.5), SOUGHT)], **plan), rows_one(), recorder(calls))
        self.assertEqual(list(calls[0])[0][:2], (7.4, 12.5))


class FourFindingsOf575(unittest.TestCase):
    def test_kept_without_text_flag_with_visible_reasons_and_separate_counts(self):
        r = rows_one()
        findings = [boundary('n1', 'suffix', (40.0, 41.0), [word('pues', 41.2, 41.5)]),
                    boundary('n2', 'prefix', (50.0, 51.0), [word('y', 49.5, 49.8)]),
                    boundary('n3', 'suffix', (60.0, 61.0), [word('ya', 61.1, 61.3)]),
                    boundary('f1', 'prefix', (9.0, 11.5), SOUGHT)]
        j = job(findings, boundary_forbidden=[(9.5, 9.6)])
        calls = []
        report, (placed, unplaced) = run(j, r, recorder(calls))
        self.assertEqual((len(placed), len(unplaced), calls, report['windows_used']), (1, 3, [], 0))
        self.assertEqual(placed[0]['unclear_reason'], 'blocked_interval')
        self.assertEqual({u['unclear_reason'] for u in unplaced}, {'gap_not_read'})
        self.assertEqual((report['counts']['unplaced'], report['counts']['still_unclear']), (3, 1))
        limit = specialist_reread.source_limit(placed + unplaced, [x['id'] for x in r])
        self.assertEqual((limit['unresolved'], limit['unplaced'], limit['original']), (1, 3, 1))
        self.assertTrue(limit['refuses'])


class SourceLimit(unittest.TestCase):
    def test_exact_third_passes_and_over_a_third_stops(self):
        ids = list(range(9))
        three = [{'id': i, 'status': 'open'} for i in range(3)]
        self.assertFalse(specialist_reread.source_limit(three, ids)['refuses'])
        four = three + [{'id': 3, 'status': 'unresolved'}, {'id': 3, 'status': 'open'}]    # one id counted once
        self.assertTrue(specialist_reread.source_limit(four, ids)['refuses'])
        noise = three + [{'id': None, 'status': 'unplaced'}, {'id': None, 'status': 'open'}, {'id': 99, 'status': 'open'}]
        out = specialist_reread.source_limit(noise, ids)
        self.assertEqual((out['unresolved'], out['unplaced'], out['refuses']), (3, 2, False))
        self.assertEqual(specialist_reread.remaining_ids(noise), {0, 1, 2, 99})              # never None


# ---------------------------------------------------------------------------------------------------------------- gap reads

class Models:
    def __init__(self):
        self.released = 0

    def release_whisper(self):
        self.released += 1

    def release_qwen(self):
        pass


class GapWorker(Worker):
    class SourceQualityError(Exception):
        pass

    def __init__(self, answer):
        super().__init__()
        self.answer, self.calls = answer, []

    def check_cancelled(self, job_id):
        pass

    def update_job(self, *args, **kwargs):
        pass

    def release_cloud_gpu_memory(self):
        pass

    def read_language_region(self, job, media, models, device, region, clip, pcm_source=None):
        self.calls.append((region['start'], region['end'], region['owner_start'], region['owner_end']))
        return self.answer(region)


def reading(region, *spoken):
    items = [{'text': t, 'start': round(a - region['start'], 6), 'end': round(b - region['start'], 6)} for t, a, b in spoken]
    return {'text': ' '.join(t for t, _, _ in spoken), 'items': items}


def gap_rows():
    return [row(None, 'vamos a casa', 10.0, 11.5, [dict(w) for w in ROW_WORDS], reader=SPANISH),
            row(None, 'muy bien', 16.0, 17.0, [word('muy', 16.0, 16.4), word('bien', 16.5, 17.0)], reader=SPANISH)]


def gap_findings():
    return [boundary('g1', 'suffix', (12.0, 15.5), [word('ahora', 12.5, 12.9)], reader=SPANISH),
            boundary('g2', 'prefix', (12.0, 15.5), [word('luego', 14.6, 15.0)], reader=SPANISH)]


@patch('specialist_reread._blocked', return_value=None)
class GapReads(unittest.TestCase):
    def setUp(self):
        verifier = patch.object(unread_speech, 'confirm_gap', return_value=None)
        self.confirm = verifier.start()
        self.addCleanup(verifier.stop)

    def test_unconfirmed_gap_stays_open(self, _):
        self.confirm.return_value = 'disagreement'
        summary, worker, j, rows, models = self.read(lambda r: reading(r, ('ahora', 12.5, 12.9)))
        self.confirm.assert_called_once()
        self.assertEqual((summary['rows'], summary['misses']), (0, 1))

    def read(self, answer, findings=None, rows=None, units=(), j=None, total=120.0, **plan):
        rows = gap_rows() if rows is None else rows
        j = j or job(gap_findings() if findings is None else findings, duration=total, **plan)
        j['language_reader_plan'].setdefault('readings', [])
        worker, models = GapWorker(answer), Models()
        summary = unread_speech.read_edge_gaps(worker, j, 'media', models, 'cpu', 'audio', list(units), rows,
                                                    j['language_reader_plan'], '/nonexistent', total)
        return summary, worker, j, rows, models

    def test_both_sides_of_one_gap_share_one_reading_and_keep_separate_decisions(self, _):
        heard = lambda region: reading(region, ('ahora', 12.5, 12.9), ('luego', 14.6, 15.0))
        summary, worker, j, rows, models = self.read(heard)
        self.assertEqual(worker.calls, [(10.5, 17.0, 11.5, 16.0)])          # 2 s context, owner = the free gap only
        findings = j['language_reader_plan']['boundary_findings']
        self.assertEqual([(f['status'], f.get('resolved_by'), f['gap_check']['status']) for f in findings],
                         [('resolved', 'unread_gap_row', 'rendered')] * 2)
        self.assertIsNot(findings[0]['gap_check'], findings[1]['gap_check'])
        self.assertEqual((summary['reads'], summary['rendered'], j['_edge_windows_used'], models.released), (1, 2, 1, 1))
        self.assertEqual(len(rows), 2 + summary['rows'])
        self.assertTrue(all(r.get('source_reader') == SPANISH for r in rows))
        # The source review then sees no open edge and re-verifies the settled ones against the current rows.
        self.assertEqual(edges.build_queue(j, rows), ([], []))

    def test_changed_row_reopens_a_settled_gap_finding(self, _):
        summary, worker, j, rows, _ = self.read(lambda region: reading(region, ('ahora', 12.5, 12.9), ('luego', 14.6, 15.0)))
        for number, item in enumerate(rows):
            item['id'] = number                                                    # numbered before the source review
        new = next(r for r in rows if r['start'] >= 12.0 and r['end'] <= 16.0)
        new['asr_words'] = [w for w in new['asr_words'] if w['text'] != 'ahora']
        placed, unplaced = edges.build_queue(j, rows)
        reopened = [e for e in placed + unplaced if e.get('reopened')]
        self.assertEqual([e['boundary_id'] for e in reopened], ['g1'])

    def test_weak_audio_is_never_assumed_to_be_speech(self, _):
        summary, worker, j, rows, _ = self.read(lambda region: {'text': '', 'items': []})
        findings = j['language_reader_plan']['boundary_findings']
        self.assertEqual({(f['status'], f['gap_check']['status']) for f in findings}, {('unresolved', 'empty')})
        self.assertEqual((len(rows), summary['misses'], j['_edge_window_misses'], j['_edge_windows_used']), (2, 1, 1, 1))
        # The same gap is never read again (no double work in the gap queue); the source review shows why.
        again, worker2, *_ = self.read(lambda region: self.fail('read again'), j=j, rows=rows)
        self.assertEqual((worker2.calls, again['statuses']), ([], {'already_read': 2}))
        _, unplaced = edges.build_queue(j, rows)
        report = edges.run(Worker(), j, rows, read_windows=recorder([]), queue=(_, unplaced))
        self.assertEqual(report['reasons'], {'gap_already_read': 2})

    def test_other_words_are_new_verified_speech_but_close_nothing(self, _):
        summary, _, j, rows, _ = self.read(lambda region: reading(region, ('otra', 13.0, 13.4), ('cosa', 13.5, 13.9)))
        self.assertEqual(summary['statuses'], {'not_rendered': 2})
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(f['status'] == 'unresolved' for f in j['language_reader_plan']['boundary_findings']))

    def test_overlap_with_an_existing_row_adds_nothing_and_never_moves_it(self, _):
        before = [dict(r) for r in gap_rows()]
        summary, _, j, rows, _ = self.read(lambda region: reading(region, ('ahora', 12.5, 12.9), ('pues', 15.7, 16.05)))
        self.assertEqual((summary['statuses'], rows), ({'dropped_overlap': 2}, before))

    def test_forbidden_seam_and_words_over_it_are_never_delivered(self, _):
        summary, worker, *_ = self.read(lambda region: reading(region, ('luego', 14.6, 15.0)),
                                        boundary_forbidden=[(12.6, 12.7)])
        self.assertEqual(summary['statuses'], {'blocked_interval': 1, 'rendered': 1})
        self.assertEqual(worker.calls, [(12.6, 17.0, 12.6, 16.0)])     # g2 alone is read; the forbidden span bounds nothing else
        plan = {'seam_joins': [{'start': 13.5, 'end': 13.5, 'status': 'seam_unmatched'}]}
        summary, worker, j, rows, _ = self.read(lambda region: reading(region, ('ahora', 12.5, 12.9), ('eh', 13.4, 13.6),
                                                                       ('luego', 14.6, 15.0)), **plan)
        self.assertEqual((summary['statuses'], len(rows)), ({'blocked_words': 2}, 2))

    def test_no_read_for_occupied_language_barrier_budget_or_paused(self, blocked):
        occupied = gap_rows() + [row(None, 'hello', 12.4, 13.0, [word('hello', 12.4, 13.0)], reader='parakeet-en-v2',
                                     language='en')]
        summary, worker, *_ = self.read(lambda region: self.fail('read'), findings=gap_findings()[:1], rows=occupied)
        self.assertEqual((worker.calls, summary['statuses']), ([], {'occupied': 1}))
        units = [{'start': 12.0, 'end': 13.2, 'status': 'candidate', 'language': 'en'}]
        summary, worker, *_ = self.read(lambda region: self.fail('read'), findings=gap_findings()[:1], units=units)
        self.assertEqual((worker.calls, summary['statuses']), ([], {'language_barrier': 1}))
        full = job(gap_findings(), duration=30.0)
        full['_edge_windows_used'] = 2
        summary, worker, j, *_ = self.read(lambda region: self.fail('read'), j=full, total=30.0)
        self.assertEqual((worker.calls, summary['statuses'], j['_edge_windows_used']), ([], {'window_budget_reached': 2}, 2))
        blocked.return_value = 'paused'
        summary, worker, j, *_ = self.read(lambda region: self.fail('read'))
        self.assertEqual((worker.calls, summary['statuses'], j.get('_edge_windows_used', 0)), ([], {'model_paused': 2}, 0))

    def test_unambiguous_neighbour_settles_without_reading(self, _):
        rows = gap_rows() + [row(None, 'pues', 13.1, 14.0, [word('pues', 13.2, 13.5)], reader=SPANISH)]
        f = boundary('g3', 'suffix', (12.0, 13.0), [word('pues', 13.2, 13.5)], reader=SPANISH)
        summary, worker, j, *_ = self.read(lambda region: self.fail('read'), findings=[f], rows=rows)
        self.assertEqual((worker.calls, summary['statuses'], f['status']), ([], {'covered_by_neighbor': 1}, 'resolved'))
        rows[-1]['asr_words'] = [word('pues', 13.3, 13.6)]                     # the neighbour changed: support lost
        placed, unplaced = edges.build_queue(j, rows)
        self.assertEqual([e['boundary_id'] for e in placed + unplaced if e.get('reopened')], ['g3'])

    def test_wired_into_the_unread_speech_pass(self, _):
        j = job(gap_findings())
        plan = j['language_reader_plan']
        plan['readings'] = []
        worker = GapWorker(lambda region: reading(region, ('ahora', 12.5, 12.9), ('luego', 14.6, 15.0)))
        rows = gap_rows()
        for item in rows:
            del item['id']                       # rows of the unread pass have no id yet
        summary = unread_speech.read_unread_speech(worker, j, 'media', Models(), 'cpu', 'audio', [], rows, plan,
                                                        '/nonexistent', 120.0)
        self.assertEqual((summary['edge_gaps']['reads'], summary['edge_gaps']['statuses']), (1, {'rendered': 2}))
        self.assertEqual(worker.calls, [(10.5, 17.0, 11.5, 16.0)])
        self.assertEqual(rows, sorted(rows, key=lambda r: (r['start'], r['end'])))
        validate_episode_segments(rows)

    def test_rejected_reading_is_a_counted_miss(self, _):
        def broken(region):
            raise ValueError('timing')
        summary, worker, j, rows, models = self.read(broken)
        self.assertEqual((summary['statuses'], summary['misses'], len(rows), models.released), ({'rejected': 2}, 1, 2, 1))


class ClipProof(unittest.TestCase):
    def check(self, text='vamos a casa', correct=True, shift=0):
        import hashlib
        from pathlib import Path
        import tempfile
        from unittest.mock import Mock
        worker = Mock()
        worker.review_paused.return_value = False
        region = dict(reader={'id': SPANISH}, start=9., end=12., language='es')
        rows = [dict(source='vamos a casa', asr_words=ROW_WORDS, source_language='es', source_reader=SPANISH)]
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder)/'clip.wav'
            clip.write_bytes(b'proof')
            digest = hashlib.sha256(clip.read_bytes()).hexdigest() if correct else '0'*64
            def witness(worker, job, row, device, tmp, *, timed):
                self.assertTrue(timed)
                items = [word(w['text'], w['start']-9+shift, w['end']-9+shift) for w in ROW_WORDS]
                self.assertEqual(specialist_reread.clip_path(job, row, tmp).read_bytes(), clip.read_bytes())
                return (dict(text=text, items=items, name='qwen3-asr', language='es', clip_sha256=digest,
                             validation=dict(status='valid', audio_sha256=digest)) if text else None)
            with patch.object(specialist_reread, '_blocked', return_value=None), \
                    patch.object(specialist_reread, 'second_reading') as same, \
                    patch.object(specialist_reread, 'qwen_reading', side_effect=witness):
                reason = unread_speech.confirm_gap(worker, {'id': 8}, 'cpu', clip, region, rows)
                same.assert_not_called()
                worker.release_cloud_gpu_memory.assert_called_once()
                return reason

    def test_one_independent_receipt(self):
        self.assertIsNone(self.check())

    def test_same_words_only_in_context(self):
        self.assertEqual(self.check(shift=-.8), 'witness_outside_gap')

    def test_changed_audio(self):
        self.assertEqual(self.check(correct=False), 'invalid_witness')

    def test_same_family_is_insufficient(self):
        self.assertEqual(self.check(None), 'no_independent_witness')

    def test_missing_word_or_repeated_anchor(self):
        for text in ('vamos a', 'vamos a casa vamos a casa'):
            self.assertEqual(self.check(text), 'disagreement')


if __name__ == '__main__':
    unittest.main()
