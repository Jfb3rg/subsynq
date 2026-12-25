import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import standard_edges as edges
import specialist_reread
import model_response

READER = 'whisper-es-specialist'          # a Whisper-family specialist: large-v2 is no independent voice
SPEAKER = None


def word(text, start, end):
    return {'text': text, 'start': start, 'end': end}


def row(id_, source, start, end, words, reader=READER, language='es'):
    return {'id': id_, 'source': source, 'start': start, 'end': end, 'asr_words': words,
            'source_reader': reader, 'source_language': language}


def boundary(id_, side, owner, words, reason='disputed', status='unresolved', language='es', reader=READER):
    return {'id': id_, 'status': status, 'side': side, 'owner_start': owner[0], 'owner_end': owner[1], 'reader': reader,
            'language': language, 'speaker': SPEAKER, 'reason': reason, 'words': words}


class Worker:
    def __init__(self, fail=False):
        self.fail = fail
        self.validated = 0

    def validate_episode_segments(self, rows):
        self.validated += 1
        if self.fail:
            raise ValueError('segment')


def voice(name, text, role='witness', valid=True, words=(), kind='asr', **extra):
    return {'role': role, 'name': name, 'text': text, 'valid': valid, 'words': list(words), 'kind': kind, **extra}


ROW_WORDS = [word('vamos', 10.0, 10.4), word('a', 10.45, 10.5), word('casa', 10.6, 11.5)]


def rows_one():
    return [row(1, 'vamos a casa', 10.0, 11.5, [dict(w) for w in ROW_WORDS])]


SOUGHT = [word('ahora', 9.4, 9.9)]
HEARD = [word('ahora', 9.4, 9.9)] + ROW_WORDS          # the selected reader's own measured words, anchor included


def job(findings, duration=120.0, **plan):
    return {'id': 7, 'audio_stream': 0, 'language_reader_plan': {'boundary_findings': findings, **plan},
            'reading_context': {'duration': duration}}


def run(worker, j, rows, **options):
    queue = edges.build_queue(j, rows)
    return edges.run(worker, j, rows, queue=queue, **options), queue


class Queue(unittest.TestCase):
    def test_key_has_id_side_boundary_version_track_owner(self):
        placed, unplaced = edges.build_queue(job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)]), rows_one())
        self.assertEqual(unplaced, [])
        entry = placed[0]
        self.assertEqual(edges.key(entry), (1, 'start', 'b1', edges.source_version(rows_one()[0]), 0, 9.0, 11.5))
        self.assertEqual((entry['start'], entry['end']), (9.4, 9.9))

    def test_two_boundaries_same_row_side_reason_stay_apart_and_close_separately(self):
        findings = [boundary('b1', 'prefix', (9.0, 11.5), SOUGHT), boundary('b2', 'prefix', (9.0, 11.5), [word('ya', 9.2, 9.3)])]
        placed, _ = edges.build_queue(job(findings), rows_one())
        self.assertEqual([p['boundary_id'] for p in placed], ['b1', 'b2'])
        closed = edges.close_finding(placed, placed[1], 'covered_by_neighbor')
        self.assertEqual([c['status'] for c in closed], ['open', 'closed'])
        stale = dict(placed[0], source_hash='old')
        self.assertEqual([c['status'] for c in edges.close_finding(placed, stale, 'x')], ['open', 'open'])

    def test_unowned_edge_is_unplaced_without_row_id(self):
        rows = rows_one() + [row(2, 'otro', 10.0, 11.5, [word('otro', 10.0, 10.4)])]   # same distance: ambiguous
        placed, unplaced = edges.build_queue(job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)]), rows)
        self.assertEqual(placed, [])
        self.assertEqual((unplaced[0]['id'], unplaced[0]['status'], unplaced[0]['placement']), (None, 'unplaced', 'ambiguous_owner'))
        report, (placed, unplaced) = run(Worker(), job([boundary('b1', 'prefix', (20.0, 21.0), SOUGHT)]), rows_one())
        self.assertEqual(report['counts']['unplaced'], 1)
        self.assertEqual(edges.open_ids(unplaced), set())       # never counted as a solved or an unclear row id

    def test_resolved_or_other_status_is_ignored(self):
        placed, unplaced = edges.build_queue(job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT, status='closed')]), rows_one())
        self.assertEqual((placed, unplaced), ([], []))

    def test_non_finite_or_malformed_finding_is_unplaced_never_dropped(self):
        bad = [boundary('n1', 'prefix', (float('nan'), 11.5), SOUGHT), boundary('n2', 'prefix', (9.0, float('inf')), SOUGHT),
               boundary('n3', 'prefix', (9.0, 11.5), [word('ahora', float('nan'), 9.9)]), boundary('n4', 'middle', (9.0, 11.5), SOUGHT),
               boundary('n5', 'prefix', (11.5, 9.0), SOUGHT), boundary('n6', 'prefix', (9.0, 11.5), [word('ahora', 9.9, 9.4)])]
        placed, unplaced = edges.build_queue(job(bad + ['garbage']), rows_one())
        self.assertEqual(placed, [])
        self.assertEqual([u['boundary_id'] for u in unplaced], ['n1', 'n2', 'n3', 'n4', 'n5', 'n6'])
        self.assertTrue(all(u['placement'] == 'invalid_finding' and u['id'] is None for u in unplaced))

    def test_non_finite_duration_reads_nothing(self):
        for duration in (float('nan'), float('inf'), None, -5):
            report, (placed, _) = run(Worker(), job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)], duration=duration), rows_one(),
                                      read_windows=Neighbor.fail_read)
            self.assertEqual((placed[0]['unclear_reason'], report['windows_used']), ('audio_length_unknown', 0))


class Neighbor(unittest.TestCase):
    def test_neighbor_must_still_cover_same_words_on_same_track(self):
        for edit in (dict(source='otro'),dict(asr_words=[]),dict(track=2),dict(speaker_id=9)):
            rows = [row(0,'ahora',9.0,9.95,[word('ahora',9.4,9.9)])] + rows_one()
            j = job([boundary('b1','prefix',(9.96,11.5),SOUGHT)])
            report,(placed,_) = run(Worker(),j,rows,read_windows=self.fail_read)
            self.assertNotIn('source_hash',report['details'][0]['neighbor'])
            self.assertEqual(edges.recheck(placed,rows),[])
            rows[0].update(edit)
            self.assertEqual(edges.recheck(placed,rows),[1])

    def test_single_neighbor_on_right_side_covers(self):
        rows = [row(0, 'ahora', 9.0, 9.95, [word('ahora', 9.4, 9.9)])] + rows_one()
        report, (placed, _) = run(Worker(), job([boundary('b1', 'prefix', (9.96, 11.5), SOUGHT)]), rows, read_windows=self.fail_read)
        self.assertEqual(placed[0]['state'], 'covered_by_neighbor')
        self.assertEqual(report['windows_used'], 0)

    def test_covered_start_never_settles_end(self):
        rows = [row(0, 'ahora', 9.0, 9.95, [word('ahora', 9.4, 9.9)])] + rows_one()
        entry = dict(edges.build_queue(job([boundary('b1', 'prefix', (9.96, 11.5), SOUGHT)]), rows)[0][0], side='end')
        self.assertEqual(edges.neighbor_covers(entry, rows), (None, 'no_neighbor_match'))

    def test_two_neighbors_are_ambiguous(self):
        rows = [row(0, 'ahora', 9.0, 9.95, [word('ahora', 9.4, 9.9)]), row(5, 'ahora', 9.1, 9.95, [word('ahora', 9.4, 9.9)])] + rows_one()
        entry = edges.build_queue(job([boundary('b1', 'prefix', (9.96, 11.5), SOUGHT)]), rows)[0][0]
        self.assertEqual(edges.neighbor_covers(entry, rows)[1], 'ambiguous_neighbor_match')

    @staticmethod
    def fail_read(*args):
        raise AssertionError('no acoustic reading here')


class Budget(unittest.TestCase):
    def test_reentry_does_not_reset_job_budget(self):
        j = job([boundary('b1','prefix',(9.0,11.5),SOUGHT)],duration=30.0)
        calls = []
        for _ in range(3):
            report,_ = run(Worker(),j,rows_one(),read_windows=lambda j,r,req: calls.extend(req) or {})
        self.assertEqual(len(calls),2)
        self.assertEqual(report['reasons']['window_budget_reached'],1)

    def test_budget_per_started_minute_and_job(self):
        self.assertEqual([edges.budget(s) for s in (0, None, float('nan'), float('inf'), True, 30, 60, 61, 300, 3600)],
                         [0, 0, 0, 0, 0, 2, 2, 4, 10, 12])

    def test_window_context_clamped_to_audio(self):
        entry = {'owner_start': .5, 'owner_end': 3.0, 'start': .6, 'end': 1.0}
        self.assertEqual(edges.window(entry, 4.0, edges.CONTEXT_SECONDS), (0.0, 3.0))

    def test_blocked_seam_and_forbidden_never_read(self):
        for plan in ({'seam_joins': [{'start': 9.5, 'end': 9.6, 'status': 'seam_unmatched'}]},
                     {'boundary_forbidden': [(9.5, 9.6)]}, {'boundary_forbidden': [(9.5, 9.5)]},
                     {'boundary_forbidden': [(float('nan'), 1.0)]}, {'boundary_forbidden': ['x']}):
            calls = []
            report, (placed, _) = run(Worker(), job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)], **plan), rows_one(),
                                      read_windows=lambda *a: calls.append(a) or {})
            if plan.get('boundary_forbidden') == ['x']:
                self.assertEqual(placed[0]['unclear_reason'], 'selected_reader_missing')    # an unparsable entry is skipped, not "all clear"
                continue
            self.assertEqual((calls, placed[0]['unclear_reason']), ([], 'blocked_interval'), plan)

    def test_cap_reached_in_long_material_and_spread_over_minutes(self):
        findings, rows = [], []
        for i in range(20):
            t = 30.0 + i * 15
            rows.append(row(i, 'vamos casa', t, t + 1, [word('vamos', t, t + .4), word('casa', t + .5, t + 1)]))
            findings.append(boundary(f'b{i}', 'prefix', (t - 1, t + 1), [word('ya', t - .6, t - .2)]))
        report, (placed, _) = run(Worker(), job(findings, duration=400.0), rows, read_windows=lambda j, r, req: {s: [] for s in req})
        reasons = [p.get('unclear_reason') for p in placed]
        self.assertEqual(report['window_budget'], 12)
        self.assertEqual(report['windows_used'], 12)
        self.assertEqual(reasons.count('window_budget_reached'), 8)
        self.assertEqual(report['reasons']['window_budget_reached'], 8)
        self.assertTrue(all(p['state'] == 'still_unclear' for p in placed))
        minutes = {int(p['start'] // 60) for p in placed if p.get('unclear_reason') != 'window_budget_reached'}
        self.assertEqual(minutes, {0, 1, 2, 3, 4, 5})                  # spread over every minute before a second one per minute

    def test_identical_windows_share_one_measurement(self):
        findings = [boundary('b1', 'prefix', (9.0, 11.5), SOUGHT), boundary('b2', 'prefix', (9.0, 11.5), SOUGHT, reason='unsupported')]
        seen = []
        run(Worker(), job(findings), rows_one(), read_windows=lambda j, r, req: seen.append(dict(req)) or {})
        self.assertEqual(len(seen[0]), 1)
        self.assertEqual(len(next(iter(seen[0].values()))), 2)

    def test_identical_spans_with_other_language_or_owner_are_not_shared(self):
        rows = rows_one() + [row(2, 'go home', 10.0, 11.5, [word('go', 10.0, 10.4), word('home', 10.6, 11.5)],
                                 reader='parakeet-en', language='en')]
        findings = [boundary('b1', 'prefix', (9.0, 11.5), SOUGHT),
                    boundary('b2', 'prefix', (9.0, 11.5), SOUGHT, language='en', reader='parakeet-en'),
                    boundary('b3', 'prefix', (9.05, 11.5), SOUGHT)]
        seen = []
        report, _ = run(Worker(), job(findings), rows, read_windows=lambda j, r, req: seen.append(dict(req)) or {})
        self.assertEqual(len(seen[0]), 3)
        self.assertEqual(report['windows_used'], 3)
        self.assertEqual(sorted((k[2], k[3]) for k in seen[0]), [('en', 'parakeet-en'), ('es', READER), ('es', READER)])
        for request, entries in seen[0].items():
            self.assertEqual({(e['language'], e['reader'], e['owner_start']) for e in entries}, {(request[2], request[3], request[5])})

    def test_pause_makes_no_inference(self):
        report, (placed, _) = run(Worker(), job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)]), rows_one(), paused=True,
                                  read_windows=Neighbor.fail_read)
        self.assertEqual(placed[0]['unclear_reason'], 'paused')
        self.assertEqual(report['windows_used'], 0)

    def test_malformed_reader_answer_is_no_evidence(self):
        for answer in (None, [], 'x', {('a',): [voice(READER, 'x', role='selected')]}):
            report, (placed, _) = run(Worker(), job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)]), rows_one(),
                                      read_windows=lambda j, r, req, a=answer: a)
            self.assertEqual(placed[0]['state'], 'still_unclear')
        bad_voices = lambda j, r, req: {k: ['text', None, voice(READER, 'ahora vamos a casa', role='selected', words=HEARD)]
                                         for k in req}
        report, (placed, _) = run(Worker(), job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)]), rows_one(), read_windows=bad_voices)
        self.assertEqual(placed[0]['unclear_reason'], 'no_independent_support')


class Expansion(unittest.TestCase):
    def test_expansion_once_counted_and_blocked_rules_still_apply(self):
        calls = []

        def reader(j, r, req):
            calls.append(list(req))
            text = 'ahora' if len(calls) == 1 else 'ahora vamos a casa'
            return {k: [voice(READER, text, role='selected', words=HEARD), voice('qwen3-asr', text)] for k in req}
        report, (placed, _) = run(Worker(), job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)]), rows_one(), read_windows=reader)
        self.assertEqual(len(calls), 2)
        self.assertEqual(report['windows_used'], 2)
        self.assertTrue(placed[0]['expanded'])
        self.assertEqual(placed[0]['state'], 'supported_completion')
        self.assertEqual(calls[1][0][:2], (5.4, 14.5))

    def test_expansion_identical_clip_is_not_read_again(self):
        calls = []

        def reader(j, r, req):
            calls.append(list(req))
            return {k: [voice(READER, 'ahora', role='selected', words=HEARD), voice('qwen3-asr', 'ahora')] for k in req}
        report, (placed, _) = run(Worker(), job([boundary('b1', 'prefix', (1.0, 3.0), [word('ya', 1.2, 1.4)])], duration=3.5),
                                  [row(1, 'vamos', 1.5, 3.0, [word('vamos', 1.5, 2.9)])], read_windows=reader)
        self.assertEqual((len(calls), placed[0]['unclear_reason'], report['windows_used']), (1, 'expansion_identical', 1))

    def test_expansion_respects_budget(self):
        reader = lambda j, r, req: {k: [voice(READER, 'ahora', role='selected', words=HEARD)] for k in req}
        report, (placed, _) = run(Worker(), job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)], duration=30.0), rows_one(),
                                  read_windows=reader)
        self.assertEqual(report['window_budget'], 2)
        self.assertLessEqual(report['windows_used'], 2)
        many = [boundary(f'b{i}', 'prefix', (9.0 + i * .01, 11.5), SOUGHT) for i in range(2)]
        report, (placed, _) = run(Worker(), job(many, duration=30.0), rows_one(), read_windows=reader)
        self.assertEqual(report['windows_used'], 2)
        self.assertEqual({p['unclear_reason'] for p in placed}, {'window_budget_reached'})


class Judge(unittest.TestCase):
    def setUp(self):
        self.entry = edges.build_queue(job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)]), rows_one())[0][0]
        self.row = rows_one()[0]
        self.selected = voice(READER, 'ahora vamos a casa', role='selected', words=HEARD)

    def test_selected_plus_independent_family_supports_completion(self):
        state, why, detail = edges.judge(self.entry, self.row, [self.selected, voice('qwen3-asr', 'ahora vamos a casa')])
        self.assertEqual((state, why), ('supported_completion', None))

    def test_same_family_is_no_second_voice(self):
        state, why, _ = edges.judge(self.entry, self.row, [self.selected, voice('whisper-large-v2', 'ahora vamos a casa')])
        self.assertEqual((state, why), ('still_unclear', 'no_independent_support'))

    def test_invalid_selected_is_never_replaced_by_its_family(self):
        for broken in (dict(self.selected, valid=False), dict(self.selected, text=None), dict(self.selected, kind='text')):
            voices = [broken, voice('whisper-large-v2', 'ahora vamos a casa'), voice('qwen3-asr', 'ahora vamos a casa')]
            self.assertEqual(edges.judge(self.entry, self.row, voices)[:2], ('still_unclear', 'selected_reader_invalid'))
        twice = [self.selected, dict(self.selected), voice('qwen3-asr', 'ahora vamos a casa')]
        self.assertEqual(edges.judge(self.entry, self.row, twice)[1], 'selected_reader_missing')
        as_witness = [voice(READER, 'ahora vamos a casa'), voice('qwen3-asr', 'ahora vamos a casa')]
        self.assertEqual(edges.judge(self.entry, self.row, as_witness)[1], 'selected_reader_missing')

    def test_two_against_one_is_disagreement(self):
        voices = [self.selected, voice('qwen3-asr', 'ahora vamos a casa'), voice('parakeet', 'vamos a casa')]
        self.assertEqual(edges.judge(self.entry, self.row, voices)[1], 'disagreement')

    def test_text_model_silence_music_vad_are_not_word_evidence(self):
        for kind in ('text', 'silence', 'music', 'vad'):
            state, why, _ = edges.judge(self.entry, self.row, [self.selected, voice('gemma4', 'ahora vamos a casa', kind=kind)])
            self.assertEqual(why, 'no_independent_support', kind)

    def test_selected_reader_required_and_anchor_on_side(self):
        self.assertEqual(edges.judge(self.entry, self.row, [voice('qwen3-asr', 'ahora vamos')])[1], 'selected_reader_missing')
        wrong_side = dict(self.selected, text='vamos a casa ahora')      # heard the anchor without the sequence before it
        self.assertEqual(edges.judge(self.entry, self.row, [wrong_side, voice('qwen3-asr', 'ahora vamos a')])[1], 'disagreement')
        no_anchor = dict(self.selected, text='ahora')
        self.assertEqual(edges.judge(self.entry, self.row, [no_anchor, voice('qwen3-asr', 'ahora')])[1], 'anchor_missing')

    def test_false_anchor_is_refused(self):
        repeated = dict(self.selected, text='ahora vamos a casa y vamos a casa')    # the anchor twice: no measured position
        self.assertEqual(edges.judge(self.entry, self.row, [repeated, voice('qwen3-asr', 'ahora vamos a casa')])[1],
                         'ambiguous_anchor')
        twice = voice('qwen3-asr', 'ahora vamos a casa ahora vamos a casa')
        self.assertEqual(edges.judge(self.entry, self.row, [self.selected, twice])[1], 'ambiguous_anchor')
        unmeasured = dict(self.row, source='pues vamos a casa')                       # the row's first word has no measured time
        self.assertEqual(edges.judge(self.entry, unmeasured, [self.selected, voice('qwen3-asr', 'ahora vamos a casa')])[1],
                         'anchor_unmeasured')
        one_word_only = voice('qwen3-asr', 'ahora vamos')                              # half the anchor is no anchor
        self.assertEqual(edges.judge(self.entry, self.row, [self.selected, one_word_only])[1], 'anchor_missing')

    def test_paused_witness_blocks(self):
        voices = [self.selected, voice('qwen3-asr', None, valid=False, skip_status='paused')]
        self.assertEqual(edges.judge(self.entry, self.row, voices)[1], 'model_paused')

    def test_already_rendered_is_acoustic_confirmation(self):
        row = dict(self.row, source='ahora vamos a casa', asr_words=[word('ahora', 9.4, 9.9)] + ROW_WORDS)
        self.assertEqual(edges.judge(self.entry, row, [self.selected, voice('qwen3-asr', 'ahora vamos a casa')])[0],
                         'acoustic_confirmed')


class Completion(unittest.TestCase):
    def test_verified_other_edge_does_not_reopen_but_external_edit_does(self):
        rows = rows_one()
        original = edges.source_version(rows[0])
        rows[0]['source'] += ' plus'
        entries = [dict(id=1,status='closed',source_hash=original) for _ in range(2)]
        entries[1]['change'] = dict(from_hash=original,to_hash=edges.source_version(rows[0]))
        self.assertFalse(edges.recheck(entries,rows))
        rows[0]['source'] += ' changed'
        self.assertEqual(len(edges.recheck(entries,rows)),2)

    def reader(self, j, r, req):
        return {k: [voice(READER, 'ahora vamos a casa', role='selected', words=HEARD),
                    voice('qwen3-asr', 'ahora vamos a casa')] for k in req}

    def test_supported_completion_changes_source_and_validates(self):
        rows, worker = rows_one(), Worker()
        rows[0]['asr_source_sha256'] = hashlib.sha256(b'vamos a casa').hexdigest()
        report, (placed, _) = run(worker, job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)]), rows, read_windows=self.reader)
        entry = placed[0]
        self.assertEqual((entry['state'], entry['status']), ('supported_completion', 'closed'))
        self.assertEqual(rows[0]['source'], 'ahora vamos a casa')
        self.assertEqual(rows[0]['start'], 9.4)
        self.assertEqual(rows[0]['asr_source_sha256'], hashlib.sha256(b'ahora vamos a casa').hexdigest())
        self.assertEqual([(w['source_start'], w['source_end']) for w in rows[0]['asr_words']], [(0, 5), (6, 11), (12, 13), (14, 18)])
        self.assertEqual(worker.validated, 1)
        self.assertEqual(report['changed'], [1])
        self.assertEqual(entry['change']['to_hash'], edges.source_version(rows[0]))
        self.assertEqual(edges.recheck(placed, rows), [])
        rows[0]['source'] = 'otra cosa'                       # a later step changed the row: the edge opens again
        self.assertEqual(edges.recheck(placed, rows), [1])
        self.assertEqual(edges.open_ids(placed), {1})

    def test_failed_validation_reverts(self):
        rows = rows_one()
        report, (placed, _) = run(Worker(fail=True), job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)]), rows,
                                  read_windows=self.reader)
        self.assertEqual(rows, rows_one())
        self.assertTrue(placed[0]['unclear_reason'].startswith('validation_failed'))
        self.assertEqual(report['reasons'], {'validation_failed': 1})
        self.assertEqual(edges.open_ids(placed), {1})

    def test_word_outside_owner_never_moves_ownership(self):
        rows = rows_one()
        _, (placed, _) = run(Worker(), job([boundary('b1', 'prefix', (9.95, 11.5), SOUGHT)]), rows, read_windows=self.reader)
        self.assertEqual(placed[0]['unclear_reason'], 'outside_owner')
        self.assertEqual(rows, rows_one())

    def test_existing_vote_is_respected(self):
        for protected in ('confirmed_source_words', 'confirmed_prefix', 'alternatives', 'source_voted'):
            rows = rows_one()
            rows[0][protected] = ['vamos']
            _, (placed, _) = run(Worker(), job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)]), rows, read_windows=self.reader)
            self.assertEqual(placed[0]['unclear_reason'], 'protected_by_vote', protected)
            self.assertEqual(rows[0]['source'], 'vamos a casa')

    def test_false_anchor_in_selected_timing_is_refused(self):
        moved = [word('ahora', 9.4, 9.9), word('vamos', 12.0, 12.4), word('a', 12.45, 12.5), word('casa', 12.6, 13.0)]
        for timed in (moved, [word('ahora', 9.4, 9.9)], HEARD + [word('ahora', 9.4, 9.9)] + ROW_WORDS,
                      [word('ahora', 9.4, 9.9), word('ahora', 9.4, 9.9)] + ROW_WORDS):
            rows = rows_one()
            reader = lambda j, r, req, t=timed: {k: [voice(READER, 'ahora vamos a casa', role='selected', words=t),
                                                     voice('qwen3-asr', 'ahora vamos a casa')] for k in req}
            _, (placed, _) = run(Worker(), job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)]), rows, read_windows=reader)
            self.assertEqual(placed[0]['unclear_reason'], 'words_not_measured')
            self.assertEqual(rows, rows_one())

    def test_non_finite_measured_word_is_refused(self):
        timed = [word('ahora', float('nan'), 9.9)] + ROW_WORDS
        rows = rows_one()
        reader = lambda j, r, req: {k: [voice(READER, 'ahora vamos a casa', role='selected', words=timed),
                                        voice('qwen3-asr', 'ahora vamos a casa')] for k in req}
        _, (placed, _) = run(Worker(), job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)]), rows, read_windows=reader)
        self.assertEqual(placed[0]['state'], 'still_unclear')
        self.assertEqual(rows, rows_one())

    def test_measured_word_in_blocked_span_is_refused(self):
        entry = edges.build_queue(job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT)]), rows_one())[0][0]
        rows = rows_one()
        self.assertEqual(edges.apply_completion(Worker(), rows, entry, HEARD, [(9.8, 9.85)]), (None, 'blocked_interval'))
        self.assertEqual(rows, rows_one())

    def test_end_side_completion(self):
        rows = rows_one()
        sought = [word('ya', 11.6, 11.9)]
        heard = ROW_WORDS + sought
        reader = lambda j, r, req: {k: [voice(READER, 'vamos a casa ya', role='selected', words=heard),
                                        voice('qwen3-asr', 'vamos a casa ya')] for k in req}
        _, (placed, _) = run(Worker(), job([boundary('b1', 'suffix', (10.0, 12.0), sought)]), rows, read_windows=reader)
        self.assertEqual(placed[0]['state'], 'supported_completion')
        self.assertEqual((rows[0]['source'], rows[0]['end']), ('vamos a casa ya', 11.9))


class Report(unittest.TestCase):
    def test_bounded_details_without_text(self):
        findings, rows = [], []
        for i in range(80):
            t = 10.0 + i * 3
            rows.append(row(i, 'secreto casa', t, t + 1, [word('secreto', t, t + .4), word('casa', t + .5, t + 1)]))
            findings.append(boundary(f'b{i}', 'prefix', (t - 1, t + 1), [word('privado', t - .6, t - .2)]))
        report, (placed, _) = run(Worker(), job(findings, duration=400.0), rows,
                                  read_windows=lambda j, r, req: {k: [voice(READER, 'privado secreto casa', role='selected',
                                                                           error='/media/x.mkv')] for k in req})
        self.assertEqual((len(report['details']), report['details_total'], report['details_dropped']), (64, 80, 16))
        dumped = json.dumps(report)
        for forbidden in ('secreto', 'privado', 'casa', '/media', 'mkv'):
            self.assertNotIn(forbidden, dumped)
        self.assertEqual(sum(v for k, v in report['counts'].items()), 80)
        self.assertTrue(all('words' in p for p in placed))              # the queue itself keeps its internal evidence


class Readers(unittest.TestCase):

    def setUp(self):
        import worker as w
        self.w = w
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.calls = {'selected': [], 'second': [], 'qwen': [], 'clips': []}

    def plan_job(self, findings):
        j = job(findings)
        j.update(id=901, media_path=str(Path(self.folder.name) / 'x.wav'))
        j['language_reader_plan']['windows'] = [{'reader': {'id': 'whisper-spanish'}, 'start': 0.0, 'end': 120.0,
                                                 'owner_start': 0.0, 'owner_end': 120.0, 'language': 'es'}]
        return j

    def rows(self, source='ahora vamos a casa'):
        words = ([word('ahora', 9.4, 9.9)] if source.startswith('ahora') else []) + [dict(x) for x in ROW_WORDS]
        main = row(1, source, words[0]['start'], 11.5, words, reader='whisper-spanish')
        far = [row(i, 'hola', 40.0 + i * 5, 41.0 + i * 5, [word('hola', 40.0 + i * 5, 41.0 + i * 5)], reader='whisper-spanish')
               for i in range(2, 5)]
        return [main] + far

    def read_region(self, fail=None):
        def read(job_, media, models, device, region, clip):
            self.calls['selected'].append((region['start'], region['end'], region['language'], region['reader']['id'], str(clip)))
            Path(clip).write_bytes(b'RIFF' + repr((region['start'], region['end'])).encode())
            if fail:
                raise fail
            base = region['start']
            items = [{'text': w['text'], 'start': round(w['start'] - base, 6), 'end': round(w['end'] - base, 6)} for w in HEARD]
            return {'text': 'ahora vamos a casa', 'items': items}
        return read

    def witness(self, name, text, paused=False, other_clip=False):
        def reading(worker, job_, clip_row, device, folder, state=None):
            self.calls['second' if name == 'whisper-large-v2' else 'qwen'].append(clip_row)
            if paused:
                return {'skip_status': 'paused', 'skipped': 'paused'}
            clip = specialist_reread.clip_path(job_, clip_row, folder)
            self.assertTrue(clip.exists(), 'the witness must reuse the selected reader clip')
            data = clip.read_bytes() + (b'x' if other_clip else b'')
            digest = hashlib.sha256(data).hexdigest()
            self.calls['clips'].append(digest)
            return {'name': name, 'text': text, 'language': 'es', 'clip_sha256': digest,
                    'validation': {'status': model_response.VALID, 'audio_sha256': digest}}
        return reading

    class Session:
        closed = 0

        def __init__(self, remote=None):
            pass

        def close(self):
            Readers.Session.closed += 1

    def assess(self, j, rows, read, second, qwen):
        w = self.w
        with patch.object(w, 'STANDARD_PIPELINE', True), patch.object(w, 'review_paused', return_value=False), \
                patch('cue_tails.verify', return_value=[]), patch.object(w, 'assess_source_quality'), \
                patch.object(w, 'source_audit_language_context', return_value={}), patch.object(w, 'audit_checkpoint'), \
                patch.object(w, 'unresolved_source_choice_ids', return_value=[]), patch.object(w, 'kana_review_ids', return_value=[]), \
                patch.object(w, 'one_word_review_ids', return_value=[]), patch.object(w.word_check, 'pending', return_value=False), \
                patch.object(w, 'update_job'), patch.object(w, 'check_cancelled'), patch.object(w, 'release_cloud_gpu_memory'), \
                patch.object(w, 'release_language_model_before_asr'), patch.object(w, 'SequentialASRModels', self.Session), \
                patch.object(w, 'read_language_region', side_effect=read), patch.object(specialist_reread, '_blocked', return_value=None), \
                patch.object(specialist_reread, 'second_reading', side_effect=second), \
                patch.object(specialist_reread, 'qwen_reading', side_effect=qwen), patch.object(w.MODEL_JOB, 'device', 'cpu', create=True):
            return w.assess_source_with_reread(j, rows)

    def test_edge_only_confirmed_through_worker(self):
        rows = self.rows()
        j = self.plan_job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT, reader='whisper-spanish')])
        still = self.assess(j, rows, self.read_region(), self.witness('whisper-large-v2', 'ahora vamos a casa'),
                            self.witness('qwen3-asr', 'ahora vamos a casa'))
        self.assertEqual(still, [])
        checks = j['source_reread']['edge_checks']
        self.assertEqual(checks['counts']['acoustic_confirmed'], 1)
        self.assertEqual(checks['windows_used'], 1)
        start, end, language, reader, clip = self.calls['selected'][0]
        self.assertEqual((start, end, language, reader), (7.4, 12.4, 'es', 'whisper-spanish'))
        self.assertEqual(len(set(self.calls['clips'])), 1)              # both witnesses decoded the selected reader's own file
        self.assertNotIn('ahora', json.dumps(checks))
        self.assertEqual(rows, self.rows())

    def test_selected_model_failure_gets_no_witness(self):
        rows = self.rows()
        j = self.plan_job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT, reader='whisper-spanish')])
        still = self.assess(j, rows, self.read_region(fail=MemoryError('simulated model limit')),
                            self.witness('whisper-large-v2', 'ahora vamos a casa'), self.witness('qwen3-asr', 'ahora vamos a casa'))
        self.assertEqual(still, [1])
        self.assertEqual((self.calls['second'], self.calls['qwen']), ([], []))
        self.assertEqual(j['source_reread']['edge_checks']['reasons'], {'selected_reader_invalid': 1})

    def test_paused_witness_and_wrong_clip_never_support(self):
        rows = self.rows('vamos a casa')
        j = self.plan_job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT, reader='whisper-spanish')])
        still = self.assess(j, rows, self.read_region(), self.witness('whisper-large-v2', 'ahora vamos a casa'),
                            self.witness('qwen3-asr', 'ahora vamos a casa', paused=True))
        self.assertEqual((still, j['source_reread']['edge_checks']['reasons']), ([1], {'model_paused': 1}))
        rows = self.rows('vamos a casa')
        j = self.plan_job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT, reader='whisper-spanish')])
        still = self.assess(j, rows, self.read_region(), self.witness('whisper-large-v2', 'ahora vamos a casa'),
                            self.witness('qwen3-asr', 'ahora vamos a casa', other_clip=True))
        self.assertEqual(still, [1])
        self.assertEqual(rows, self.rows('vamos a casa'))

    def test_missing_plan_window_reads_nothing(self):
        rows = self.rows()
        j = self.plan_job([boundary('b1', 'prefix', (9.0, 11.5), SOUGHT, reader='whisper-spanish')])
        j['language_reader_plan']['windows'] = []
        self.assess(j, rows, self.read_region(), self.witness('whisper-large-v2', 'x'), self.witness('qwen3-asr', 'x'))
        self.assertEqual((self.calls['selected'], self.calls['second'], self.calls['qwen']), ([], [], []))


class Limit(unittest.TestCase):
    def test_exactly_one_third_allowed_more_stops(self):
        rows = [{'id': i} for i in range(6)]
        two = [{'id': i, 'status': 'open'} for i in range(2)]
        three = [{'id': i, 'status': 'open'} for i in range(3)]
        self.assertFalse(specialist_reread.limit_refuses(two, len(rows)))
        self.assertTrue(specialist_reread.limit_refuses(three, len(rows)))
        unplaced = [{'id': None, 'status': 'unplaced'}]
        self.assertEqual(specialist_reread.remaining_ids(two + unplaced), {0, 1})


if __name__ == '__main__':
    unittest.main()
