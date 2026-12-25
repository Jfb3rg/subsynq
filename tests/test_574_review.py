import copy
import hashlib
import json
import os
import unittest
from unittest.mock import patch

import specialist_translation as st
import subtitle_publication as pub
import worker


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def spoken(i, text=None):
    text = text or f'Det här är replik {i}.'
    return {'id': i, 'start': float(i), 'end': i + .8, 'source': text, 'source_language': 'sv', 'source_reader': 'kb',
            'asr_source_sha256': sha(text),
            'asr_words': [{'word': w, 'start': i + .1 * k, 'end': i + .1 * k + .08} for k, w in enumerate(text.split())]}


def translate(rows, *, language='sv', basis='specialist', answer=None, refused=None, target='sv', name='Swedish'):
    calls = []

    def call(request):
        calls.append(request)
        return {'done_reason': 'stop', 'response': answer or 'Översatt.'}
    out = st.translate_rows(rows, model='m', target_key=target, target_language=name, identify_language=lambda row: language,
                            call=call, cancelled=lambda: None, refused=refused, language_basis={r['id']: basis for r in rows})
    return out, calls


def protected_rows(count):
    return translate([spoken(i) for i in range(count)])[0]


def verdict(sample):
    return {'flags': [], 'comparisons': [{'id': r['id'], 'source_meaning': 'A source meaning.', 'target_meaning': 'The same meaning.',
                                          'meaning_preserved': True, 'scope_preserved': True} for r in sample]}


def checks(sample, bad=None):
    return {'checks': [{'id': r['id'], 'intelligible': r['id'] != bad, 'context_intact': True, 'source_uncertain': False,
                        'note': 'Ordet går inte att förstå här.' if r['id'] == bad else ''} for r in sample]}


class OriginTests(unittest.TestCase):
    def test_same_language_copy_is_protected_and_decided_per_target_and_attempt(self):
        rows, calls = translate([spoken(1)])
        self.assertEqual(calls, [])
        record = rows[0]['translation_origins']['sv']
        self.assertEqual((record['kind'], record['source_id'], record['attempt'], record['translation_calls']), ('source_copy', 1, 0, 0))
        self.assertEqual(record['source_sha256'], sha(rows[0]['source']))
        self.assertIs(st.protected_original(rows[0], 'sv'), True)
        self.assertIs(st.protected_original(rows[0], 'en'), False)         # no decision for this target

    def test_same_spelling_in_another_language_is_never_protected(self):
        row = dict(spoken(2, 'Hej då.'), source_language='en')
        rows, calls = translate([row], language='en', answer='Hej då.')
        self.assertEqual(len(calls), 1)
        self.assertEqual(rows[0]['sv'], rows[0]['source'])                # equal text, but a translation call made it
        self.assertEqual(rows[0]['translation_origins']['sv']['kind'], 'model')
        self.assertIs(st.protected_original(rows[0], 'sv'), False)

    def test_changed_source_target_or_cached_copy_loses_protection(self):
        row = protected_rows(1)[0]
        self.assertIs(st.protected_original(dict(row, sv='Annan text.'), 'sv'), False)
        self.assertIs(st.protected_original(dict(row, source='Annan källa.', sv='Annan källa.'), 'sv'), False)
        self.assertIs(st.protected_original(dict(row, asr_source_sha256='x'), 'sv'), False)
        cached = {k: v for k, v in row.items() if k != 'translation_origins'}
        self.assertIs(st.protected_original(cached, 'sv'), False)         # equal text without the decision
        self.assertIs(st.protected_original(None, 'sv'), False)
        self.assertIs(st.protected_original({'id': 1}, 'sv'), False)

    def test_retranslation_records_a_new_attempt_and_keeps_history(self):
        first = protected_rows(1)[0]
        again, _ = translate([{k: v for k, v in first.items() if k != 'sv'}], language='en', refused={0: ['Gammal.']}, basis='judgment')
        record = again[0]['translation_origins']['sv']
        self.assertEqual((record['kind'], record['attempt'], record['language_basis']), ('model', 1, 'judgment'))
        self.assertEqual(record['previous_attempts'][0]['kind'], 'source_copy')
        self.assertIs(st.protected_original(again[0], 'sv'), False)

    def test_translate_specialist_reports_protected_ids_and_drops_stale_ones(self):
        job = {'id': 7, 'spoken_swedish_ids': [0, 1, 99], 'protected_original_ids': {'sv': [99]}}
        rows = [spoken(0), dict(spoken(1, 'Hello there.'), source_language='en')]
        def call(request):
            if 'format' in request:
                return {'done_reason': 'stop', 'response': json.dumps({'language': 'en'})}
            return {'done_reason': 'stop', 'response': 'Hej där.'}
        with patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'call_ollama', side_effect=call), \
                patch.object(worker, 'source_audit_language_context', return_value={'verified_local_languages': {'0': 'sv'}}), \
                patch.object(worker, 'alternative_translators', return_value=()), patch.object(worker, 'check_cancelled'):
            out = worker.translate_specialist(job, rows)
        self.assertEqual(out[0]['translation_origins']['sv']['language_basis'], 'specialist')
        self.assertEqual(out[1]['translation_origins']['sv']['language_basis'], 'judgment')
        self.assertEqual(job['protected_original_ids']['sv'], [0, 99])
        self.assertEqual(job['spoken_swedish_ids'], [0, 99])


class PlanTests(unittest.TestCase):
    def blocks(self, rows):
        return [rows[0:12], rows[10:22], rows[20:24], rows[15:24]]

    def test_182_like_shape_has_zero_compact_blocks(self):
        rows = protected_rows(24)
        for index in (5, 17, 19):                                         # SRT 6, 18 and 20 (one-based)
            rows[index]['source_unclear'] = True
        plan = st.compact_review_plan(rows, self.blocks(rows), 'sv', ordinary_blocks={2, 3})
        self.assertEqual((plan['compact'], plan['outcome']), ([], 'no_candidates'))
        self.assertIn('unresolved', plan['reasons']['0'])

    def test_neighbour_unsafety_and_ordinary_overlap_block_candidates(self):
        rows = protected_rows(36)
        blocks = [rows[0:12], rows[10:22], rows[20:32], rows[30:36]]
        self.assertEqual(st.compact_review_plan(rows, blocks, 'sv', ordinary_blocks={3})['compact'], [0, 1])
        rows[22]['sv'] = 'Ändrad.'                                       # neighbour of block 1: block 1 is ordinary, so is block 0 (shares 10-11)
        plan = st.compact_review_plan(rows, blocks, 'sv', ordinary_blocks={3})
        self.assertEqual(plan['compact'], [])
        self.assertIn('not_protected_original', plan['reasons']['1'])
        self.assertEqual(plan['reasons']['0'], ['needed_in_ordinary_block'])
        rows = protected_rows(24)
        rows[12]['source_unclear'] = True                                 # only a neighbour of block 0
        plan = st.compact_review_plan(rows, [rows[0:12], rows[12:24]], 'sv')
        self.assertEqual((plan['compact'], plan['reasons']['0']), ([], ['unresolved']))
        rows = protected_rows(36)
        rows[11]['source_unclear'] = True                                 # an id that block 0 shares with an ordinary block
        self.assertEqual(st.compact_review_plan(rows, blocks, 'sv', ordinary_blocks={3})['compact'], [])

    def test_strictest_value_wins(self):
        rows = protected_rows(14)
        variants = {'judgment': lambda r: r['translation_origins']['sv'].update(language_basis='judgment'),
                    'times': lambda r: r['asr_words'][0].update(end=r['asr_words'][0]['start']),
                    'bool': lambda r: r['asr_words'][0].update(start=True),
                    'reader': lambda r: r.update(source_language='en'),
                    'checksum': lambda r: r.update(asr_source_sha256='0')}
        for name, change in variants.items():
            with self.subTest(name):
                data = copy.deepcopy(rows)
                change(data[3])
                self.assertEqual(st.compact_review_plan(data, [data[0:12], data[10:14]], 'sv', ordinary_blocks={1})['compact'], [])
        twice = rows + [rows[0]]
        self.assertEqual(st.compact_review_plan(twice, [twice[0:12]], 'sv')['outcome'], 'conflicting_ids')

    def test_source_check_validation(self):
        rows = protected_rows(3)
        self.assertEqual(st.validate_source_checks(checks(rows), rows, 'sv'), [])
        flags = st.validate_source_checks(checks(rows, bad=1), rows, 'sv')
        self.assertEqual([(f['id'], f['category']) for f in flags], [(1, 'source_uncertain')])
        broken = [
            {'checks': checks(rows)['checks'][:2]},
            {'checks': list(reversed(checks(rows)['checks']))},
            {'checks': checks(rows)['checks'], 'sv': 'omskrivet'},
            {'checks': [dict(c, sv='omskriven') for c in checks(rows)['checks']]},
            {'checks': [dict(c, intelligible='yes') for c in checks(rows)['checks']]},
            {'checks': [dict(c, note='Allt bra här egentligen.') for c in checks(rows)['checks']]},
            {'checks': [dict(c, context_intact=False) for c in checks(rows)['checks']]},
        ]
        for answer in broken:
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                st.validate_source_checks(answer, rows, 'sv')

    def test_trial_selection_defaults_to_off(self):
        self.assertIsNone(st.review_trial({}))
        self.assertIsNone(st.review_trial({'SUBSYNQ_REVIEW_TRIAL': '0'}))
        self.assertIsNone(st.review_trial({'SUBSYNQ_REVIEW_TRIAL': 'compact'}))
        self.assertEqual(st.review_trial({'SUBSYNQ_REVIEW_TRIAL': ' Source '}), 'source')
        self.assertEqual(st.review_trial({'SUBSYNQ_REVIEW_TRIAL': 'brief'}), 'brief')

    def test_brief_instruction_only_drops_exact_repeats(self):
        text = 'Return JSON only. Judge each id. return  json only. Keep quotes exact.'
        self.assertEqual(st.brief_instruction(text), 'Return JSON only. Judge each id. Keep quotes exact.')


class AssessTrialTests(unittest.TestCase):
    def run_audit(self, data, trial, answer=None):
        history, requests = [], []

        def call(request):
            requests.append(request)
            sample = json.loads(request['prompt'])['rows']
            if 'checks' in request['format']['properties']:
                self.assertNotIn('sv', json.dumps(json.loads(request['prompt'])['rows'][0]).replace('"source_language": "sv"', ''))
                return {'response': json.dumps(answer(sample) if answer else checks(sample))}
            return {'response': json.dumps(verdict(sample))}
        env = {k: v for k, v in os.environ.items() if k != 'SUBSYNQ_REVIEW_TRIAL'}
        if trial:
            env['SUBSYNQ_REVIEW_TRIAL'] = trial
        with patch.dict(os.environ, env, clear=True), patch.object(worker, 'STANDARD_PIPELINE', True), \
                patch.object(worker, 'FOCUSED_REVIEW', True), patch.object(worker, 'parallel_workers', return_value=1), \
                patch.object(worker, 'release_language_model_before_asr'), patch.object(worker, 'call_ollama', side_effect=call):
            worker.assess_translation_quality(data, audit=history, whole_file=True)
        return history, requests

    def compact_calls(self, requests):
        return [r for r in requests if 'checks' in r['format']['properties']]

    def test_default_is_the_ordinary_review_without_plan(self):
        history, requests = self.run_audit(protected_rows(36), None)
        self.assertEqual(self.compact_calls(requests), [])
        self.assertFalse([h for h in history if h.get('trial')])
        self.assertEqual(pub.review_summary(protected_rows(36), 'once', history), dict(mode='once', reviewed=36, planned=36))

    def test_zero_candidates_stops_before_any_extra_call(self):
        rows = protected_rows(24)
        for index in (5, 17, 19):
            rows[index]['source_unclear'] = True
        ordinary, ordinary_requests = self.run_audit(copy.deepcopy(rows), None)
        history, requests = self.run_audit(rows, 'source')
        self.assertEqual(self.compact_calls(requests), [])
        self.assertEqual(len(requests), len(ordinary_requests))
        self.assertEqual(history[0]['plan']['outcome'], 'no_candidates')
        self.assertEqual(pub.review_summary(rows, 'once', history)['reviewed'], 24)

    def test_compact_blocks_are_source_checked_and_counted_separately(self):
        rows = protected_rows(70)
        history, requests = self.run_audit(rows, 'source', answer=lambda s: checks(s, bad=s[0]['id']))
        compact = self.compact_calls(requests)
        self.assertTrue(compact)
        plan = history[0]['plan']
        self.assertNotIn(plan['blocks'] - 1, plan['compact'])            # final block always ordinary
        self.assertEqual(json.loads(compact[0]['prompt'])['rows'][0]['source'], rows[0]['source'])
        checked = [h for h in history if h.get('status') == 'source_checked']
        self.assertTrue(all('reviewed_rows' not in h for h in checked))
        self.assertTrue(all(f['category'] == 'source_uncertain' for h in checked for f in h['flags']))
        summary = pub.review_summary(rows, 'once', history)
        self.assertLess(summary['reviewed'], 70)                          # a source check never fills a translation comparison
        self.assertEqual(summary['missing'], 0)
        self.assertGreater(summary['source_only'], 0)
        self.assertGreater(summary['overlap'], 0)
        self.assertEqual([r['id'] for r in rows], list(range(70)))

    def test_compact_findings_obey_the_same_whole_file_stop(self):
        def all_bad(sample):
            return {'checks':[checks([r],bad=r['id'])['checks'][0] for r in sample]}
        with self.assertRaises(worker.SourceQualityError):
            self.run_audit(protected_rows(100),'source',answer=all_bad)

    def test_invalid_compact_answer_fails_the_variant_and_keeps_ordinary_coverage(self):
        rows = protected_rows(70)
        history, requests = self.run_audit(rows, 'source', answer=lambda s: {'checks': []})
        self.assertEqual(len(self.compact_calls(requests)), 1)
        self.assertEqual([h['status'] for h in history if h.get('trial') == 'source'][1], 'source_check_invalid')
        summary = pub.review_summary(rows, 'once', history)
        self.assertEqual((summary['reviewed'], summary['source_checked'], summary['missing']), (70, 0, 0))

    def test_translated_rows_never_get_the_compact_question(self):
        rows = [dict(spoken(i, f'Line {i}.'), source_language='en') for i in range(40)]
        rows, _ = translate(rows, language='en', basis='specialist', answer='Rad.')
        history, requests = self.run_audit(rows, 'source')
        self.assertEqual(self.compact_calls(requests), [])

    def test_brief_keeps_format_and_records_measure(self):
        rows = protected_rows(14)
        _, ordinary = self.run_audit(copy.deepcopy(rows), None)
        history, brief = self.run_audit(rows, 'brief')
        self.assertEqual([r['format'] for r in brief], [r['format'] for r in ordinary])
        measured = [h['instruction'] for h in history if 'instruction' in h]
        self.assertTrue(measured)
        self.assertTrue(all(m['chars'] <= m['ordinary_chars'] for m in measured))


class RecordReviewTests(unittest.TestCase):
    def test_state_keys_for_trial_and_off(self):
        rows = [{'id': i} for i in range(4)]
        reviews = [{'reviewed_rows': rows[:2]}, {'source_checked_rows': rows[1:], 'trial': 'source', 'status': 'source_checked'},
                   {'ids': [3], 'status': 'source_check_invalid', 'trial': 'source'}]
        for mode, expected in (('once', 'source_checked'), ('off', 'off')):
            job, payload = {}, {'review_mode': mode, 'reviews': reviews}
            worker.record_review(job, payload, rows, rows, 'sv')
            counts = job['review_counts']['sv']
            self.assertEqual(counts['state'], expected)
            self.assertEqual((counts['reviewed'], counts['source_checked'], counts['source_only'], counts['overlap'], counts['missing']),
                             (2, 3, 2, 1, 0))
        job, payload = {}, {'review_mode': 'once', 'reviews': reviews[:1]}
        worker.record_review(job, payload, rows, rows, 'sv')
        self.assertEqual(job['review_counts']['sv']['state'], 'partial')
        self.assertEqual(job['review_counts']['sv']['source_checked'], 0)
        self.assertEqual(job['review_counts']['sv']['missing'], 2)


if __name__ == '__main__':
    unittest.main()
