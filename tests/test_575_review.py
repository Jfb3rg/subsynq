import json
import unittest
from unittest.mock import patch

import worker
from translation_qa import (ReviewVerdictError, is_address_choice, merge_review_findings, review_error_code,
                            review_retry_instruction, shared_reason_is_valid, unfounded_flags)

ROWS = [
    {'id': 1, 'start': 0.0, 'end': 1.5, 'source': 'He sold the red car yesterday.', 'sv': 'Han sålde den blå bilen igår.'},
    {'id': 2, 'start': 2.0, 'end': 3.5, 'source': 'She sold the red car yesterday.', 'sv': 'Hon sålde den blå bilen igår.'},
    {'id': 3, 'start': 4.0, 'end': 5.5, 'source': 'We never went there.', 'sv': 'Vi gick alltid dit.'},
    {'id': 4, 'start': 6.0, 'end': 7.5, 'source': 'Goodbye.', 'sv': 'Hej då.'},
]


def flag(row_id, category='meaning', source_quote='red car', target_quote='blå bilen',
         reason='Färgen har ändrats från röd till blå i repliken.'):
    return {'id': row_id, 'category': category, 'source_quote': source_quote,
            'target_quote': target_quote, 'reason': reason}


def comparison(row_id, preserved=True, source='A red car was sold.', target='A blue car was sold.'):
    return {'id': row_id, 'source_meaning': source if not preserved else f'Meaning of {row_id}.',
            'target_meaning': target if not preserved else f'Meaning of {row_id}.', 'meaning_preserved': preserved,
            'scope_preserved': True}


def code_of(callable_, *args, **kwargs):
    try:
        callable_(*args, **kwargs)
    except ValueError as error:
        return review_error_code(error)
    return None


class ValidationTests(unittest.TestCase):
    def test_valid_repeated_fact_in_two_rows_is_accepted_without_retake(self):
        verdict = {'flags': [flag(1), flag(2)],
                   'comparisons': [comparison(1, False), comparison(2, False), comparison(3), comparison(4)]}
        flags = worker.validate_translation_flags(verdict, ROWS, 'sv')
        self.assertEqual([f['id'] for f in flags], [1, 2])
        worker.validate_translation_comparisons(verdict, ROWS, flags, require_scope=True)

    def test_same_quotes_but_different_meaning_is_refused(self):
        verdict = {'flags': [flag(1), flag(2)],
                   'comparisons': [comparison(1, False), comparison(2, False, target='A green car was sold.'),
                                   comparison(3), comparison(4)]}
        self.assertEqual(code_of(worker.validate_translation_flags, verdict, ROWS, 'sv'), 'REASON')

    def test_short_shared_quote_in_other_roles_is_no_shared_evidence(self):
        rows = [{**ROWS[0], 'source': 'Go now.', 'sv': 'Gå nu.'}, {**ROWS[1], 'source': 'Go home.', 'sv': 'Gå hem.'}]
        flags = [flag(1, source_quote='Go', target_quote='Gå', reason='Fel verb för rörelsen.'),
                 flag(2, source_quote='Go', target_quote='Gå', reason='Fel verb för rörelsen.')]
        verdict = {'flags': flags, 'comparisons': [comparison(1, False), comparison(2, False)]}
        self.assertEqual(code_of(worker.validate_translation_flags, verdict, rows, 'sv'), 'REASON')

    def test_generic_reason_without_comparisons_is_still_refused(self):
        verdict = {'flags': [flag(1), flag(2)]}
        self.assertEqual(code_of(worker.validate_translation_flags, verdict, ROWS, 'sv'), 'REASON')

    def test_independent_findings_for_one_id_stay_separate(self):
        flags = [flag(1), flag(1, category='grammar', source_quote='sold', target_quote='sålde den',
                            reason='Bestämd form saknar korrekt böjning efter verbet.')]
        merged = worker.validate_translation_flags({'flags': flags}, ROWS, 'sv')
        self.assertEqual(len(merged), 2)
        self.assertEqual({f['category'] for f in merged}, {'meaning', 'grammar'})

    def test_only_identical_findings_are_merged(self):
        merged = worker.validate_translation_flags({'flags': [flag(1), flag(1)]}, ROWS, 'sv')
        self.assertEqual(merged, [flag(1)])

    def test_same_anchor_with_different_explanations_is_a_contradiction(self):
        flags = [flag(1), flag(1, reason='Bilen har bytt ägare till en annan person.')]
        self.assertEqual(code_of(worker.validate_translation_flags, {'flags': flags}, ROWS, 'sv'), 'CONTRADICTION')

    def test_repetition_loop_is_refused(self):
        self.assertEqual(code_of(worker.validate_translation_flags, {'flags': [flag(1)] * 5}, ROWS, 'sv'), 'REPETITION')
        many = [flag(1, reason=f'Färgen har ändrats till blå, variant {n}.', target_quote=q)
                for n, q in enumerate(['blå', 'blå bilen', 'den blå', 'den blå bilen'])]
        self.assertEqual(code_of(merge_review_findings, many), 'REPETITION')

    def test_wrong_order_duplicate_and_missing_last_row_are_coverage_errors(self):
        for ids in ([2, 1, 3, 4], [1, 1, 2, 3], [1, 2, 3]):
            with self.subTest(ids=ids):
                verdict = {'flags': [], 'comparisons': [comparison(i) for i in ids]}
                self.assertEqual(code_of(worker.validate_translation_comparisons, verdict, ROWS, []), 'COVERAGE')

    def test_contradicting_comparison_and_flag(self):
        verdict = {'flags': [], 'comparisons': [comparison(1, False), comparison(2), comparison(3), comparison(4)]}
        self.assertEqual(code_of(worker.validate_translation_comparisons, verdict, ROWS, []), 'CONTRADICTION')

    def test_denied_own_category_is_a_contradiction(self):
        bad = flag(3, source_quote='never', target_quote='alltid', reason='Detta är inte ett betydelsefel, bara stil.')
        self.assertEqual(code_of(worker.validate_translation_flags, {'flags': [bad]}, ROWS, 'sv'), 'CONTRADICTION')

    def test_generic_placeholder_and_quote_errors_have_their_codes(self):
        self.assertEqual(code_of(worker.validate_translation_flags, {'flags': [flag(1, reason='none')]}, ROWS, 'sv'), 'REASON')
        self.assertEqual(code_of(worker.validate_translation_flags, {'flags': [flag(1, target_quote='röd')]}, ROWS, 'sv'), 'QUOTE')
        self.assertEqual(code_of(worker.validate_translation_flags, {'flags': 'x'}, ROWS, 'sv'), 'FORMAT')

    def test_codes_are_value_errors_and_quote_rule_only_for_quote(self):
        self.assertTrue(issubclass(ReviewVerdictError, ValueError))
        self.assertEqual(review_retry_instruction('QUOTE', 'QR'), 'QR')
        for code in ('COVERAGE', 'REASON', 'CONTRADICTION', 'REPETITION', 'FORMAT'):
            self.assertNotIn('QR', review_retry_instruction(code, 'QR'))
        self.assertEqual(review_error_code(ValueError('x')), 'FORMAT')

    def test_shared_reason_requires_each_rows_own_quotes(self):
        by_id = {row['id']: row for row in ROWS}
        comps = {1: comparison(1, False), 3: comparison(3, False)}
        self.assertFalse(shared_reason_is_valid([flag(1), flag(3)], by_id, comps))


class AddressTests(unittest.TestCase):
    ROW = {'id': 9, 'source': 'Können Sie mir helfen?', 'sv': 'Kan ni hjälpa mig?'}

    def test_pure_address_choice_is_still_set_aside_after_validation(self):
        pure = flag(9, source_quote='Sie', target_quote='ni', reason='Tilltalet borde vara du i stället för ni.')
        kept, removed = unfounded_flags([pure], [self.ROW])
        self.assertEqual(kept, [])
        self.assertEqual(len(removed), 1)

    def test_uncertain_person_or_number_is_never_dismissed_as_style(self):
        for reason in ('Oklart vem ni syftar på: en person eller flera.', 'Antalet mottagare ändras när ni används.',
                       'It is unclear who is addressed by ni here.'):
            with self.subTest(reason=reason):
                item = flag(9, source_quote='Sie', target_quote='ni', reason=reason)
                self.assertFalse(is_address_choice(item, self.ROW['source'], self.ROW['sv']))


class ReviewLoopTests(unittest.TestCase):

    def run_review(self, responses):
        audit = []
        # This fixture exercises the classic schema, without the SubSynq-only scope field.
        responses = [{**r,'comparisons':[{k:v for k,v in c.items() if k != 'scope_preserved'}
                      for c in r['comparisons']]} for r in responses]
        with patch.object(worker, 'call_ollama', side_effect=[{'response': json.dumps(r)} for r in responses]) as model, \
                patch.object(worker, 'FOCUSED_REVIEW', True), patch.object(worker, 'STANDARD_PIPELINE', False):
            worker.assess_translation_quality([dict(r) for r in ROWS], audit=audit)
        return audit, model

    def test_two_findings_on_one_id_need_no_retake_and_both_are_reported(self):
        flags = [flag(1), flag(1, category='grammar', source_quote='sold', target_quote='sålde den',
                            reason='Bestämd form saknar korrekt böjning efter verbet.')]
        answer = {'flags': flags, 'comparisons': [comparison(1, False), comparison(2), comparison(3), comparison(4)]}
        audit, model = self.run_review([answer])
        self.assertEqual(model.call_count, 1)
        final = audit[-1]
        self.assertEqual(final['bad_ids'], [1])
        self.assertEqual(len(final['flags']), 2)
        self.assertEqual(len([r for r in final['reasons'] if r['id'] == 1]), 2)

    def test_retake_records_code_and_quote_rule_only_for_quote_errors(self):
        bad = {'flags': [flag(1), flag(1, reason='Bilen har bytt ägare till en annan person.')],
               'comparisons': [comparison(1, False), comparison(2), comparison(3), comparison(4)]}
        good = {'flags': [flag(1)], 'comparisons': [comparison(1, False), comparison(2), comparison(3), comparison(4)]}
        audit, model = self.run_review([bad, good])
        self.assertEqual(model.call_count, 2)
        self.assertEqual(audit[0]['code'], 'CONTRADICTION')
        second = model.call_args_list[1].args[0]['system']
        self.assertIn('(code CONTRADICTION)', second)
        self.assertNotIn(worker.QUOTE_RULE_RETRY, second)
        audit, model = self.run_review([{**good, 'flags': [flag(1, target_quote='röd')]}, good])
        self.assertEqual(audit[0]['code'], 'QUOTE')
        self.assertIn(worker.QUOTE_RULE_RETRY, model.call_args_list[1].args[0]['system'])

    def test_two_refusals_split_the_block_with_all_rows_kept(self):
        loop = {'flags': [flag(1)] * 5, 'comparisons': [comparison(i) for i in (1, 2, 3, 4)]}
        clean = lambda ids: {'flags': [], 'comparisons': [comparison(i) for i in ids]}
        audit, model = self.run_review([loop, loop, clean([1, 2]), clean([3, 4])])
        self.assertEqual(model.call_count, 4)
        self.assertEqual([a['code'] for a in audit if a.get('status') == 'reviewer_error'], ['REPETITION', 'REPETITION'])
        self.assertEqual(next(a for a in audit if a.get('status') == 'split')['ids'], [1, 2, 3, 4])
        reviewed = [row['id'] for a in audit if 'reviewed_rows' in a for row in a['reviewed_rows']]
        self.assertEqual(reviewed, [1, 2, 3, 4])

    def test_schema_allows_several_findings_per_id(self):
        answer = {'flags': [], 'comparisons': [comparison(i) for i in (1, 2, 3, 4)]}
        _audit, model = self.run_review([answer])
        self.assertEqual(model.call_args.args[0]['format']['properties']['flags']['maxItems'], 2 * len(ROWS))


if __name__ == '__main__':
    unittest.main()
