import sys
import unittest

sys.path[:0] = ['/app', '/ai']
import specialist_translation
from specialist_translation import FIDELITY_CLAUSE, MAX_PROMPT_BYTES, build_request, fresh_wording
from translation_review_prompt import REGISTER_RULE, audit_system


class TranslatorInstructionTests(unittest.TestCase):
    def test_the_clause_is_part_of_the_translation_instruction_before_the_text_for_every_model(self):
        for model in ('translategemma:12b', 'gemma3:12b'):
            with self.subTest(model=model):
                request = build_request(model, 'Go fuck yourself.', 'en', 'sv')
                self.assertEqual(request['model'], model)
                self.assertNotIn('raw', request)
                instruction, _, text = request['prompt'].partition('\n\n\n')
                self.assertIn(FIDELITY_CLAUSE, instruction)
                self.assertEqual(text, 'Go fuck yourself.')

    def test_it_asks_for_full_strength_and_forbids_softening_omitting_and_censoring(self):
        for needle in ('swearing', 'insults', 'vulgar, sexual or sensitive words', 'full strength', 'never softened, omitted or censored'):
            self.assertIn(needle, FIDELITY_CLAUSE)

    def test_it_is_in_every_request_kind_and_every_language_pair(self):
        for pair in (('en', 'sv'), ('fr', 'sv'), ('es', 'sv'), ('de', 'sv'), ('ja', 'sv')):
            with self.subTest(pair=pair):
                for request in (build_request('translategemma:12b', 'Hej.', *pair),
                                build_request('translategemma:12b', 'Hej.', *pair, rejected=['Gammal.']),
                                build_request('translategemma:12b', 'Hej.', *pair, context='Annan text.'),
                                build_request('translategemma:12b', 'Hej.', *pair, hint='Fel ord.')):
                    self.assertIn(FIDELITY_CLAUSE, request['prompt'])

    def test_a_target_that_is_not_swedish_gets_the_clause_without_swedish_examples(self):
        request = build_request('translategemma:12b', 'Hej.', 'sv', 'en')
        self.assertIn(specialist_translation.FIDELITY_CLAUSE_GENERIC, request['prompt'])
        self.assertNotIn('jävla', request['prompt'])
        self.assertIn('jävla', build_request('translategemma:12b', 'Hello.', 'en', 'sv')['prompt'])

    def test_the_longest_line_the_adapter_accepts_still_fits_the_prompt_budget(self):
        longest = 'a' * specialist_translation.MAX_SOURCE_BYTES
        request = build_request('translategemma:12b', longest, 'en', 'sv')
        self.assertLessEqual(len(request['prompt'].encode()), MAX_PROMPT_BYTES)

    def test_the_prompt_budget_leaves_room_for_the_context_it_had_before_the_clause(self):
        self.assertGreaterEqual(MAX_PROMPT_BYTES - len(FIDELITY_CLAUSE.encode()), 1400)

    def test_a_fresh_wording_asks_with_the_same_instruction(self):
        seen = []

        def call(request):
            seen.append(request['prompt'])
            return {'response': 'Ny.', 'done_reason': 'stop'}
        fresh_wording([('gemma3:12b', call)], 'Hello.', 'en', 'sv', forbidden=['Gammal.'], cancelled=lambda: None)
        self.assertIn(FIDELITY_CLAUSE, seen[0])


class ReviewRuleTests(unittest.TestCase):
    def test_standard_review_flags_a_softened_word_and_never_a_faithful_one(self):
        system = audit_system('sv', 'Swedish', standard=True)
        self.assertIn(REGISTER_RULE, system)
        for needle in ('softens, omits', 'changes the meaning', 'never a defect', 'never flagged as inappropriate'):
            self.assertIn(needle, REGISTER_RULE)

    def test_the_ordinary_pipeline_review_instruction_is_unchanged(self):
        self.assertNotIn(REGISTER_RULE, audit_system('sv', 'Swedish'))
        self.assertNotIn('softens, omits', audit_system('en', 'English'))

    def test_the_worker_adds_the_rule_to_its_repair_rules_only_in_standard(self):
        from unittest.mock import patch
        import worker
        with patch.object(worker, 'STANDARD_PIPELINE', True):
            self.assertIn(REGISTER_RULE, worker.output_rules('sv'))
        with patch.object(worker, 'STANDARD_PIPELINE', False):
            self.assertNotIn(REGISTER_RULE, worker.output_rules('sv'))


if __name__ == '__main__':
    unittest.main()
