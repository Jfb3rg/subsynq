from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import worker
from repair_comparison import choose_candidate, select_repairs
from translation_facts import (bound_relation, fact_change, fact_flags, fact_notes, final_fact_check, grammar_support,
                               kinship_form_issue, lateral, malformed_kinship, proposal_issue, relation_fact)
from translation_qa import deterministic_flags, outstanding_findings, swedish_resource_flags
from translation_review_prompt import MANDATORY_REVIEW_QUESTIONS, audit_system, keep_mandatory


def row(i, source, sv, **extra):
    return dict(id=i, start=float(i), end=i + .9, source=source, sv=sv, **extra)


def flag(i, source_quote, target_quote, category='meaning'):
    return dict(id=i, category=category, source_quote=source_quote, target_quote=target_quote, reason='Konkret fel i raden.')


def answer(ids, choice):
    return {'done_reason': 'stop', 'response': json.dumps({'rows': [
        {'id': i, 'a_acceptable': choice in ('a', 'equivalent'), 'b_acceptable': choice in ('b', 'equivalent'),
         'evidence_sufficient': choice != 'uncertain', 'reason': 'The chosen version keeps the actual source meaning.'}
        for i in ids]})}


class Relations(unittest.TestCase):

    def test_minimal_pairs_are_contradictions_with_the_right_role(self):
        cases = [('My great-aunt left.', 'Min moster gick.', 'relation', 'generation'),
                 ('My aunt left.', 'Min morbror gick.', 'relation', 'gender'),
                 ("My mother's sister left.", 'Min faster gick.', 'relation', 'side'),
                 ('My aunt left.', 'Din faster eller moster gick.', 'owner', 'owner'),
                 ('Her uncle came.', 'Hans morbror eller farbror kom.', 'owner', 'owner')]
        for source, target, role, aspect in cases:
            with self.subTest(target=target):
                fact = relation_fact(source, target)
                self.assertEqual((fact['status'], fact['role'], fact['aspect']), ('contradiction', role, aspect))
                flags = fact_flags([row(1, source, target)])
                self.assertEqual([(f['category'], f['fact']['role']) for f in flags], [('meaning', role)])
                self.assertIn(flags[0]['source_quote'], source)
                self.assertIn(flags[0]['target_quote'], target)

    def test_same_relation_open_side_and_reflexive_owner_are_clean(self):
        for source, target in [('My great-aunt left.', 'Min gammelmoster eller gammelfaster gick.'),
                               ('My aunt left.', 'Min faster eller moster gick.'),
                               ('My aunt left.', 'Min förälders syster gick.'),
                               ("My mother's sister left.", 'Min moster gick.'),
                               ('He visited his uncle.', 'Han besökte sin morbror eller farbror.'),
                               ('Her great-uncle arrived.', 'Hennes mor- eller farförälders bror kom.')]:
            with self.subTest(target=target):
                self.assertIsNone(relation_fact(source, target))
                self.assertEqual(fact_flags([row(1, source, target)]), [])

    def test_an_invented_side_is_unsupported_precision_not_a_hard_finding(self):
        fact = relation_fact('My aunt left.', 'Min moster gick.')
        self.assertEqual((fact['status'], fact['aspect']), ('unsupported_precision', 'side'))
        rows = [row(1, 'My aunt left.', 'Min moster gick.')]
        self.assertEqual(fact_flags(rows), [])
        self.assertEqual(final_fact_check(rows)['unsupported_precision'], 1)

    def test_an_unambiguous_neighbour_supports_the_side_but_a_conflicting_one_does_not(self):
        support = ["She is my mother's sister.", "Her mother's sister is here."]
        self.assertIsNone(relation_fact('My aunt left.', 'Min moster gick.', support[:1]))
        self.assertEqual(relation_fact('My aunt left.', 'Min moster gick.', ["My father's sister came.", support[0]])['status'],
                         'unsupported_precision')
        self.assertEqual(relation_fact('My aunt left.', 'Min moster gick.', ["My mother's brother."])['status'],
                         'unsupported_precision')

    def test_unknown_relation_is_never_a_contradiction(self):
        for target in ('Min släkting gick.', 'Hon gick.', 'Min zorfem gick.'):
            self.assertIsNone(relation_fact('My great-aunt left.', target))
            self.assertEqual(fact_flags([row(1, 'My great-aunt left.', target)]), [])

    def test_address_titles_names_and_metaphors_are_negative_cases(self):
        for source, target in [('Aunt May, come in.', 'Moster May, kom in.'),
                               ('Uncle!', 'Farbror!'),
                               ('Thanks, Aunt May.', 'Tack, faster May.'),
                               ('Uncle Sam wants you.', 'Farbror Sam vill ha dig.'),
                               ('Mother Nature is cruel.', 'Moder natur är grym.'),
                               ('He is like a brother to me.', 'Han är som en bror för mig.')]:
            with self.subTest(source=source):
                self.assertEqual(fact_flags([row(1, source, target)]), [])
        self.assertIsNone(bound_relation('Moster, kom hit!'))
        self.assertEqual(bound_relation('Min moster Anna kom.'), (1, 'f', 'mother'))

    def test_unclear_source_keeps_its_own_path(self):
        self.assertEqual(fact_flags([row(1, 'My great-aunt left.', 'Min moster gick.', source_unclear=True)]), [])
        self.assertEqual(final_fact_check([row(1, 'My aunt left.', 'Min moster gick.', source_unclear=True)])['unsupported_precision'], 0)

    def test_possessive_ancestor_and_owner_edges(self):
        from translation_facts import relation_owner
        self.assertEqual(relation_owner("My mother's aunt came."), '1s')
        self.assertIsNone(relation_owner('Hello there.'))
        fact = relation_fact("My mother's aunt came.", 'Din mors moster kom.')
        self.assertEqual((fact['status'], fact['role']), ('contradiction', 'owner'))
        self.assertIsNone(relation_fact("My mother's aunt came.", 'Min mors moster kom.'))
        self.assertIsNone(lateral('Min moster eller morbror kom.'))  # two different relations: no single fact
        self.assertIsNone(fact_change('My aunt came.', 'Min moster kom.', 'Min moster kom.'))


class WordFormation(unittest.TestCase):
    def test_valid_and_unknown_compounds_survive(self):
        for word in ('mormor', 'farfar', 'farbror', 'gammelmoster', 'gammelfarbror', 'mormorsmor', 'farmorsbror', 'brorsdotter',
                     'systerdotter', 'barnbarn', 'barnbarnsbarn', 'kusinbarn', 'morbröderna', 'halvbror', 'svärmor',
                     'svärmorsdröm', 'barnmorska', 'farmorsbrorsdotter', 'fastersmor'):
            self.assertIsNone(kinship_form_issue(word), word)

    def test_malformed_kinship_words(self):
        for word in ('brormor', 'mosterfar', 'sonmor', 'gammelbror', 'gammelson', 'dotterbror', 'systerfar', 'moster-far',
                     'morgammelmor', 'farbror' * 5):
            self.assertEqual(kinship_form_issue(word), 'malformed', word)

    def test_word_over_the_row_boundary_is_joined_before_a_verdict(self):
        self.assertEqual(malformed_kinship('Min gammel-', 'moster kom.'), [])
        self.assertEqual(malformed_kinship('Min gammel-', 'bror kom.'), ['gammel-'])
        self.assertEqual(malformed_kinship('Min gammel-', 'Moster kom.'), [])  # not a continuation
        rows = [row(1, 'My great-aunt', 'Min gammel-'), row(2, 'came.', 'moster kom.')]
        self.assertEqual([f for f in fact_flags(rows) if f['category'] == 'grammar'], [])

    def test_malformed_word_needs_a_relation_in_the_source(self):
        bad = [row(1, 'My aunt came.', 'Min brormor kom.')]
        self.assertEqual([(f['category'], f['target_quote']) for f in fact_flags(bad)], [('grammar', 'brormor')])
        self.assertEqual(fact_flags([row(1, 'Something came.', 'Min brormor kom.')]), [])
        self.assertIn('brormor', fact_notes('My aunt came.', 'Min brormor kom.')['word_formation']['malformed_kinship'])


class LanguageResources(unittest.TestCase):
    def quotes(self, rows):
        return [(f['category'], f['target_quote']) for f in swedish_resource_flags(rows)]

    def test_degree_comparison_and_agreement(self):
        cases = {'Han är mer bättre.': [('grammar', 'mer bättre')],
                 'Han är bättre.': [],
                 'Det är väldigt.': [('grammar', 'är väldigt.')],
                 'Det är så.': [],
                 'Huset är stor.': [('grammar', 'Huset är stor')],
                 'Huset är stort.': [],
                 'Ägaren till huset är stor.': [],
                 'Hon har ett stor hus.': [('grammar', 'ett stor hus')],
                 'Hon har ett stort hus.': []}
        for target, expected in cases.items():
            with self.subTest(target=target):
                self.assertEqual(self.quotes([row(1, 'x', target)]), expected)

    def test_incomplete_sentence_finished_on_the_next_row_passes(self):
        rows = [row(1, 'It is very', 'Det är väldigt'), row(2, 'important.', 'viktigt.')]
        self.assertEqual(self.quotes(rows), [])
        closed = [row(1, 'It is very important.', 'Det är väldigt'), row(2, 'Yes.', 'Ja.')]
        self.assertEqual(self.quotes(closed), [('grammar', 'är väldigt')])
        self.assertEqual(self.quotes([row(1, 'It is very important.', 'Det är väldigt')]), [])  # last row: may be cut off

    def test_literal_idiom_only_when_the_source_uses_the_idiom(self):
        rows = [row(1, "It's raining cats and dogs.", 'Det regnar katter och hundar.'),
                row(2, 'Break a leg!', 'Bryt ett ben!'),
                row(3, 'He will break a leg if he falls.', 'Han bryter ett ben om han faller.'),
                row(4, 'He kicked the bucket over.', 'Han sparkade hinken.'),
                row(5, "It's raining cats and dogs.", 'Det ösregnar.')]
        found = swedish_resource_flags(rows)
        self.assertEqual([(f['id'], f['category']) for f in found], [(1, 'meaning'), (2, 'meaning')])
        self.assertEqual(found[0]['source_quote'], 'raining cats and dogs')

    def test_names_glossary_and_original_numbers_are_not_touched(self):
        rows = [row(1, 'Agent Brormor has 3 sisters.', 'Agent Brormor har 3 systrar.'),
                row(2, 'Det är väldigt bra.', 'Det är väldigt bra.')]
        self.assertEqual(swedish_resource_flags(rows), [])
        self.assertEqual(fact_flags(rows), [])

    def test_target_without_local_grammar_gets_meaning_check_and_explicit_statement(self):
        rows = [dict(id=1, source='Min gammelmoster gick.', en='My aunt left.'),
                dict(id=2, source='Det är väldigt.', en='It is very.')]
        flags = deterministic_flags(rows, 'en')
        self.assertEqual([(f['id'], f['category']) for f in flags], [(1, 'meaning')])
        self.assertEqual(grammar_support('en')['grammar'], 'unsupported')
        self.assertEqual(grammar_support('sv')['grammar'], 'local')
        summary = final_fact_check(rows, 'en')
        self.assertEqual((summary['grammar'], summary['reason'], summary['contradiction_relation']),
                         ('unsupported', 'no_local_grammar_resource', 1))

    def test_final_swedish_check_includes_facts_and_resources(self):
        rows = [row(1, 'My great-aunt left.', 'Min moster gick.'), row(2, 'He is better.', 'Han är mer bättre.')]
        ids = {(f['id'], f.get('check')) for f in deterministic_flags(rows)}
        self.assertIn((1, 'facts-578-v1'), ids)
        self.assertIn((2, 'language-resources-578-v1'), ids)


class Proposals(unittest.TestCase):

    def test_value_judgement_negation_number_condition_relation(self):
        cases = [('He came.', 'Han kom.', 'Han kom tyvärr.', 'value_judgement_added'),
                 ('He came.', 'Han kom.', 'Den idioten kom.', 'value_judgement_added'),
                 ('He came.', 'Han kom.', 'Han kom inte.', 'negation_added'),
                 ('He came.', 'Han kom.', 'Han kom 3 gånger.', 'number_added'),
                 ('Come if you can.', 'Kom om du kan.', 'Kom, du kan.', 'condition_lost'),
                 ('My great-aunt left.', 'Min gammelmoster eller gammelfaster gick.', 'Min moster gick.', 'relation_changed'),
                 ('My aunt left.', 'Min tant gick.', 'Min moster gick.', 'side_invented'),
                 ('My aunt left.', 'Min tant gick.', 'Din faster eller moster gick.', 'owner_changed'),
                 ('My aunt left.', 'Min tant gick.', 'Min brormor gick.', 'malformed_term')]
        for source, original, candidate, expected in cases:
            with self.subTest(candidate=candidate):
                self.assertEqual(proposal_issue(source, original, candidate), expected)
                self.assertEqual(proposal_issue(source, original, candidate, shortening=True) in (expected, 'reference_changed'),
                                 True)

    def test_supported_or_neutral_changes_pass(self):
        for source, original, candidate in [('Unfortunately he came.', 'Han kom.', 'Han kom tyvärr.'),
                                            ('He came three times.', 'Han kom tre gånger.', 'Han kom 3 gånger.'),
                                            ('He did not come.', 'Han kom inte.', 'Han kom aldrig.'),
                                            ('My aunt left.', 'Min moster gick.', 'Min faster eller moster gick.'),
                                            ('Come if you can.', 'Kom om du kan.', 'Kom ifall du kan.')]:
            with self.subTest(candidate=candidate):
                self.assertIsNone(proposal_issue(source, original, candidate))

    def test_unreadable_source_never_blocks_on_lexicon_alone(self):
        self.assertIsNone(fact_change('彼は来た。', 'Han kom.', 'Han kom tyvärr.'))

    def test_existing_contradiction_is_not_blamed_on_the_proposal(self):
        self.assertIsNone(fact_change('My great-aunt left.', 'Min moster gick.', 'Min moster gick nu.'))


class Ranking(unittest.TestCase):
    def test_order_of_proposals_never_decides(self):
        options = [('bounded', 'Det är en samlad apparat.'), ('whole_row', 'Det är en stram apparat.')]
        first = choose_candidate('Det är en stabil apparat.', options, [flag(5, 'x', 'stabil')])
        second = choose_candidate('Det är en stabil apparat.', options[::-1], [flag(5, 'x', 'stabil')])
        self.assertEqual(first[0], second[0])
        self.assertEqual(first[1]['runner_up'], second[1]['runner_up'])

    def test_a_proposal_that_solves_the_attested_defect_beats_the_smallest_change(self):
        source, original = 'My aunt came.', 'Min brormor kom.'
        flags = [flag(1, 'came', 'brormor', 'grammar')]
        options = [('bounded', 'Min brormoder kom.'), ('whole_row', 'Min faster eller moster kom.')]
        for order in (options, options[::-1]):
            text, report = choose_candidate(original, order, flags, source=source)
            self.assertEqual(text, 'Min faster eller moster kom.')
            self.assertEqual(report['runner_up'], 'Min brormoder kom.')

    def test_value_judgement_is_rejected_before_display(self):
        text, report = choose_candidate('Han kom.', [('bounded', 'Han kom tyvärr.'), ('whole_row', 'Den idioten kom.')],
                                        [flag(1, 'came', 'Han kom.')], source='He came.')
        self.assertIsNone(text)
        self.assertEqual(report['rejected'], {'value_judgement_added': 2})

    def test_neutral_rewording_can_win_over_a_literal_one(self):
        source = "It's raining cats and dogs."
        text, _ = choose_candidate('Det regnar katter och hundar.',
                                   [('bounded', 'Det regnar katter och hundar ute.'), ('whole_row', 'Det ösregnar.')],
                                   [flag(1, source, 'Det regnar katter och hundar.')], source=source)
        self.assertEqual(text, 'Det ösregnar.')


class Comparisons(unittest.TestCase):
    def run_compare(self, before, after, replies, **options):
        calls, records = [], []

        def call(request):
            calls.append(deepcopy(request))
            return replies[len(calls) - 1]
        result = select_repairs(before, after, {r['id'] for r in after}, key='sv', language='Swedish', model='reviewer',
                                call=call, record=records.append, **options)
        return result, calls, records

    def test_a_split_decision_is_never_adopted_in_either_order(self):
        before = [row(1, 'He came.', 'Han kom.')]
        after = [row(1, 'He came.', 'Han anlände.')]
        for replies in ([answer([1], 'b'), answer([1], 'b')], [answer([1], 'a'), answer([1], 'a')]):
            result, calls, records = self.run_compare(before, after, replies)
            self.assertEqual(result, before)
            self.assertEqual(len(calls), 2)
            self.assertEqual(records[-1]['outcomes'], {1: 'kept_split_verdict'})

    def test_both_orders_are_asked_in_the_same_context(self):
        rows = [row(1, 'Hello.', 'Hej.'), row(2, 'He came.', 'Han kom.'), row(3, 'Bye.', 'Hejdå.')]
        after = deepcopy(rows)
        after[1]['sv'] = 'Han anlände.'
        result, calls, _ = self.run_compare(rows, after, [answer([2], 'b'), answer([2], 'a')])
        self.assertEqual(result, after)
        first, second = (json.loads(c['prompt'])['rows'][0] for c in calls)
        self.assertEqual((first['a'], first['b']), (second['b'], second['a']))
        self.assertEqual(first['context_a'], second['context_b'])

    def test_the_same_pair_is_never_asked_again_even_in_a_new_batch(self):
        cache = {}
        before = [row(1, 'He came.', 'Han kom.'), row(2, 'Yes.', 'Ja.'), row(3, 'No.', 'Nej.')]
        after = deepcopy(before)
        after[0]['sv'] = 'Han anlände.'
        self.run_compare(before, after, [answer([1], 'a'), answer([1], 'b')], cache=cache)
        later = deepcopy(after)
        later[0]['sv'] = 'Han anlände.'
        later[2]['sv'] = 'Nä.'
        result, calls, records = self.run_compare(before, later, [answer([3], 'a'), answer([3], 'b')], cache=cache)
        self.assertEqual(len(calls), 2)
        self.assertEqual([r['id'] for r in json.loads(calls[0]['prompt'])['rows']], [3])
        self.assertEqual(records[-1]['outcomes'], {1: 'kept_original_better', 3: 'kept_original_better'})
        _, calls, records = self.run_compare(before, later, [], cache=cache)
        self.assertEqual(calls, [])
        self.assertTrue(records[-1]['reused'])

    def test_format_error_is_separate_from_disagreement_and_does_not_poison_cache(self):
        cache = {}
        before = [row(1, 'He came.', 'Han kom.')]
        after = [row(1, 'He came.', 'Han anlände.')]
        result, calls, records = self.run_compare(before, after, [{'done_reason': 'stop', 'response': '{}'}], cache=cache)
        self.assertEqual(result, before)
        self.assertEqual((records[0]['status'], records[0]['error_kind'], records[0]['outcomes']),
                         ('invalid', 'format', {1: 'kept_invalid_format'}))
        result, calls, records = self.run_compare(before, after, [answer([1], 'b'),answer([1], 'a')], cache=cache)
        self.assertEqual((result, len(calls), records[0]['reused']), (after, 2, False))

    def test_shorter_reading_time_decides_only_on_proven_equivalence(self):
        before = [row(1, 'He came.', 'Han kom hit.')]
        after = [row(1, 'He came.', 'Han kom.')]
        adopted, _, _ = self.run_compare(before, after, [answer([1], 'equivalent')] * 2, shorter={1})
        self.assertEqual(adopted, after)
        for replies in ([answer([1], 'uncertain')] * 2, [answer([1], 'equivalent'), answer([1], 'a')]):
            kept, _, _ = self.run_compare(before, after, replies, shorter={1})
            self.assertEqual(kept, before)
        kept, _, _ = self.run_compare(before, after, [answer([1], 'equivalent')] * 2)
        self.assertEqual(kept, before)

    def test_one_alternative_only_after_a_valid_no_better_verdict(self):
        before = [row(1, 'He came.', 'Han kom.')]
        after = [row(1, 'He came.', 'Han anlände.')]
        result, calls, records = self.run_compare(before, after, [answer([1], 'a'), answer([1], 'b'),
                                                                  answer([1], 'b'), answer([1], 'a')],
                                                  alternatives={1: 'Han dök upp.'})
        self.assertEqual(result[0]['sv'], 'Han dök upp.')
        self.assertEqual(len(calls), 4)
        self.assertTrue(records[-1]['alternative'])
        result, calls, records = self.run_compare(before, after, [answer([1], 'b'), answer([1], 'b'),
                                                                  answer([1], 'b'), answer([1], 'a')],
                                                  alternatives={1: 'Han dök upp.'})
        self.assertEqual((len(calls),result[0]['sv']), (4,'Han dök upp.'))
        for replies in ([answer([1], 'uncertain')] * 2,
                        [{'done_reason': 'stop', 'response': '{}'}]):
            result, calls, _ = self.run_compare(before, after, replies, alternatives={1: 'Han dök upp.'})
            self.assertEqual((result, len(calls)), (before, len(replies)))
        same_words, calls, _ = self.run_compare(before, after, [answer([1], 'a'), answer([1], 'b')],
                                                alternatives={1: 'Han, anlände!'})
        self.assertEqual((same_words, len(calls)), (before, 2))

    def test_connected_edits_get_no_alternative_and_long_input_is_never_asked(self):
        before = [row(1, 'He came', 'Han kom'), row(2, 'home.', 'hem.')]
        after = [row(1, 'He came', 'Han anlände'), row(2, 'home.', 'hemåt.')]
        result, calls, _ = self.run_compare(before, after, [answer([1, 2], 'a'), answer([1, 2], 'b')],
                                           alternatives={1: 'Han dök upp', 2: 'hem igen.'})
        self.assertEqual((result, len(calls)), (before, 2))
        long_before = [row(1, 'He came.', 'A' * 9000)]
        result, calls, records = self.run_compare(long_before, [row(1, 'He came.', 'B' * 9000)], [])
        self.assertEqual((result, calls, records[0]['outcomes']), (long_before, [], {1: 'kept_input_too_long'}))


class WorkerIntegration(unittest.TestCase):
    def setUp(self):
        self.patches = [patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'load_glossary', return_value=[]),
                        patch.object(worker, 'check_cancelled')]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_unsupported_value_judgement_is_stopped_without_a_model_call(self):
        rows = [row(1, 'He came.', 'Han kom.')]
        records = []
        with patch.object(worker, 'call_ollama') as call:
            result = worker.compare_repair_proposal({}, rows, [row(1, 'He came.', 'Han kom tyvärr.')], {1}, record=records.append,
                                                    flags=[flag(1, 'came', 'kom')])
        self.assertEqual(result, rows)
        call.assert_not_called()
        self.assertEqual(records, [{'stage': 'repair_guard', 'status': 'value_judgement_added', 'ids': [1]}])

    def test_runner_up_is_compared_once_through_the_real_route(self):
        job = {'id': 7}
        rows = [row(1, 'Hold on.', 'Håll på.')]
        flags = [flag(1, 'Hold on.', 'Håll på.')]
        bounded = [row(1, 'Hold on.', 'Vänta lite.')]
        rendered = [row(1, 'Hold on.', 'Vänta.')]
        candidate = worker.choose_repair_candidates(job, rows, bounded, rendered, flags, {}, target_key='sv')
        chosen = candidate[0]['sv']
        other = ({'Vänta lite.', 'Vänta.'} - {chosen}).pop()
        self.assertEqual(job['_repair_alternatives']['sv:1']['text'], other)
        replies = [answer([1], 'a'), answer([1], 'b'), answer([1], 'b'), answer([1], 'a')]
        records = []
        with patch.object(worker, 'call_ollama', side_effect=replies) as call:
            result = worker.compare_repair_proposal(job, rows, candidate, {1}, record=records.append, flags=flags)
        self.assertEqual(call.call_count, 4)
        self.assertEqual(result[0]['sv'], other)
        self.assertNotIn('sv:1', job['_repair_alternatives'])
        # The judged pair is never asked again, and a stale stash (text changed since ranking) is never used.
        job['_repair_alternatives'] = {'sv:1': {'original': 'Något annat.', 'chosen': chosen, 'text': other}}
        with patch.object(worker, 'call_ollama') as call:
            result = worker.compare_repair_proposal(job, rows, candidate, {1}, record=records.append, flags=flags)
        self.assertEqual((call.call_count, result), (0, rows))
        job.pop('_repair_comparison_cache')
        job['_repair_alternatives'] = {'sv:1': {'original': 'Något annat.', 'chosen': chosen, 'text': other}}
        with patch.object(worker, 'call_ollama', side_effect=replies[:2]) as call:
            result = worker.compare_repair_proposal(job, rows, candidate, {1}, record=records.append, flags=flags)
        self.assertEqual((call.call_count, result), (2, rows))

    def test_review_rows_carry_fact_evidence_and_mandatory_questions(self):
        meta = worker.translation_context_metadata(row(1, 'My great-aunt left.', 'Min moster gick.'), 'sv')
        self.assertEqual(meta['target_facts']['relation']['status'], 'contradiction')
        self.assertNotIn('target_facts', worker.translation_context_metadata(row(1, 'He left.', 'Han gick.'), 'sv'))
        with patch.object(worker, 'STANDARD_PIPELINE', False):
            self.assertEqual(worker.translation_context_metadata(row(1, 'My great-aunt left.', 'Min moster gick.'), 'sv'), {})

    def test_mandatory_questions_survive_a_shorter_instruction(self):
        system = audit_system('sv', 'Swedish', standard=True)
        for question in MANDATORY_REVIEW_QUESTIONS:
            self.assertIn(question.strip(), system)
        from specialist_translation import brief_instruction
        self.assertTrue(all(q.strip() in brief_instruction(system + ' ' + system) for q in MANDATORY_REVIEW_QUESTIONS))
        trimmed = system.replace(MANDATORY_REVIEW_QUESTIONS[1].strip(), '')
        self.assertIn(MANDATORY_REVIEW_QUESTIONS[1].strip(), keep_mandatory(trimmed))
        self.assertEqual(keep_mandatory(system), system)
        for target in ('sv', 'en'):
            self.assertFalse(any(q.strip() in audit_system(target, 'Swedish') for q in MANDATORY_REVIEW_QUESTIONS))

    def test_a_clean_model_verdict_cannot_hide_a_relation_contradiction(self):
        rows = [row(1, 'My great-aunt left.', 'Min moster gick.'), row(2, 'Good.', 'Bra.'),
                row(3, 'My aunt came.', 'Min brormor kom.')]
        clean = {'flags': [], 'comparisons': [dict(id=r['id'], source_meaning=r['source'], target_meaning=r['source'],
                                                   meaning_preserved=True, scope_preserved=True) for r in rows]}
        audit = []
        with patch.object(worker, 'FOCUSED_REVIEW', True), \
                patch.object(worker, 'call_ollama', return_value={'response': json.dumps(clean), 'done_reason': 'stop'}) as call:
            try:
                worker.assess_translation_quality(rows, audit=audit)
            except worker.SourceQualityError:
                pass
        deterministic = [entry for entry in audit if entry.get('deterministic')]
        self.assertEqual(deterministic[0]['bad_ids'], [1, 3])
        self.assertEqual([(f['id'], f['category']) for f in deterministic[0]['flags']], [(1, 'meaning'), (3, 'grammar')])
        self.assertEqual(deterministic[0]['flags'][0]['fact']['role'], 'relation')
        system = call.call_args.args[0]['system']
        self.assertTrue(all(q.strip() in system for q in MANDATORY_REVIEW_QUESTIONS))
        self.assertIn('target_facts', call.call_args.args[0]['prompt'])

    def test_the_brief_review_trial_keeps_every_mandatory_question(self):
        import os
        rows = [row(1, 'He came.', 'Han kom.'), row(2, 'Good.', 'Bra.')]
        clean = {'flags': [], 'comparisons': [dict(id=r['id'], source_meaning=r['source'], target_meaning=r['source'],
                                                   meaning_preserved=True, scope_preserved=True) for r in rows]}
        with patch.dict(os.environ, {'SUBSYNQ_REVIEW_TRIAL': 'brief'}), patch.object(worker, 'FOCUSED_REVIEW', True), \
                patch.object(worker, 'call_ollama', return_value={'response': json.dumps(clean), 'done_reason': 'stop'}) as call:
            worker.assess_translation_quality(rows, audit=[])
        system = call.call_args.args[0]['system']
        self.assertTrue(all(q.strip() in system for q in MANDATORY_REVIEW_QUESTIONS))

    def test_a_vanished_finding_is_not_an_approved_repair(self):
        before = [row(1, 'My great-aunt left.', 'Min moster gick.')]
        after = [row(1, 'My great-aunt left.', 'Min faster gick.')]
        reviews = [{'flags': [flag(1, 'great-aunt', 'moster')]}]
        remaining = outstanding_findings(reviews, after, 'sv', deterministic_flags(after), before)
        self.assertEqual([(f['id'], f['target_quote']) for f in remaining], [(1, 'faster')])
        fixed = [row(1, 'My great-aunt left.', 'Min gammelmoster eller gammelfaster gick.')]
        self.assertEqual(outstanding_findings(reviews, fixed, 'sv', deterministic_flags(fixed), before), [])

    def test_a_repair_that_introduces_a_contradiction_is_reverted(self):
        rows = [row(1, 'My great-aunt left.', 'Min gammelmoster eller gammelfaster gick.')]
        bad = [row(1, 'My great-aunt left.', 'Min moster gick.')]
        records = []
        with patch.object(worker, 'repair_flagged_translation_split', return_value=deepcopy(bad)):
            result = worker.repair_flagged_translation({'id': 1}, rows, [flag(1, 'left', 'gick')], record=records.append)
        self.assertEqual(result, rows)
        self.assertEqual(records[-1]['stage'], 'repair_reverted')

    def test_review_decisions_count_facts_and_guards_per_target_without_texts(self):
        job = {'id': 3}
        for target_key in ('sv', 'en'):
            rows = [dict(id=1, source='My great-aunt left.', **{target_key: 'Min moster gick.' if target_key == 'sv' else 'My aunt left.'}),
                    dict(id=2, source='My aunt came.', **{target_key: 'Min moster kom.' if target_key == 'sv' else 'My aunt came.'})]
            payload = {'reviews': [], 'repair_steps': [{'stage': 'repair_guard', 'status': 'side_invented', 'ids': [2]}]}
            worker.record_review(job, payload, deepcopy(rows), rows, target_key)
            summary = job['review_decisions'][target_key]
            self.assertEqual(summary['facts']['contradiction_relation'], 1)
            self.assertEqual(summary['guarded'], {'side_invented': 1})
            self.assertEqual((summary['refusals'], summary['outcomes']), ({}, {}))
            self.assertFalse(any(isinstance(v, str) and 'moster' in v for v in summary['facts'].values()))
        self.assertEqual(job['review_decisions']['sv']['facts']['unsupported_precision'], 1)
        self.assertEqual(job['review_decisions']['en']['facts']['grammar'], 'unsupported')

    def test_clean_rows_add_no_review_decisions(self):
        job = {'id': 4}
        rows = [row(1, 'He came.', 'Han kom.')]
        worker.record_review(job, {'reviews': []}, deepcopy(rows), rows, 'sv')
        self.assertNotIn('review_decisions', job)


if __name__ == '__main__':
    unittest.main()
