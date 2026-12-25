import json
import unittest
from unittest.mock import patch

import worker
from repair_comparison import changes_outside, choose_candidate, select_repairs


def flag(target_quote, row_id=5, category='meaning'):
    return {'id': row_id, 'category': category, 'source_quote': 'x', 'target_quote': target_quote, 'reason': 'Konkret fel.'}


class ChooseCandidateTests(unittest.TestCase):
    ORIGINAL = 'Han har 3 bröder och kommer inte i dag.'

    def test_refused_edit_cannot_let_invalid_rewrite_through(self):
        row = dict(id=5,source='He has 3 sisters and will not come today.',sv=self.ORIGINAL)
        refused = self.ORIGINAL.replace('bröder','systrar')
        result = worker.choose_repair_candidates({},[row],[dict(row,sv=refused)],
                    [dict(row,sv='Vi har vänner.')],[flag('bröder')],{5:{worker.wording_key(refused)}})
        self.assertEqual(result,[row])

    def test_smallest_change_that_resolves_wins_over_rewrite(self):
        text, report = choose_candidate(self.ORIGINAL, [('bounded', 'Han har 3 systrar och kommer inte i dag.'),
                                                        ('whole_row', 'Han har 3 systrar men dyker inte upp i dag.')],
                                        [flag('bröder')])
        self.assertEqual(report['rejected'], {'outside_scope': 1})
        self.assertEqual(text, 'Han har 3 systrar och kommer inte i dag.')
        self.assertEqual(report['chosen'], 'bounded')

    def test_whole_row_rewrite_allowed_when_whole_line_is_flagged_and_kept_as_second_candidate(self):
        original = 'Håll ut.'
        text, report = choose_candidate(original, [('bounded', 'Håll ut. Nu.'), ('whole_row', 'Vänta lite.')], [flag(original)])
        self.assertEqual(report['kept'], ['bounded', 'whole_row'])
        self.assertEqual(text, 'Vänta lite.')   # the bounded edit leaves the flagged words intact and does not resolve it

    def test_refused_wording_is_checked_per_candidate(self):
        text, report = choose_candidate('Det är en stabil apparat.',
                                        [('bounded', 'Det är en samlad apparat.'), ('whole_row', 'Det är en stram apparat.')],
                                        [flag('stabil')], refused_keys={'Det är en samlad apparat.'})
        self.assertEqual(report['rejected'], {'refused_before': 1})
        self.assertEqual(text, 'Det är en stram apparat.')

    def test_equal_candidates_leave_one(self):
        text, report = choose_candidate('A b.', [('bounded', 'A c.'), ('whole_row', 'A  c.')], [flag('b')])
        self.assertEqual(report['kept'], ['bounded'])
        self.assertEqual(report['rejected'], {'duplicate': 1})
        self.assertEqual(text, 'A c.')

    def test_number_and_negation_losses_are_rejected(self):
        original = 'Vi var 12 och ingen kom hem.'
        source = 'We were 12 and nobody came home.'
        lost = choose_candidate(original, [('whole_row', 'Vi var elva och alla kom hem.')], [flag(original)], source=source)
        self.assertIsNone(lost[0])
        self.assertEqual(lost[1]['rejected'], {'number_lost': 1})
        spelled = choose_candidate(original, [('whole_row', 'Vi var tolv och ingen kom hem.')], [flag(original)], source=source)
        self.assertEqual(spelled[0], 'Vi var tolv och ingen kom hem.')
        both = choose_candidate(original, [('whole_row', 'Vi var tolv och alla kom hem.')], [flag(original)], source=source)
        self.assertEqual(both[1]['rejected'], {'negation_lost': 1})
        negation = choose_candidate(original, [('whole_row', 'Vi var 12 och alla kom hem.')], [flag(original)], source=source)
        self.assertEqual(negation[1]['rejected'], {'negation_lost': 1})
        kept = choose_candidate(original, [('whole_row', 'Vi var 12 och ingen tog sig hem.')], [flag(original)], source=source)
        self.assertEqual(kept[0], 'Vi var 12 och ingen tog sig hem.')
        outside = choose_candidate('Han kommer inte nu.', [('bounded', 'Hon kommer nu.')], [flag('Han kommer')])
        self.assertEqual(outside[1]['rejected'], {'outside_scope': 1})

    def test_at_most_two_candidates_and_never_the_original(self):
        text, report = choose_candidate('A b.', [('bounded', 'A b.'), ('whole_row', 'A c.'), ('third', 'A d.')], [flag('b')])
        self.assertEqual(report['proposals'], 2)
        self.assertEqual(report['rejected'], {'unchanged': 1})
        self.assertEqual(text, 'A c.')

    def test_changes_outside(self):
        self.assertFalse(changes_outside('Han har bröder.', 'Han har systrar.', ['bröder']))
        self.assertTrue(changes_outside('Han har bröder.', 'Hon har systrar.', ['bröder']))


class SpanRepairWiringTests(unittest.TestCase):
    ROWS = [{'id': 4, 'source': 'Look.', 'sv': 'Titta.'},
            {'id': 5, 'source': 'My grandson is here.', 'sv': 'Min son är här.'},
            {'id': 6, 'source': 'Good.', 'sv': 'Bra.'}]
    FLAG = {'id': 5, 'category': 'meaning', 'source_quote': 'grandson', 'target_quote': 'Min son är här.',
            'reason': 'Barnbarnet har blivit son, en generation fel.'}

    def run_repair(self, render):
        answer = {'rows': [{'id': 5, 'intended_meaning': 'My grandson is here.',
                            'edits': [{'before': 'Min son är här.', 'after': 'Mitt barnbarn är här.'}]}]}
        job, steps = {'id': -1}, []
        with patch.object(worker, 'check_cancelled'), \
                patch.object(worker, 'call_ollama', return_value={'response': json.dumps(answer)}), \
                patch.object(worker, 'render_whole_cue_meanings', side_effect=render):
            result = worker.repair_translation_spans(job, [dict(r) for r in self.ROWS], [dict(self.FLAG)], record=steps.append)
        return result, job, steps

    def test_invalid_rewrite_keeps_the_validated_bounded_repair(self):
        def render(*args, **kwargs):
            raise ValueError('Betydelsens målformulering ändrar rad-ID eller saknar giltig text.')
        result, job, steps = self.run_repair(render)
        self.assertEqual(result[1]['sv'], 'Mitt barnbarn är här.')
        self.assertIn('phrase_render_invalid', [s['stage'] for s in steps])
        self.assertEqual(job['_repair_candidates']['chosen'], {'bounded': 1})

    def test_rewrite_that_drops_the_generation_does_not_overwrite_the_concrete_proposal(self):
        def render(job, rows, flags, answer, *args, **kwargs):
            return [{**item, 'edits': [{'before': 'Min son är här.', 'after': 'Mitt barnbarn är här nu.'}]} for item in answer]
        result, job, steps = self.run_repair(render)
        self.assertEqual(result[1]['sv'], 'Mitt barnbarn är här.')   # smallest resolving change; rewrite stays recorded
        report = next(s for s in steps if s['stage'] == 'repair_candidates')['candidates'][0]
        self.assertEqual(report['kept'], ['bounded', 'whole_row'])
        self.assertEqual(job['_repair_candidates']['proposals'], 2)

    def test_interrupt_is_never_hidden(self):
        class Stop(Exception):
            pass
        def render(*args, **kwargs):
            raise Stop()
        with self.assertRaises(Stop):
            self.run_repair(render)

    def test_neighbours_are_untouched(self):
        result, _job, _steps = self.run_repair(lambda job, rows, flags, answer, *a, **k: answer)
        self.assertEqual([r['sv'] for r in result], ['Titta.', 'Mitt barnbarn är här.', 'Bra.'])


def decision(choice, a, b, sufficient=True):
    return {'id': 0, 'reason': 'Konkret skillnad i betydelse.', 'a_acceptable': a, 'b_acceptable': b, 'evidence_sufficient': sufficient}


class ComparisonOutcomeTests(unittest.TestCase):
    BEFORE = [{'id': 1, 'source': 'Two dogs.', 'sv': 'Tre hundar.'}, {'id': 2, 'source': 'Not now.', 'sv': 'Inte nu.'}]

    def run_select(self, first, second, *, refused=frozenset(), after_text='Två hundar.'):
        after = [dict(self.BEFORE[0], sv=after_text), dict(self.BEFORE[1])]
        replies = iter([first, second])
        def call(request):
            ids = [r['id'] for r in json.loads(request['prompt'])['rows']]
            rows = [{**next(replies), 'id': ids[0]}]
            return {'done_reason': 'stop', 'response': json.dumps({'rows': rows})}
        records = []
        result = select_repairs([dict(r) for r in self.BEFORE], after, {1}, key='sv', language='Swedish', model='m',
                                call=call, record=records.append, refused=refused)
        return result, records[-1]

    def test_same_clear_winner_in_both_orders_is_adopted(self):
        result, record = self.run_select(decision('b', False, True), decision('a', True, False))
        self.assertEqual(result[0]['sv'], 'Två hundar.')
        self.assertEqual(record['outcomes'], {1: 'adopted_improved'})
        self.assertFalse(record['approves_subtitle'])

    def test_order_dependent_verdict_keeps_original(self):
        result, record = self.run_select(decision('b', False, True), decision('b', False, True))
        self.assertEqual(result[0]['sv'], 'Tre hundar.')
        self.assertEqual(record['outcomes'], {1: 'kept_split_verdict'})

    def test_equivalence_keeps_original_and_refused_target_is_not_approved_by_no_winner(self):
        result, record = self.run_select(decision('e', True, True), decision('e', True, True))
        self.assertEqual(result[0]['sv'], 'Tre hundar.')
        self.assertEqual(record['outcomes'], {1: 'kept_equivalent'})
        result, record = self.run_select(decision('n', False, False), decision('n', False, False), refused={1})
        self.assertEqual(result[0]['sv'], 'Tre hundar.')
        self.assertEqual(record['outcomes'], {1: 'kept_no_winner'})
        self.assertFalse(record['approves_subtitle'])

    def test_insufficient_evidence_keeps_original(self):
        result, record = self.run_select(decision('b', False, True, False), decision('a', True, False, False))
        self.assertEqual(result[0]['sv'], 'Tre hundar.')
        self.assertEqual(record['outcomes'], {1: 'kept_uncertain'})


if __name__ == '__main__':
    unittest.main()
