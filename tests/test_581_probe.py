import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.append(str(Path(__file__).resolve().parents[1] / 'tools'))
import probe_581_facts as probe  # noqa: E402

DOCS = probe.ROOT / 'tests' / 'fixtures'
STORED = all((DOCS / name).is_file() for name in (probe.FILTER, probe.ANSWERS))


def no_network(*_args, **_kwargs):
    raise AssertionError('The probe may not open a connection')


class Offline(unittest.TestCase):
    def setUp(self):
        for name in ('socket.socket', 'socket.create_connection'):
            patcher = patch(name, no_network)
            patcher.start()
            self.addCleanup(patcher.stop)


@unittest.skipUnless(STORED, 'synthetic meaning fixtures unavailable')
class Replay(Offline):
    @classmethod
    def setUpClass(cls):
        cls.cases = probe.load()
        cls.results = probe.replay(cls.cases)

    def test_first_pass_variant_keeps_target_source_and_parameters(self):
        for case in probe.load():
            if case['route'] != 'prompt':continue
            base, trial = probe.first_requests(case)
            self.assertEqual({**base,'prompt':trial['prompt']},trial)
            self.assertIn(case['source'],trial['prompt'])
            self.assertIn('Produce only the Swedish translation',trial['prompt'])
            self.assertLess(len(trial['prompt']),len(base['prompt']))

    def test_the_same_84_and_61_cases(self):
        self.assertEqual(len(self.cases), 84)
        routes = [case['route'] for case in self.cases]
        self.assertEqual([routes.count(name) for name in ('prompt', 'unsupported', 'copy')], [61, 22, 1])
        for rows, harms, repairs in ((self.results, 64, 56), ([r for r in self.results if r['route'] == 'prompt'], 46, 39)):
            totals = probe.count(rows)
            self.assertEqual((totals['stored_harms_stopped'], totals['stored_repairs_stopped']), (harms, repairs))
            self.assertEqual(totals['harms_stopped'] + totals['harms_passed'], len(rows))
            self.assertEqual(totals['repairs_stopped'] + totals['repairs_passed'], len(rows))

    def test_no_stored_stop_of_a_harm_is_gone_and_no_repair_is_lost(self):
        changes = probe.changes(self.results)
        self.assertEqual(changes['safety_regressions'], [])
        self.assertEqual(changes['repairs_newly_stopped'], [])
        self.assertEqual(probe.count(self.results)['simulated_harms_adopted'], 0)

    def test_a_lost_stop_is_found_behind_an_equal_total(self):
        def row(name, stored, stop):
            return dict(id=name, harm=dict(stored=stored, stop=stop), repair=dict(stored=None, stop=None))
        changes = probe.changes([row('x1', 'roles_changed', None), row('x2', None, 'roles_changed')])
        self.assertEqual((changes['safety_regressions'], changes['harms_newly_stopped']), (['x1'], ['x2']))

    def test_exit_status_follows_the_harms(self):
        for passes, status in ((False, 0), (True, 1)):
            choose = (lambda before, candidates, flags, **_kw: (candidates[0][1], {'rejected': {}})) if passes else probe.choose_candidate
            with self.subTest(passes=passes), patch.object(probe, 'choose_candidate', choose), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(probe.main([]), status)
                self.assertEqual(json.loads(out.getvalue())['questions']['sent'], 0)

    def test_every_stopped_repair_says_what_is_missing(self):
        for result in self.results:
            if result['repair']['stop']:
                with self.subTest(case=result['id']):
                    self.assertTrue(result['repair']['grounds'])
                    self.assertIn(result['repair']['status'], ('undetermined', 'contradicted'))

    def test_questions_for_all_stored_cases(self):
        lines, key = probe.questions(self.cases)
        self.assertEqual((len(lines), len(key)), (168, 168))
        first = [item['right'] for item in key if item['order'] == 1]
        self.assertTrue(20 < first.count('a') < 64, 'the first order may not point to the right text')


class Neutral(Offline):
    def setUp(self):
        super().setUp()
        self.cases = [*probe.controls(), *probe.controls(probe.TIES)]
        self.case = self.cases[0]

    def ask(self, call):
        return probe.compare(self.case, self.case['wrong'], self.case['right'], call)[:2]

    def test_the_question_never_tells_which_text_is_current(self):
        lines, key = probe.questions(self.cases, rules=probe.target_rules())
        self.assertEqual(len(lines), 2 * len(self.cases))
        for one, two in zip(lines[::2], lines[1::2]):
            self.assertEqual((one['question'], one['order'], two['order']), (two['question'], 1, 2))
            probe.check_neutral(one['request'], two['request'])
        shown = json.dumps(lines, ensure_ascii=False)
        for item in key:
            self.assertNotIn(f'"{item["case"]}"', shown)
        self.assertEqual({tuple(sorted(line)) for line in lines}, {('order', 'question', 'request')})
        self.assertEqual({(k['question'], k['right']) for k in key}, {(n, side) for n in range(1, len(self.cases) + 1) for side in 'ab'})
        # The order of the table does not change a question.
        self.assertEqual(probe.questions(self.cases[::-1], rules=probe.target_rules()), (lines, key))

    def test_a_leading_question_is_refused(self):
        _final, _outcome, pair = probe.compare(self.case, self.case['wrong'], self.case['right'], probe.verdicts(lambda row: (False, False, False)))
        probe.check_neutral(*pair)

        def changed(request, **fields):
            packet = json.loads(request['prompt'])
            packet['rows'][0].update(fields)
            return {**request, 'prompt': json.dumps(packet, ensure_ascii=False)}
        for first, second in ((pair[0], pair[0]), (changed(pair[0], current='a'), changed(pair[1], current='b')),
                              (changed(pair[0], source='x'), pair[1]), ({**pair[0], 'system': 'Prefer B.'}, pair[1])):
            with self.assertRaises(ValueError):
                probe.check_neutral(first, second)

    def test_only_a_repair_proved_in_both_orders_is_adopted(self):
        case, right = self.case, self.case['right']
        for judge, outcome in ((probe.knows({right}), 'adopted_improved'),
                               (lambda row: (True, False, True), 'kept_split_verdict'),
                               (lambda row: (False, True, True), 'kept_split_verdict'),
                               (lambda row: (True, True, True), 'kept_equivalent'),
                               (lambda row: (False, False, True), 'kept_no_winner'),
                               (lambda row: (row['a'] == right, row['b'] == right, False), 'kept_uncertain'),
                               (probe.knows({case['wrong']}), 'kept_original_better')):
            with self.subTest(outcome=outcome):
                self.assertEqual(self.ask(probe.verdicts(judge)), (right if outcome == 'adopted_improved' else case['wrong'], outcome))

    def test_a_malformed_answer_keeps_the_current_text(self):
        good = probe.verdicts(probe.knows({self.case['right']}))

        def rows(change):
            def call(request):
                answer = json.loads(good(request)['response'])['rows']
                change(answer)
                return probe.reply(answer)
            return call
        broken = {
            'other id': rows(lambda r: r[0].update(id=2)), 'boolean id': rows(lambda r: r[0].update(id=True)),
            'missing row': rows(lambda r: r.clear()), 'repeated row': rows(lambda r: r.append(dict(r[0]))),
            'number for boolean': rows(lambda r: r[0].update(a_acceptable=1)), 'no reason': rows(lambda r: r[0].update(reason='')),
            'extra field': rows(lambda r: r[0].update(winner='b')),
            'cut off': lambda request: {**good(request), 'done_reason': 'length'},
            'repeated key': lambda request: {**good(request), 'response': good(request)['response'].replace(
                '"a_acceptable"', '"b_acceptable": true, "a_acceptable"')},
            'no JSON': lambda request: {**good(request), 'response': 'B'}}
        for name, call in broken.items():
            with self.subTest(answer=name):
                self.assertEqual(self.ask(call), (self.case['wrong'], 'kept_invalid_format'))

    def test_two_right_or_two_wrong_texts_replace_nothing(self):
        for case in probe.controls(probe.TIES):
            right = {case['right'], case['wrong']} if case['kind'] == 'both_right' else set()
            for before, after in probe.directions(case).values():
                with self.subTest(case=case['id'], before=before):
                    final, outcome, asked = probe.compare(case, before, after, probe.verdicts(probe.knows(right)))
                    self.assertEqual((final, len(asked)), (before, 2))
                    self.assertEqual(outcome, 'kept_equivalent' if right else 'kept_no_winner')

    def test_parts_are_split_by_event(self):
        self.assertEqual({probe.event(name) for name in ('new3', 'direct3', 'reverse3')}, {'new3'})
        self.assertEqual({probe.event(name) for name in ('base3', 'flip3')}, {'base3'})
        self.assertEqual({probe.part(case['event']) for case in self.cases}, {'development', 'final'})


if __name__ == '__main__':
    unittest.main()
