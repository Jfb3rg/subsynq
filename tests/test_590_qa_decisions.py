import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import comparison_budget
import compare_repair_batch as trial
import repair_comparison
import repair_decisions as book
import worker

CASE = ('We leave at dawn.', 'Vi åker i skymningen.', 'Vi åker i gryningen.', 'meaning', 'skymningen')
ROWS, FLAGS = trial.material((CASE,))


def split(row, good):
    return (False, good['b'])


def run(judge=split, aspects=None, cases=(CASE,), rows=None, flags=None, **kw):
    if rows is None:
        rows, flags = trial.material(cases)
    return trial.run(copy.deepcopy(rows), copy.deepcopy(flags), batch=False, engine=trial.Engine(cases, judge=judge, aspects=aspects), **kw)


def outcome(result, n=-1):
    return [s for s in result['steps'] if s['stage'] == 'repair_comparison'][n]['outcomes']


class Targeted(unittest.TestCase):

    def test_a_split_verdict_gets_one_pair_with_grammar_and_support_apart(self):
        result = run()
        self.assertEqual([k for k, _ in result['engine'].log], ['phrase', 'comparison', 'comparison', 'targeted', 'targeted'])
        self.assertEqual(result['result'][1]['sv'], CASE[2])
        step = [s for s in result['steps'] if s.get('targeted')][0]
        self.assertEqual(step['aspects'], {1: dict(grammatical=dict(current=False, proposal=True), supported=dict(current=False, proposal=True))})
        self.assertEqual((result['calls'][('sv', 1)], result['calls'][('*', -1)]), (4, 2))
        self.assertEqual(result['summary']['left_reserved'], 0)
        self.assertEqual([s['step'] for s in result['ledger']['listed'][0]['steps']], ['comparison', 'targeted_comparison'])

    def test_the_question_does_not_reveal_which_text_is_the_current_one(self):
        for kind, request in run()['engine'].requests:
            if kind != 'targeted':
                continue
            row = json.loads(request['prompt'])['rows'][0]
            self.assertEqual(row['questioned'], [dict(category='meaning', source_quote=CASE[0])])
            self.assertNotIn(FLAGS[0]['reason'], request['prompt'])
            self.assertIn('evaluation', request['system'])

    def test_grammar_never_makes_up_for_missing_support_or_the_other_way(self):
        def verdict(current, proposal):
            first = (current[0], proposal[0], current[1], proposal[1])
            second = (proposal[0], current[0], proposal[1], current[1])
            seen = []
            def aspects(_row, _good):
                seen.append(1)
                return first if len(seen) == 1 else second
            return run(aspects=aspects)
        for current, proposal, expected in (
                ((True, False), (True, True), 'adopted_improved'), ((False, True), (True, True), 'adopted_improved'),
                ((True, False), (False, True), 'kept_no_winner'), ((False, True), (True, False), 'kept_no_winner'),
                ((True, True), (True, True), 'kept_equivalent'), ((True, True), (True, False), 'kept_original_better')):
            with self.subTest(current=current, proposal=proposal):
                result = verdict(current, proposal)
                self.assertEqual(outcome(result), {1: expected})
                self.assertEqual(result['result'][1]['sv'], CASE[2] if expected.startswith('adopted') else CASE[1])

    def test_still_split_is_final(self):
        result = run(aspects=lambda r, good: (False, good['b'], False, good['b']))
        self.assertEqual(outcome(result), {1: 'kept_split_verdict'})
        self.assertEqual(result['result'], ROWS)
        self.assertEqual(result['engine'].count('targeted'), 2)
        again = trial.run(ROWS, FLAGS, batch=False, engine=trial.Engine((CASE,), judge=split), job=dict(result['job'], _budgeted_comparisons=False))
        self.assertEqual(again['engine'].count('targeted'), 0)
        self.assertEqual(again['result'], ROWS)

    def test_no_attempt_without_a_split_or_without_room(self):
        self.assertEqual(run(judge=lambda r, good: (True, True))['engine'].count('targeted'), 0)
        self.assertEqual(run(judge=lambda r, good: (False, False))['engine'].count('targeted'), 0)
        def spent(path):
            ticket = comparison_budget.reserve(path, 7, 'sv', [1], needed=1)
            ticket.spend()
            ticket.release()
        result = run(prepare=spent)
        self.assertEqual(result['engine'].count('comparison', 'targeted'), 2)
        self.assertEqual(result['result'], ROWS)
        self.assertEqual(outcome(result), {1: 'kept_split_verdict'})
        self.assertIn('kept_split_verdict:', result['ledger']['listed'][0]['steps'][-1]['reason'])

    def test_a_split_on_a_finding_that_does_not_quote_the_row_is_not_tried_again(self):
        result = run(rows=ROWS, flags=[dict(FLAGS[0], source_quote='We stay here.')])
        self.assertEqual(result['engine'].count('targeted'), 0)
        self.assertEqual(result['result'], ROWS)

    def test_an_unknown_delivery_of_the_targeted_question_is_not_repeated(self):
        engine = trial.Engine((CASE,), judge=split)
        sent = []
        def lost(http, timeout=None):
            if engine.kind(json.loads(http.data)) == 'targeted':
                sent.append(1)
                raise ConnectionResetError('reset')
            return engine(http, timeout)
        class Proxy:
            __call__ = staticmethod(lost)
            __getattr__ = lambda self, name: getattr(engine, name)
        result = trial.run(copy.deepcopy(ROWS), FLAGS, batch=False, engine=Proxy())
        self.assertEqual(len(sent), 1)
        self.assertEqual(result['result'], ROWS)
        self.assertEqual(result['summary']['left_reserved'], 0)
        self.assertEqual(result['ledger']['outcomes'], {'kept': 1})

    def test_an_invented_evaluation_is_stopped_before_any_comparison(self):
        for text in ('Vi åker tyvärr i gryningen.', 'Vi åker lyckligtvis i gryningen.'):
            with self.subTest(text=text):
                case = (*CASE[:2], text, 'fragment', None)
                result = run(judge=None, cases=(case,))
                self.assertEqual(result['engine'].count('comparison', 'targeted'), 0)
                self.assertEqual(result['result'], ROWS)
                self.assertEqual(result['ledger']['listed'][0]['steps'][-1]['step'], 'fact_guard')


class Route(unittest.TestCase):

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.media = self.folder / 'video.mkv'
        self.media.touch()
        self.output = self.folder / 'out.srt'
        for name in ('update_job', 'save_doubtful_report', 'note_report_error'):
            self.enterContext(patch.object(worker, name))
        self.enterContext(patch.object(worker, 'FOCUSED_REVIEW', True))
        self.reviews = 0

    def answers(self, wrong):
        def review(ids):
            self.reviews += 1
            named = {f['id']: f for f in wrong if f['id'] in ids and self.reviews == 1}
            return dict(flags=list(named.values()), comparisons=[
                dict(id=i, source_meaning='A' if i in named else 'Same.', target_meaning='B' if i in named else 'Same.',
                     meaning_preserved=i not in named, scope_preserved=True) for i in ids])
        return review

    def review(self, rows, flags, cases, *, light=True, final=False, batch=False, **kw):
        job = dict(id=7, _budgeted_comparisons=True, reading_context=dict(duration=rows[-1]['end'] + 5))
        engine = trial.Engine(cases, review=self.answers(flags), **kw)
        patches = trial.environment(worker, self.folder, engine, batch=batch)
        for p in patches:
            p.start()
        try:
            if light:
                worker.review_light(job, rows, 'once')
            else:
                with patch.object(worker, 'LIGHT_REVIEW', False):
                    worker.review_and_save_translation(job, rows, final=final)
        finally:
            for p in reversed(patches):
                p.stop()
        return job, engine, json.loads((self.folder / 'job-7.json').read_text())

    def write(self, job, rows):
        def publish(db, job, media, key, candidate, *args):
            self.output.write_text(candidate, encoding='utf-8')

            job.setdefault('target_outcomes', {}).setdefault(key, {}).update(phase='verified', sha=hashlib.sha256(candidate.encode()).hexdigest())
            return self.output
        with patch.object(worker.publication, 'publish', side_effect=publish):
            return worker.write_srt(job, self.media, rows)

    def balanced(self, ledger):
        self.assertEqual(ledger['total'], sum(ledger['outcomes'].values()))
        self.assertEqual(ledger['total'], len(ledger['listed']) + ledger['omitted'])
        self.assertEqual(ledger['total'], sum(ledger['reasons'].values()))
        self.assertEqual(ledger['omitted'], sum(ledger['omitted_outcomes'].values()))
        self.assertEqual(sum(ledger['file'].values()), ledger['outcomes'].get('adopted', 0))

    def test_a_proposal_is_followed_from_the_first_check_to_the_file(self):
        for batch in (False, True):
            with self.subTest(batch=batch):
                self.reviews = 0
                rows, flags = trial.material(trial.CASES[:3])
                job, _engine, report = self.review(rows, flags, trial.CASES[:3], batch=batch)
                before = report['review_decisions']['ledger']
                self.balanced(before)
                self.assertEqual((before['outcomes'], before['file']), ({'adopted': 3}, {'not_written': 3}))
                self.write(job, rows)
                ledger = job['review_decisions']['sv']['ledger']
                self.balanced(ledger)
                self.assertEqual(ledger['file'], {'verified': 3})
                for entry in ledger['listed']:
                    row = next(r for r in rows if r['id'] == entry['id'])
                    self.assertEqual(entry['text'], book.digest(row['sv']))
                    self.assertIn(row['sv'], self.output.read_text())
                    self.assertEqual(entry['source_version'], book.source_version(row))
                    self.assertTrue(entry['steps'])
                self.assertNotIn('gryningen', json.dumps(ledger, ensure_ascii=False))

    def test_a_disputed_finding_stays_in_the_report_in_both_routes(self):

        cases = (CASE, trial.CASES[1])
        judge = lambda r, good: split(r, good) if r['source'] == CASE[0] else (good['a'], good['b'])
        for light in (True, False):
            with self.subTest(light=light):
                self.reviews = 0
                (self.folder / 'jobs.db').unlink(missing_ok=True)
                rows, flags = trial.material(cases)
                job, engine, report = self.review(rows, flags, cases, light=light, judge=judge,
                                                  aspects=lambda r, good: (False, good['b'], False, good['b']))
                self.assertEqual((engine.count('review'), rows[3]['sv']), (1 if light else 2, trial.CASES[1][2]))
                self.assertEqual(engine.count('targeted'), 2)
                self.assertEqual(rows[1]['sv'], CASE[1])

                expected = [1, 3] if light else [1]
                self.assertEqual([f['id'] for f in report['open_findings']], expected)
                self.assertEqual([f['id'] for f in job['review_findings']['sv']], expected)
                self.assertEqual(job['review_counts']['sv']['remaining'], len(expected))
                self.assertEqual(job['review_decisions']['sv']['outcomes'], {'kept_split_verdict': 1, 'adopted_improved': 1})
                self.assertIs(report['open_findings'][0].get('review_disagreement', False), not light)

    def test_a_blocked_file_says_so_for_every_adopted_proposal(self):
        rows, flags = trial.material((CASE,))
        job, _engine, _report = self.review(rows, flags, (CASE,))
        with self.assertRaises(worker.ExportQualityError):
            self.write(job, [*rows[:-1], dict(rows[-1], sv='')])
        ledger = job['review_decisions']['sv']['ledger']
        self.balanced(ledger)
        self.assertEqual((ledger['outcomes'], ledger['file']), ({'adopted': 1}, {'blocked': 1}))
        self.assertFalse(self.output.exists())

    def test_a_text_changed_after_the_decision_is_never_called_verified(self):
        rows, flags = trial.material((CASE,))
        job, _engine, _report = self.review(rows, flags, (CASE,))
        self.write(job, [dict(r, sv='Vi reser i gryningen.') if r['id'] == 1 else r for r in rows])
        self.assertEqual(job['review_decisions']['sv']['ledger']['file'], {'changed': 1})


class Ledger(unittest.TestCase):
    row = dict(id=1, sv='a', source='s', start=0., end=1.)

    def balanced(self, job, rows):
        s = book.settle_review(job, 'sv', rows)
        self.assertEqual(s['total'], sum(s['outcomes'].values()))
        self.assertEqual(s['total'], len(s['listed']) + s['omitted'])
        self.assertEqual(s['total'], sum(s['reasons'].values()))
        self.assertNotIn('open', s['outcomes'])
        return s

    def test_an_early_stop_leaves_nothing_open(self):
        job = {}
        book.propose(job, 'sv', self.row, 'b', 'bounded')
        s = self.balanced(job, [self.row])
        self.assertEqual((s['outcomes'], s['reasons']), ({'kept': 1}, {'review_end:stopped_before_decision': 1}))

    def test_the_report_limit_still_counts_everything_and_shows_changes_first(self):
        job, rows = {}, []
        for i in range(book.REPORT_LIMIT + 20):
            row = dict(self.row, id=i)
            book.propose(job, 'sv', row, 'b', 'bounded')
            last = i >= book.REPORT_LIMIT + 15
            book.decide(job, 'sv', row, 'b', 'comparison', 'x', 'adopted' if last else 'kept')
            rows.append(dict(row, sv='b') if last else row)
        s = self.balanced(job, rows)
        self.assertEqual((s['total'], s['omitted'], s['omitted_outcomes']), (84, 20, {'kept': 20}))
        self.assertEqual([e['outcome'] for e in s['listed'][:6]], ['adopted'] * 5 + ['kept'])

    def test_a_wording_offered_again_is_one_proposal_with_a_longer_trail(self):
        job = {}
        book.propose(job, 'sv', self.row, 'b', 'batch')
        book.keep(job, 'sv', self.row, 'b', 'batch_answer', 'version')
        book.propose(job, 'sv', self.row, 'b', 'bounded')
        book.decide(job, 'sv', self.row, 'b', 'comparison', 'adopted_improved', 'adopted')
        s = self.balanced(job, [dict(self.row, sv='b')])
        self.assertEqual((s['total'], s['outcomes'], len(s['listed'][0]['steps'])), (1, {'adopted': 1}, 2))

    def test_a_later_change_supersedes_and_an_export_can_revert(self):
        job = {}
        book.decide(job, 'sv', self.row, 'b', 'comparison', 'x', 'adopted')
        book.decide(job, 'sv', dict(self.row, sv='b'), 'c', 'comparison', 'x', 'adopted')
        s = self.balanced(job, [dict(self.row, sv='c')])
        self.assertEqual(s['outcomes'], {'superseded': 1, 'adopted': 1})
        job['review_decisions'] = dict(sv=dict(ledger=s))
        book.settle_export(job, 'sv', reverted={1}, reason='amount_contradiction')
        s = job['review_decisions']['sv']['ledger']
        self.assertEqual((s['outcomes'], s['file']), ({'superseded': 1, 'reverted': 1}, {}))

    def test_shared_cues_are_unverified_and_a_new_review_starts_over(self):
        self.assertEqual(book.read_back([(0, 1, 'a'), (1, 2, 'b'), (2, 3, 'c d')], [(1,), (1,), (2, 3)]),
                         dict(texts={1: 'a b'}, unclear={2, 3}))
        self.assertEqual(book.read_back([(0, 1, 'a')], [(1,), (2,)])['unclear'], {1, 2})
        job = {}
        book.propose(job, 'sv', self.row, 'b', 'bounded')
        book.propose(job, 'en', dict(self.row, en='x'), 'y', 'bounded')
        book.reset(job, 'sv')
        self.assertIsNone(book.settle_review(job, 'sv', [self.row]))
        self.assertEqual(book.settle_review(job, 'en', [dict(self.row, en='x')])['total'], 1)

    def test_two_routes_to_one_wording_are_one_proposal(self):
        rows, flags = trial.material()
        s = trial.run(rows, flags, batch=False)['ledger']
        self.assertEqual((s['total'], s['outcomes']), (12, {'adopted': 12}))


if __name__ == '__main__':
    unittest.main()
