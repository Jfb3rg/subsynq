from collections import defaultdict
import copy
import json
import sqlite3
from contextlib import closing
import unittest
from unittest.mock import patch

import comparison_budget
import compare_repair_batch as trial
import repair_batch
import worker

ROWS, FLAGS = trial.material()
IDS = sorted({f['id'] for f in FLAGS})


def run(fault=None, at=(1,), rows=ROWS, flags=FLAGS, batch=True, **kw):
    return trial.run(copy.deepcopy(rows), copy.deepcopy(flags), batch=batch, engine=trial.Engine(fault=fault, at=at), **kw)


def codes(result):
    return result['job']['_repair_batch']['sv']['failures']


class Switch(unittest.TestCase):
    def test_off_unless_exactly_one(self):
        for value in (None, '', '0', 'true', '2'):
            self.assertFalse(repair_batch.enabled({} if value is None else {'SUBSYNQ_REPAIR_BATCH': value}))
        self.assertTrue(repair_batch.enabled({'SUBSYNQ_REPAIR_BATCH': '1'}))
        from pathlib import Path
        compose = (Path(__file__).resolve().parent.parent / 'compose.yaml')
        if compose.exists():
            self.assertIn('SUBSYNQ_REPAIR_BATCH: "${SUBSYNQ_REPAIR_BATCH:-0}"', compose.read_text())

    def test_the_ordinary_route_never_reaches_the_trial(self):
        with patch.object(repair_batch, 'run', side_effect=AssertionError('trial')):
            self.assertEqual(run(batch=False)['summary']['corrected'], 12)


class Requests(unittest.TestCase):
    def test_counted_comparison_on_the_same_material(self):
        report = trial.compare()
        self.assertLessEqual(report['request_ratio']['spread'], .5)

        self.assertLess(report['request_ratio']['one_group_of_12'], 1)
        self.assertLess(report['request_ratio']['pairs'], 1)
        for name, routes in report['scenarios'].items():
            for route, s in routes.items():
                with self.subTest(name=name, route=route):
                    self.assertEqual(s['corrected'] + s['kept'], s['flagged'])
                    self.assertEqual((s['other_rows_changed'], s['left_reserved']), (0, 0))
                    self.assertLessEqual(s['highest_row_budget'], comparison_budget.MAX_ROW)
                    self.assertLessEqual(s['extra_budget'], comparison_budget.MAX_EXTRA)
                    if name != 'lost':
                        self.assertEqual(s['corrected'], s['flagged'])
        clean = report['scenarios']['spread']
        self.assertEqual(clean['batch']['comparison_requests'], clean['ordinary']['comparison_requests'])
        self.assertEqual(clean['batch']['highest_row_budget'], clean['ordinary']['highest_row_budget'])

    def test_neighbours_and_shared_readings_never_share_a_question(self):
        rows, flags = trial.material(run=3)
        rows[0]['reading_parents'] = rows[8]['reading_parents'] = ['abc']
        flags.append(dict(FLAGS[0], id=0, target_quote=None, category='grammar', source_quote='Hello.'))
        engine = trial.Engine((*trial.CASES, ('Hello.', 'Hej.', 'Hejsan.', 'grammar', None)))
        result = trial.run(rows, flags, batch=True, engine=engine)
        asked = [ids for kind, ids in result['engine'].log if kind == 'batch']
        self.assertEqual(sorted(i for ids in asked for i in ids), sorted({f['id'] for f in flags}))
        for ids in asked:
            self.assertTrue(all(b - a > 1 for a, b in zip(ids, ids[1:])), ids)
            self.assertFalse({0, 8} <= set(ids))

    def test_every_question_keeps_the_fixed_token_budget(self):
        rows = [dict(r, source=r['source'] + ' And then we waited there for a long time.' * 12) for r in ROWS]
        engine = trial.Engine(tuple((c[0] + ' And then we waited there for a long time.' * 12, *c[1:]) for c in trial.CASES))
        result = trial.run(rows, [dict(f, source_quote=f['source_quote'][:8]) for f in FLAGS], batch=True, engine=engine)
        sent = [r for kind, r in engine.requests if kind == 'batch']
        self.assertGreater(len(sent), 2)
        for request in sent:
            self.assertTrue(repair_batch.fits(request))
            self.assertIs(request['truncate'], False)
            self.assertEqual(request['options']['num_ctx'], repair_batch.CONTEXT)
        self.assertEqual(sorted(i for kind, ids in engine.log if kind == 'batch' for i in ids), IDS)

    def test_a_row_too_large_for_any_question_is_kept_and_never_sent(self):
        rows = copy.deepcopy(ROWS)
        rows[1]['source'] += ' word' * 9000
        engine = trial.Engine()
        result = trial.run(rows, FLAGS, batch=True, engine=engine)
        self.assertNotIn(1, [i for kind, ids in engine.log if kind == 'batch' for i in ids])
        self.assertEqual(result['result'][1], rows[1])
        self.assertEqual(result['job']['_repair_batch']['sv']['kept'], {'input_too_long': 1})
        self.assertEqual(result['ledger']['without_proposal'], {'batch_input_too_long': 1})


class Failures(unittest.TestCase):
    def test_only_the_rows_known_to_have_failed_are_asked_again_once(self):
        first = IDS[:8]
        for fault, code, again in (('missing', 'missing', first[-1:]), ('duplicate', 'duplicate', first[:1]),
                                   ('reordered', 'order', first[:2]), ('wrong_version', 'version', first[:1]),
                                   ('foreign_quote', 'quote', first[:1]), ('foreign_row', 'foreign_row', first)):
            with self.subTest(fault=fault):
                result = run(fault)
                asked = [ids for kind, ids in result['engine'].log if kind == 'batch']
                self.assertEqual(asked, [first, IDS[8:], again])
                self.assertEqual(codes(result), {code: len(again)})
                self.assertEqual(result['summary']['corrected'], 12)
                self.assertEqual(result['summary']['extra_budget'], 1)

                self.assertEqual({i: n for (t, i), n in result['calls'].items() if t == 'sv'},
                                 {i: 2 + (i in again) for i in IDS})

    def test_a_cut_off_answer_is_asked_again_in_smaller_questions(self):
        result = run('cut_off')
        asked = [ids for kind, ids in result['engine'].log if kind == 'batch']
        self.assertEqual(asked, [IDS[:8], IDS[8:], IDS[:4], IDS[4:8]])
        self.assertEqual(codes(result), {'cut_off': 8})

    def test_a_second_failure_keeps_text_and_finding(self):
        for fault in ('missing', 'cut_off', 'wrong_version', 'foreign_row'):
            with self.subTest(fault=fault):
                result = run(fault, at=range(1, 99))
                kept = [r for r in result['result'] if r['id'] in IDS and r['sv'] == ROWS[r['id']]['sv']]
                self.assertTrue(kept)
                self.assertEqual(sum(result['job']['_repair_batch']['sv']['kept'].values()), len(kept))
                asked = [i for kind, ids in result['engine'].log if kind == 'batch' for i in ids]
                self.assertLessEqual(max(asked.count(i) for i in IDS), 2)
                failed = next(s for s in result['steps'] if s['stage'] == 'repair_failed')
                self.assertEqual(failed['ids'], [r['id'] for r in kept])
                refused = {e['id'] for e in result['ledger']['listed'] if e['outcome'] == 'kept'}
                self.assertEqual(sum(result['ledger']['without_proposal'].values()) + len(refused), len(kept))

    def test_an_unknown_delivery_is_never_sent_again(self):
        result = run('lost')
        asked = [ids for kind, ids in result['engine'].log if kind == 'batch']
        self.assertEqual(asked, [IDS[:8], IDS[8:]])
        self.assertEqual(result['job']['_repair_batch']['sv']['kept'], {'delivery_unknown': 8})
        self.assertEqual(result['ledger']['without_proposal'], {'batch_delivery_unknown': 8})
        self.assertEqual([r for r in result['result'] if r['id'] in IDS[:8]], [ROWS[i] for i in IDS[:8]])
        self.assertEqual(result['summary']['extra_budget'], 0)

    def test_a_lost_retry_is_charged_and_not_repeated(self):
        engine = trial.Engine(fault='missing')
        normal = engine.__call__
        def reply(http, timeout=None):
            if engine.count('batch') == 2 and engine.kind(json.loads(http.data)) == 'batch':
                engine.fault, engine.at = 'lost', (3,)
            return normal(http, timeout)
        engine_proxy = type('Proxy', (), dict(__call__=lambda self, h, timeout=None: reply(h, timeout),
                                              __getattr__=lambda self, n: getattr(engine, n)))()
        result = trial.run(copy.deepcopy(ROWS), FLAGS, batch=True, engine=engine_proxy)
        self.assertEqual(engine.count('batch'), 3)
        self.assertEqual(codes(result), {'missing': 1, 'delivery_unknown': 1})
        self.assertEqual(result['calls'][('sv', IDS[7])], 1)
        self.assertEqual(result['summary']['left_reserved'], 0)

    def test_individual_answer_checks(self):
        rows = [ROWS[1], ROWS[3]]
        flags = [f for f in FLAGS if f['id'] in (1, 3)]
        refused = defaultdict(list)
        _request, versions = repair_batch.build(worker, ROWS, [1, 3], FLAGS, refused, {}, 'sv', 'Swedish')
        good = [dict(id=i, language='sv', context_version=versions[i], source_quote=ROWS[i]['source'][:6], meaning='x y',
                     text=trial.CASES[n][2]) for n, i in enumerate((1, 3))]
        def check(change=None, envelope=None, at=0, **state):
            answer = copy.deepcopy(good)
            if change:
                answer[at].update(change)
            response = dict(done=True, done_reason='stop', response=json.dumps(dict(rows=answer)), **(envelope or {}))
            return repair_batch.validate(worker, response, rows, versions, state.get('flags', flags), state.get('refused', refused), 'sv')
        self.assertEqual(set(check()[0]), {1, 3})
        for change, code in ((dict(language='en'), 'language'), (dict(context_version=versions[3]), 'version'),
                             (dict(source_quote='The door'), 'quote'), (dict(source_quote=' '), 'quote'),
                             (dict(text=' '), 'format'), (dict(extra=1), 'format'),
                             (dict(meaning=''), 'format'), (dict(text=None), 'format')):
            with self.subTest(change=change):
                accepted, failed, _texts = check(change)
                self.assertEqual((set(accepted), failed), ({3}, {1: code}))
        self.assertEqual(check(dict(text=ROWS[3]['source']), at=1)[1], {3: 'untranslated'})
        self.assertEqual(check(refused={1: [trial.CASES[0][2]], 3: []})[1], {1: 'refused_before'})
        for envelope in (dict(done=False), dict(truncated=True), dict(prompt_eval_count=8000, eval_count=400)):
            with self.subTest(envelope=envelope):
                answer = dict(done=True, done_reason='stop', response=json.dumps(dict(rows=good)))
                self.assertEqual(repair_batch.validate(worker, {**answer, **envelope}, rows, versions, flags, refused, 'sv')[1],
                                 {1: 'cut_off', 3: 'cut_off'})
        doubled = '{"rows":[],"rows":' + json.dumps(good) + '}'
        self.assertEqual(repair_batch.validate(worker, dict(done_reason='stop', response=doubled), rows, versions, flags, refused, 'sv')[1],
                         {1: 'format', 3: 'format'})


    def test_the_version_follows_the_row_and_both_neighbours(self):
        base = repair_batch.version(ROWS, 3, 'sv')
        for index, field in ((2, 'sv'), (3, 'source'), (3, 'sv'), (3, 'start'), (4, 'sv')):
            rows = copy.deepcopy(ROWS)
            rows[index][field] = 'annat'
            self.assertNotEqual(repair_batch.version(rows, 3, 'sv'), base)
        rows = copy.deepcopy(ROWS)
        rows[7]['sv'] = 'annat'
        self.assertEqual(repair_batch.version(rows, 3, 'sv'), base)


class Budget(unittest.TestCase):
    def fill(self, *keys):
        def prepare(path):
            with closing(sqlite3.connect(path)) as db, db:
                comparison_budget._begin(db)
                db.executemany('INSERT INTO comparison_calls_v1 VALUES (7,?,?,?)', keys)
        return prepare

    def test_no_retry_when_the_job_has_spent_its_extra_attempts(self):
        result = run('cut_off', prepare=self.fill(('*', -1, comparison_budget.MAX_EXTRA)))
        self.assertEqual(result['engine'].count('batch'), 2)
        self.assertEqual(result['job']['_repair_batch']['sv']['kept'], {'budget': 8})
        self.assertEqual(result['summary']['corrected'], 4)
        self.assertEqual(result['calls'][('*', -1)], comparison_budget.MAX_EXTRA)

    def test_one_used_up_row_does_not_hold_back_the_others(self):
        result = run('foreign_row', prepare=self.fill(('sv', IDS[0], comparison_budget.MAX_ROW)))
        self.assertEqual(result['job']['_repair_batch']['sv']['kept'], {'budget': 1})
        self.assertEqual(result['summary']['corrected'], 11)
        self.assertEqual(result['calls'][('sv', IDS[0])], comparison_budget.MAX_ROW)
        self.assertEqual(result['summary']['left_reserved'], 0)

    def test_the_in_memory_allowance_is_shared_too(self):
        job = dict(id=7, _extra_comparisons=dict(remaining=1))
        result = run('cut_off', job=job)
        self.assertEqual(result['job']['_extra_comparisons']['remaining'], 0)
        self.assertEqual(result['engine'].count('batch'), 3)
        self.assertEqual(result['job']['_repair_batch']['sv']['kept'], {'budget': 4})


class Guards(unittest.TestCase):
    def test_the_same_fact_guard_and_comparison_still_decide(self):
        cases = list(trial.CASES)
        cases[0] = (*cases[0][:2], 'Vi åker tyvärr i gryningen.', *cases[0][3:])
        engine = trial.Engine(tuple(cases), judge=lambda r, good: (True, True) if r['source'].startswith('She sold') else (good['a'], good['b']))
        result = trial.run(copy.deepcopy(ROWS), FLAGS, batch=True, engine=engine)
        self.assertEqual(result['result'][1], ROWS[1])
        self.assertEqual(result['result'][5], ROWS[5])
        self.assertEqual(result['ledger']['outcomes'], {'adopted': 10, 'kept': 2})
        self.assertNotIn(1, [i for kind, ids in engine.log if kind == 'comparison' for i in ids])

    def test_a_finding_the_model_disputes_leaves_the_text_alone(self):
        cases = [(c[0], c[1], c[1], *c[3:]) if n == 0 else c for n, c in enumerate(trial.CASES)]
        result = trial.run(copy.deepcopy(ROWS), FLAGS, batch=True, engine=trial.Engine(tuple(cases)))
        self.assertEqual(result['result'][1], ROWS[1])
        self.assertEqual(result['ledger']['without_proposal'], {'text_kept_by_repair': 1})

    def test_an_uncertain_source_is_never_filled_in(self):
        result = run(flags=[dict(FLAGS[0], category='source_uncertain')])
        self.assertIn('SourceQualityError', result['error'])
        self.assertEqual(result['engine'].log, [])


if __name__ == '__main__':
    unittest.main()
