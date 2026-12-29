"""581 P7-P8: every comparison attempt is charged once, pairs are complete, ambiguous answers are refused. No models or network."""
import io
import json
import socket
import sqlite3
import ssl
import tempfile
import threading
import unittest
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import comparison_budget as budget
import job_attempts
import strict_json
import worker
from repair_comparison import _fits, _validate, select_repairs
from test_578_review import answer, row

REFUSED = urllib.error.URLError(ConnectionRefusedError('refused'))        # 586: only a question that never left is asked again
RESET = ConnectionResetError('reset')
CRASH = object()


def http_reply(body, **fields):
    return json.dumps({'done': True, 'model': 'review', **body, **fields}).encode()


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix='subsynq581-')
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / 'jobs.db'

    def rows(self, sql):
        with closing(sqlite3.connect(self.db)) as db:
            return db.execute(sql).fetchall()

    def calls(self):
        return {(target, i): n for target, i, n in self.rows('SELECT target,row_id,calls FROM comparison_calls_v1')}

    def reserved(self):
        return self.rows('SELECT COALESCE(SUM(places),0) FROM comparison_reserved_v1')[0][0]

    def fill_extra(self, count):
        for i in range(count):
            self.assertTrue(budget.charge(self.db, 7, 'en', [1000 + i], extra=True))


class StrictJson(unittest.TestCase):
    def test_ambiguous_and_non_standard_documents_are_refused(self):
        for text in ('{"a":1,"a":1}', '{"x":[{"a":true,"a":false}]}', '{"a":NaN}', '[Infinity]', '[-Infinity]', '[1e999]',
                     '', 'x', '{"a":1} {"a":2}', None, {'a': 1}, b'\xff\xfe\xfa', '[' * 200000):
            with self.subTest(text=str(text)[:30]), self.assertRaises(ValueError):
                strict_json.loads(text)

    def test_ordinary_documents_are_unchanged(self):
        value = {'a': [1, 2.5, None, True, 'å'], 'b': {'a': {}}, 'c': -1e-9}
        self.assertEqual(strict_json.loads(json.dumps(value)), value)
        self.assertEqual(strict_json.loads(json.dumps(value).encode()), value)


class Budget(Base):
    def test_pair_is_reserved_whole_and_each_attempt_spent_once(self):
        ticket = budget.reserve(self.db, 7, 'sv', [0, 0, 3])
        self.assertEqual((ticket.left, self.reserved()), (2, 4))
        ticket.spend()
        self.assertEqual(self.calls(), {('sv', 0): 1, ('sv', 3): 1})
        ticket.spend()
        with self.assertRaises(budget.BudgetRefused):
            ticket.spend()
        self.assertEqual((self.calls(), self.reserved()), ({('sv', 0): 2, ('sv', 3): 2}, 0))

    def test_extra_limit_at_23_24_and_25(self):
        self.fill_extra(22)
        self.assertIsNotNone(budget.reserve(self.db, 8, 'sv', [1], extra=True), 'another job has its own allowance')
        pair = budget.reserve(self.db, 7, 'sv', [1], extra=True)
        self.assertIsNone(budget.reserve(self.db, 7, 'en', [2], extra=True, needed=1), 'reserved places count')
        pair.spend()
        self.assertEqual(self.calls()['*', -1], 23)
        self.assertIsNone(budget.reserve(self.db, 7, 'en', [2], extra=True, needed=1))
        pair.spend()
        self.assertEqual(self.calls()['*', -1], 24)
        self.assertFalse(budget.charge(self.db, 7, 'en', [2], extra=True))
        self.assertIsNotNone(budget.reserve(self.db, 7, 'en', [2]), 'a base pair does not use the extra allowance')

    def test_one_free_extra_place_never_starts_a_pair(self):
        self.fill_extra(23)
        self.assertIsNone(budget.reserve(self.db, 7, 'sv', [1], extra=True))
        self.assertEqual(self.reserved(), 0)

    def test_parallel_requests_for_the_last_places(self):
        self.fill_extra(22)
        gate = threading.Barrier(8)

        def attempt(i):
            gate.wait()
            return budget.reserve(self.db, 7, 'sv', [i], extra=True)
        with ThreadPoolExecutor(8) as pool:
            got = [ticket for ticket in pool.map(attempt, range(8)) if ticket]
        self.assertEqual(len(got), 1)
        got[0].spend()
        got[0].spend()
        self.assertEqual(self.calls()['*', -1], 24)

    def test_the_older_interface_respects_reservations(self):
        ticket = budget.reserve(self.db, 7, 'sv', [1])
        self.assertTrue(budget.charge(self.db, 7, 'sv', [1], extra=False, needed=2))
        self.assertFalse(budget.charge(self.db, 7, 'sv', [1], extra=False, needed=2))
        ticket.spend()
        ticket.spend()
        self.assertEqual(self.calls(), {('sv', 1): 3})

    def claim(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            return job_attempts.claim(db, 7)

    def test_restart_between_orders_keeps_spent_and_returns_unsent(self):
        first = budget.reserve(self.db, 7, 'sv', [1], owner=self.claim())
        first.spend()                       # the process dies here: outcome unknown, one place never sent
        second_owner = self.claim()
        second = budget.reserve(self.db, 7, 'sv', [1], owner=second_owner)
        self.assertEqual((self.calls()['sv', 1], self.reserved()), (1, 2))
        with self.assertRaises(budget.OwnerLost):
            first.spend()
        with self.assertRaises(budget.OwnerLost):
            first.extend()
        second.spend()
        second.spend()
        self.assertEqual(self.calls()['sv', 1], 3)
        self.assertIsNone(budget.reserve(self.db, 7, 'sv', [1], owner=second_owner), 'half a pair is never started')

    def test_locked_or_unreadable_counter_refuses(self):
        ticket = budget.reserve(self.db, 7, 'sv', [1])
        real = sqlite3.connect
        with closing(real(self.db)) as lock, patch.object(budget.sqlite3, 'connect', lambda path, timeout: real(path, timeout=.01)):
            lock.execute('BEGIN IMMEDIATE')
            self.assertIsNone(budget.reserve(self.db, 7, 'sv', [2]))
            with self.assertRaises(budget.BudgetRefused):
                ticket.spend()
            lock.rollback()
        self.assertEqual(self.calls(), {})
        with closing(real(self.db)) as db, db:
            db.execute("INSERT INTO comparison_calls_v1 VALUES (7,'sv',5,'many')")
        self.assertIsNone(budget.reserve(self.db, 7, 'sv', [5]))
        self.assertIsNone(budget.reserve(self.db, 7, 'sv', [True]))
        self.assertIsNone(budget.reserve(self.db, 7, 'sv', []))


class Transport(Base):

    def setUp(self):
        super().setUp()
        self.job = {'id': 7, '_budgeted_comparisons': True}
        self.before = [row(1, 'Turn back now!', 'Vänd!')]
        self.after = [row(1, 'Turn back now!', 'Vänd om nu!')]
        self.records = []
        self.stopped = None
        self.state = threading.local()
        self.state.__dict__.update(job_id=7, device='', active_model=None)
        for name, value in dict(DATABASE=self.db, STANDARD_PIPELINE=True, SV_GUARD=False, REVIEW_MODEL_NAME='review', MODEL_JOB=self.state,
                                CONTEXT_MODE='off', CPU_GEMMA_CTX=0, FINAL_CONTEXT=False, TRANSLATION_CONTEXT=False, BATCH_TRIAL='0',
                                load_glossary=Mock(return_value=[]), check_cancelled=self.check, require_text_model=Mock(),
                                require_standard_device=Mock(), cloud_base_url=Mock(return_value=''), log_model_timing=Mock(),
                                shown_model_name=lambda name: name).items():
            self.enterContext(patch.object(worker, name, value))
        self.sleep = self.enterContext(patch.object(worker.time, 'sleep'))
        self.sent = []

    def check(self, job_id):
        if self.stopped:
            raise self.stopped

    def run_pair(self, replies, before=None, after=None):
        replies = iter(replies)

        def urlopen(request, timeout=None):
            self.sent.append(json.loads(request.data))
            if '_budgeted_comparisons' in self.job:
                self.assertEqual(self.calls()['sv', 1], len(self.sent), 'charged before the network boundary')
            item = next(replies)
            if item is CRASH:
                raise urllib.error.HTTPError('u', 500, 'x', {}, io.BytesIO(b'{"error":"llama runner process has terminated: exit status 2"}'))
            if isinstance(item, BaseException):
                raise item
            return io.BytesIO(item if isinstance(item, bytes) else http_reply(item))
        with patch.object(worker.urllib.request, 'urlopen', urlopen):
            before, after = before or self.before, after or self.after
            return worker.compare_repair_proposal(self.job, before, after, {r['id'] for r in before}, record=self.records.append)

    def outcome(self):
        return self.records[-1]['error_kind'], self.records[-1]['traffic']

    def test_two_ordinary_questions_are_two_charged_attempts(self):
        self.job['model_revision'] = 'revision-for-cache-test'
        self.assertEqual(self.run_pair([answer([1], 'b'), answer([1], 'a')]), self.after)
        self.assertEqual((len(self.sent), self.calls(), self.reserved()), (2, {('sv', 1): 2}, 0))
        self.assertTrue(all(item['truncate'] is False for item in self.sent))
        self.assertEqual({key for item in self.sent for key in item},
                         {'model', 'think', 'stream', 'keep_alive', 'system', 'prompt', 'format', 'options', 'truncate'}, 'no bookkeeping in the question')
        self.assertEqual(self.records[-1]['traffic'], dict(questions=2, dispatches=2, errors=0, answers=2))
        self.run_pair([])
        self.assertEqual(self.calls(), {('sv', 1): 2}, 'a reused answer is free')

    def test_two_failures_before_each_answer_stop_at_the_fourth_attempt(self):
        self.assertEqual(self.run_pair([REFUSED, urllib.error.URLError(socket.gaierror(socket.EAI_AGAIN, 'dns')), answer([1], 'b'), REFUSED]), self.before)
        self.assertEqual((len(self.sent), self.calls(), self.reserved()), (4, {('sv', 1): 4, ('*', -1): 2}, 0))
        self.assertEqual(self.outcome(), ('transport', dict(questions=2, dispatches=4, errors=3, answers=1)))
        self.assertEqual(self.records[-1]['outcomes'], {1: 'kept_transport_error'})

    def test_a_restarted_connection_or_runner_can_still_complete_the_pair(self):
        for failure, pause in ((REFUSED, 2), (CRASH, 5)):
            with self.subTest(pause=pause):
                self.db.unlink(missing_ok=True)
                self.sent.clear()
                self.job.pop('_repair_comparison_cache', None)
                self.assertEqual(self.run_pair([failure, answer([1], 'b'), answer([1], 'a')]), self.after)
                self.assertEqual(self.calls(), {('sv', 1): 3, ('*', -1): 1})
                self.assertEqual(self.sleep.call_args.args, (pause,))

    def test_security_timeout_and_wrong_model_are_never_retried_or_swallowed(self):
        wrapped = urllib.error.URLError('x')
        wrapped.reason = ConnectionResetError('outer')
        wrapped.reason.__cause__ = ssl.SSLCertVerificationError('bad certificate')
        cases = [urllib.error.URLError(ssl.SSLCertVerificationError('bad')), wrapped, urllib.error.URLError('unknown'),
                 TimeoutError(), urllib.error.URLError(TimeoutError()), http_reply(answer([1], 'b'), model='other')]
        for failure in cases:
            with self.subTest(failure=repr(failure)[:60]):
                self.db.unlink(missing_ok=True)
                self.sent.clear()
                with self.assertRaises(RuntimeError) as raised:
                    self.run_pair([failure])
                self.assertNotIsInstance(raised.exception, budget.ComparisonUnavailable)
                self.assertEqual((len(self.sent), self.calls(), self.reserved()), (1, {('sv', 1): 1}, 0))

    def test_cancellation_after_the_first_order_returns_the_unsent_place(self):
        first = answer([1], 'b')

        class Stop(io.BytesIO):
            def read(inner, *args):
                self.stopped = worker.JobCancelled('stop')
                return super().read(*args)
        with patch.object(worker.urllib.request, 'urlopen', side_effect=lambda *a, **k: Stop(http_reply(first))), \
                self.assertRaises(worker.JobCancelled):
            worker.compare_repair_proposal(self.job, self.before, self.after, {1})
        self.assertEqual((self.calls(), self.reserved()), ({('sv', 1): 1}, 0))
        self.assertFalse(getattr(self.state, 'comparing'))
        self.assertIsNone(self.state.comparison_spend)

    def test_a_lost_owner_stops_before_anything_is_sent(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            self.job['_owner'] = job_attempts.claim(db, 7)
            job_attempts.claim(db, 7)
        with self.assertRaises(worker.JobSuperseded):
            self.run_pair([])
        self.assertEqual(self.sent, [])

    def test_a_format_retry_keeps_the_place_of_the_other_order(self):
        broken = {**answer([1], 'b'), 'response': '{"rows":[],"rows":[]}'}
        self.assertEqual(self.run_pair([broken, answer([1], 'b'), answer([1], 'a')]), self.after)
        self.assertEqual(self.calls(), {('sv', 1): 3, ('*', -1): 1})

    def test_duplicate_fields_in_the_outer_answer_are_a_format_error(self):
        outer = http_reply(answer([1], 'b'))[:-1] + b',"done":true}'
        self.assertEqual(self.run_pair([outer, outer]), self.before)
        self.assertEqual((self.outcome()[0], self.calls()), ('format', {('sv', 1): 2, ('*', -1): 1}))

    def test_cut_off_answer_or_question_is_not_asked_again(self):
        too_long = urllib.error.HTTPError('u', 400, 'x', {}, io.BytesIO(b'{"error":"input exceeds the available context size"}'))
        for reply in (http_reply(answer([1], 'b'), done_reason='length'), too_long,
                      http_reply(answer([1], 'b'), prompt_eval_count=8000, eval_count=500)):
            self.db.unlink(missing_ok=True)
            self.sent.clear()
            self.assertEqual(self.run_pair([reply]), self.before)
            self.assertEqual((self.outcome()[0], len(self.sent), self.reserved()), ('cut_off', 1, 0))

    def test_a_used_up_row_does_not_hold_back_an_independent_edit(self):
        before = [row(i, 'Turn back now!', 'Vänd!') for i in range(3)]
        after = [dict(r, sv='Vänd om nu!') if r['id'] != 1 else r for r in before]
        for _ in range(3):
            self.assertTrue(budget.charge(self.db, 7, 'sv', [0], extra=False))
        with patch.object(worker.urllib.request, 'urlopen',
                          side_effect=[io.BytesIO(http_reply(answer([2], c))) for c in 'ba']) as send:
            got = worker.compare_repair_proposal(self.job, before, after, {0, 2}, record=self.records.append)
        self.assertEqual((got, send.call_count), ([before[0], before[1], after[2]], 2))
        self.assertEqual(self.calls(), {('sv', 0): 3, ('sv', 2): 2})
        self.assertEqual([r['outcomes'] for r in self.records], [{0: 'kept_budget'}, {2: 'adopted_improved'}])

    def test_without_an_allowance_there_is_no_retry(self):
        self.job.pop('_budgeted_comparisons')
        with patch.object(worker.urllib.request, 'urlopen', side_effect=RESET) as send:
            self.assertEqual(worker.compare_repair_proposal(self.job, self.before, self.after, {1}), self.before)
        self.assertEqual(send.call_count, 1)

    def test_other_model_roles_keep_their_own_retries(self):
        replies = [REFUSED, REFUSED, io.BytesIO(http_reply({'done_reason': 'stop', 'response': 'ok'}))]
        with patch.object(worker.urllib.request, 'urlopen', side_effect=replies) as send:
            self.assertEqual(worker._send_ollama({'model': 'review', 'prompt': 'x'})['response'], 'ok')
        self.assertEqual(send.call_count, 3)


class Answers(unittest.TestCase):
    def changed(self, **fields):
        reply = answer([0, 1], 'b')
        rows = json.loads(reply['response'])['rows']
        rows[0].update(fields)
        return {**reply, 'response': json.dumps({'rows': rows})}

    def test_envelope_ids_and_duplicates_refuse_the_whole_answer(self):
        good = answer([0, 1], 'b')
        nested = {**good, 'response': good['response'].replace('"a_acceptable": false', '"a_acceptable": true, "a_acceptable": false', 1)}
        extra = {**good, 'response': good['response'][:-1] + ', "note": 1}'}
        for reply in (nested, extra, self.changed(id=False), self.changed(id=1), {**good, 'response': None}, {**good, 'response': '[]'}):
            bad = set()
            with self.assertRaises(ValueError):
                _validate(reply, [0, 1], local_errors=bad)
            self.assertEqual(bad, set())

    def test_a_located_field_error_stays_local(self):
        for fields in (dict(a_acceptable=1), dict(reason='short'), dict(reason='x' * 241), dict(evidence_sufficient=None), dict(other=1)):
            bad = set()
            rows = _validate(self.changed(**fields), [0, 1], local_errors=bad)
            self.assertEqual((bad, rows[0]['choice'], rows[1]['choice']), ({0}, 'invalid', 'b'))

    def test_the_whole_question_and_answer_must_fit(self):
        def request(size, **options):
            return {'system': 'å', 'prompt': 'x' * size, 'options': {'num_ctx': 8192, 'num_predict': 512, **options}}
        limit = 8192 - 512 - 512 - 64 - 2
        self.assertEqual([_fits(request(n)) for n in (limit - 1, limit, limit + 1)], [True, True, False])
        self.assertFalse(_fits(request(limit // 2 + 1) | {'prompt': 'å' * (limit // 2 + 1)}))
        self.assertFalse(_fits(request(10, num_ctx=None)))
        self.assertFalse(_fits(request(10) | {'prompt': '\ud800'}))

    def test_injected_calls_keep_the_older_interface(self):
        before, after = [row(1, 'Turn back now!', 'Vänd!')], [row(1, 'Turn back now!', 'Vänd om nu!')]
        debit, call = Mock(return_value=True), Mock(side_effect=[answer([1], 'b'), answer([1], 'a')])
        got = select_repairs(before, after, {1}, key='sv', language='Swedish', model='m', call=call, allowance={'charge': debit})
        self.assertEqual(got, after)
        self.assertEqual([c.kwargs for c in debit.call_args_list], [dict(extra=False, needed=2), dict(extra=False, needed=1)])
        self.assertTrue(all(len(c.args) == 1 and not c.kwargs for c in call.call_args_list))


if __name__ == '__main__':
    unittest.main()
