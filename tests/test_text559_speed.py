import json
import re
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'ai')]
import inference_speed as s                    # noqa: E402
import pipeline_text_speed as t               # noqa: E402
import pipeline_text_offline as o             # noqa: E402

REPORT, APPLY, OFF = {s.FLAG: 'report'}, {s.FLAG: 'apply'}, {}
PROFILE = {('gemma4:12b', 'cpu'): s.Profile(minimum_drop=10.)}
IDENTITY = {'model_digest': 'sha256:a', 'engine_instance': 'e1', 'engine_num_ctx': 8192, 'engine_num_batch': 1024, 'engine_num_ubatch': 512}


def req(ctx=8192, batch=None, model='gemma4:12b'):
    return o.prompt(ctx, batch, model)


def ans(reported, speed=None, **extra):
    return o.answer(reported, speed, **extra)


def verified(tokens, speed):
    return ans(tokens, speed, computed=tokens)


class PlanNumberTests(unittest.TestCase):
    def test_inflated_reference_and_the_next_ordinary_answer(self):
        result = ans(4079, computed=892, nanoseconds=26_441_000_000)
        self.assertAlmostEqual(s.reported_speed(result), 154.27, places=2)
        pair, reason = s.verified_prompt(result)
        self.assertEqual(reason, 'response')
        self.assertAlmostEqual(pair.tokens_per_second, 33.74, places=2)
        self.assertAlmostEqual(.6 * s.reported_speed(result), 92.56, places=2)
        for speed in (36., 37.):
            self.assertLess(speed, .6 * s.reported_speed(result))
        self.assertLess(21165, 27540)


class VerifyTests(unittest.TestCase):
    def test_stock_ollama_has_no_verified_count(self):
        self.assertEqual(s.verified_prompt(ans(4000, 37.)), (None, 'missing'))
        self.assertEqual(s.verified_prompt(None), (None, 'invalid'))

    def test_counters_must_be_integers_with_positive_duration_and_not_above_reported(self):
        cases = {'not_integer': [(True, 10**9, 4000), (2000.0, 10**9, 4000), (2000, 10**9, None), (-1, 10**9, 4000)],
                 'no_duration': [(2000, 0, 4000)], 'nothing_computed': [(0, 10**9, 4000)], 'exceeds_reported': [(4001, 10**9, 4000)]}
        for reason, values in cases.items():
            for tokens, ns, reported in values:
                with self.subTest(reason=reason, values=(tokens, ns, reported)):
                    self.assertEqual(s.check_prompt_pair(tokens, ns, reported, 'response'), (None, reason))
        pair, reason = s.check_prompt_pair(4000, 4000, 4000, 'engine')
        self.assertEqual((reason, pair.tokens_per_second), ('engine', 1e9))

    def test_shape_and_identity_only_from_complete_engine_fields(self):
        request = req(8192, 512)
        self.assertEqual(s.engine_shape({}, request), (8192, 512, None, 'requested'))
        self.assertEqual(s.engine_shape({'engine_num_ctx': 8192, 'engine_num_batch': 1024}, request), (8192, 512, None, 'requested'))
        self.assertEqual(s.engine_shape({'engine_num_ctx': 8000, 'engine_num_batch': 1024, 'engine_num_ubatch': 512}, request),
                         (8000, 1024, 512, 'engine'))
        self.assertIsNone(s.engine_identity({'model_digest': 'x'}))
        self.assertIsNone(s.engine_identity({'model_digest': 'x' * 129, 'engine_instance': 'e'}))
        self.assertEqual(s.engine_identity(IDENTITY), ('sha256:a', 'e1'))

    def test_existing_api_is_unchanged(self):
        self.assertEqual(s.OUTCOMES[-1], 'slow_already_requested')
        self.assertIsNone(s.measured_prompt(ans(4000, 37.)))
        self.assertEqual(s.PROFILES, {})


class MonitorTests(unittest.TestCase):
    def observe(self, monitor, result, ctx=8192, legacy=None, **kwargs):
        return monitor.observe(req(ctx), result, job_id=1, attempt=1, device='cpu', legacy_slow=legacy, **kwargs)

    def test_reference_is_median_of_earlier_verified_warm_values(self):
        m = t.TextSpeedMonitor(mode='report')
        outcomes = [self.observe(m, verified(4000, v)).outcome for v in (36., 38., 37.)]
        decision = self.observe(m, verified(4000, 21.))
        self.assertEqual(outcomes, ['no_reference', 'normal', 'normal'])
        self.assertAlmostEqual(decision.reference, 37., places=3)
        self.assertEqual((decision.outcome, decision.applies, decision.abstain), ('low_unprofiled', False, 'mode_report'))
        self.assertEqual([round(v, 6) for v in m.speeds], [36., 38., 37.])

    def test_unverified_short_parallel_and_cold_never_set_the_reference(self):
        m = t.TextSpeedMonitor(mode='report')
        self.assertEqual(self.observe(m, ans(4000, 150.)).outcome, 'unverified')
        self.assertEqual(self.observe(m, verified(1499, 37.)).outcome, 'short')
        self.assertEqual(self.observe(m, verified(4000, 37.), concurrent=True).outcome, 'parallel')
        m.engine_released('gemma4:12b', confirmed=True)
        m.started(req())
        cold = self.observe(m, ans(4000, 20.))
        self.assertEqual((cold.outcome, cold.basis, round(cold.speed, 1)), ('cold', 'cold', 20.))
        self.assertEqual(m.speeds, [])

    def test_cold_ratio_is_measured_against_the_previous_engine(self):
        m = t.TextSpeedMonitor(mode='report')
        for v in (36., 38.):
            self.observe(m, verified(4000, v))
        m.engine_released('gemma4:12b', confirmed=True)
        m.started(req())
        cold = self.observe(m, verified(4000, 18.5))
        self.assertEqual(cold.outcome, 'cold')
        self.assertAlmostEqual(cold.cold_ratio, .5, places=3)
        self.assertEqual(m.summary()['cold_ratios'], [.5])

    def test_shared_engine_and_retries_are_never_cold(self):
        m = t.TextSpeedMonitor(mode='report', shared_engine=True)
        m.engine_released('gemma4:12b', confirmed=True)
        m.started(req())
        self.assertEqual(self.observe(m, ans(4000, 20.)).outcome, 'unverified')
        m = t.TextSpeedMonitor(mode='report')
        m.engine_released('gemma4:12b', confirmed=True)
        m.started(req()); m.started(req())
        self.assertEqual(self.observe(m, ans(4000, 20.)).outcome, 'unverified')

    def test_every_group_change_forgets_the_reference(self):
        changes = {'context': dict(request=req(4096)), 'batch': dict(request=req(8192, 512)), 'model': dict(request=req(model='gemma3:12b')),
                   'device': dict(device='cuda'), 'attempt': dict(attempt=2), 'job': dict(job_id=2),
                   'identity': dict(result=ans(4000, 15., computed=4000, **IDENTITY)),
                   'micro-batch': dict(result=ans(4000, 15., computed=4000, engine_num_ctx=8192, engine_num_batch=1024, engine_num_ubatch=256))}
        for name, change in changes.items():
            with self.subTest(name):
                m = t.TextSpeedMonitor(mode='report')
                self.observe(m, verified(4000, 37.))
                args = {'job_id': 1, 'attempt': 1, 'device': 'cpu', **change}
                decision = m.observe(args.pop('request', req()), args.pop('result', verified(4000, 15.)), **args)
                self.assertEqual((decision.outcome, decision.reference_count), ('no_reference', 0))

    def test_confirmed_unload_cancel_and_parallel_reset(self):
        for action in ('unload', 'cancel', 'parallel'):
            with self.subTest(action):
                m = t.TextSpeedMonitor(mode='report')
                self.observe(m, verified(4000, 37.))
                if action == 'unload':
                    m.engine_released('gemma4:12b', confirmed=True)
                elif action == 'cancel':
                    m.reset('cancelled')
                else:
                    m.mark_parallel()
                self.assertEqual(self.observe(m, verified(4000, 15.)).reference_count, 0)

    def test_profiled_real_slowdown_requests_one_release_that_short_and_missing_answers_keep(self):
        m = t.TextSpeedMonitor(mode='apply', profiles=PROFILE)
        self.observe(m, ans(4000, 37., computed=4000, **IDENTITY))
        slow = self.observe(m, ans(4000, 15., computed=4000, **IDENTITY))
        self.assertEqual((slow.outcome, slow.applies, m.advice(slow)), ('slow', True, True))
        for result in (ans(1000, 37., computed=1000, **IDENTITY), ans(4000, 150., **IDENTITY)):    # short, stock answer
            decision = self.observe(m, result)
            self.assertTrue(decision.release_pending)
            self.assertIs(m.advice(decision), True)
        again = self.observe(m, ans(4000, 14., computed=4000, **IDENTITY))
        self.assertEqual(again.outcome, 'slow_already_requested')
        other_group = self.observe(m, ans(4000, 150., computed=4000))          # no identity: another group, still pending
        self.assertEqual((other_group.outcome, other_group.release_pending, m.advice(other_group)), ('no_reference', True, True))
        m.engine_released('gemma4:12b', confirmed=False)
        self.assertTrue(m.release_pending)                  # an unconfirmed unload keeps it
        m.engine_released('gemma4:12b', confirmed=True)
        self.assertFalse(m.release_pending)

    def test_profiled_drop_within_variation_warns_and_never_releases(self):
        m = t.TextSpeedMonitor(mode='apply', profiles=PROFILE)
        self.observe(m, ans(4000, 20., computed=4000, **IDENTITY))
        first = self.observe(m, ans(4000, 11., computed=4000, **IDENTITY))
        second = self.observe(m, ans(4000, 11., computed=4000, **IDENTITY))
        self.assertEqual([(d.outcome, d.warning) for d in (first, second)], [('low_uncertain', False), ('low_uncertain', True)])
        self.assertFalse(m.release_pending)

    def test_apply_without_profile_or_off_cpu_abstains_with_a_reason(self):
        cases = {'no_profile': (dict(), 'cpu', False), 'not_cpu': (PROFILE, 'cuda', False), 'shared_engine': (PROFILE, 'cpu', True)}
        for reason, (profiles, device, shared) in cases.items():
            with self.subTest(reason):
                m = t.TextSpeedMonitor(mode='apply', profiles={(k[0], device): v for k, v in profiles.items()}, shared_engine=shared)
                m.observe(req(), ans(4000, 37., computed=4000, **IDENTITY), job_id=1, device=device)
                decision = m.observe(req(), ans(4000, 15., computed=4000, **IDENTITY), job_id=1, device=device)
                self.assertEqual((decision.applies, decision.abstain), (False, reason))
                self.assertIsNone(m.advice(decision))

    def test_requested_shape_cannot_trigger_a_release(self):
        monitor = t.TextSpeedMonitor(mode='apply', profiles=PROFILE)
        for rate in (37., 15.):
            decision = self.observe(monitor, ans(4000, rate, computed=4000, model_digest='x', engine_instance='e'))
        self.assertEqual(decision.abstain, 'no_engine_shape')
        self.assertFalse(decision.release_pending)
        self.assertIsNone(monitor.advice(decision))

    def test_record_holds_codes_and_numbers_only(self):
        m = t.TextSpeedMonitor(mode='report')
        record = self.observe(m, verified(4000, 37.), legacy=False).as_record()
        self.assertNotIn('HEMLIG', json.dumps(record))
        for value in record.values():
            self.assertIsInstance(value, (type(None), bool, int, float, str))
        self.assertIn(record['outcome'], t.OUTCOMES)
        self.assertIn(record['guard'], t.GUARD)


class GuardTests(unittest.TestCase):

    def run_sequence(self, results_and_legacy):
        m = t.TextSpeedMonitor(mode='report')
        return m, [m.observe(req(), result, job_id=1, device='cpu', legacy_slow=legacy) for result, legacy in results_and_legacy]

    def test_too_high_earlier_value_old_rule_releases_and_guard_would_abstain(self):
        inflated = ans(4079, computed=892, nanoseconds=26_441_000_000)
        m, decisions = self.run_sequence([(verified(3000, 36.), False), (verified(3000, 36.4), False), (inflated, False),
                                          (verified(2600, 36.5), True)])
        self.assertEqual(decisions[2].outcome, 'short')        # the inflated answer never reaches the reference
        self.assertEqual(decisions[3].guard, 'suppressed')
        self.assertEqual(m.block['guarded_suppressed'], 1)
        self.assertEqual(m.block_boundary(released=True)['release_guard'], 'suppressed')

    def test_too_high_current_value_hides_a_real_slowdown(self):
        hidden = ans(4000, computed=1500, nanoseconds=100_000_000_000)        # reported 40 tokens/s, really 15
        _, decisions = self.run_sequence([(verified(3000, 36.), False), (verified(3000, 36.5), False), (hidden, True)])
        self.assertEqual(decisions[2].guard, 'suppressed')
        self.assertEqual(decisions[2].outcome, 'low_unprofiled')             # the verified rule still sees the drop: why the guard only reports

    def test_real_slowdown_is_kept_and_missing_reference_keeps_the_old_decision(self):
        _, decisions = self.run_sequence([(verified(3000, 36.), False), (verified(4000, 15.), True)])
        self.assertEqual(decisions[1].guard, 'kept')
        _, decisions = self.run_sequence([(ans(4000, 150.), False), (ans(3000, 36.), True)])
        self.assertEqual(decisions[1].guard, 'no_reference')

    def test_cold_start_does_not_lower_the_bar(self):
        m = t.TextSpeedMonitor(mode='report')
        m.engine_released('gemma4:12b', confirmed=True)
        m.started(req())
        m.observe(req(), verified(4000, 10.), job_id=1, device='cpu', legacy_slow=False)
        decision = m.observe(req(), ans(3000, 30.), job_id=1, device='cpu', legacy_slow=True)
        self.assertEqual(decision.guard, 'no_reference')

    def test_blocks_count_and_bound_their_history(self):
        m = t.TextSpeedMonitor(mode='report')
        for _ in range(t.BLOCK_HISTORY + 5):
            m.observe(req(), verified(3000, 36.), job_id=1, device='cpu', legacy_slow=False)
            m.block_boundary(released=False)
        summary = m.summary()
        self.assertEqual((summary['blocks'], summary['blocks_dropped'], len(m.blocks)), (t.BLOCK_HISTORY + 5, 5, t.BLOCK_HISTORY))
        self.assertEqual(m.blocks[-1]['index'], t.BLOCK_HISTORY + 5)


class AdapterTests(unittest.TestCase):
    def drive(self, environ, answers, profiles=None, blocks=()):
        worker = o.OfflineWorker(o.OfflineEngine(answers), environ=environ, profiles=profiles)
        slow = []
        for number in range(len(answers)):
            worker.call(req())
            slow.append(worker.state.engine_slow)
            if number in blocks:
                worker.block()
        return worker, slow

    SEQUENCE = [ans(3000, 36., computed=3000), ans(4079, computed=892, nanoseconds=26_441_000_000), ans(2600, 36.5, computed=2600),
                ans(1000, 36., computed=1000)]

    def test_off_and_report_leave_the_old_rule_exactly_as_it_was(self):
        baseline, legacy = self.drive(OFF, self.SEQUENCE)
        self.assertEqual(legacy, [False, False, True, True])
        self.assertTrue(all('text_speed' not in record for record in baseline.printed))
        self.assertIsNone(baseline.state.text_speed)
        report, slow = self.drive(REPORT, self.SEQUENCE)
        self.assertEqual(slow, legacy)
        checks = [r['text_speed'] for r in report.printed if 'text_speed' in r]
        self.assertEqual([c['outcome'] for c in checks], ['no_reference', 'short', 'normal', 'short'])
        self.assertEqual(checks[2]['guard'], 'suppressed')
        apply_unprofiled, slow = self.drive(APPLY, self.SEQUENCE)
        self.assertEqual(slow, legacy)
        self.assertEqual([r['text_speed']['abstain'] for r in apply_unprofiled.printed if 'text_speed' in r], ['no_profile'] * 4)

    def test_block_records_unload_and_summary(self):
        worker, _ = self.drive(REPORT, self.SEQUENCE[:3], blocks=(2,))
        self.assertEqual(worker.releases, 1)
        block = [r for r in worker.printed if r.get('event') == 'text_speed_block'][0]
        self.assertEqual((block['released'], block['legacy_slow'], block['guarded_suppressed'], block['release_guard']), (True, 1, 1, 'suppressed'))
        self.assertEqual(worker.state.text_speed.engine, 1)
        summary = worker.finish()
        self.assertEqual((summary['event'], summary['releases_seen'], summary['releases_guard_suppressed']), ('text_speed_summary', 1, 1))
        self.assertIsNone(worker.state.text_speed)
        self.assertNotIn('HEMLIG', json.dumps(worker.printed))

    def test_apply_with_profile_follows_verified_answers_and_keeps_pending_release(self):
        answers = [ans(4000, 37., computed=4000, **IDENTITY), ans(4000, 15., computed=4000, **IDENTITY), ans(4000, 40.)]
        worker, slow = self.drive(APPLY, answers, profiles=PROFILE)
        self.assertEqual(slow, [False, True, True])                   # the stock answer (old rule: not slow) cannot clear it
        answers = [ans(3000, 36., computed=3000, **IDENTITY), ans(4079, computed=892, nanoseconds=26_441_000_000, **IDENTITY),
                   ans(2600, 36.5, computed=2600, **IDENTITY)]
        _, slow = self.drive(APPLY, answers, profiles=PROFILE)
        self.assertEqual(slow, [False, False, False])                 # the verified rule overrides the false collapse

    def test_report_failure_never_reaches_the_worker(self):
        state = SimpleNamespace(job_id=1, attempt=1, device='cpu', text_speed=None)
        broken = t.TextSpeedMonitor(mode='report')
        broken.observe = lambda *a, **k: (_ for _ in ()).throw(ValueError('x'))
        state.text_speed = broken
        record = {}
        self.assertIsNone(t.worker_hook(state, 'model_complete', req(), ans(4000, 37.), job_id=1, legacy_slow=True, record=record, environ=REPORT))
        self.assertEqual(record, {})
        self.assertIsNone(t.block_boundary(SimpleNamespace(), released=True, environ=REPORT))
        self.assertIsNone(t.finish(SimpleNamespace(), environ=REPORT))

    def test_a_monitor_from_another_thread_is_replaced_and_marks_the_parent(self):
        state = SimpleNamespace(job_id=1, attempt=1, device='cpu', speed_tracker=None, text_speed=None)
        parent = t.monitor(state, environ=REPORT)
        parent.observe(req(), verified(4000, 37.), job_id=1, attempt=1, device='cpu')
        seen = {}

        def child():
            copy = SimpleNamespace(**vars(state))
            current = t.monitor(copy, environ=REPORT)
            seen['child'] = (current is not parent, current.concurrent,
                             current.observe(req(), verified(4000, 37.), job_id=1, attempt=1, device='cpu').outcome)
        thread = threading.Thread(target=child)
        thread.start(); thread.join()
        self.assertEqual(seen['child'], (True, True, 'parallel'))
        self.assertEqual(parent.observe(req(), verified(4000, 15.), job_id=1, attempt=1, device='cpu').reference_count, 0)

    def test_mode_off_creates_nothing(self):
        state = SimpleNamespace(job_id=1, device='cpu')
        self.assertIsNone(t.monitor(state, environ=OFF))
        self.assertFalse(hasattr(state, 'text_speed'))


class WorkerContractTests(unittest.TestCase):

    def test_old_rule_constants_and_signatures(self):
        source = (ROOT / 'ai' / 'worker.py').read_text(encoding='utf-8')
        self.assertRegex(source, r'ENGINE_SLOW_SHARE = \.6\b')
        self.assertIn("count >= 1500 and duration > 0", source)
        self.assertIn('def record_speed(tracker, event, request, result, job_id, legacy_slow, record):', source)
        self.assertIn('def log_model_timing(event, request, started, *, result=None):', source)
        self.assertIn('def block_release_due():', source)
        self.assertEqual(o.ENGINE_SLOW_SHARE, float(re.search(r'ENGINE_SLOW_SHARE = (\.\d+)', source).group(1)))


if __name__ == '__main__':
    unittest.main()
