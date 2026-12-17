import json
import sys
import unittest
from pathlib import Path

sys.path[:0] = ['/app', '/ai', str(Path(__file__).resolve().parents[1] / 'ai')]
import inference_speed as s

APPLY, REPORT, OFF = {s.FLAG: 'apply'}, {s.FLAG: 'report'}, {}
CPU_PROFILE = {('gemma4:12b', 'cpu'): s.Profile(minimum_drop=10.)}


def request(model='gemma4:12b', num_ctx=8192, num_batch=None, **extra):
    options = {'num_ctx': num_ctx, **({'num_batch': num_batch} if num_batch is not None else {})}
    return {'model': model, 'options': options, 'messages': [{'role': 'user', 'content': 'HEMLIG REPLIK'}], **extra}


def answer(reported, speed=None, nanoseconds=None):
    duration = nanoseconds if nanoseconds is not None else int(reported * 1e9 / speed)
    return {'done_reason': 'stop', 'prompt_eval_count': reported, 'prompt_eval_duration': duration,
            'load_duration': 1_000_000, 'eval_count': 10, 'eval_duration': 1_000_000_000}


def pair(tokens, speed):
    return tokens, int(tokens * 1e9 / speed)


class ModeTests(unittest.TestCase):
    def test_only_report_and_apply_change_anything_and_the_default_is_the_old_rule(self):
        for value, expected in ((None, '0'), ('', '0'), ('0', '0'), ('report', 'report'), (' APPLY ', 'apply'),
                                ('on', '0'), ('1', '0'), ('true', '0'), ('aply', '0')):
            with self.subTest(value=value):
                self.assertEqual(s.mode({} if value is None else {s.FLAG: value}), expected)

    def test_no_profile_is_shipped_so_apply_alone_never_takes_over(self):
        self.assertEqual(s.PROFILES, {})
        tracker = s.SpeedTracker(environ=APPLY)
        tracker.observe(request(), answer(4000, 37.), job_id=1, device='cpu', computed=pair(4000, 37.))
        decision = tracker.observe(request(), answer(4000, 15.), job_id=1, device='cpu', computed=pair(4000, 15.))
        self.assertEqual((decision.outcome, decision.applies, decision.release), ('low_unprofiled', False, False))


class PerformanceEstimateTests(unittest.TestCase):
    CALLS = ((4213, 4213, 36.7), (4122, 934, 34.1), (4079, 892, 34.4), (2868, 2868, 36.6), (2472, 2472, 37.7))

    def legacy(self):
        best, flags = 0., []
        for reported, computed, speed in self.CALLS:
            nanoseconds = int(computed * 1e9 / speed)
            old = reported * 1e9 / nanoseconds
            best = max(best, old)
            flags.append(old < .6 * best)
        return best, flags

    def test_the_old_rule_raised_its_best_on_a_reused_prefix_and_flagged_ordinary_calls(self):
        best, flags = self.legacy()
        self.assertAlmostEqual(.6 * best, 94.4, delta=.2)
        self.assertEqual(flags, [False, False, False, True, True])

    def test_ollama_fields_alone_give_no_speed_and_no_release(self):
        tracker = s.SpeedTracker(profiles=CPU_PROFILE, environ=APPLY)
        _, flags = self.legacy()
        for (reported, computed, speed), old in zip(self.CALLS, flags):
            decision = tracker.observe(request(), answer(reported, nanoseconds=int(computed * 1e9 / speed)), job_id=165, device='cpu', legacy_slow=old)
            self.assertEqual(decision.outcome, 'unknown_cache')
            self.assertFalse(decision.release)
            self.assertIsNone(decision.sample.tokens_per_second)
        self.assertEqual(tracker.speeds, [])
        self.assertFalse(decision.as_record()['agrees_with_legacy'])

    def test_verified_computed_counts_keep_the_reference_and_short_reads_never_raise_it(self):
        tracker = s.SpeedTracker(profiles=CPU_PROFILE, environ=APPLY)
        outcomes = []
        for reported, computed, speed in self.CALLS:
            decision = tracker.observe(request(), answer(reported, nanoseconds=pair(computed, speed)[1]), job_id=165, device='cpu',
                                       computed=pair(computed, speed))
            outcomes.append(decision.outcome)
            self.assertFalse(decision.release)
        self.assertEqual(outcomes, ['no_reference', 'short', 'short', 'normal', 'normal'])
        self.assertAlmostEqual(max(tracker.speeds), 37.7, delta=.1)


class SlowEngineTests(unittest.TestCase):
    def run_drop(self, environ, profiles=CPU_PROFILE, device='cpu'):
        tracker = s.SpeedTracker(profiles=profiles, environ=environ)
        first = tracker.observe(request(), answer(4000, 37.), job_id=7, device=device, computed=pair(4000, 37.))
        second = tracker.observe(request(), answer(4000, 15.), job_id=7, device=device, computed=pair(4000, 15.), legacy_slow=True)
        third = tracker.observe(request(), answer(4000, 14.), job_id=7, device=device, computed=pair(4000, 14.))
        return first, second, third

    def test_one_verified_drop_from_37_to_15_releases_once_in_apply(self):
        first, second, third = self.run_drop(APPLY)
        self.assertEqual(first.outcome, 'no_reference')
        self.assertEqual((second.outcome, second.applies, second.release), ('slow', True, True))
        self.assertTrue(second.as_record()['agrees_with_legacy'])
        self.assertEqual((third.outcome, third.release), ('slow_already_requested', False))

    def test_report_logs_the_alternative_without_deciding(self):
        _, second, _ = self.run_drop(REPORT)
        self.assertEqual((second.outcome, second.applies, second.release, second.would_release), ('slow', False, False, True))

    def test_off_never_decides(self):
        _, second, _ = self.run_drop(OFF)
        self.assertEqual((second.mode, second.applies, second.release), ('0', False, False))

    def test_a_device_without_its_own_profile_is_only_reported(self):
        _, second, _ = self.run_drop(APPLY, device='cloud-gpu')
        self.assertEqual((second.outcome, second.applies, second.release), ('low_unprofiled', False, False))

    def test_a_drop_within_normal_variation_warns_after_two_planned_observations_and_never_releases(self):
        tracker = s.SpeedTracker(profiles=CPU_PROFILE, environ=APPLY)
        tracker.observe(request(), answer(4000, 20.), job_id=7, device='cpu', computed=pair(4000, 20.))
        first = tracker.observe(request(), answer(4000, 11.), job_id=7, device='cpu', computed=pair(4000, 11.))
        second = tracker.observe(request(), answer(4000, 11.), job_id=7, device='cpu', computed=pair(4000, 11.))
        self.assertEqual([(d.outcome, d.warning, d.release) for d in (first, second)],
                         [('low_uncertain', False, False), ('low_uncertain', True, False)])
        normal = tracker.observe(request(), answer(4000, 20.), job_id=7, device='cpu', computed=pair(4000, 20.))
        self.assertEqual(normal.outcome, 'normal')
        self.assertEqual(tracker.uncertain_streak, 0)

    def test_the_current_value_is_compared_with_the_median_of_earlier_values_only(self):
        tracker = s.SpeedTracker(profiles=CPU_PROFILE, environ=APPLY)
        for speed in (36., 38., 37.):
            tracker.observe(request(), answer(4000, speed), job_id=7, device='cpu', computed=pair(4000, speed))
        decision = tracker.observe(request(), answer(4000, 21.), job_id=7, device='cpu', computed=pair(4000, 21.))
        self.assertAlmostEqual(decision.reference, 37., delta=.01)
        self.assertEqual(decision.reference_count, 3)
        self.assertEqual(decision.outcome, 'slow')


class ColdTests(unittest.TestCase):
    def test_only_the_first_request_after_a_confirmed_unload_is_cold(self):
        tracker = s.SpeedTracker(environ=REPORT)
        tracker.engine_released('gemma4:12b', confirmed=True)
        tracker.started(request())
        cold = tracker.observe(request(), answer(4000, 37.), job_id=1, device='cpu')
        tracker.started(request())
        warm = tracker.observe(request(), answer(4000, 150.), job_id=1, device='cpu')
        self.assertEqual((cold.sample.basis, cold.outcome), ('cold', 'no_reference'))
        self.assertEqual(warm.outcome, 'unknown_cache')
        self.assertEqual(len(tracker.speeds), 1)

    def test_a_retry_an_unconfirmed_unload_another_model_or_a_shared_engine_is_not_cold(self):
        cases = {}
        tracker = s.SpeedTracker(environ=REPORT)
        tracker.engine_released('gemma4:12b', confirmed=True)
        tracker.started(request()); tracker.started(request())
        cases['retry'] = tracker.observe(request(), answer(4000, 37.), job_id=1)
        tracker = s.SpeedTracker(environ=REPORT)
        tracker.engine_released('gemma4:12b', confirmed=False)
        tracker.started(request())
        cases['unconfirmed'] = tracker.observe(request(), answer(4000, 37.), job_id=1)
        tracker = s.SpeedTracker(environ=REPORT)
        tracker.engine_released('gemma3:12b', confirmed=True)
        tracker.started(request())
        cases['other model'] = tracker.observe(request(), answer(4000, 37.), job_id=1)
        tracker = s.SpeedTracker(environ=REPORT, shared_engine=True)
        tracker.engine_released('gemma4:12b', confirmed=True)
        tracker.started(request())
        cases['shared'] = tracker.observe(request(), answer(4000, 37.), job_id=1)
        tracker = s.SpeedTracker(environ=REPORT)
        tracker.engine_released('gemma4:12b', confirmed=True)
        cases['not started'] = tracker.observe(request(), answer(4000, 37.), job_id=1)
        for name, decision in cases.items():
            with self.subTest(name):
                self.assertEqual(decision.outcome, 'unknown_cache')

    def test_a_short_cold_prompt_never_sets_the_reference(self):
        tracker = s.SpeedTracker(environ=REPORT)
        tracker.engine_released('gemma4:12b', confirmed=True)
        tracker.started(request())
        decision = tracker.observe(request(), answer(1499, 37.), job_id=1)
        self.assertEqual((decision.sample.basis, decision.outcome), ('cold', 'short'))
        self.assertEqual(tracker.speeds, [])

    def test_a_cold_reference_and_a_later_verified_drop_release(self):
        tracker = s.SpeedTracker(profiles=CPU_PROFILE, environ=APPLY)
        tracker.engine_released('gemma4:12b', confirmed=True)
        tracker.started(request())
        tracker.observe(request(), answer(4000, 37.), job_id=1, device='cpu')
        tracker.started(request())
        decision = tracker.observe(request(), answer(4000, 60.), job_id=1, device='cpu', computed=pair(1600, 15.))
        self.assertEqual((decision.sample.basis, decision.outcome, decision.release), ('computed', 'slow', True))

    def test_unload_requests_are_not_prompts(self):
        tracker = s.SpeedTracker(environ=APPLY)
        tracker.engine_released('gemma4:12b', confirmed=True)
        tracker.started({'model': 'gemma4:12b', 'keep_alive': 0})
        self.assertIsNone(tracker.observe({'model': 'gemma4:12b', 'keep_alive': 0}, {'done_reason': 'unload'}, job_id=1))
        self.assertEqual(tracker.cold_model, 'gemma4:12b')


class ResetTests(unittest.TestCase):
    def tracker_with_reference(self):
        tracker = s.SpeedTracker(profiles=CPU_PROFILE, environ=APPLY)
        tracker.observe(request(), answer(4000, 37.), job_id=1, attempt=1, device='cpu', computed=pair(4000, 37.))
        return tracker

    def test_every_change_of_group_starts_without_a_reference(self):
        changes = {'job': dict(job_id=2), 'attempt': dict(attempt=2), 'device': dict(device='amd-rx-9070-xt'), 'revision': dict(revision='sha256:b'),
                   'model': dict(request=request(model='gemma3:12b')), 'context': dict(request=request(num_ctx=4096)),
                   'batch': dict(request=request(num_batch=256))}
        for name, change in changes.items():
            with self.subTest(name):
                tracker = self.tracker_with_reference()
                arguments = {'job_id': 1, 'attempt': 1, 'device': 'cpu', 'computed': pair(4000, 15.), **change}
                decision = tracker.observe(arguments.pop('request', request()), answer(4000, 15.), **arguments)
                self.assertEqual((decision.outcome, decision.release, decision.reference_count), ('no_reference', False, 0))

    def test_a_confirmed_unload_starts_a_new_engine_instance(self):
        tracker = self.tracker_with_reference()
        tracker.engine_released('gemma4:12b', confirmed=True)
        decision = tracker.observe(request(), answer(4000, 15.), job_id=1, attempt=1, device='cpu', computed=pair(4000, 15.))
        self.assertEqual(decision.outcome, 'no_reference')
        self.assertEqual(tracker.engine, 1)

    def test_reset_forgets_reference_release_and_cold_mark(self):
        tracker = self.tracker_with_reference()
        tracker.observe(request(), answer(4000, 15.), job_id=1, attempt=1, device='cpu', computed=pair(4000, 15.))
        self.assertTrue(tracker.release_requested)
        tracker.engine_released('gemma4:12b', confirmed=True)
        tracker.reset('cancelled')
        self.assertEqual((tracker.speeds, tracker.release_requested, tracker.cold_model, tracker.group, tracker.last_reset),
                         ([], False, None, None, 'cancelled'))

    def test_trackers_share_nothing(self):
        first, second = self.tracker_with_reference(), s.SpeedTracker(profiles=CPU_PROFILE, environ=APPLY)
        decision = second.observe(request(), answer(4000, 15.), job_id=1, attempt=1, device='cpu', computed=pair(4000, 15.))
        self.assertEqual(decision.outcome, 'no_reference')
        self.assertEqual(len(first.speeds), 1)


class FieldTests(unittest.TestCase):
    def test_missing_zero_or_wrongly_typed_fields_are_invalid_not_zero_speed(self):
        bad = ({}, {'prompt_eval_count': 4000}, {'prompt_eval_count': 4000, 'prompt_eval_duration': 0},
               {'prompt_eval_count': True, 'prompt_eval_duration': 10**9}, {'prompt_eval_count': 4000.0, 'prompt_eval_duration': 10**9},
               {'prompt_eval_count': -1, 'prompt_eval_duration': 10**9}, None, 'stop')
        for result in bad:
            with self.subTest(result=result):
                self.assertEqual(s.sample_from_ollama(result, cold=True).basis, 'invalid')

    def test_a_computed_pair_must_be_complete_and_not_exceed_the_prompt(self):
        result = answer(4000, 37.)
        for computed in ((4001, 10**9), (2000, 0), (2000,), [2000, 10**9], (2000.0, 10**9), (None, 10**9)):
            with self.subTest(computed=computed):
                self.assertEqual(s.sample_from_ollama(result, computed=computed).basis, 'invalid')
        self.assertEqual(s.sample_from_ollama(result, computed=(2000, 10**9)).tokens_per_second, 2000.)

    def test_the_record_holds_codes_and_numbers_only(self):
        tracker = s.SpeedTracker(profiles=CPU_PROFILE, environ=APPLY)
        tracker.observe(request(), answer(4000, 37.), job_id=1, device='cpu', computed=pair(4000, 37.))
        record = tracker.observe(request(), answer(4000, 15.), job_id=1, device='cpu', computed=pair(4000, 15.)).as_record()
        self.assertNotIn('HEMLIG', json.dumps(record))
        self.assertEqual(set(record), {'mode', 'basis', 'outcome', 'reported_tokens', 'computed_tokens', 'tokens_per_second',
                                       'reference_tokens_per_second', 'reference_count', 'ratio', 'applies', 'release', 'would_release',
                                       'warning', 'legacy_slow', 'agrees_with_legacy'})
        self.assertEqual((record['outcome'], record['tokens_per_second'], record['reference_tokens_per_second']), ('slow', 15.0, 37.0))
        self.assertIn(record['outcome'], s.OUTCOMES)


if __name__ == '__main__':
    unittest.main()
