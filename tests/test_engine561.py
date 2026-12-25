import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
import context_policy as policy
import inference_speed as speed
import worker
import test_check560 as fixtures


def response(**overrides):
    return dict(dict(model=policy.CPU.model, done=True, done_reason='stop', response='ok',
                     prompt_eval_count=18, prompt_eval_cached_count=13, eval_count=2,
                     prompt_eval_duration=289282000), **overrides)


def question(**overrides):
    return dict(dict(model=policy.CPU.model, prompt='Sample', keep_alive='3m',
                     options=dict(num_ctx=4096, num_predict=256, seed=7, temperature=0)), **overrides)


class CounterTests(unittest.TestCase):
    def test_real_cached_prefix(self):
        for cached, expected in ((0,18), (13,5)):
            self.assertEqual(speed.measured_prompt(response(prompt_eval_cached_count=cached)),
                             (expected,289282000))
        pair, basis = speed.verified_prompt(response())
        self.assertEqual((pair.tokens, pair.reported, basis), (5,18,'response'))
        self.assertAlmostEqual(pair.tokens_per_second, 5/.289282)

    def test_unknown_or_conflicting_cache(self):
        for value in (False, None, -1, 18, 19, 1.0, '13'):
            self.assertIsNone(speed.measured_prompt(response(prompt_eval_cached_count=value)))
        for key in ('prompt_eval_count','prompt_eval_cached_count','prompt_eval_duration'):
            result = response()
            del result[key]
            self.assertIsNone(speed.measured_prompt(result))
        for value in (4, 6, True, None):
            self.assertIsNone(speed.measured_prompt(response(prompt_eval_computed_count=value)))
        self.assertEqual(speed.measured_prompt(response(prompt_eval_computed_count=5)), (5,289282000))

    def test_cache_distortion_does_not_make_a_long_prompt(self):
        m = worker.pipeline_text_speed.TextSpeedMonitor(mode='report')
        answer = response(prompt_eval_count=4074, prompt_eval_cached_count=3357,
                          prompt_eval_duration=21471720000)
        d = m.observe(question(), answer, job_id=1, attempt=1, device='cpu')
        self.assertEqual(d.outcome,'short')
        self.assertEqual(d.reference_count, 0)
        self.assertFalse(d.applies)

    def test_explicit_refusal_contract_only(self):
        req = question(truncate=False)
        self.assertEqual(policy.check_response(response(),req,strict_engine=True),'confirmed')
        self.assertEqual(policy.check_response(response(),req),'unknown')
        self.assertEqual(policy.check_response(response(),question(),strict_engine=True),'unknown')
        for change in (dict(model='other'),dict(done=False),dict(prompt_eval_cached_count=True),
                       dict(prompt_eval_cached_count=30),dict(input_token_count=17),
                       dict(truncated=True),dict(done_reason='length'),dict(prompt_eval_count=4000)):
            self.assertNotEqual(policy.check_response(response(**change),req,strict_engine=True),'confirmed')

    def test_reference_short_of_full_reserve_keeps_actual_answer(self):
        req = question(truncate=False, options=dict(num_ctx=4096, num_predict=2048))
        answer = response(prompt_eval_count=2472, eval_count=23)
        self.assertEqual(policy.check_response(answer,req,strict_engine=True,reference=True),'budget')
        self.assertEqual(policy.check_response(answer,req,strict_engine=True),'invalid')
        answer['prompt_truncated'] = True
        self.assertEqual(policy.check_response(answer,req,strict_engine=True,reference=True),'invalid')

    def test_version_gate(self):
        for version in ('0.40.15',None,'0.40.16-pipeline',''):
            body = io.BytesIO(json.dumps(dict(version=version)).encode())
            with patch.object(worker.urllib.request,'urlopen',return_value=body) as get:
                self.assertIsNone(worker.context_revision())
                self.assertTrue(get.call_args.args[0].endswith('/api/version'))

    def test_wire_and_cache_separation(self):
        state = SimpleNamespace(phase='translation',device='cpu',job_id=1)
        request = question()
        sent = []
        def send(q):
            sent.append(q)
            return response()
        with patch.object(policy,'engine_capacity',return_value=True), patch.multiple(
                worker, MODEL_JOB=state, _CALL_CACHE={}, STANDARD_PIPELINE=True, CPU_GEMMA_CTX=0,
                FINAL_CONTEXT=False, TRANSLATION_CONTEXT=False, BATCH_TRIAL='0', send_ollama=send,
                context_revision=lambda:policy.CPU.revision, cloud_base_url=lambda:None), patch.object(
                    worker,'require_active_model'), patch.object(worker,'check_cancelled'), redirect_stdout(io.StringIO()):
            with patch.dict(worker.os.environ, SUBSYNQ_VERIFY_INPUT='0'):
                worker.call_ollama(request)
                self.assertIs(sent[-1],request)
            with patch.dict(worker.os.environ, SUBSYNQ_VERIFY_INPUT='1'):
                worker.call_ollama(request)
                self.assertIs(sent[-1]['truncate'],False)
                self.assertEqual(sent[-1]['options'],request['options'])
            worker.TRANSLATION_CONTEXT=True
            worker.call_ollama(request)
            worker.call_ollama(request)
            self.assertEqual(len(sent),3)
            self.assertIs(sent[-1]['truncate'],False)
            self.assertEqual(sent[-1]['options']['num_ctx'],8192)
            self.assertNotIn('truncate', request)
            for device in ('cuda','cloud-gpu'):
                state.device=device
                worker._CALL_CACHE.clear()
                worker.call_ollama(request)
                self.assertIs(sent[-1],request)


class ReleaseTests(fixtures.Base):
    def test_561_pairs(self):
        for pair in ('559/561','560/561'):
            s = self.series(pair)
            s.make(fixtures.OFF,fixtures.OFF)
            self.assertTrue(s.check('baseline')['passed'])

    def test_older_reports_and_missing_evidence_option(self):
        s = self.series('559/560')
        s.make(fixtures.OFF,fixtures.OFF)
        for i in range(3):
            for side in 'AB':
                s.edit(i,side,'trial.json',lambda d:d['settings'].pop('SUBSYNQ_VERIFY_INPUT'))
        self.assertTrue(s.check('baseline')['passed'])
        t = self.series('561/561')
        t.make(fixtures.OFF,fixtures.on(TRANSLATION_CONTEXT='8192'))
        self.assertIn('settings',t.check('translation_context')['reasons'])

    def test_requires_per_call_evidence(self):
        s = self.series('561/561')
        s.make(fixtures.on(VERIFY_INPUT='1'),fixtures.on(TRANSLATION_CONTEXT='8192',VERIFY_INPUT='1'),
               metrics=(dict(engine_measured=7,input_confirmed=7),
                        dict(engine_measured=7,input_confirmed=6)))
        self.assertTrue(s.check('translation_context')['passed'])
        for key, value in (('engine_measured',6),('input_unknown',1),('input_confirmed',5),
                           ('engine_unverified',1),('metrics_dropped',1)):
            t = self.series('561/561')
            t.make(fixtures.on(VERIFY_INPUT='1'),fixtures.on(TRANSLATION_CONTEXT='8192',VERIFY_INPUT='1'),
                   metrics=(dict(engine_measured=7,input_confirmed=7),
                            {**dict(engine_measured=7,input_confirmed=6),key:value}))
            if key == 'metrics_dropped':
                self.invalid('cleanup', t, 'translation_context')
            else:
                self.assertIn('text_evidence',t.check('translation_context')['reasons'])
