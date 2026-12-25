import io
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import worker as w
import context_policy as cp
import pipeline_token_count as tc
import inference_speed
import pipeline_text_speed
import pipeline_text_replay as replay
from test_engine561 import question, response


def mixed_dialogue(long=False):
    lines = ('Har du sett den lille gutten i dag?', 'Where do you think they went this morning?')
    if long:
        lines = ('Har du sett den lille gutten i dag? Han skulle komme tilbake etter skolen sammen med broren sin.',
                 'Where do you think they went this morning? They should have been home before dinner yesterday.')
    return ('Översätt endast sista repliken till svenska. Skriv enbart översättningen.\n' +
            '\n'.join(lines[i % 2] for i in range(135)) + '\nVi må dra nå.')


class Counter(unittest.TestCase):
    def test_exact_template(self):
        self.assertEqual(tc.render(question(system=' Test ', prompt=' \nあ\nö ')),
                         '<bos><|turn>system\nTest<turn|>\n<|turn>user\nあ\nö<turn|>\n<|turn>model\n<|channel>thought\n<channel|>')
        self.assertTrue(tc.render(question()).startswith('<bos><|turn>user\n'))
        for addition in (dict(think=True), dict(system=None), dict(images=[]), dict(prompt=' '),
                         dict(raw=False), dict(template='x'), dict(prompt='<|turn>'), dict(prompt='x\x00'),
                         dict(prompt='x' * (tc.MAX_BYTES + 1)), dict(model='other')):
            self.assertIsNone(tc.render(question(**addition)))

    def test_unknown_template_and_vocabulary(self):
        with self.assertRaises(ValueError):
            tc.vocabulary({})
        with self.assertRaisesRegex(ValueError, 'vocabulary'):
            tc.vocabulary(dict(renderer='gemma4-large', template='{{ .Prompt }}',
                               model_info={'tokenizer.ggml.'+k: [] for k in ('tokens','merges','token_type')}))

    def test_cache_scoped_to_attempt_and_cleanup(self):
        state = SimpleNamespace(job_id=3, attempt=1)
        tokenizer = Mock()
        tokenizer.encode.return_value.ids = [1, 2]
        url = 'http://localhost/api/generate'
        with patch.object(tc.urllib.request, 'urlopen', side_effect=[io.BytesIO(b'{}'), OSError()]) as get, \
                patch.object(tc, 'vocabulary', return_value=tokenizer):
            for _ in range(2):
                self.assertEqual(tc.count(state, question(), url), 2)
            query = get.call_args.args[0]
            self.assertTrue(query.full_url.endswith('/api/show'))
            self.assertNotIn(b'Sample', query.data)
            tokenizer.encode.return_value.ids = [3]
            self.assertIsNone(tc.count(state, question(), url))
            state.attempt += 1
            self.assertIsNone(tc.count(state, question(), url))
            self.assertEqual(get.call_count, 2)
            self.assertIsNone(state.count_tokenizer)
        tc.clear(state)
        self.assertIsNone(state.count_owner)

    def test_owner_peak_and_pressure(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name, value in [('max', 16 << 30), ('current', 12 << 30), ('events', 'oom 0\noom_kill 0\nmax 0')]:
                (root / ('memory.'+name)).write_text(str(value))
            for peak, ok in [(None, False), (13, True), (15, False), (0, False)]:
                if peak is not None:
                    (root/'memory.peak').write_text(str(peak << 30))
                self.assertEqual(cp.engine_capacity(2 << 30, root, check_peak=True), ok)


class Calls(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.state = SimpleNamespace(job_id=5, phase='translation', device='cpu')
        self.send = Mock(return_value=response())
        self.count = stack.enter_context(patch.object(tc, 'count', return_value=18))
        self.capacity = stack.enter_context(patch.object(cp, 'engine_capacity', return_value=True))
        self.memory = dict(current=1 << 30, limit=3 << 30, available=2 << 30, oom=0, oom_kill=0)
        stack.enter_context(patch.object(w.performance, 'memory', return_value=self.memory))
        self.add = stack.enter_context(patch.object(w.performance, 'add'))
        stack.enter_context(patch.multiple(w, MODEL_JOB=self.state, _CALL_CACHE={}, STANDARD_PIPELINE=True,
                                           CPU_GEMMA_CTX=12288, FINAL_CONTEXT=False, TRANSLATION_CONTEXT=False,
                                           CONTEXT_MODE='full', LLM_PARALLEL=1, BATCH_TRIAL='0', send_ollama=self.send,
                                           context_revision=lambda:cp.CPU.revision, cloud_base_url=lambda:None,
                                           require_active_model=Mock(), check_cancelled=Mock()))
        stack.enter_context(patch.dict(os.environ, SUBSYNQ_VERIFY_INPUT='1', SUBSYNQ_TOKEN_COUNT='exact'))
        self.q = question(prompt=mixed_dialogue(True))
        self.assertGreater(cp.prompt_bound(self.q, cp.CPU), 12288)

    def test_exact_only_after_byte_refusal_cache_and_preserved_quota(self):
        w.call_ollama(question(prompt=mixed_dialogue()))
        self.count.assert_not_called()
        for _ in range(2):
            w.call_ollama(self.q)
        self.assertEqual(self.send.call_count, 2)
        self.assertEqual(self.send.call_args.args[0], dict(self.q, truncate=False, options=dict(self.q['options'], num_ctx=12288)))
        w.call_ollama(dict(self.q, options=dict(self.q['options'], num_ctx=8192)))
        self.assertEqual(self.send.call_count, 3)
        self.assertIsNone(self.state.preflight_tokens)

    def test_full_quota_at_boundary(self):
        for number, size in [(11968, 12288), (11969, 4096), (0, 4096), (True, 4096), (None, 4096)]:
            planned, _ = cp.plan(self.q, 'full', job_id=1, phase='translation', device='cpu', cloud=False,
                                 capacity=True, revision=cp.CPU.revision, exact_count=number)
            self.assertEqual(planned['options']['num_ctx'], size)

    def test_unknown_or_lost_margin(self):
        self.count.return_value = None
        w.call_ollama(self.q)
        self.add.assert_any_call('count_unknown')
        self.assertIs(self.send.call_args.args[0], self.q)
        self.count.return_value = 18
        self.capacity.side_effect = [True, False]
        w._CALL_CACHE.clear()
        w.call_ollama(self.q)
        self.assertIs(self.send.call_args.args[0], self.q)

    def test_mismatch_refuses_cache(self):
        self.count.return_value = 19
        with self.assertRaises(RuntimeError):
            w.call_ollama(self.q)
        self.assertFalse(w._CALL_CACHE)
        self.assertIsNone(self.state.preflight_tokens)
        self.add.assert_any_call('count_mismatch')

    def test_shadow_total_includes_cache_and_never_raises_context(self):
        os.environ['SUBSYNQ_TOKEN_COUNT'] = 'shadow'
        w.CPU_GEMMA_CTX = 0
        for n in (18, 19):
            self.count.return_value = n
            self.assertEqual(w.call_ollama(self.q), response())
            self.assertEqual(self.send.call_args.args[0], dict(self.q, truncate=False))
        self.add.assert_any_call('count_exact')
        self.add.assert_any_call('count_mismatch')

    def test_shadow_low_memory_preserves_verification(self):
        os.environ['SUBSYNQ_TOKEN_COUNT'] = 'shadow'
        w.CPU_GEMMA_CTX = 0
        self.capacity.side_effect = [True, False]
        w.call_ollama(self.q)
        self.count.assert_not_called()
        self.assertEqual(self.send.call_args.args[0], dict(self.q, truncate=False))
        self.add.assert_any_call('count_unknown')

    def test_worker_out_of_room(self):
        self.memory['current'] = self.memory['limit']
        w.call_ollama(self.q)
        self.count.assert_not_called()
        self.assertIs(self.send.call_args.args[0], self.q)

    def test_impossible_count(self):
        self.count.return_value = 99999
        w.call_ollama(self.q)
        self.add.assert_any_call('count_mismatch')
        self.assertIs(self.send.call_args.args[0], self.q)

    def test_cancel_after_count(self):
        w.check_cancelled.side_effect = [None, RuntimeError('cancel')]
        with self.assertRaisesRegex(RuntimeError, 'cancel'):
            w.call_ollama(self.q)
        self.send.assert_not_called()

    def test_ordinary_remote_parallel_and_unverified_owners(self):
        for device, cloud, owner, parallel, pipeline in [('cuda',False,True,1,True), ('cloud_gpu',True,True,1,True),
                ('cpu',True,True,1,True), ('cpu',False,False,1,True), ('cpu',False,True,2,True), ('cpu',False,True,1,False)]:
            w._CALL_CACHE.clear()
            self.state.device = device
            w.cloud_base_url = lambda: cloud
            self.capacity.return_value = owner
            w.LLM_PARALLEL, w.STANDARD_PIPELINE = parallel, pipeline
            w.call_ollama(self.q)
            self.assertIs(self.send.call_args.args[0], self.q)
        self.count.assert_not_called()

    def test_config_combinations(self):
        for setting, mode in [('exact','full'), ('shadow','off')]:
            self.assertTrue(tc.compatible(setting, mode, os.environ))
            self.assertFalse(tc.compatible(setting, mode, {}))
        for setting, mode in [('exact','off'), ('shadow','full'), ('1','full'), ('exact','final')]:
            self.assertFalse(tc.compatible(setting, mode, os.environ))


class Measurements(unittest.TestCase):
    def test_report_only_diagnostics_and_no_hindsight(self):
        for count, refused in [(4213,0), (4212,1), (None,1)]:
            event = dict(kind='call', phase='final_review', model=cp.CPU.model, num_ctx=8192, num_predict=4096,
                         reported_tokens=4213, preflight_tokens=count, prompt_bound=14000, prompt_ns=1000000,
                         context_profile_verified=True)
            events = [event, dict(event, reported_tokens=2472, num_ctx=4096, num_predict=2048, prompt_bound=6000)]
            trial = replay.replay_case(dict(device='cpu', events=events), index=1)['trials562']
            self.assertEqual(trial['exact']['budget_refused'], refused)
            self.assertEqual([x['minimum'] for x in trial['diagnostics']['examples']], [12288,8192])
            self.assertEqual(event['num_ctx'], 8192)

    def test_warm_profile_speed_and_shape_reset(self):
        key = (cp.CPU.model, 'cpu', cp.CPU.revision, 8192, 1024, 512)
        with patch.dict(inference_speed.TEXT_PROFILES, {key: inference_speed.Profile(10.)}):
            monitor = pipeline_text_speed.TextSpeedMonitor(mode='apply')
            def observe(duration, cached=0, **extra):
                fields = dict(prompt_eval_count=4079, prompt_eval_cached_count=cached, prompt_eval_duration=duration*10**9,
                              model_digest=cp.CPU.revision, engine_instance='one', engine_num_ctx=8192,
                              engine_num_batch=1024, engine_num_ubatch=512)
                return monitor.observe(question(options={'num_ctx':8192}), response(**dict(fields, **extra)), job_id=1, device='cpu')
            self.assertEqual(observe(50).outcome, 'cold')
            self.assertEqual(observe(26,3187).outcome, 'short')
            self.assertEqual(observe(50).outcome, 'no_reference')
            self.assertTrue(observe(160).release_pending)
            self.assertEqual(observe(50,engine_instance='two').outcome, 'cold')
            self.assertFalse(observe(160,engine_num_ubatch=1024).applies)
            self.assertFalse(observe(160,model_digest='different').applies)
