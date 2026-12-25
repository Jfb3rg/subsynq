import io
import json
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout

sys.path[:0] = ['/app', '/ai']
import context_policy as policy
import reader_reuse as nb
import pipeline_text_replay as replay
import pipeline_text_speed as speed
import worker
import cpu_performance
import job_performance


def prompt(size=2048, **extra):
    return dict(model='gemma4:12b', prompt='Fråga', system='Översätt', keep_alive='5m',
                options=dict(num_ctx=size, temperature=0, seed=7, num_predict=512), **extra)


def plan(req, mode='translation', **kw):
    return policy.plan(req, mode, **dict(dict(job_id=5, phase='translation', device='cpu',
                                             revision=policy.CPU.revision, capacity=True, cloud=False), **kw))


class Context(unittest.TestCase):
    def test_conflicts_abstain(self):
        for key, value, mode in policy.FLAGS:
            self.assertEqual(policy.configuration({key: value}), mode)
            for other, val, _ in policy.FLAGS:
                if other != key:
                    warnings = []
                    self.assertEqual(policy.configuration({key: value, other: val}, warnings.append), 'invalid')
                    self.assertTrue(warnings)
        self.assertEqual(policy.configuration({policy.FLAGS[0][0]: '12288'}, lambda x: None), 'invalid')
        self.assertEqual(policy.configuration({}), 'off')

    def test_phase_and_budget(self):
        for phase in policy.FINAL + policy.TRANSLATION:
            for ctx in (2048, 4096, 8192, 12288, 16384, 4000):
                p = prompt(ctx)
                new, _ = plan(p, phase=phase)
                self.assertEqual(new['options']['num_ctx'], 8192 if ctx in (2048, 4096) else ctx)
                self.assertEqual(p, prompt(ctx))
        self.assertEqual(plan(prompt(), phase='source_review')[1], 'ordinary')
        self.assertEqual(plan(prompt(4096), mode='final')[1], 'ordinary')
        self.assertEqual(plan(prompt(8192), mode='full')[0]['options']['num_ctx'], 12288)

    def test_no_truncation_or_unbounded_history(self):
        p = prompt()
        p['prompt'] = '語' * 3000
        self.assertEqual(plan(p)[1], 'budget')
        for field in ('images', 'context', 'messages', 'template', 'tools', 'suffix', 'raw'):
            self.assertEqual(plan(prompt(**{field: ['hidden']}))[1], 'budget')
        for quota in (0, True, 1.5, None, -1):
            p = prompt()
            p['options']['num_predict'] = quota
            self.assertEqual(plan(p)[1], 'budget')

    def test_reserve_and_owner(self):
        fields = dict(phase='final_review', model=policy.CPU.model, device='cpu', ctx=4096,
                      revision=policy.CPU.revision, capacity=True, batch=None, bound=4213, predict=4096)
        self.assertEqual(policy.decide('translation', **fields), (4096, 'budget'))
        self.assertEqual(policy.decide('full', **fields), (12288, 'raised'))
        fields.update(bound=4032)
        self.assertEqual(policy.decide('translation', **fields), (8192, 'raised'))
        for changes in (dict(revision=None), dict(revision='other'), dict(capacity=False),
                        dict(device='cuda'), dict(remote=True), dict(batch=1023), dict(profile=None)):
            self.assertEqual(policy.decide('translation', **dict(fields, **changes)), (4096, 'unsupported'))

    def test_profiles_for_different_owners(self):
        for device, remote in (('cpu', False), ('cuda', False), ('amd', False), ('cloud_gpu', True)):
            model = replace(policy.CPU, model='test', revision='one', device=device, remote=remote)
            p = dict(prompt(), model='test')
            for supported in (True, False):
                new, reason = plan(p, device=device, cloud=remote, profile=model, revision='one', capacity=supported)
                self.assertEqual(new['options']['num_ctx'], 8192 if supported else 2048)
                self.assertEqual(reason, 'raised' if supported else 'unsupported')
            self.assertIs(plan(p, device=device, cloud=not remote, profile=model, revision='one')[0], p)

    def test_no_change_to_unload_or_other_owner(self):
        for extra in (dict(keep_alive=0), dict(keep_alive='0s'), dict(model='different')):
            p = dict(prompt(), **extra)
            self.assertIs(plan(p)[0], p)
        for kwargs in (dict(job_id=None),dict(job_id=True),dict(cloud=True),dict(device='cuda')):
            self.assertNotEqual(plan(prompt(), **kwargs)[1], 'raised')

    def test_clipping_and_unknown_evidence(self):
        p = prompt()
        ans = dict(done_reason='stop', prompt_eval_count=120, eval_count=8)
        self.assertEqual(policy.check_response(ans, p), 'unknown')
        self.assertEqual(policy.check_response(dict(ans, input_token_count=120), p), 'confirmed')
        for override in (dict(input_token_count=125), dict(eval_count=516), dict(done_reason='length'),
                         dict(truncated=True), dict(prompt_eval_count=2000), dict(engine_num_ctx=1024)):
            self.assertEqual(policy.check_response(dict(ans, **override), p), 'invalid')

    def test_engine_must_have_own_budget(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            self.assertFalse(policy.engine_capacity(2**30, folder))
            (folder/'memory.max').write_text(str(16<<30))
            (folder/'memory.current').write_text(str(13<<30))
            (folder/'memory.events').write_text('oom 0\noom_kill 0\n')
            self.assertTrue(policy.engine_capacity(3<<30, folder))
            self.assertFalse(policy.engine_capacity(1024, folder))
            (folder/'memory.current').write_text(str(15<<30))
            self.assertFalse(policy.engine_capacity(3<<30, folder))

    def test_only_unique_local_digest_qualifies(self):
        entry = dict(name=policy.CPU.model, digest='sha256:' + policy.CPU.revision)
        for entries, expected in (([], None), ([entry, entry], None), ([entry], policy.CPU.revision)):
            body = io.BytesIO(json.dumps(dict(models=entries)).encode())
            version = io.BytesIO(b'{"version":"0.40.16"}')
            with patch.object(worker.urllib.request, 'urlopen', side_effect=[version, body]) as get:
                self.assertEqual(worker.context_revision(), expected)
                self.assertTrue(get.call_args.args[0].endswith('/api/tags'))

    def test_worker_before_cache_and_bad_results(self):
        state = SimpleNamespace(phase='translation', device='cpu', job_id=100)
        measured = []
        def send(q):
            measured.append(q)
            return dict(done=True, model=q['model'], done_reason='stop', response='ok', prompt_eval_count=180, eval_count=20,
                        prompt_truncated=q['prompt']=='broken')
        with patch.object(policy, 'engine_capacity', return_value=True), patch.multiple(worker, MODEL_JOB=state, _CALL_CACHE={}, STANDARD_PIPELINE=True,
                            TRANSLATION_CONTEXT=True, FINAL_CONTEXT=False, CPU_GEMMA_CTX=0,
                            send_ollama=send, context_revision=lambda:policy.CPU.revision, cloud_base_url=lambda:None), patch.object(
                                worker, 'require_active_model'), patch.object(worker, 'check_cancelled'), redirect_stdout(io.StringIO()):
            for _ in range(2):
                worker.call_ollama(prompt())
            self.assertEqual([q['options']['num_ctx'] for q in measured], [8192])
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, 'Kontextprovet'):
                    worker.call_ollama(dict(prompt(), prompt='broken'))
            self.assertEqual(len(measured), 3)


class Evidence(unittest.TestCase):
    def test_automatic_runner_replacement(self):
        monitor = speed.TextSpeedMonitor(mode='report')
        r = dict(model_digest='rev', engine_instance='one', engine_num_ctx=8192, engine_num_batch=512,
                 engine_num_ubatch=512, prompt_eval_count=4000, prompt_eval_computed_count=4000,
                 prompt_eval_duration=100_000_000_000)
        def observe(**fields):
            return monitor.observe(prompt(), dict(r, **fields), job_id=1, attempt=1, device='cpu')
        self.assertEqual(observe().outcome, 'no_reference')
        self.assertEqual(observe().outcome, 'normal')
        self.assertEqual(observe(engine_instance='two').outcome, 'cold')
        self.assertEqual(monitor.engine, 1)
        self.assertEqual(observe(engine_instance='two').reference_count, 0)
        self.assertEqual(observe(engine_instance='two', engine_num_ctx=4096).reference_count, 0)
        self.assertEqual(monitor.engine, 1)

    def test_cache_never_creates_false_reference(self):
        m = speed.TextSpeedMonitor(mode='report')
        for reported, computed, seconds in [(4213,4213,116),(4122,934,27.5),(4079,892,26),(2868,2868,79)]:
            answer = dict(prompt_eval_count=reported, prompt_eval_computed_count=computed,
                          prompt_eval_duration=int(seconds*1e9))
            decision = m.observe(prompt(8192), answer, job_id=5)
        self.assertEqual(decision.outcome, 'normal')
        self.assertEqual(decision.reference_count, 1)
        self.assertLess(decision.reference, 37)

    def test_replay_includes_budget_and_all_phases(self):
        case = replay.synthetic_document()['cases'][0]
        trial = replay.replay_case(case, index=1, batch='512')['trials560']
        self.assertGreater(trial['full']['batch_changed'], 0)
        self.assertGreater(trial['translation']['final_context_changed'], 0)
        self.assertIn('batch_not_verified', trial['full']['reasons'])
        case = dict(case, events=[dict(replay._call('translation', 2048, 100, 40), prompt_bound=None), replay.BLOCK])
        self.assertEqual(replay.replay_case(case, index=1)['trials560']['translation']['budget_refused'], 1)

    def test_budget_and_cgroup_counters(self):
        mem = dict(anon=3<<30, file=5<<30, current=8<<30, limit=8<<30, inactive_file=2<<30, available=3<<30)
        for change in (dict(anon=None), dict(anon=9<<30), dict(inactive_file=True), dict(oom=1),
                       dict(available=0), dict(inactive_file=0)):
            with patch.object(nb.performance, 'memory', return_value=dict(mem, **change)):
                self.assertFalse(nb.budget_ok())
        with patch.object(nb, 'budget_ok', return_value=True), patch.object(nb, 'pressure', side_effect=[(0,0),(1,0)]):
            window = nb._Window(SimpleNamespace(), 'gap', 9, {}, 'cpu')
            self.assertFalse(window.has_margin())

    def test_pressure_without_high_watermark(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            self.assertEqual(nb.pressure(root), (None,))
            (root/'memory.pressure').write_text('some avg10=0 total=200')
            for n in (0, 1):
                (root/'memory.events').write_text(f'high 0\nmax {n}\noom 0\noom_kill 0')
                self.assertEqual(nb.pressure(root), (0,n,0,0,200))

    def test_local_revision_requires_complete_snapshot(self):
        with tempfile.TemporaryDirectory() as t:
            settings = dict(download_root=t, local_files_only=True)
            reader = dict(name='NbAiLab/nb-whisper-large')
            root = Path(t)/'models--NbAiLab--nb-whisper-large'
            (root/'refs').mkdir(parents=True)
            (root/'refs/main').write_text('b'*40)
            self.assertIsNone(nb.revision(reader, settings))
            snapshot = root/'snapshots'/('b'*40)
            snapshot.mkdir(parents=True)
            (snapshot/'model.bin').touch()
            self.assertEqual(nb.revision(reader, settings),'b'*40)
            (root/'refs/main').write_text('../invalid')
            self.assertIsNone(nb.revision(reader, settings))

    def test_report_labels_and_privacy(self):
        with tempfile.TemporaryDirectory() as t:
            meter = cpu_performance.Meter(Path(t)/'job-1.json', 'test', {'id':1}, 1, '0.8.560')
            for field in ('ctx_budget','ctx_unknown','nb_budget_rejected','engine_restarts'):
                meter.add(field)
            job_performance.validate(meter.data)
            for lang, text in [('sv','Fullständig indata'), ('en','Input completeness')]:
                self.assertIn(text, job_performance.render(meter.data, lang=lang))
