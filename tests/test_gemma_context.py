import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import urllib.error
from unittest.mock import patch
from types import SimpleNamespace
from contextlib import ExitStack, redirect_stdout

sys.path[:0] = ['/app','/ai']
import worker as w
import cpu_performance as p
import job_performance as view


def question(ctx, **kw):
    return dict(model='gemma4:12b', keep_alive='5m', stream=False, prompt='private text',
                options=dict(temperature=0, seed=7, num_ctx=ctx, num_predict=512, **kw))


class ContextTests(unittest.TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        self.job=SimpleNamespace(job_id=1, device='cpu', phase='final_review')
        self.payloads=[]
        self.log=stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(patch.multiple(w,STANDARD_PIPELINE=True,CPU_GEMMA_CTX=12288,
                                           MODEL_JOB=self.job,_CALL_CACHE={},CPU_THREADS=8))
        stack.enter_context(patch.object(w.context_policy, 'engine_capacity', return_value=True))
        stack.enter_context(patch.object(w, 'context_revision', return_value=w.context_policy.CPU.revision))
        for name in ('require_active_model','check_cancelled','cloud_base_url'):
            stack.enter_context(patch.object(w,name,return_value=None))
        def post(req,timeout):
            body=json.loads(req.data)
            self.payloads.append(body)
            return io.BytesIO(json.dumps(dict(done=True,model=body['model'],response='secret reply',prompt_eval_count=353,eval_count=7,
                    done_reason='unload' if body['keep_alive']==0 else 'stop')).encode())
        stack.enter_context(patch.object(w.urllib.request,'urlopen',side_effect=post))
        root=Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.m=p.Meter(root/'job-1.json','test',{'id':1},1,'0.8.542')
        stack.enter_context(patch.object(p,'_active',self.m))

    def test_deferred_context_does_not_change_gpu_or_cloud(self):
        args = dict(target=8192,pipeline=True,job_id=1,device='cpu',cloud=False)
        for override in (dict(device='nvidia-cuda'),dict(device='cloud-provider'),dict(cloud=True),dict(pipeline=False)):
            q = question(4096)
            self.assertIs(w.cpu_context_request(q,**{**args,**override}),q)

    def test_report_failure_cannot_mask_answer(self):
        import inference_speed
        self.job.attempt = 1
        self.job.speed_tracker = inference_speed.SpeedTracker()
        with patch.object(self.job.speed_tracker,'observe',side_effect=ValueError('bad timing')) as observe:
            self.assertEqual(w.call_ollama(question(4096))['response'],'secret reply')
            observe.assert_called_once()

    def test_review_only_context(self):
        with patch.multiple(w, CPU_GEMMA_CTX=0, FINAL_CONTEXT=True):
            for phase, size in [('translation',4096), ('final_review',4096), ('final_review',16384),
                                ('english_final_review',2048), ('english_final_review',8192)]:
                self.job.phase = phase
                w.call_ollama(question(size))
            self.assertEqual([q['options']['num_ctx'] for q in self.payloads], [4096,8192,16384,2048,8192])

    def test_flag(self):
        self.assertEqual(w.configured_cpu_context('12288'),12288)
        for setting in (None,'','0','8192','123','ignored'):
            self.assertEqual(w.configured_cpu_context(setting),0)

    def test_pure_budget_selection(self):
        args=dict(pipeline=True,target=12288,job_id=1,device='cpu',cloud=False)
        for size in (2048,4096,8192,12288,16384,3072,6144,'8192',True,None,2048.0):
            q=question(size)
            if size is None: del q['options']['num_ctx']
            before=json.dumps(q)
            out=w.cpu_context_request(q,**args)
            changed=type(size) is int and size in (2048,4096,8192)
            self.assertEqual(out['options'].get('num_ctx'),12288 if changed else size)
            self.assertEqual(json.dumps(q),before)
            self.assertEqual(out is q,not changed)
        q=question(2048)
        for override in (dict(pipeline=False),dict(target=0),dict(job_id=0),dict(job_id=None),dict(job_id=-1),
                         dict(device='auto'),dict(device='cloud-cpu-test'),dict(device='cuda'),dict(cloud=True)):
            self.assertIs(w.cpu_context_request(q,**{**args,**override}),q)
        for q in (dict(q,model='gemma4:12b-q8'),dict(q,keep_alive=0),dict(q,keep_alive='0s'),{}):
            self.assertIs(w.cpu_context_request(q,**args),q)

    def test_distinct_cache_keys_and_wire(self):
        for size in [2048,4096,8192,12288,16384,2048]:
            w.call_ollama(question(size))
        self.assertEqual([q['options']['num_ctx'] for q in self.payloads],[12288]*4+[16384])
        self.assertEqual(self.payloads[0]['options'],dict(question(12288)['options'],use_mmap=True,num_gpu=0))
        self.assertEqual(len(w._CALL_CACHE[1]),5)
        metrics=self.m.a['metrics']
        self.assertEqual([metrics[k] for k in ('ctx_changes','ctx_raised','prompt_tokens','llm_stops','cache_hits')],[1,3,1765,5,1])
        self.assertNotIn('private text',self.log.getvalue())
        self.assertNotIn('secret reply',self.log.getvalue())
        self.assertIn('"requested_ctx": 2048',self.log.getvalue())
        self.assertIn('"prompt_eval_count": 353',self.log.getvalue())
        view.validate(self.m.data)
        with patch.object(w,'CPU_GEMMA_CTX',0):
            w.call_ollama(question(2048))
            self.assertEqual(self.payloads[-1]['options']['num_ctx'],2048)

    def test_cleanup_and_pause(self):
        w.call_ollama(question(2048))
        with patch.object(w,'check_cancelled',side_effect=RuntimeError('cancel')),self.assertRaises(RuntimeError):
            w.call_ollama(question(2048))
        with patch.object(w,'require_active_model',side_effect=RuntimeError('pause')),self.assertRaises(RuntimeError):
            w.call_ollama(question(2048))
        w.release_language_model_before_asr()
        self.assertEqual(self.job.phase,'final_review')
        self.assertNotIn('options',self.payloads[-1])
        self.assertEqual(self.m.a['metrics']['http'],1)
        self.assertEqual(self.m.a['metrics']['ctx_effective'],12288)

    def test_effective_context_changes_only(self):
        self.assertEqual(self.m.a['metrics'].get('ctx_changes',0),0)
        for src in [2048,4096,8192]:
            p.context(src,12288)
        p.context(16384,16384)
        self.assertEqual(self.m.a['metrics']['ctx_changes'],1)

    def test_failed_answer_not_cached(self):
        with patch.object(w.urllib.request,'urlopen',return_value=io.BytesIO(b'{"done_reason":"length"}')):
            with self.assertRaises(w.OutputTruncated):
                w.call_ollama(question(2048))
        self.assertFalse(w._CALL_CACHE)
        self.assertEqual(self.m.a['metrics']['llm_truncated'],1)
        w.call_ollama(question(2048))
        self.assertEqual(len(self.payloads),1)

    def test_retry_counts_context_once(self):
        with patch.object(w.urllib.request,'urlopen',side_effect=[
                urllib.error.URLError(ConnectionRefusedError('retry')),io.BytesIO(b'{"done":true,"model":"gemma4:12b","done_reason":"stop","response":"ok"}')]),patch.object(w.time,'sleep'):
            w.call_ollama(question(2048))
        metrics=self.m.a['metrics']
        self.assertEqual([metrics[k] for k in ('http','retries','ctx_raised','llm_errors','llm_stops')],[2,1,1,1,1])

    def test_review_light_single_phase_and_step_count(self):
        rows=[dict(id=1,source='Hello',sv='Hej',start=0,end=1)]
        def audit(rows, *, audit, **kwargs):
            audit.append(dict(flags=[dict(id=1,category='grammar')]))
        def repair(job, rows, flags, *, record, **kwargs):
            record(dict(stage='phrase'))
            record(dict(stage='repair_comparison'))
            return [dict(rows[0],sv='Hej!')]
        with tempfile.TemporaryDirectory() as tmp, patch.object(w,'QUALITY_REPORTS',Path(tmp)), \
                patch.object(w,'assess_translation_quality',side_effect=audit), \
                patch.object(w,'checked_translation_repair',side_effect=repair), \
                patch.object(w,'translation_review_mode',return_value='once'):
            w.review_and_save_translation({'id':1},rows)
            report=json.loads((Path(tmp)/'job-1.json').read_text())
        self.assertEqual(self.m.a['metrics']['repairs'],len(report['repair_steps']))
        self.assertEqual(len([e for e in self.m.a['events'] if e['kind']=='review']),1)

    def test_reader_reuse_switch_and_release_before_qwen(self):
        session = w.SequentialASRModels(None)
        with patch.object(w, 'WhisperModel') as factory, patch.object(w, 'qwen_unload') as unload:
            p.change('pauses')
            for _ in range(2):
                session.create_whisper('nb-whisper', device='cpu', reuse=True)
            factory.assert_called_once()
            self.assertEqual(self.m.a['metrics']['reuses'], 1)
            session.create_whisper('large-v3', device='cpu', reuse=True)
            session.qwen(lambda: self.assertIsNone(session.active))
            session.close()
            unload.assert_called_once()
        metrics = self.m.a['metrics']
        self.assertEqual(metrics['whisper_switches'], 1)
        self.assertEqual(metrics['unloads'], 2)
        self.assertIn('nb_whisper_pauses_load_ms', metrics)
        self.assertIn('NB-Whisper', view._dynamic_label('nb_whisper_pauses_load_ms', 'sv'))
        self.assertEqual([(e['phase'], e['kind']) for e in self.m.a['events'] if e['kind'].startswith('release_')],
                         [('pauses', 'release_switch'), ('pauses', 'release_qwen')])
        view.validate(self.m.data)

    def test_parallel_requests_keep_logical_context_and_phase(self):
        import threading
        barrier = threading.Barrier(3)
        seen = []
        def run(size):
            def task():
                barrier.wait(timeout=5)
                return w.call_ollama(question(size))
            return task
        def send(q):
            seen.append((w.MODEL_JOB.requested_ctx, q['options']['num_ctx'], w.MODEL_JOB.phase))
            return {'done_reason': 'stop'}
        with patch.object(w, 'MODEL_JOB', threading.local()), patch.object(w, 'send_ollama', side_effect=send):
            vars(w.MODEL_JOB).update(vars(self.job))
            sizes = (2048, 4096, 8192)
            w.run_parallel([run(size) for size in sizes], 3)
            self.assertEqual(sorted(seen), [(n, 12288, 'final_review') for n in sizes])
            self.assertIsNone(getattr(w.MODEL_JOB, 'requested_ctx', None))

    def test_slow_engine_still_releases_once(self):
        w.call_ollama(question(4096))
        self.job.engine_slow = True
        self.assertTrue(w.block_release_due())
        w.release_language_model_before_asr()
        self.assertFalse(w.block_release_due())
        self.assertEqual(self.m.a['metrics']['slow_releases'], 1)
        self.assertEqual(self.m.a['metrics']['llm_releases'], 1)
        self.assertEqual(self.job.phase, 'final_review')
        view.validate(self.m.data)
