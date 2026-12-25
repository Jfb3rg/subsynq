import contextlib
import urllib.error
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/name) for name in ('ai','app','tools')]
import cloud_cpu_service as cloud
import cloud_runtime
import cpu_performance as p
from language_readers import PARAKEET
import reader_reuse
import job_performance as view
import jobs
import load_policy as policy
import model_load_check as gate
import model_load_watch as watch
import worker as w

G = 1024**3


class Integration(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.m = p.Meter(self.root/'report.json','test',{'id':11},1,'0.8.559','cpu')
        self.stats = self.m.a['metrics']
        stack.enter_context(patch.object(p, '_active', self.m))
        stack.enter_context(patch.object(w, 'MODEL_JOB', SimpleNamespace(
            job_id=11, attempt=1, phase='final_review', device='cpu', speed_tracker=None)))

    def test_owner_eligibility_all_devices(self):
        for device in ('cpu','cuda','cloud_gpu','amd'):
            owner = policy.Owner(1,1,device,2,'a','int8',(1,2),'reader')
            for key, value in vars(owner).items():
                other = policy.Owner(**{**vars(owner),key: 'different'})
                self.assertEqual(policy.decide(owner,other,supported=True,budget=True),'release')
            self.assertEqual(policy.decide(owner,owner,supported=True,budget=True),'reuse')
            for why in (dict(budget=None), dict(budget=True,paused=True),dict(budget=True,failed=True)):
                self.assertEqual(policy.decide(owner,owner,supported=True,**why),'release')
            self.assertEqual(policy.decide(owner,owner,supported=False,budget=True),'ordinary')
        self.assertFalse(policy.margin(2*G,8*G,4*G,gpu=True,free=2*G))
        self.assertTrue(policy.margin(2*G,8*G,4*G,gpu=True,free=2*G,reserve=G))

    def test_file_cache_is_not_all_reclaimable(self):
        mem = dict(anon=3*G,current=8*G,file=5*G,limit=8*G,available=4*G)
        with patch.object(p,'memory',return_value=mem):
            self.assertFalse(reader_reuse.budget_ok())
            mem['inactive_file'] = 3*G
            self.assertTrue(reader_reuse.budget_ok())
            mem['inactive_file'] = 6*G
            self.assertFalse(reader_reuse.budget_ok())
            mem.update(inactive_file=2*G,available=1024)
            self.assertFalse(reader_reuse.budget_ok())

    def test_unknown_budget_drops_nb_even_after_a_clean_read(self):
        models = w.SequentialASRModels(None)
        plan = {}
        reader = reader_reuse.READER
        with patch.object(reader_reuse,'MODE',{'gap'}), patch.object(p,'memory',return_value={}), \
                patch.object(w,'WhisperModel',return_value=Mock()):
            with reader_reuse.window(models,'gap',dict(id=11),'cpu',plan):
                with reader_reuse.attempt(models,'gap',dict(id=11),dict(id=reader,name='NbAiLab/nb-whisper-large',kind='whisper',language='no')):
                    models.create_whisper('NbAiLab/nb-whisper-large',device='cpu',compute_type='int8')
                self.assertIsNone(models.active)
        self.assertEqual(self.stats['ml_nb_rejected'],1)
        self.assertEqual(self.stats['ml_nb_release_memory'],1)

    def test_resident_proof_needed_each_time(self):
        models = w.SequentialASRModels(None)
        models.qwen_pending = True
        data = dict(schema='subsynq.service_perf/1',service='qwen-asr',route='/specialist/parakeet-en-v2',
                    mode='resident',device='cpu',instance='secret',seq=2,models=[dict(owner='resident',model='parakeet_en_v2',uses=1,event='load')],
                    memory={'cgroup_after':{'current_bytes':3*G,'limit_bytes':11*G}})
        with patch.dict(os.environ,SUBSYNQ_REUSE_PARAKEET='1'), patch.object(w,'STANDARD_PIPELINE',True), \
                patch.object(p,'memory',return_value={'available':4*G}):
            def ok():
                return models.keep_for_next(dict(id=11),'cpu',PARAKEET,dict(PARAKEET))
            for invalid in [None, dict(data,mode='child'),dict(data,device='cuda'),dict(data,memory={})]:
                models.service_info = invalid
                self.assertFalse(ok())
            models.service_info = data
            self.assertTrue(ok())
            actual = dict(data,seq=3,process_start=False,models=[dict(data['models'][0],uses=2,event='reuse')])
            for bad in [dict(actual,seq=4),dict(actual,process_start=True),dict(actual,instance='other'),
                        dict(actual,models=data['models'])]:
                self.assertFalse(policy.received(models.offered,bad,11,models.attempt,PARAKEET,'cpu'))
            models.service_info = policy.proof(dict(actual,raw_log='private'))
            self.assertNotIn('private',json.dumps(models.service_info))
            models.confirm_specialist(dict(id=11), PARAKEET,'cpu')
            self.assertEqual(self.stats['parakeet_received'], 1)
            models.service_info = None
            self.assertFalse(ok())
            data['memory']['cgroup_after'].update(current_bytes=11*G, file_bytes=5*G, inactive_file_bytes=1*G)
            models.service_info = data
            self.assertFalse(ok())
            data['memory']['cgroup_after']['inactive_file_bytes'] = 2*G
            models.service_info = data
            self.assertTrue(ok())
            models.service_info = data
            w.MODEL_JOB.attempt = 2
            self.assertFalse(ok())
        self.assertNotIn('secret',json.dumps(self.m.data))

    def test_limits_and_release_boundaries(self):
        for i in range(650):
            self.m.add('ml_nb_x' + str(i))
            self.m.event('load','nb_whisper')
        p.milestone('raw_ms')
        p.milestone('srt_ms')
        p.context(4096,8192)
        p.cleanup('unknown')
        p.ollama(dict(done_reason='unload'), 'gemma4')
        self.assertEqual(self.stats['ml_gemma_release_end'],1)
        self.assertEqual(self.stats['events_dropped'],586)
        self.assertGreater(self.stats['metrics_dropped'],0)
        self.assertIn('srt_ms',self.stats)
        view.validate(self.m.data)
        self.assertLess(len(json.dumps(self.m.data)),p.LIMIT)

    def test_summary_before_eviction_and_before_reset(self):
        for i in range(80):
            with p.stage('load','large-v3','loads'):
                pass
        self.assertEqual(self.stats['ml_whisper_starts'],80)
        self.assertEqual(len(self.m.a['events']),64)
        self.assertEqual(policy.delta({'x':4,'y':2},{'x':2,'y':5}),{'y':3})
        self.assertIn('cpu_ms',policy.snapshot(self.root,self.root))

    def test_service_fields_never_expose_private_data(self):
        data = dict(schema='subsynq.service_perf/1',service='qwen-asr',device='cpu',route='/transcribe',
                    ms=dict(load=35,service=55),models=[
                        dict(model='qwen3_asr', event='load',load_ms=30,released='aligner_swap',
                             io={'major_faults':4}, memory={'anon_bytes':15}),
                        dict(model='qwen3_aligner',event='load',load_ms=5,released='process_exit'),
                        dict(model='secret',event='load',load_ms=8000)],
                    released=[dict(model='parakeet_en_v2',reason='other_reader',confirmed=True)])
        p.service_result(data)
        self.assertEqual(self.stats['ml_qwen_load_ms'],30)
        self.assertEqual(self.stats['ml_align_load_ms'],5)
        self.assertEqual(self.stats['ml_qwen_majflt'],4)
        self.assertEqual(self.stats['ml_parakeet_release_switch'],1)
        self.assertEqual(self.stats['svc_qwen_load_ms'],35)
        self.assertNotIn('secret',json.dumps(self.m.data))
        p.service_result(None,time.monotonic_ns())
        self.assertTrue(self.m.unknown_load)

    def test_first_remote_whisper_load_failure_is_an_operational_error(self):
        error = urllib.error.HTTPError('https://invalid.test',500,'failed',{},
                                       io.BytesIO(b'{"status":"error","error":"CUDA OOM"}'))
        with patch.object(cloud_runtime.urllib.request,'urlopen',side_effect=error):
            with self.assertRaisesRegex(cloud_runtime.CloudRequestError,'CUDA OOM'):
                cloud_runtime.request('https://invalid.test','/full/track',b'fake')

    def test_gpu_fails_closed(self):
        with patch.dict(os.environ,SUBSYNQ_DEFER_PRIMARY='1'),patch.object(cloud,'DEVICE','cuda'), \
                patch.object(cloud,'whisper_state',{}), patch.object(cloud,'configure_vad'), \
                patch.object(cloud,'activate_whisper') as activate, \
                patch('ctranslate2.get_supported_compute_types',return_value=set()) as types:
            cloud.load_whisper()
            self.assertEqual(cloud.whisper_state['status'],'error')
            types.return_value = {'float16'}
            cloud.load_whisper()
            self.assertEqual(cloud.whisper_state['status'],'ready')
            activate.assert_not_called()
        p.remote_load({'device':'cuda','weight_perf':{'loaded':True,'load_ms':20}}, 'large-v3')
        p.remote_load({'device':'cuda','weight_perf':{'loaded':False,'load_ms':0}}, 'large-v3')
        self.assertEqual((self.stats['ml_whisper_starts'], self.stats['ml_whisper_reused']),(1,1))
        self.assertFalse(self.m.serial)
        self.m.a['device']='amd'
        p.amd_load(dict(weight_perf=dict(whisper=[True,25],qwen=[True,30])))
        self.assertEqual(self.stats['ml_whisper_load_ms'],45)
        self.assertEqual(self.stats['ml_qwen_load_ms'],30)

    def test_real_worker_keeps_old_speed_rule_when_unverified(self):
        with contextlib.redirect_stdout(io.StringIO()) as logs, patch.dict(os.environ,SUBSYNQ_LLM_SPEED='report'):
            for count, seconds in [(4079,26.441),(2400,66.1)]:
                request = {'model':'gemma4:12b','options':{'num_ctx':8192},'prompt':'secret'}
                w.log_model_timing('model_start',request,time.monotonic())
                w.log_model_timing('model_complete',request,time.monotonic(),
                                   result=dict(prompt_eval_count=count,prompt_eval_duration=int(seconds*1e9)))
            self.assertTrue(w.block_release_due())
            self.assertFalse(w.block_release_due())
            p.ollama(dict(done_reason='unload'),'gemma4')
            p.cleanup('unknown')
            p.ollama(dict(done_reason='unload'),'gemma4')
        self.assertEqual(self.stats['ml_gemma_release_speed'],1)
        self.assertEqual(self.stats['ml_gemma_release_end'],1)
        self.assertNotIn('secret',logs.getvalue())
        self.assertIn('text_speed_block',logs.getvalue())

    def test_sqlite_closes_on_exception_and_early_return(self):
        import job_execution, job_history, cloud_session, server
        db = self.root/'job.db'
        original = sqlite3.connect
        calls = []
        def tracked(*a, **k):
            calls.append(original(*a,**k))
            return calls[-1]
        with patch.object(w,'DATABASE',db), patch.object(sqlite3,'connect',tracked):
            with self.assertRaises(sqlite3.OperationalError):
                w.check_cancelled(1)
            jobs.initialize_jobs(db)
            with contextlib.closing(original(db)) as conn:
                conn.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT)')
            for _ in range(12):
                self.assertIsNone(w.claim_job())
            self.assertEqual(job_execution.load(db), 'auto')
            self.assertEqual(cloud_session.load(db), {'state':'off'})
            job_history.hide(db,[91])
            self.assertEqual(job_history.hidden_ids(db), {91})
            with patch.object(server,'DATABASE',db):
                server.remember_opensubtitles_notice('saved')
                self.assertEqual(server.opensubtitles_notice(), 'saved')
        self.assertGreaterEqual(len(calls),21)
        for connection in calls:
            with self.assertRaises(sqlite3.ProgrammingError):
                connection.execute('select 1')

    def test_watch_tracks_cleanup_and_rejects_stale_markers_and_restarts(self):
        marker = self.root/'done'
        parent = Mock()
        parent.children.side_effect = [[parent], [], []]
        parent.memory_info.return_value.rss = 10
        parent.num_fds.return_value = 4
        sample = watch.observe({'worker':parent}, marker, 60, clock=iter([0,0,1,46]).__next__,
                               sleep=lambda _:marker.touch())
        self.assertTrue(sample['complete'])
        self.assertEqual(sample['observed_ms'],45_000)
        self.assertEqual(sample['owners']['worker']['final_children'],0)
        self.assertEqual(sample['owners']['worker']['peak_rss_sum_bytes'],20)
        with self.assertRaises(ValueError):
            watch.observe({'worker':parent},marker,60)
        marker.unlink()
        parent.is_running.return_value = False
        with self.assertRaises(RuntimeError):
            watch.observe({'worker':parent},marker,60)

    def test_matched_gate_does_not_accept_a_changed_subtitle(self):
        pairs = []
        for i in range(3):
            folder = self.root/str(i)
            folder.mkdir()
            pairs.append(folder)
            (folder/'order.txt').write_text('BA' if i%2 else 'AB')
            for group in ('A','B'):
                root = folder/group
                root.mkdir()
                meta = dict.fromkeys(gate.MATCH,'fixed')
                meta.update(device='cpu',cache='warm',track=0,automatic_quality=True,memory_ok=True,restarted=False,
                            active_after=False,observed_ms=45000)
                (root/'trial.json').write_text(json.dumps(meta))
                observed = dict(complete=True,observed_ms=45000,samples=47,min_available_bytes=G,
                                owners={'worker':dict(initial_children=0,final_children=0,final_rss_sum_bytes=G)})
                (root/'watch.json').write_text(json.dumps(observed))
                (root/'quality.json').write_text(json.dumps(dict.fromkeys(gate.QUALITY,['secret'])))
                (root/'output.srt').write_bytes(b'1\n00:00:00,000 --> 00:00:01,000\nTest\n')
                k = 10 if group == 'A' else 8
                a = dict(self.m.a,elapsed_ms=100*k,outcome='completed',cleanup='confirmed',
                         metrics=dict(raw_ms=40*k,srt_ms=90*k))
                data = dict(self.m.data,attempts=[a],version='0.8.558' if group=='A' else '0.8.559')
                (root/'report.json').write_text(json.dumps(data))
        self.assertTrue(gate.check('combined',pairs)['passed'])
        (root/'watch.json').write_text(json.dumps(dict(observed,complete=False)))
        with self.assertRaises(ValueError):
            gate.check('combined',pairs)
        (root/'watch.json').write_text(json.dumps(observed))
        a['elapsed_ms'] = 1100
        (root/'report.json').write_text(json.dumps(data))
        self.assertIn('elapsed',gate.check('combined',pairs)['reasons'])
        a['elapsed_ms'] = 800
        (root/'report.json').write_text(json.dumps(data))
        with (root/'output.srt').open('ab') as stream:
            stream.write(b'changed')
        outcome = gate.check('combined',pairs)
        self.assertFalse(outcome['passed'])
        self.assertNotIn('secret',json.dumps(outcome))
        with self.assertRaises(ValueError):
            gate.check('combined',pairs[:2])
