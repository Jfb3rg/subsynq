import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import json
import cloud_runtime
import cpu_performance
import worker
from residual_speech import memory_ready
from subtitle_layout import protected_cut, validate_cues
from test_language_unit_cache_a07 import ANSWERS, CONDITIONS, SHORT
from language_unit_cache import LanguageUnitCache


class Resources(unittest.TestCase):
    def test_invalid_root_and_conflicting_saves(self):
        with tempfile.TemporaryDirectory() as d:
            def cache():
                return LanguageUnitCache(d,'abc','cpu',conditions=CONDITIONS)
            path = cache().path
            for value in [None, [], 'x', 1, dict(partitions=[])]:
                path.write_text(json.dumps(value))
                a,b = cache(),cache()
                self.assertIsNone(a.get(SHORT[0],'evidence'))
                for n, writer in enumerate([a,b]):
                    writer.put(SHORT[n],'evidence',ANSWERS[n])
                    writer.save()
                for n in (0,1):
                    self.assertEqual(cache().get(SHORT[n],'evidence'),ANSWERS[n])
            with patch('os.replace',side_effect=OSError):
                a.put(SHORT[0],'evidence',ANSWERS[1])
                a.save()
            self.assertEqual(cache().get(SHORT[0],'evidence'),ANSWERS[0])

    def test_event_details_bounded_totals_exact(self):
        with tempfile.TemporaryDirectory() as d:
            m = cpu_performance.Meter(Path(d)/'meter','test',{'id':9},1,'test')
            for n in range(103):
                m.event('load','reader',n,parent='asr')
            self.assertEqual(len(m.a['events']),64)
            self.assertEqual(m.a['metrics']['events_asr_count'],103)
            self.assertEqual(m.a['metrics']['events_asr_ms'],sum(range(103)))
            self.assertEqual(m.a['metrics']['events_dropped'],39)

    def test_remote_memory_never_substitutes_local(self):
        remote = worker.RemoteCloudWhisperModel('https://invalid','test')
        models = SimpleNamespace(remote=remote)
        G = 2**30
        group = dict(current_bytes=G, limit_bytes=8*G, available_bytes=4*G,
                     anon_bytes=G,file_bytes=0,inactive_file_bytes=0,oom=0,oom_kill=0)
        gpu = dict(device_free_bytes=2*G,device_total_bytes=4*G)
        with patch.object(cloud_runtime,'request',return_value=dict(memory=dict(cuda=gpu,cgroup_after=group))) as req, \
             patch('reader_reuse.budget_ok',side_effect=AssertionError):
            self.assertFalse(memory_ready('cloud-vast',models))
            req.assert_not_called()
            remote.runtime_state.update(installed=True,last_clip={'measured':-10,'memory':{}})
            self.assertTrue(memory_ready('cloud-vast',models))
            self.assertEqual(req.call_args.args[1],'/full/memory')
            gpu['device_free_bytes']=0
            self.assertFalse(memory_ready('cloud-vast',models))
            req.side_effect=cloud_runtime.CloudRequestError('offline')
            self.assertFalse(memory_ready('cloud-vast',models))

    def test_boundaries(self):
        words='Betala 50 000 kr nu'.split()
        self.assertEqual([protected_cut(words,i) for i in range(1,5)], [False,True,True,False])
        validate_cues([(0,.001,'A'),(.001,.002,'B')],2)
        for start in [0,.0001,.002]:
            with self.assertRaises(ValueError):
                validate_cues([(0,.001,'A'),(start,.002,'B')],2)

    def test_saturated_counters_keep_every_phase_and_bound_unknown_labels(self):
        with tempfile.TemporaryDirectory() as d:
            m = cpu_performance.Meter(Path(d)/'meter','test',{'id':9},1,'test')
            for n in range(550):
                m.add('trial_metric_' + str(n))
            for phase in cpu_performance.PHASE_CODES:
                m.event('load','reader',3,parent=phase)
            for n in range(70):
                m.event('decode','reader',1,parent='unknown'+str(n))
            counters = m.a['metrics']
            self.assertLessEqual(len(counters),512)
            for phase in cpu_performance.PHASE_CODES:
                self.assertEqual(counters[f'events_{phase}_ms'],73 if phase == 'other' else 3)
            self.assertEqual(counters['events_dropped'],70+len(cpu_performance.PHASE_CODES)-64)

    def test_cold_warm_then_different_engine_do_not_share_token_savings(self):
        p = cpu_performance
        with tempfile.TemporaryDirectory() as d:
            meter = p.Meter(Path(d)/'meter','test',{'id':9},1,'test')
            job = SimpleNamespace(job_id=9,attempt=1,device='cpu',context_profile_verified=True)
            req = dict(model='gemma',system='same',options=dict(num_ctx=1024))
            with patch.object(p,'_active',meter),patch.object(p,'current_role',return_value='review'):
                for engine,loaded,cached in [('a',True,0),('a',False,70),('b',False,70)]:
                    result = dict(done_reason='stop',prompt_eval_count=120,prompt_eval_cached_count=cached,
                                  prompt_eval_duration=100000000,eval_count=9,load_duration=1000000,
                                  model_digest='same',engine_instance=engine,weights_loaded=loaded)
                    p.ollama(result,'gemma')
                    p.text_request(job,'model_complete',req,result)
            totals = meter.a['metrics']
            self.assertEqual(totals['text_review_computed'],220)
            self.assertEqual(totals['text_review_output_tokens'],27)
            self.assertEqual(totals['text_cached_tokens'],70)
            self.assertEqual((totals['ml_gemma_starts'],totals['ml_gemma_reused']),(1,2))
