import os
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import worker as w
import cpu_performance as p
import job_performance as view


class PerformanceTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.m = p.Meter(Path(root.name)/'job-1.json', 'test', {'id':1}, 1, '0.8.544', 'cloud_gpu')
        self.enterContext(patch.object(p, '_active', self.m))

    def test_devices(self):
        with patch.object(p,'begin') as start, patch.object(w.cpu_recovery, 'start', return_value=2) as guard:
            for preference, gpu, native, expected in [('auto',True,True,'cuda'), ('auto',True,False,'amd'),
                    ('cloud-example',False,False,'cloud_gpu'),('cloud-cpu-test',False,False,'cloud_cpu'),
                    ('auto',False,False,'cpu')]:
                with patch.object(w,'NATIVE_CUDA_ENABLED',native):
                    w.start_measurement({'id':1}, preference, gpu)
                    self.assertEqual(start.call_args.args[-1], expected)
                    self.assertEqual(start.call_args.args[3], 2 if expected=='cpu' else 1)
            guard.assert_called_once_with(w.DATABASE, 1)

    def test_service_metrics_are_bounded(self):
        info = dict(schema='subsynq.service_perf/1',service='qwen-asr',device='cuda',
                    route='/transcribe',instance='private',process_start=True,
                    loads=dict(asr=True),ms=dict(service=1000,decode=500,evil=42),
                    memory=dict(cgroup_before=dict(anon_bytes=500),cgroup_after=dict(anon_bytes=400)))
        p.service_result(None)
        p.service_result(dict(info,schema=2))
        p.service_result(info)
        p.service_result(dict(info,ms={'service':float('inf')}))
        m = self.m.a['metrics']
        self.assertEqual(m['svc_qwen_anon_bytes'],500)
        self.assertEqual(m['svc_qwen_starts'],2)
        self.assertEqual(m['svc_qwen_service_ms'],1000)
        self.assertNotIn('private',json.dumps(self.m.data))
        self.assertNotIn('evil',json.dumps(self.m.data))
        view.validate(self.m.data)
        self.assertIn('500 B', view.render(self.m.data,lang='sv'))

    def test_service_stage(self):
        with p.service_window('parakeet',{'start':0,'end':1.5}):
            with p.service_stage():
                pass
        with p.service_stage():
            pass
        m = self.m.a['metrics']
        self.assertEqual(m['parakeet_audio_ms'],1500)
        self.assertEqual(m['qwen'],2)
        self.assertEqual(len(self.m.a['events']),2)
        self.assertEqual(self.m.a['phase'],'setup')

    def test_missing_coverage(self):
        import doubtful_report
        with patch.object(w, 'STANDARD_PIPELINE',True), patch.object(w.word_check,'READABLE',True):
            job = {}
            w.reading_coverage(job,{}, {},'sv')
            report = dict(quality_checks=w.display_checks(job))
            self.assertIn('Talintervall saknas',doubtful_report.quality_section(report,'sv'))
            w.reading_coverage(job,{'spans':[(1,2)]}, {},'sv')
            self.assertEqual(w.display_checks(job)[0]['reason'],'missing_duration')
            w.reading_coverage(job,{'spans':[(1,2)],'duration':4},{},'sv')
            self.assertEqual(w.display_checks(job),[])

    def test_all_specialists(self):
        from language_readers import READERS, SPANISH_MEXICAN
        for reader in (*READERS.values(), SPANISH_MEXICAN):
            label = p.label(reader['name'])
            self.assertIn(label, view.MODELS)
            self.assertNotEqual(label, 'other')
            self.assertEqual(p.label(reader.get('local_path',reader['name'])), label)
        self.assertEqual(p.label('/private/unknown'), 'other')

    def test_speed_integration(self):
        from types import SimpleNamespace
        import time
        import inference_speed
        req = {'model':'gemma4:12b','options':{'num_ctx':8192}}
        tracker = inference_speed.SpeedTracker(environ={inference_speed.FLAG:'report'})
        state = SimpleNamespace(job_id=1,device='cpu',speed_tracker=tracker,attempt=1)
        with patch.object(w,'MODEL_JOB',state), patch('builtins.print') as output:
            for seconds in (10, 50):
                w.log_model_timing('model_start',req,time.monotonic())
                w.log_model_timing('model_complete',req,time.monotonic(),
                                   result={'prompt_eval_count':3000,'prompt_eval_duration':seconds*10**9})
            self.assertTrue(state.engine_slow)
            record = json.loads(output.call_args.args[0])
            self.assertEqual(record['speed_check']['outcome'],'unknown_cache')
            self.assertFalse(record['speed_check']['applies'])
            self.assertEqual(self.m.a['metrics']['speed_unknown_cache'],2)

    def test_deferred_start(self):
        with patch.multiple(w,STANDARD_PIPELINE=True,LANGUAGE_READERS=True,NATIVE_CUDA_ENABLED=False), \
                patch.dict(os.environ,SUBSYNQ_DEFER_PRIMARY='1'):
            self.assertTrue(w.defer_primary_model(False))
            self.assertFalse(w.defer_primary_model(True))
            with patch.object(w,'NATIVE_CUDA_ENABLED',True):
                self.assertTrue(w.defer_primary_model(True))
            with patch.object(w,'LANGUAGE_READERS',False):
                self.assertFalse(w.defer_primary_model(False))
            with patch.object(w,'duration',return_value=12), patch.object(w,'transcribe_language_regions',return_value=[]) as read:
                with patch.object(w,'WhisperModel') as load:
                    self.assertEqual(w.transcribe({'id':1},'clip',None,'cpu'),[])
                    self.assertIsNone(read.call_args.args[2])
                    load.assert_not_called()

    def test_parallel(self):
        p.request_time(3,5)
        p.request_time(1,4)
        p.request_time(3,4)
        self.assertEqual(self.m.a['metrics']['http_active_ms'],4000)
        self.assertEqual(self.m.a['metrics']['http_ms'],6000)

    def test_intervals_and_live_view(self):
        for a,b,track in [(4,6,0),(0,2,0),(1,5,0),(1,5,0),(1,5,1)]:
            p.window(dict(start=a,end=b,reader={'id':'private'}),track)
        metrics=self.m.a['metrics']
        self.assertEqual((metrics['unique_audio_ms'],metrics['audio_ms']), (10000,16000))
        self.assertEqual(metrics['repeated'],1)
        p.change('review')
        p.review([{'id':1},{'id':2}])
        p.ollama({'prompt_eval_duration':250000000,'prompt_eval_count':100,'response':'private'})
        self.assertEqual(metrics['llm_review_prompt_ms'],250)
        view.validate(self.m.data)
        self.assertNotIn('private',json.dumps(self.m.data))
        with patch.object(view,'load',return_value=self.m.data):
            for lang in ('sv','en'):
                self.assertIn('2',view.live(None,{'status':'verifying'},'test',lang))
            self.m.a['outcome']='completed'
            self.assertFalse(view.live(None,{'status':'verifying'},'test','sv'))

    def test_ratios(self):
        with p.stage('decode','nb-whisper',audio={'start':0,'end':2}):
            pass
        m=self.m.a['metrics']
        self.assertEqual(m['nb_whisper_audio_ms'],2000)
        m.update(nb_whisper_window_ms=4000,nb_whisper_load_ms=1000)
        self.assertIn('2.50',view.ratios(m,'en'))
        self.assertFalse(view.ratios(dict(m,nb_whisper_audio_ms=0),'en'))
        view.render(self.m.data,lang='sv')

    def test_compact_is_lossless(self):
        packet={'rows':[{'id':3,'source':'blitt lærer, å:  b'}],'surrounding_context':[{'id':4}]}
        with patch.object(w,'STANDARD_PIPELINE',True), patch.dict(os.environ,SUBSYNQ_COMPACT_REVIEW='1'):
            compact=w.review_packet(packet)
            self.assertEqual(json.loads(compact),packet)
            self.assertLess(len(compact),len(json.dumps(packet,ensure_ascii=False)))
