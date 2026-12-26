import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

import test_574_pairs
import cpu_performance as p
import primary_handoff as hand
import specialist_translation as st
import worker as w

GiB = 1024**3
SETTINGS = dict(device='cpu', compute_type='int8', cpu_threads=hand.cpu_budget(6), download_root='/models', local_files_only=True)


class ReportVersion(unittest.TestCase):
    def test_worker_reports_match_web_version(self):
        import server
        self.assertEqual(w.VERSION, server.VERSION)


class Transfer(unittest.TestCase):
    def setUp(self):
        for setting in (patch.dict(os.environ, SUBSYNQ_DEFER_PRIMARY='handoff'),
                        patch.object(hand.language_unit_cache,'primary_revision',return_value='r1'),
                        patch.object(hand,'pressure',return_value=(0,0,0,0,0)),
                        patch.object(p,'memory',return_value=dict(current=3*GiB,anon=2*GiB,file=GiB,
                                                                 limit=8*GiB,available=4*GiB)),
                        patch.object(w,'require_active_model'),patch.object(w,'check_cancelled'),
                        patch.object(w,'MODEL_JOB', SimpleNamespace(job_id=32,attempt=2,device='cpu')),
                        patch.object(w,'STANDARD_PIPELINE',True)):
            setting.start()
            self.addCleanup(setting.stop)
        self.model = hand.setup(lambda: SimpleNamespace(model=Mock(device='cpu', compute_type='int8_float32')), 'cpu',32,2)

    def claim(self, **kw):
        args=dict(settings=(('large-v3',), SETTINGS),job_id=32,attempt=2,device='cpu',duration=40)
        return hand.claim(self.model, **{**args,**kw})

    def test_consumed_once(self):
        self.assertTrue(self.claim())
        self.assertFalse(self.claim())

    def test_worker_handoff_and_cleanup(self):
        models=w.SequentialASRModels(self.model)
        models.primary_window=(32,60)
        with patch.object(w,'WhisperModel') as factory:
            models.create_whisper('large-v3',**SETTINGS)
            factory.assert_not_called()
            models.close()
            self.model.model.unload_model.assert_called_once()

    def test_job_attempt_device_precision_length(self):
        for wrong in (dict(job_id=3),dict(attempt=1),dict(device='cloud-gpu'),dict(duration=0),
                      dict(duration=float('nan')),dict(settings=(('large-v3',),{**SETTINGS,'compute_type':'float16'}))):
            self.model=hand.setup(lambda:SimpleNamespace(model=Mock()),'cpu',32,2)
            self.assertFalse(self.claim(**wrong))
            self.assertFalse(self.claim())

    def test_pressure_never_authorises_transfer(self):
        hand.pressure.return_value=(0,1,0,0,0)
        self.assertFalse(self.claim())

    def test_real_precision_disagrees_with_request(self):
        self.model.model.compute_type = 'float32'
        self.assertFalse(self.claim())

    def test_changed_revision(self):
        hand.language_unit_cache.primary_revision.return_value='r2'
        self.assertFalse(self.claim())

    def test_insufficient_reserved_margin(self):
        p.memory.return_value['current']=7*GiB
        self.assertFalse(self.claim())

    def test_disabled_default(self):
        os.environ.pop('SUBSYNQ_DEFER_PRIMARY')
        self.assertFalse(self.claim())

    def test_missing_gpu_memory(self):
        self.model=hand.setup(lambda:SimpleNamespace(model=Mock(device='cuda', compute_type='float16')),'nvidia-cuda',32,2)
        with patch('parakeet_process.whisper_cuda_memory',return_value=None):
            self.assertFalse(self.claim(device='nvidia-cuda',
                settings=(('large-v3',),dict(SETTINGS,device='cuda',compute_type='float16'))))


class Text(unittest.TestCase):
    def test_prefix_preserves_independent_context_and_final_task(self):
        for model in ('gemma4:12b','translategemma:12b'):
            def request(context='A book.'):
                return st.build_request(model,'Read it.', 'en','sv',context=context)['prompt']
            with patch.dict(os.environ,SUBSYNQ_TEXT_PREFIX='0'):
                original=request()
                before=os.path.commonprefix([original,request('Two books.')])
            with patch.dict(os.environ,SUBSYNQ_TEXT_PREFIX='instructions'):
                variant=request()
                after=os.path.commonprefix([variant,request('Two books.')])
            self.assertGreater(len(after),len(before))
            self.assertNotEqual(original,variant)
            for part in ('Read it.', 'A book.'):
                self.assertEqual(variant.count(part),1)
            self.assertLess(variant.index('A book.'),variant.index('Read it.'))
            self.assertLessEqual(len(variant.encode())+512+64,2048)

    def test_role_counts_do_not_imply_cache_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            meter=p.Meter(Path(d)/'perf','test',{'id':1},1,'0.8.576','cpu')
            job=SimpleNamespace(job_id=1,attempt=1,device='cpu')
            with patch.object(p,'_active',meter),p.text_role('review'):
                p.text_request(job,'model_complete',{'model':'engine'},
                               dict(done_reason='stop',prompt_eval_count=40,eval_count=17))
            totals=meter.a['metrics']
            self.assertEqual((totals['text_review_input_tokens'],totals['text_review_output_tokens']),(40,17))
            self.assertNotIn('text_review_computed',totals)


class Pairs(test_574_pairs.fx.Base):
    make = test_574_pairs.Comparison.make

    def test_baseline_diagnostic(self):
        self.assertEqual(self.make('baseline','575/576').check('baseline')['reasons'],['diagnostic'])

    def test_deferred_start(self):
        self.assertTrue(self.make('defer','576/576').check('defer')['passed'])

    def test_missing_handoff(self):
        pair=self.make('baseline','576/576')
        for i in range(3):
            pair.edit(i,'B','trial.json',lambda d:d['settings'].update(SUBSYNQ_DEFER_PRIMARY='handoff'))
        self.assertIn('reuse',pair.check('handoff')['reasons'])
