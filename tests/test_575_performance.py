from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import tempfile
import json

import test_574_pairs
import specialist_translation as st
import cpu_performance as p
import job_performance as view
import worker as w


class Pairs(test_574_pairs.fx.Base):
    def test_truncated_translation_never_counts_as_complete(self):
        for flags in ({'done':False},{'truncated':True},{'prompt_truncated':True}):
            self.assertIsNone(st.complete_answer(dict(response='Ja',done_reason='stop',**flags),'Yes'))

    def test_reload_belongs_to_the_released_model(self):
        state = SimpleNamespace(job_id=4,last_slow_release=('second',1.))
        with patch.object(w,'MODEL_JOB',state),patch.object(p,'add') as add:
            for name in ('first','second'):
                w.log_model_timing('model_complete',{'model':name},3.,result={'done_reason':'stop','load_duration':9000000})
            add.assert_any_call('speed_next_call_ms',2000)
            add.assert_any_call('speed_next_load_ms',9)
            self.assertIsNone(state.last_slow_release)

    make = test_574_pairs.Comparison.make

    def test_quality_version_cannot_approve_speed(self):
        pair = self.make('baseline','574/575')
        self.assertEqual(pair.check('baseline')['reasons'], ['diagnostic'])

    def test_only_matched_defer(self):
        pair = self.make('defer','575/575')
        self.assertTrue(pair.check('defer')['passed'])
        pair.edit(0,'B','trial.json',lambda d:d.update(starts=3))
        self.assertIn('starts', pair.check('defer')['reasons'])

    def test_changed_question_always_diagnostic(self):
        pair = self.make('baseline','575/575')
        for i in range(3):
            pair.edit(i,'B','trial.json',lambda d:d['settings'].update(SUBSYNQ_TEXT_PREFIX='passage'))
        self.assertEqual(pair.check('passage')['reasons'], ['diagnostic'])


class Passage(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(id=i,source=s,start=i,end=i+1) for i,s in enumerate(['What is it?', 'A boat.', 'Fine.'])]
        self.pos={i:i for i in range(3)}
        self.lang={i:'en' for i in range(3)}

    def make(self, index, fixed=True, rejected=()):
        return st.context_request('translategemma:12b',self.rows[index],'en','sv',self.rows,
                                  self.pos,self.lang,fixed=fixed,rejected=rejected)

    def test_context_including_retry_reserves_answer(self):
        request,meta = self.make(1,rejected=['Skeppet'])
        self.assertEqual(meta['ids'],[0,1,2])
        self.assertEqual(meta['mode'],'fixed_passage')
        self.assertLess(request['prompt'].index('Fine.'),request['prompt'].index('Skeppet'))
        self.assertFalse(request['truncate'])
        self.assertLessEqual(len(request['prompt'].encode())+65+request['options']['num_predict'],
                             request['options']['num_ctx'])
        self.assertEqual(self.make(2)[1]['context_sha256'],meta['context_sha256'])
        self.rows[0]['source']='Changed.'
        self.assertNotEqual(self.make(2)[1]['context_sha256'],meta['context_sha256'])

    def test_fallback_and_switch(self):
        self.rows[2]['source']='A'*1900
        self.assertEqual(self.make(1),self.make(1,False))
        self.lang[2]='fr'
        self.assertEqual(self.make(1)[1]['ids'],[0,1])
        self.rows[0]['speaker']=self.rows[1]['speaker']=0
        self.rows[0]['source']='Well'
        self.rows[1]['source']='then.'
        self.assertEqual(self.make(1)[1]['fragment'],'before')

    def test_role_boundary_and_missing_engine(self):
        with tempfile.TemporaryDirectory() as d:
            meter=p.Meter(Path(d)/'perf','test',{'id':1},1,'0.8.575','cpu')
            job=SimpleNamespace(job_id=1,attempt=1,device='cpu',context_profile_verified=True)
            data=dict(done_reason='stop',prompt_eval_count=120,prompt_eval_cached_count=20,prompt_eval_duration=100000000,
                      load_duration=1000000,eval_duration=2000000,weights_loaded=False,engine_instance='a',model_digest='123')
            with patch.object(p,'_active',meter):
                for role,index,ident in [('translate',0,'a'),('translate',1,'a'),('repair',1,None)]:
                    with p.text_role(role):
                        p.text_request(job,'model_complete',self.make(index)[0],dict(data,engine_instance=ident))
            m=meter.a['metrics']
            self.assertEqual((m['text_translate_load_ms'],m['text_translate_eval_ms'],m['text_translate_computed']),
                             (2,4,200))
            self.assertEqual((m['text_cached_tokens'],m['text_prefix_unknown']),(20,1))
            self.assertGreater(m['text_shared_bytes'],0)
            self.assertNotIn('text_repair_computed',m)
            self.assertNotIn('boat',json.dumps(meter.a))
            self.assertIn('beräknade token',view._models(meter.a,'sv'))

    def test_cache_scoped_to_attempt_role_and_surroundings(self):
        req=self.make(1)[0]
        with patch.object(w,'STANDARD_PIPELINE',True),patch.object(w.MODEL_JOB,'job_id',-575,create=True), \
             patch.object(w,'check_cancelled'),patch.object(w,'require_active_model'),patch.object(w,'_CALL_CACHE',{}), \
             patch.object(w,'send_ollama',return_value=dict(done=True,model=req['model'],done_reason='stop',response='Svar')) as send:
            for role,attempt,scope in [('translate',1,'a'),('translate',1,'a'),('translate',1,'b'),
                                       ('repair',1,'b'),('repair',2,'b')]:
                with patch.object(w.MODEL_JOB,'attempt',attempt,create=True), \
                     patch.object(w.MODEL_JOB,'translation_scope',scope,create=True),patch.object(p,'current_role',return_value=role):
                    w.call_ollama(req)
            self.assertEqual(send.call_count,4)
