"""Model-independent pressure regressions. All clocks, services and devices are simulated."""
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

import cpu_performance as p
import pressure_monitor as pm
import pressure_policy as policy
import job_performance as view
import model_pause
import worker as w
from test_587_pressure import monitor, frame, history, profile


class Evidence(unittest.TestCase):
    def setUp(self):
        self.now = self.enterContext(patch.object(pm,'clock',return_value=7000))

    def test_only_confirmed_warm_audio_can_warn(self):
        for observation, expected in (({},False),({'observed':True,'unknown':True},False),
                                      ({'observed':True,'loads':1},False),
                                      ({'observed':True,'reuses':1},True)):
            m = monitor()
            for i in range(32):
                f = dict(frame(), route='/decode', op='asr', audio=[(0,16000)], loads=0)
                f.update(observation)
                m.opened(f)
                m.sent(f)
                self.now.return_value += 100 if i < 16 else 400
                m.closed(f,False)
            self.assertIs(bool(m.metrics.get('p_warning')),expected,observation)

    def test_maintenance_and_stop_never_replace_first_engine_failure(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        meter = p.Meter(Path(folder)/'a.json','test',{'id':1},1,'0.8.588')
        self.enterContext(patch.object(p,'_active',meter))
        self.enterContext(patch.object(w,'QWEN_ASR_URL','http://test.invalid'))
        with patch.object(w.urllib.request,'urlopen',side_effect=[
                TimeoutError(),io.BytesIO(b'{"status":"ready","model_loaded":false}')]):
            w.qwen_unload(attempts=2,retry_delay=0)
        m = meter.pressure.metrics
        self.assertEqual((m['p_maintenance'],m['p_maintenance_failed']),(2,1))
        self.assertNotIn('p_calls',m)
        for error in (w.JobCancelled('stop'), model_pause.ModelPaused('pause')):
            with self.assertRaises(type(error)), p.service_call('llm'):
                p.service_attempt()
                p.text_sample({'model':'x'},None,0,False,False)
                raise error
        self.assertNotIn('p_first_err_seq',m)
        with self.assertRaises(TimeoutError), p.service_call('llm'):
            p.service_attempt()
            p.text_sample({'model':'x'},None,0,False,False)
            raise TimeoutError()
        self.assertEqual(m['p_first_err_seq'],3)

    def test_failed_first_without_prior_stays_unknown(self):
        m = monitor('cloud_gpu')
        m.fault(1)
        self.now.return_value = 7200
        m.accept(dict(age_ms=0,current=5),7100,m.context())
        m.fault(2)
        self.assertNotIn('p_before_error_bytes',m.metrics)
        self.assertNotIn('p_error_age_ms',m.metrics)
        self.assertEqual(m.metrics['p_after_error_bytes'],5)

    def test_delayed_sample_is_never_an_after_reading(self):
        m = monitor()
        m.accept(dict(at_ms=6850,seq=1,generation=5,current=8),6950,m.context())
        m.fault(3)
        self.now.return_value = 7500
        m.accept(dict(at_ms=6900,seq=2,generation=5,current=10),7400,m.context())
        self.assertNotIn('p_after_error_bytes',m.metrics)
        m.fault(4)
        self.assertEqual((m.metrics['p_before_error_bytes'],m.metrics['p_error_age_ms']),(8,150))
        m.accept(dict(at_ms=7400,seq=3,generation=5,current=3),7450,m.context())
        self.assertEqual(m.metrics['p_after_error_bytes'],3)
        self.assertEqual(m.metrics['p_after_error_ms'],7400)

    def test_restart_and_gap_break_counter_and_after_evidence(self):
        m = monitor()
        for seq,g,stamp,n in ((1,1,6800,4),(2,1,100,6),(3,1,6900,15)):
            m.accept(dict(current=n,seq=seq,generation=g,at_ms=stamp,oom=n),6999,m.context())
        self.assertNotIn('p_delta_oom',m.metrics)
        m.fault(1)
        self.now.return_value = 7300
        m.accept(dict(current=3,seq=1,generation=2,at_ms=7200,oom=20),7299,m.context())
        self.assertNotIn('p_after_error_bytes',m.metrics)

    def test_different_remote_ages_and_overlapping_error(self):
        m = monitor('cloud_gpu')
        f = frame()
        m.opened(f)
        m.sent(f)
        self.now.return_value = 7100
        m.fault(1)
        self.now.return_value = 7300
        m.accept(dict(current=100,age_ms=2350,group_age_ms=10,vram_free=8,vram_total=10,
                      gpu_seq=1,available=6),7050,m.context())
        self.assertEqual((m.metrics['p_gpu_seq'],m.metrics['p_engine_seq'],m.metrics['p_remote_seq']),(0,1,1))
        self.assertNotIn('p_after_error_bytes',m.metrics)
        self.assertEqual(m.metrics['p_age_ms'],260)
        self.assertEqual(m.metrics['p_gpu_age_ms'],2600)

    def test_device_sample_cannot_move_to_new_request_or_job(self):
        m = monitor('gpu')
        f = frame()
        m.opened(f)
        m.sent(f)
        sample = dict(vram_free_bytes=1,vram_total_bytes=2)
        with patch.object(p,'pressure',return_value=m):
            observation = p.gpu_begin()
            m.closed(f,False)
            m.opened(f)
            m.sent(f)
            p.gpu_sample(sample,observation)
            self.assertEqual(m.metrics['p_gpu_seq'],0)
        other = monitor('gpu')
        with patch.object(p,'pressure',return_value=other):
            p.gpu_sample(sample,observation)
        self.assertIsNone(other.gpu)

    def test_native_health_through_three_independent_samples(self):
        m = monitor('gpu')
        card = {'device_free_bytes':80,'device_total_bytes':100}
        with patch.object(p,'pressure',return_value=m), patch.object(w,'NATIVE_CUDA_ENABLED',True), \
                patch.object(w,'gpu_health',return_value={'status':'ready'}),patch.object(w,'HARDWARE',Path('/not-present')), \
                patch('parakeet_process.whisper_cuda_memory',return_value=card):
            for i in range(5):
                self.now.return_value = 7000 + i*1000
                if i%2 == 0:
                    w.refresh_resource_usage(True)
                m.accept(dict(current=1,limit=9,seq=i,generation=5,at_ms=self.now.return_value),
                         self.now.return_value,m.context())
        gpu = profile(step={'gpu':30},cold={'gpu':40},reserve={'gpu':10},reclaim={'gpu':50})
        samples = policy.observations(m,gpu)
        self.assertEqual(policy.decide(gpu,samples,11000,True),'ready')
        self.assertEqual(policy.decide(gpu,tuple(m.history),11000,True),'unknown')
        m.local_gpu({},11000,m.context())
        self.assertFalse(m.card_history)
        self.assertEqual(m.metrics['p_gpu_missing'],1)

    def test_fresh_independent_host_clock(self):
        host = profile(step={'host':30},cold={'host':40},reserve={'host':10},reclaim={'host':50})
        samples = [dict(s,host_at=s['sampled']+500,available=80) for s in history()]
        self.assertEqual(policy.decide(host,samples,3500,True),'ready')
        self.assertEqual(policy.decide(host,samples,3000,True),'unknown')
        samples[0]['host_at'] = 2500
        self.assertEqual(policy.decide(host,samples,3500,True),'unknown')

    def test_same_prompt_size_with_different_cache_work(self):
        for change, expected in (('cache',False),('threads',False),('rate',True)):
            m = monitor()
            for i in range(33):
                f = frame()
                m.opened(f)
                m.sent(f)
                cached = 900 if change=='cache' and i<17 else 0
                cost = 1 if i<17 or change=='cache' else 4
                threads = 2 if change=='threads' and i<17 else 6
                ms = (1024-cached)*cost
                result = dict(done_reason='stop',model_digest='d',engine_instance='e',eval_count=8,
                              prompt_eval_count=1024,prompt_eval_cached_count=cached,prompt_eval_duration=ms*1000000)
                m.text({'model':'a','options':{'num_thread':threads}},result,ms+40,True)
                m.closed(f,False)
            self.assertIs(bool(m.metrics.get('p_warning')),expected,change)

    def test_budget_and_display_keep_one_coherent_window(self):
        m = monitor()
        m.record(dict(warning=0,provisional=1,ratio=1000),'text')
        m.record(dict(warning=2,baseline_ms=600,window_ms=1400),'audio')
        self.assertNotIn('p_provisional',m.metrics)
        self.assertNotIn('p_ratio',m.metrics)
        m.metrics.update({'p_dummy_'+str(i):i for i in range(75)})
        m.metrics.update(p_first_err_seq=8,p_error_age_ms=123,p_before_error_bytes=77,p_action=5)
        target = {'op_detail_'+str(i):i for i in range(512)}
        m.export(target)
        self.assertEqual(target['p_before_error_bytes'],77)
        self.assertEqual(target['p_action'],5)
        self.assertLessEqual(len(target),512)
        self.assertLessEqual(sum(k.startswith('p_') for k in target),64)
        for lang,label in (('sv','Taligenkänning'),('en','Speech recognition')):
            html = view._pressure(dict(metrics=target,device='cpu'),lang)
            for term in (label,'600 ms','1400 ms'):
                self.assertIn(term,html)


class Guard(unittest.TestCase):
    def test_no_sticky_authority_after_unknown_or_different_model(self):
        m = monitor()
        m.mode = 'apply'
        m.history.extend(history(current=20))
        wjob = SimpleNamespace(used=True,guard_local=True)
        a = dict(model='a')
        session = SimpleNamespace(w=SimpleNamespace(MODEL_JOB=wjob,LLM_PARALLEL=1),
            pending=('actual','identity','lookup'), previous_model='a', stable=True, active=(a,'','single'),
            block=None,device='cpu',cloud=False)
        key = policy.key('identity','cpu',a)
        with patch.dict(policy.PROFILES,{key:profile()}),patch.object(policy,'clock',return_value=3000):
            policy.guard(session,m,a,'actual')
            self.assertTrue(policy.owns_decision(m,session,'a'))
            self.assertFalse(policy.owns_decision(m,session,'b'))
            session.stable=False
            self.assertFalse(policy.owns_decision(m,session,'a'))
            policy.guard(session,m,a,'actual')
            self.assertFalse(m.managed)
            session.stable=True
            policy.guard(session,m,a,'actual')
            self.assertTrue(policy.owns_decision(m,session,'a'))
            m.history.clear()
            m.history.extend(history())
            m.consumed=True
            session.previous_model='other'
            with self.assertRaisesRegex(RuntimeError,'minnesmarginal'):
                policy.guard(session,m,a,'actual')
            self.assertEqual(m.metrics['p_action'],3)
