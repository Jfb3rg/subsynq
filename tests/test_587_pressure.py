"""Only synthetic sources, clocks, disposable local storage and controlled responses."""
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace

import cpu_performance as performance
import pressure_monitor as pm
import pressure_policy as policy
import job_performance as view
import test_585_session as fixtures


def profile(**kw):
    args = dict(step={'engine':20}, cold={'engine':60}, reclaim={'engine':65},
                reserve={'engine':10}, psi_us=1000, exclusive=lambda *_: True, beneficial=True)
    return policy.Profile(**{**args, **kw})


def history(start=1000, current=90):
    return [dict(current=current, limit=100, sampled=start + i*1000, file=0, generation=1, max=i)
            for i in range(3)]


def monitor(device='cpu'):
    m = SimpleNamespace(a={'phase':'translate','device':device,'memory':{'available':0}},
                        start=0, stop=threading.Event(), lock=threading.RLock())
    return pm.Monitor(m)


def frame():
    return dict(model='arbitrary',phase='translate',http=True,route='llm',op=None,default=None)


class Evidence(unittest.TestCase):
    def test_strict_file_and_symlinks(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'state'
            valid = dict(version=1, at_ms=20, generation=2, seq=1, current=0)
            f.write_text(json.dumps(valid))
            self.assertEqual(pm.engine_file(f),valid)
            link = f.with_suffix('.link')
            link.symlink_to(f)
            with self.assertRaises(OSError):
                pm.engine_file(link)
            for bad in [dict(current=True),dict(current=-1),dict(other=10),dict(generation=0),
                        dict(version=2),dict(current=2**63)]:
                with self.assertRaises(ValueError):
                    pm.decode(json.dumps({**valid, **bad}))
            for bad in [b'{"version":1,"version":1,"age_ms":0}',b'x'*4097,b'[]',
                        b'{"version":1,"age_ms":0,"available":3,"total":1}']:
                with self.assertRaises(ValueError):
                    pm.decode(bad,True)

    def test_no_insecure_gateway(self):
        for url,ctx in [('http://test',object()),('https://test',None)]:
            with self.assertRaises(ValueError):
                pm.gateway(url,ctx)

    def test_source_age_restart_and_zero(self):
        m = monitor()
        with patch.object(pm,'clock',return_value=4000):
            for seq,n in [(1,5),(2,7),(3,0),(4,1)]:
                m.accept(dict(seq=seq, generation=1, at_ms=4000, current=0, oom=n),4000,m.context())
            self.assertEqual(m.metrics['p_delta_oom'],3)
            self.assertEqual(m.metrics['p_resets'],1)
            self.assertEqual(m.metrics['p_engine_bytes'],0)
            m.accept(dict(seq=5, generation=1, at_ms=20, current=999),4000,m.context())
            self.assertFalse(m.history)
            self.assertEqual(m.metrics['p_engine_bytes'],0)

    def test_remote_never_borrows_local(self):
        m = monitor('cloud_gpu')
        with patch.object(pm,'clock',return_value=4000):
            m.tick(4000,{'available':25})
            m.accept(dict(age_ms=10, current=18, available=55, vram_free=23, vram_total=100),3900,m.context())
            self.assertEqual(m.history[-1]['available'],55)
            self.assertEqual(m.metrics['p_gpu_bytes'],23)
            self.assertEqual(m.metrics['p_age_ms'],110)
            m.accept(dict(age_ms=2999, current=99),3900,m.context())
            self.assertFalse(m.history)
            self.assertEqual(m.metrics['p_engine_bytes'],18)

    def test_equal_gap_distinct_phases_and_attempts(self):
        for phase in ('source','translate'):
            m = monitor()
            m.meter.a['phase'] = phase
            f = frame()
            f['phase'] = phase
            m.opened(f)
            m.sent(f)
            m.tick(1000,dict(available=0))
            m.tick(83162,dict(available=1000))
            m.closed(f,True)
            for i in range(110):
                m.opened(f)
                m.sent(f)
                m.closed(f,False)
            self.assertEqual(m.metrics['p_gap_ms'],82162)
            self.assertEqual(m.metrics['p_host_bytes'],0)
            self.assertEqual(m.metrics['p_host_seq'],1)
            self.assertEqual(m.metrics['p_first_err_seq'],1)
            self.assertEqual(pm.PHASES[m.metrics['p_gap_from']],phase)

    def test_live_meter_schema_and_budget(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'job-1.json'
            m = performance.Meter(p,'test',{'id':1},1,'0.8.587')
            with patch.object(performance,'_active',m):
                for i in range(1000):
                    m.add('ml_detail_' + str(i))
                with performance.service_call('llm'):
                    performance.service_attempt()
                    m.tick()
                with performance.service_call('llm'):
                    performance.cache_hit()
                performance.draft_value('draft_sv_first',8)
                for i in range(120):
                    m.event('op_text')
                m.tick(save=True)
            data = json.loads(p.read_bytes())
            view.validate(data)
            a = data['attempts'][0]
            self.assertEqual(len(a['events']),64)
            self.assertLessEqual(len(a['metrics']),512)
            self.assertEqual(a['metrics']['p_calls'],1)
            self.assertEqual(a['metrics']['draft_sv_first'],8)
            for lang, word in [('sv','Minnestryck'),('en','Memory pressure')]:
                self.assertIn(word,view.render(data,lang=lang))

    def test_trend_both_sides_of_legacy_threshold(self):
        for count in (465,1499,1500,1800):
            m = monitor()
            f = frame()
            m.opened(f)
            m.sent(f)
            for i in range(33):
                response = dict(done_reason='stop', model_digest='digest',engine_instance='new',
                                eval_count=8,prompt_eval_count=count,prompt_eval_cached_count=0,
                                prompt_eval_duration=count*(25000000 if i<=16 else 100000000))
                m.text({'model':'other'},response,1000,True)
            self.assertEqual(m.metrics['p_warning'],1)
            self.assertEqual(m.metrics['p_ratio'],250)
            response.pop('engine_instance')
            for i in range(33):
                m.text({},response,1000,True)
            self.assertEqual(m.metrics['p_warnings'],1)

    def test_no_single_outlier(self):
        trend=pm.Trend()
        for i in range(32):
            result=trend.observe('a',1,114000 if i==22 else 1000,None)
        self.assertEqual(result['warning'],0)
        self.assertFalse(trend.observe('different',1,100000,None))

    def test_off(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,SUBSYNQ_PRESSURE_MODE='off'):
            m = performance.Meter(Path(d)/'test','test',{'id':1},1,'0.8.587')
            self.assertIsNone(m.pressure)


class Decisions(unittest.TestCase):
    def test_default_no_profiles(self):
        self.assertEqual(policy.PROFILES,{})

    def test_missing_stale_spike_reset_and_low_cache(self):
        self.assertEqual(policy.decide(profile(),history(),3000),'release')
        for samples in [[],history()[:2],history()+history(),[dict(s,max=0) for s in history()],
                        [*history()[:2],dict(history()[-1],generation=2)]]:
            self.assertNotEqual(policy.decide(profile(),samples,3000),'release')
        self.assertEqual(policy.decide(profile(),history(),7000),'unknown')
        self.assertEqual(policy.decide(profile(),history(1000,30),3000),'ready')
        self.assertEqual(policy.decide(profile(),history(),3000,True),'insufficient')
        self.assertEqual(policy.decide(profile(reclaim={'engine':10}),history(),3000),'decline')

    def test_gpu_room_does_not_come_from_host(self):
        p = profile(step={'gpu':30},cold={'gpu':40},reserve={'gpu':10},reclaim={'gpu':50})
        samples = [dict(s,available=1000,vram_free=1,vram_total=100) for s in history()]
        self.assertEqual(policy.decide(p,samples,3000),'release')
        self.assertEqual(policy.decide(p,[dict(s,gpu_at=-1) for s in samples],3000),'unknown')

    def test_one_reservation_even_after_new_claim(self):
        case = fixtures.DraftTests()
        self.addCleanup(case.doCleanups)
        case.setUp()
        self.assertTrue(policy.reserve(case.path,case.job))
        case.claim(1)
        self.assertFalse(policy.reserve(case.path,case.job))

    def test_identical_checked_srt_after_ambiguous_delivery(self):
        from speech_timing import checked_layout, export_check
        from subtitle_layout import format_srt

        def run(saved):
            case = fixtures.DraftTests()
            self.addCleanup(case.doCleanups)
            case.setUp()
            try:
                if saved:
                    case.fail_at = saved + 1
                    with self.assertRaisesRegex(RuntimeError, 'Okänt sändningsläge'):
                        case.translate(fixtures.rows(630))
                    self.assertEqual(case.sender.call_count, saved + 1)
                    self.assertEqual(case.metrics['draft_sv_stored'], saved)
                    case.fail_at = None
                    case.claim(2)
                result = case.translate(fixtures.rows(630))
                self.assertEqual(case.sender.call_count, 630 - saved)
                self.assertEqual(case.metrics.get('draft_sv_hits', 0), saved)
                self.assertEqual([r['sv'] for r in result], ['Se på himlen.'] * 630)
                owners = []
                cues, limits = checked_layout(result, 'sv', 1260, ownership=owners, rescue=True)
                text = format_srt(cues)
                report = export_check(text, result, 'sv', owners, 1260, cues=cues, limits=limits)
                self.assertFalse(report['blocked'])
                self.assertTrue(text)
                return text
            finally:
                case.doCleanups()

        uninterrupted = run(0)
        for saved in (88, 229):
            with self.subTest(saved=saved):
                self.assertEqual(run(saved), uninterrupted)


class Control(unittest.TestCase):
    def setUp(self):
        self.case = fixtures.DraftTests()
        self.addCleanup(self.case.doCleanups)
        self.case.setUp()
        self.case.local.guard_local = True
        self.case.local.used = True
        self.case.local.active_model = self.case.model
        self.m = monitor()
        self.m.mode = 'apply'
        self.m.history.extend(history())
        self.session = SimpleNamespace(w=fixtures.w, pending=(self.case.model,self.case.engine,'key'), first_query=True,
            device='cpu',unsaved=False,stable=True,block=None, active=({},'','single'),previous_model=self.case.model,
            cloud=False,check=Mock(),profile=Mock(return_value=self.case.engine), job=self.case.job)
        self.request = dict(model=self.case.model)
        self.enterContext(patch.object(fixtures.w, 'LLM_PARALLEL', 1))
        self.now = 3000
        self.enterContext(patch.object(policy,'clock',side_effect=lambda:self.now))
        self.enterContext(patch.dict(policy.PROFILES, {policy.key(self.case.engine,'cpu',self.request):profile()}))
        self.real_unload=policy.unload
        self.release=self.enterContext(patch.object(policy,'unload',side_effect=self.after))

    def guard(self):
        policy.guard(self.session,self.m,self.request,self.case.model)

    def after(self,*args):
        self.m.history.extend(history(4000,10))
        self.session.check.side_effect = lambda *args: setattr(self,'now',6001)

    def test_only_one_action_and_confirmed_cold_capacity(self):
        self.guard()
        self.guard()
        self.release.assert_called_once()
        self.assertEqual(self.m.metrics['p_action'],2)
        self.assertFalse(self.m.blocked)
        self.assertTrue(self.m.next_load)

    def test_missed_receipt_stays_blocked(self):
        self.release.side_effect=TimeoutError()
        with self.assertRaises(TimeoutError):
            self.guard()
        with self.assertRaises(RuntimeError):
            self.guard()
        self.assertTrue(self.m.blocked)
        self.assertEqual(self.release.call_count,1)

    def test_recheck_on_loss_of_ownership(self):
        self.session.check.side_effect=[None,RuntimeError('lost')]
        with self.assertRaisesRegex(RuntimeError,'lost'):
            self.guard()
        self.release.assert_not_called()

    def test_shadow_then_unsaved_preserves_decision(self):
        self.m.mode='report'
        self.guard()
        self.session.unsaved=True
        self.guard()
        self.assertEqual(self.m.metrics['p_action'],1)
        self.assertEqual(self.m.metrics['p_proposals'],1)
        self.assertFalse(self.m.consumed)
        self.release.assert_not_called()

    def test_no_intervention_mid_row_or_provisional(self):
        for attr,name in [('first_query',False),('unsaved',True),('block',(1,2)),('pending',None)]:
            with patch.object(self.session,attr,name):
                self.guard()
        self.release.assert_not_called()

    def test_changed_model_is_a_new_load(self):
        self.session.previous_model='another'
        with self.assertRaisesRegex(RuntimeError,'marginal'):
            self.guard()
        self.release.assert_not_called()

    def test_file_backed_weights_and_non_independent_gpu_readings(self):
        samples = [dict(s,file=85) for s in history()]
        self.assertEqual(policy.decide(profile(),samples,self.now,True),'unknown')
        p=profile(step={'gpu':30},cold={'gpu':40},reserve={'gpu':10},reclaim={'gpu':50})
        samples=[dict(s,gpu_at=self.now,vram_free=1,vram_total=100) for s in samples]
        self.assertEqual(policy.decide(p,samples,self.now),'unknown')

    def test_delayed_cloud_release_only_unloads_target(self):
        self.session.cloud=True
        replies=[dict(model='real',done=True,done_reason='unload'),dict(models=[{}]),dict(models=[])]
        with patch.object(policy.local_engine_guard,'request',side_effect=replies) as ask:
            with patch.object(policy.time,'sleep'):
                self.real_unload(self.session,'alias','real',policy.time.monotonic()+2)
        self.assertEqual(ask.call_count,3)
        self.assertEqual(json.loads(ask.call_args_list[0].args[0].data),dict(model='real',keep_alive=0))

    def test_base_call_uses_previous_model_for_first_load(self):
        c = self.case
        c.local.active_model='previous'
        with patch.object(performance,'pressure',return_value=self.m), \
             patch.object(policy,'key',return_value=next(iter(policy.PROFILES))), \
             patch.object(policy.local_engine_guard,'release',return_value={'done_reason':'unload','done':True}):
            with self.assertRaisesRegex(RuntimeError,'marginal'):
                c.translate(fixtures.rows(2))
        self.release.assert_not_called()
        self.assertEqual(c.sender.call_count,0)

    def test_base_release_only_after_durable_first_answer(self):
        c = self.case
        seen=[]
        def acknowledge(session, *args):
            seen.append((session.saved, c.sender.call_count, session.first_query))
            self.m.history.extend(history(4000,10))
            self.now=6001
        self.release.side_effect=acknowledge
        # The release is acknowledged just before the new samples arrive.
        def timeline():
            if seen and not getattr(self,'receipt',False):
                self.receipt=True
                return 3000
            return self.now
        with patch.object(performance,'pressure',return_value=self.m), \
             patch.object(policy,'key',return_value=next(iter(policy.PROFILES))), \
             patch.object(policy,'clock',side_effect=timeline):
            result=c.translate(fixtures.rows(3))
        self.assertEqual(len(result),3)
        self.assertEqual(seen,[(1,1,True)])
        self.assertEqual(c.sender.call_count,3)
        self.assertEqual(c.metrics['draft_sv_stored'],3)
        self.assertEqual(self.m.metrics['p_action'],2)
