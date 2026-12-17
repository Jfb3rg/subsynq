import sys
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = ['/app','/ai',str(Path(__file__).parent)]
import inference_speed as speed
import swedish_grammar as sv
import pianissimo_reader as piano
import word_check as wc
import worker as w
from speech_timing import written_metrics, redivide_with_reasons
from doubtful_report import quality_section
from test_word545 import cue, words
from test_weak545 import gap_fake, run


class Grammar(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=4,start=1,end=2,source_language='no',source='Hun så det huset.',sv='Den husen är tomma.'),
                     dict(id=6,start=3,end=4,source_language='no',source='Han har et brev.',sv='Han har en brev.')]
        self.job = {'id':9}

    def test_definite_requires_source_and_matching_language(self):
        row = dict(self.rows[0],sv='Jag hörde att den husen står kvar.')
        self.assertEqual(sv.proposals([row]),{0:'Jag hörde att det huset står kvar.'})
        for change in (dict(source='Hun så husene.'),dict(source_language='en'),dict(source_unclear=True)):
            self.assertEqual(sv.proposals([{**row,**change}]),{})

    def test_swapped_comparison_and_protected_speech(self):
        responses = []
        def call(req):
            group = json.loads(req['prompt'])['rows']
            responses.append(group)
            return dict(done_reason='stop',response=json.dumps(dict(rows=[
                dict(id=r['id'],reason='Confirmed singular',evidence_sufficient=True,
                     a_acceptable=len(responses)==2,b_acceptable=len(responses)==1) for r in group])))
        self.job['spoken_swedish_ids'] = [4]
        with patch.object(w,'STANDARD_PIPELINE',True), patch.object(w,'SV_GUARD',True), patch.object(w,'call_ollama',call), patch.object(w,'check_cancelled'):
            w.guarded_swedish(self.job,self.rows,{})
        self.assertEqual(self.rows[1]['sv'],'Han har ett brev.')
        self.assertEqual(self.rows[0]['sv'],'Den husen är tomma.')
        self.assertEqual([x[0]['id'] for x in responses],[6,6])
        self.assertEqual(responses[0][0]['b'],responses[1][0]['a'])

    def test_no_interjection_rewrite(self):
        self.assertTrue(sv.preserve_short_reply('Hej där!', 'Hallå där!'))
        self.assertFalse(sv.preserve_short_reply('Hej där!', 'Hej där.'))

    def test_display_labels_and_missing_speaker(self):
        rows = [dict(id=i,sv='Och',start=float(i),end=i+.5) for i in range(2)]
        result,notes = redivide_with_reasons(rows,[],3.)
        self.assertEqual(result,rows)
        self.assertEqual(notes[0]['reason'],'speaker_unknown')
        job={'division_notes':[dict(id=0,start=0,end=.5,status='kept',reason='speaker_unknown')],
             '_written_cue_times':[(0,.5)]}
        checks = w.display_checks(job)
        for lang,label in [('sv','Talaren okänd'),('en','Unknown speaker')]:
            html = quality_section({'quality_checks':checks},lang)
            for s in ('SRT 1','id 0',label): self.assertIn(s,html)

    def test_rounding_read_from_file(self):
        counts,times = written_metrics('1\n00:00:00,000 --> 00:00:00,999\nEn text\n')
        self.assertEqual((counts['under_one_second'],counts['short'],counts['overlap']),(1,1,0))
        self.assertEqual(times,[(0,.999)])


class Acoustic(unittest.TestCase):
    def test_checked_language_switch_requires_two_timelines(self):
        row = cue('den stora bilen',lang='sv')
        text = 'den store bilen'
        evidence = (text,'no',words(text))
        other = dict(text=text,language='no')
        self.assertEqual(wc.guard_replacement(row,[row],evidence,other,'pianissimo','parakeet')[1],'language_change')
        row = cue('we sell fish',lang='sv')
        evidence = ('we smell fish','en',words('we smell fish'))
        rec=dict(witness='qwen3-asr',witness_family='qwen',status='unconfirmed',witness_window=[1.,2.])
        for aligned in (False,True):
            other = dict(text=evidence[0],language='en',detected='English',
                         items=words(evidence[0],0.,1.) if aligned else [])
            job={}
            with patch.object(wc,'read_witness',return_value=other),patch.object(wc,'MODE','apply'):
                wc.guarded(w,job,None,'cpu',[row],row,rec,'x',evidence)
            self.assertEqual(bool(job.get('_word_proposals')),aligned)

    def test_mild_clip_voice_reaches_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            fake = gap_fake(Path(folder),strict=(), observations=[dict(start=3.5,end=4.8,language='sv',language_probability=.97)])
            def mild(*args,**kwargs):
                args[4]['measured_voice']=[(3.55,4.7)]
                args[4]['no_vad']=True
                return fake.read(*args,**kwargs)
            fake.worker.read_language_region=mild
            self.assertEqual(run(fake)[0]['status'],'applied')

    def test_cpu_witness_refuses_remote_or_gpu(self):
        worker=SimpleNamespace(STANDARD_PIPELINE=True,cloud_base_url=lambda:'https://remote')
        with patch.dict('os.environ',{'SUBSYNQ_PIANO':'1'}), patch.object(piano.subprocess,'Popen') as popen:
            for device in ('cpu','nvidia-cuda','cloud-gpu'):
                self.assertEqual(piano.witness(worker,{},device,'clip')['reason'],'piano_device')
            popen.assert_not_called()

    def test_piano_retry_only_after_timeout(self):
        failure={'reason':'piano_timeout'}
        for results,count in (([failure,[{'text':'ok'}]],2),([failure,failure],2),([{'reason':'piano_memory'}],1)):
            with patch.object(piano,'_attempt',side_effect=results) as attempt:
                piano.witness(w,{},'cpu','clip')
                self.assertEqual(attempt.call_count,count)
        with patch.object(piano,'_attempt',side_effect=w.JobCancelled('cancelled')) as attempt:
            with self.assertRaises(w.JobCancelled):
                piano.witness(w,{},'cpu','clip')
            self.assertEqual(attempt.call_count,1)

    def test_piano_host_and_container_headroom(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'memory.max').write_text('max')
            host=root/'info'
            host.write_text('MemAvailable: 6000000 kB')
            self.assertTrue(piano.room(root,host))
            (root/'memory.max').write_text(str(8*2**30))
            (root/'memory.current').write_text(str(7*2**30))
            (root/'memory.stat').write_text('inactive_file 0')
            self.assertFalse(piano.room(root,host))
            (root/'memory.stat').write_text('inactive_file '+str(3*2**30))
            self.assertTrue(piano.room(root,host))
            host.write_text('MemAvailable: 1500000 kB')
            self.assertFalse(piano.room(root,host))


class Performance(unittest.TestCase):
    def test_batch_matrix_and_preservation(self):
        for target in (0,8192):
            for batch in ('512','1024'):
                req=dict(model='gemma4:12b',options=dict(num_ctx=4096,num_predict=512))
                args=dict(job_id=1,device='cpu',pipeline=True,cloud=False)
                result=speed.batch_trial(w.cpu_context_request(req,target=target,**args),value=batch,**args)
                self.assertEqual(result['options'],dict(num_ctx=target or 4096,num_predict=512,num_batch=int(batch)))
                self.assertEqual(req['options'],dict(num_ctx=4096,num_predict=512))
                for override in ({'cloud':True},{'device':'nvidia-cuda'},{'pipeline':False},{'job_id':None}):
                    self.assertIs(speed.batch_trial(req,value=batch,**{**args,**override}),req)

    def test_runtime_prompt_counters(self):
        msg=dict(prompt_eval_count=4122,prompt_eval_duration=27480000000)
        for value in (None,True,0.5,-1,4123):
            self.assertIsNone(speed.measured_prompt(dict(msg,prompt_eval_computed_count=value)))
        answer=dict(msg,prompt_eval_computed_count=934)
        self.assertAlmostEqual(speed.sample_from_ollama(answer,computed=speed.measured_prompt(answer)).tokens_per_second,33.99,places=1)

    def test_cold_start_cannot_set_warm_baseline(self):
        t=speed.SpeedTracker(exclude_cold=True,environ={speed.FLAG:'report'})
        req=dict(model='gemma4:12b',options=dict(num_ctx=4096,num_batch=512))
        t.engine_released(req['model'],confirmed=True)
        t.started(req)
        d=t.observe(req,dict(prompt_eval_count=2000,prompt_eval_duration=10**11),job_id=1)
        self.assertEqual(d.sample.basis,'cold')
        self.assertEqual(t.speeds,[])


class ReportContract(unittest.TestCase):
    def test_report_gaps_do_not_guard_visible_end(self):
        ctx=dict(duration=3.,spans=[{'start':0.,'end':.5}])
        rows=[dict(start=0.,end=.5,id=1,sv='Ja.')]
        plan={'weak_speech':{'mode':'report'},'gap_warnings':[dict(start=.75,end=1.)]}
        with patch.object(w,'STANDARD_PIPELINE',True), patch.object(wc,'READABLE',True):
            self.assertEqual(w.display_times({},rows,ctx,'sv'),w.display_times({'language_reader_plan':plan},rows,ctx,'sv'))

    def test_witness_timeout_does_not_consume_a_cancelled_job(self):
        worker=SimpleNamespace(STANDARD_PIPELINE=True,cloud_base_url=lambda:None,check_cancelled=lambda job: (_ for _ in ()).throw(w.JobCancelled('stop')))
        with patch.object(piano,'ROOT',Path('/tmp')),patch.dict('os.environ',{'SUBSYNQ_PIANO':'1'}):
            with self.assertRaises(w.JobCancelled):
                piano.witness(worker,{'id':1},'cpu','unused')

    def test_empty_gap_cannot_have_a_guessed_srt_number(self):
        plan={'gap_warnings':[dict(start=2.,end=3.,status='gap',reason='boundary_margin')]}
        self.assertNotIn('srt',w.display_checks(dict(language_reader_plan=plan,_written_cue_times=[(2.5,4.)]))[0])

    def test_long_report_reserves_room_for_each_kind(self):
        many = [dict(start=i,end=i+.8,status='kept',reason='speaker_unknown') for i in range(600)]
        plan = dict(gap_warnings=[dict(start=600,end=605,status='gap')],word_unchecked=many)
        checks = w.display_checks(dict(language_reader_plan=plan,layout_limits=many,division_notes=many))
        self.assertEqual(len(checks),128)
        self.assertEqual({r['kind'] for r in checks},{'weak','word','reading','division'})
        self.assertEqual(sum(r.get('omitted',0) for r in checks),1801-128)
        self.assertIn('more omitted',quality_section(dict(quality_checks=checks),'en'))
