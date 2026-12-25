import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import wave
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

sys.path[:0] = ['/app','/ai']
import worker as w
import word_check as c
import doubtful_report as dr


def cue(text='Blue whale.', lang='en'):
    return dict(id=1, start=1., end=2., source=text, source_language=lang, source_reader='nb-norwegian',
                asr_words=words(text))


def words(text):
    tokens = text.split()
    return [dict(text=t, start=1+i/len(tokens), end=1+(i+1)/len(tokens)) for i,t in enumerate(tokens)]


class Safety(unittest.TestCase):
    def test_select_unvoiced_or_reply(self):
        rows = [dict(cue('Chief Rosa.'),start=0.,end=.9),cue(),dict(cue(),start=8.,end=9.)]
        self.assertEqual(c.candidates(rows, {'strict_speech':[dict(start=0,end=3)]}),
                         [(0,2,'isolated'),(1,1,'reply')])
        rows[-1]['confirmed_source_words'] = True
        self.assertEqual(len(c.candidates(rows, {'strict_speech':[dict(start=0,end=3)]})),1)

    def test_reject_weak_boundaries(self):
        word = NS(start=.5,end=1.5,probability=.9,word='sample')
        self.assertFalse(c.aligned(NS(words=[word]),1,2,0))
        self.assertTrue(c.aligned(NS(words=[word]),1,2,.5))
        word.probability=.1
        self.assertFalse(c.aligned(NS(words=[word]),1,2,.5))

    def test_change_needs_independent_agreement_and_timing(self):
        row = cue()
        def propose(text, other=None, lang='english', timing=None):
            return c.replacement(row,[row],(text,'en',words(text) if timing is None else timing),
                                 dict(language=lang,text=other or text))
        self.assertIsNone(propose('Blue wall.', 'Blue vase.'))
        self.assertIsNone(propose('Blue wall.', lang='norwegian'))
        self.assertIsNone(propose('Blue wall.',timing=[]))
        self.assertIsNone(propose('Blue 2.'))
        self.assertIsNone(propose('Blue never.'))
        self.assertEqual(propose('Blue wall.')['source'],'Blue wall.')
        row=cue('We walk home.')
        self.assertIsNone(propose('We never walk home.'))
        self.assertIsNone(propose('We always walk home.',timing=row['asr_words']))
        result=propose('We always walk home.')
        self.assertEqual(len(result['asr_words']),4)
        self.assertEqual(row['source'],'We walk home.')

    def test_no_reread_when_disabled_or_paused(self):
        for mode,paused,enabled in [('off',False,True),('apply',True,True),('report',False,False)]:
            worker=Mock(STANDARD_PIPELINE=True,REREAD_ENABLED=enabled)
            worker.review_paused.return_value=paused
            with patch.object(c,'MODE',mode):
                c.prepare(worker,{},'cpu',None,[],{},'.',100)
            worker.reread_whisper.assert_not_called()

    def exercise(self, device='cpu', base=None, mode='report', cancel=False, tight=None, low=False):
        rows=[cue(lang='no') if tight else dict(cue(), source_reader='parakeet-en-v2')]
        job=dict(id=7,language_routing=dict(audio_sha256=hashlib.sha256(b'').hexdigest(),strict_speech=[dict(start=4,end=5)]))
        plan=dict(audio_sha256=hashlib.sha256(b'').hexdigest())
        remote=bool(base)
        worker=Mock(STANDARD_PIPELINE=True,QWEN_ASR_URL=base+'/qwen' if remote else 'http://local/qwen',
                    JobCancelled=w.JobCancelled,is_cloud_cpu=w.is_cloud_cpu,QWEN_TO_WHISPER=w.QWEN_TO_WHISPER)
        worker.cloud_base_url.return_value=base
        worker.review_paused.return_value=False
        if cancel:
            worker.check_cancelled.side_effect=[None,w.JobCancelled()]
        models=Mock()
        identity = dict(schema='model-response-v1', device='cuda' if remote else 'cpu',
                        status='valid', audio_sha256='1'*64)
        models.qwen.return_value=dict(text='Blue wall.',language='English',
            validation=dict(identity, model='qwen3-asr', role='qwen-identify'))
        segment=NS(text='Blue wall.',words=[NS(word=t,start=a,end=b,probability=.98)
                                           for t,a,b in [('Blue',.3,.8),('wall.',.8,1.3)]])
        worker.reread_whisper.return_value.transcribe.return_value=([segment],NS(language='en',language_probability=.9,
            validation=dict(identity, model='large-v2', role='clip')))
        if tight:
            first = copy.deepcopy(segment)
            first.words[0].start = .1
            second = NS(text=tight,words=[NS(word=t,start=a,end=b,probability=.98)
                                          for t,a,b in [('Blue',0,.5),('wall.',.5,1.)]])
            if low:
                second.words[0].probability = .42
            worker.reread_whisper.return_value.transcribe.side_effect=[
                ([seg], NS(language='en',language_probability=.9)) for seg in (first,second)]
        with patch.object(c,'MODE',mode), patch.object(c,'_paused',return_value=None), \
                patch.object(c,'pcm_clip',side_effect=[(.7,2.3),(.3,1.3)]):
            c.prepare(worker,job,device,'/dev/null',rows,plan,'.',100)
            c.run(worker,job,models,device,rows,plan,{})
        return worker,models,job,plan,rows

    def test_tighter_window_requires_stable_transcript_before_qwen(self):
        for text, expected in [('Blue wall.', 'candidate'), ('Blue door.', 'unstable')]:
            worker,models,job,plan,rows = self.exercise(tight=text)
            check=plan['word_checks'][0]
            self.assertEqual(check['status'],expected)
            self.assertEqual(worker.reread_whisper.return_value.transcribe.call_count,2)
            self.assertEqual(models.qwen.call_count,int(expected=='candidate'))
            if expected=='candidate':
                self.assertEqual(check['witness_window'],[1.,2.])
                self.assertTrue(str(models.qwen.call_args.args[1]).endswith('.exact.wav'))

    def test_independent_agreement_cannot_override_uncertain_timing(self):
        _,models,job,plan,rows = self.exercise(tight='Blue wall.', low=True, mode='apply')
        models.qwen.assert_called_once()
        self.assertEqual(plan['word_checks'][0]['status'],'timing_uncertain')
        self.assertNotIn('_word_proposals',job)
        self.assertEqual(rows[0]['source'],'Blue whale.')

    def test_report_and_apply(self):
        for mode in ('report','apply'):
            worker,models,job,plan,rows=self.exercise(mode=mode)
            self.assertEqual(rows[0]['source'],'Blue whale.')
            self.assertEqual(plan['word_checks'][0]['status'],'candidate')
            self.assertEqual(job['_extra_checks'],1)
            json.dumps(job)
            with patch.object(c,'MODE',mode):
                c.apply(job,rows,[])
            self.assertEqual(rows[0]['source'],'Blue wall.' if mode=='apply' else 'Blue whale.')
            models.release_qwen.assert_called_once()

    def test_no_stale_change_or_override(self):
        for manual in (True,False):
            _,_,job,_,rows=self.exercise(mode='apply')
            if not manual:
                rows[0]['start'] += .1
            with patch.object(c,'MODE','apply'):
                c.apply(job,rows,[1] if manual else [])
            self.assertEqual(rows[0]['source'],'Blue whale.')

    def test_other_vote_does_not_discard_proposal(self):
        _,_,job,plan,rows=self.exercise(mode='apply')
        with patch.object(c,'MODE','apply'):
            self.assertEqual(c.apply(job,rows,[2]),[1])
            self.assertEqual(plan['word_checks'][0]['status'],'applied')

    def test_failure_is_reported_without_flagging_unread_rows(self):
        row=cue()
        worker=Mock(JobCancelled=w.JobCancelled)
        worker.cloud_base_url.return_value=None
        worker.reread_whisper.side_effect=RuntimeError('model unavailable')
        rec=dict(start=1.,end=2.,status='not_read')
        plan=dict(word_checks=[rec],word_summary=dict(audio_seconds=0))
        job=dict(id=1,_word_clips=[(c.fingerprint(row),'clip.wav',rec)],language_reader_plan=plan)
        with patch.object(c,'MODE','apply'),patch.object(c,'allowed',return_value=True),patch.object(c,'_paused',return_value=None):
            self.assertFalse(c.unresolved(job,[row]))
            c.run(worker,job,Mock(),'cpu',[row],plan,{})
            self.assertEqual(rec['status'],'unavailable')
            self.assertFalse(c.unresolved(job,[row]))
            rec['status']='disagreement'
            self.assertEqual(c.unresolved(job,[row]),{1})

    @patch('model_pause.choices', return_value={'whisper-large-v2': False})
    def test_cloud_no_local_fallback(self, active_v2):
        with self.assertRaises(RuntimeError):
            self.exercise('cloud-test')
        worker,models,job,plan,rows=self.exercise('cloud-test','https://server')
        self.assertTrue(worker.release_cloud_gpu_memory.called)
        self.assertEqual(plan['word_checks'][0]['status'],'candidate')
        with patch.object(w,'TRANSLATE_URL','https://server/ollama/api/generate'),patch.object(w,'WhisperModel') as local:
            self.assertIsInstance(w.reread_whisper('large-v2'),w.RemoteCloudWhisperModel)
            local.assert_not_called()
        worker,*_=self.exercise('cloud-cpu-test','https://server')
        worker.reread_whisper.assert_not_called()

    def test_cancel(self):
        with self.assertRaises(w.JobCancelled):
            self.exercise(cancel=True)

    def test_doubtful_report_preserves_privacy(self):
        with tempfile.TemporaryDirectory() as root,patch.object(w,'DOUBTFUL_REPORTS',Path(root)):
            job={'id':1,'language_reader_plan':{'word_checks':[dict(start=2.,end=3.,status='unsupported',text='private')]}}
            w.save_doubtful_report(job,Path('test'),[])
            report=json.loads((Path(root)/'job-1.json').read_text())
            self.assertNotIn('private',str(report))
            self.assertIn('Oberoende språkstöd saknas',dr.render_report_content(report))
            self.assertIn('independent language support',dr.render_report_content(report,'en'))
            self.assertEqual(dr.quality_section(dict(quality_checks=[None,{'kind':'<script>'}]),'sv'),'')


class Integration(unittest.TestCase):
    def test_swedish_evidence_only_for_enabled_swedish(self):
        class Captured(Exception):
            pass
        for enabled,language in [(False,'sv'),(True,'sv'),(True,'en')]:
            row = dict(cue(), sv='Blåval.', en='Blue whale.')
            with patch.object(w,'STANDARD_PIPELINE',True), patch.object(w,'FOCUSED_REVIEW',True), \
                 patch.object(c,'SV_REVIEW',enabled), patch.object(w,'call_ollama',side_effect=Captured) as ask:
                with self.assertRaises(Captured):
                    w.assess_translation_quality([row],target_key=language,whole_file=True,shape_checks=False)
                request = ask.call_args.args[0]
                required = request['format']['properties']['comparisons']['items']['required']
                self.assertEqual('noun_check' in required,enabled and language == 'sv')
                self.assertEqual('noun_check' in request['system'],enabled and language == 'sv')

    def test_cloud_clip_evidence_is_required(self):
        import cloud_runtime
        with tempfile.TemporaryDirectory() as d,patch.object(w,'STANDARD_PIPELINE',True), \
             patch.object(w,'LANGUAGE_READERS',True),patch.object(w.RemoteCloudWhisperModel,'ensure_runtime'), \
             patch.object(cloud_runtime,'request') as remote,patch.object(w,'WhisperModel') as local:
            clip=Path(d)/'word.wav'
            with wave.open(str(clip),'wb') as wav:
                wav.setparams((1,2,16000,0,'NONE','not compressed'));wav.writeframes(bytes(3200))
            audio=clip.read_bytes()
            self.enterContext(patch('model_revisions.expected',return_value=('a'*40,'installed')))
            model=w.RemoteCloudWhisperModel('https://server','cloud','large-v2')
            remote.return_value=dict(device='cpu',source_sha256=hashlib.sha256(audio).hexdigest(),
                                     response_schema='model-response-v1',role='clip',time_source='whisper',revision='a'*40,
                                     samples=1600,sample_rate=16000,source_bytes=len(audio),transcribe_calls=1,generator_exhausted=True,segments=[])
            with self.assertRaises(RuntimeError):
                model.transcribe(clip,language=None,word_timestamps=True)
            remote.return_value.update(device='cuda',language='en',language_probability=.94)
            with self.assertRaises(RuntimeError):
                model.transcribe(clip,language=None,word_timestamps=True)
            remote.return_value.update(model='large-v2')
            self.assertEqual(model.transcribe(clip,language=None,word_timestamps=True)[1].language,'en')
            self.assertEqual(remote.call_args.args[1],'/full/clip/large-v2')
            local.assert_not_called()

    def test_paused_or_stale_source_never_spends_a_read(self):
        job=dict(id=1,_word_clips=[('wrong','path',{})])
        with patch.object(c,'MODE','apply'),patch.object(c,'allowed',return_value=True):
            models=Mock()
            c.run(w,job,models,'cpu',[cue()],{},{})
            models.close.assert_not_called()
            self.assertFalse(c.pending(job))
            with patch.object(w,'review_paused',return_value=True),patch.object(w,'reread_flagged_rows') as read:
                w.assess_source_with_reread(dict(job,_word_clips=[1]),[cue()])
                read.assert_not_called()

    def test_report_does_not_change_display_but_apply_protects_gap(self):
        context=dict(duration=4,spans=[dict(start=1,end=1.4)])
        with patch.object(c,'READABLE',True),patch.object(w,'STANDARD_PIPELINE',True):
            for mode in ('report','apply'):
                job=dict(language_reader_plan=dict(weak_checks=[dict(start=1.8,end=2.3,mode=mode,status='unresolved')]))
                padded,_=w.display_times(job,[dict(id=1,start=1.,end=1.4,sv='Ja.')],context,'sv')
                self.assertEqual(padded[0]['end'],2.2 if mode=='report' else 1.72)

    def test_export_counts_the_actual_file(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as d,patch.object(c,'READABLE',True),patch.object(w,'STANDARD_PIPELINE',True), \
             patch.object(w,'DATABASE',Path(d)/'db'),patch.object(w,'update_job'), \
             patch.object(w,'subtitle_candidates',return_value=[Path(d)/'out.srt']):
            with sqlite3.connect(w.DATABASE) as db:
                db.execute('create table metadata (key text,value text)')
            db.close()
            job=dict(id=1,reading_context=dict(duration=3))
            path=w.write_srt(job,Path(d)/'movie',[dict(id=2,start=1.,end=1.7,sv='Här.')])
            self.assertIn('00:00:01,700',path.read_text())
            self.assertIn('under_one_second',job['layout_limits'][0]['kinds'])
            self.assertEqual(job['layout_limits'][0]['ids'],[2])
