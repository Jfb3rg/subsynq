import base64
from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import wave

sys.path[:0]=['/app','/ai']
import aligned_source
import language_readers
import forced_alignment
import models_card
import worker


def audio():
    buf=io.BytesIO()
    with wave.open(buf,'wb') as wav:
        wav.setparams((1,2,16000,0,'NONE','not compressed'));wav.writeframes(b'\0'*32000)
    return buf.getvalue()


def body(text='こんにちは、世界。',**edits):
    return json.dumps({'audio':base64.b64encode(audio()).decode(),'text':text,'language':'ja',**edits}).encode()


def region():
    return {'start':0.,'end':20.,'language':'ja','reader':dict(language_readers.READERS['ja'])}


def native_items():
    return [{'text':'こんにちは','start':.1,'end':.5},{'text':'世界','start':.5,'end':.9}]


class JapaneseTextTests(unittest.TestCase):
    def reading(self,text='こんにちは、世界。',items=None):
        return {'text':text,'items':aligned_source.source_items(text,items or native_items()),
                'alignment':'qwen3-forced-aligner','preserve_word_boundaries':True}

    def test_punctuation_and_native_word_times_survive_without_inserted_japanese_spaces(self):
        rows=language_readers.timed_rows(self.reading(),region())
        self.assertEqual(rows[0]['source'],'こんにちは、世界。')
        self.assertEqual([(w['start'],w['end']) for w in rows[0]['asr_words']],[(.1,.5),(.5,.9)])
        self.assertEqual(rows[0]['source_reader'],'kotoba-japanese')
        self.assertEqual(rows[0]['source_alignment'],'qwen3-forced-aligner')
        self.assertNotIn('confirmed_source_words',rows[0])

    def test_existing_spaces_quotes_and_latin_characters_are_preserved_exactly(self):
        text='「こんにちは、 CPU 世界！」'
        items=[{'text':'こんにちは','start':.1,'end':.3},{'text':'CPU','start':.3,'end':.6},
               {'text':'世界','start':.6,'end':.9}]
        rows=language_readers.timed_rows(self.reading(text,items),region())
        self.assertEqual(rows[0]['source'],text)

    def test_missing_changed_extra_or_empty_alignment_tokens_are_rejected(self):
        for items in [native_items()[:1],[{**native_items()[0],'text':'安全'},native_items()[1]],
                      [*native_items(),{'text':'追加','start':.9,'end':1.}],
                      [{**native_items()[0],'text':'...'},native_items()[1]]]:
            with self.subTest(items=items),self.assertRaises(ValueError):self.reading(items=items)

    def test_zero_overlapping_and_out_of_bounds_native_times_are_not_repaired(self):
        for edit in [{'start':.5,'end':.5},{'start':.2,'end':.9},{'start':.5,'end':21.}]:
            with self.subTest(edit=edit),self.assertRaises(ValueError):
                language_readers.timed_rows(self.reading(items=[native_items()[0],{**native_items()[1],**edit}]),region())

    def test_japanese_native_boundaries_allow_multiple_cues_instead_of_one_long_merged_word(self):
        text='こんにちは。'*5
        items=[{'text':'こんにちは','start':n*3.,'end':n*3.+2.} for n in range(5)]
        rows=language_readers.timed_rows(self.reading(text,items),region())
        self.assertEqual(len(rows),5)
        self.assertEqual(''.join(r['source'] for r in rows),text)
        self.assertTrue(all(r['end']-r['start']==2. for r in rows))

    def test_english_japanese_plan_chooses_distinct_readers_and_existing_aligner(self):
        plan=language_readers.plan({'status':'complete','duration_seconds':20.,'regions':[
            {'start':0.,'end':10.,'status':'candidate','language':'en'},
            {'start':10.,'end':20.,'status':'candidate','language':'ja'}]})
        self.assertEqual([r['reader']['id'] for r in plan],['parakeet-en-v2','kotoba-japanese'])
        self.assertEqual(plan[1]['reader']['timing'],'qwen3-forced-aligner')

    def test_japanese_model_is_in_gui_language_group_without_optional_toggle(self):
        with patch.dict(os.environ,{'SUBSYNQ_PIPELINE':'standard'}):
            html=models_card.render_models_page({'models':[{'id':'kotoba-japanese','name':'kotoba-tech/kotoba-whisper-v2.0-faster',
                 'state':'present','enabled':True}]},'test-token')
        self.assertIn('Avskrift per språk',html);self.assertIn('Qwen tidsätter orden',html)
        self.assertNotIn('/models/pack',html)


class AlignmentServiceTests(unittest.TestCase):
    def test_local_service_routes_alignment_without_starting_another_asr(self):
        from test_qwen_lazy_alignment import load_service
        asr,aligner=Mock(),Mock();service=load_service(asr,aligner,True)
        handler=object.__new__(service.Handler);handler.path='/align';handler.send_json=Mock()
        with patch.object(forced_alignment,'handle') as handle:
            service.Handler.do_POST(handler)
        handle.assert_called_once();asr.from_pretrained.assert_not_called()
    def test_request_checks_whole_pcm_and_original_japanese_text(self):
        data,text=forced_alignment.decode_request(body())
        self.assertEqual(data,audio());self.assertEqual(text,'こんにちは、世界。')
        for data in [body(text=''),body(language='sv'),body(audio='bad'),body(audio=base64.b64encode(audio()[:-100]).decode())]:
            with self.subTest(data=data[:50]),self.assertRaises(Exception):forced_alignment.decode_request(data)

    def fake_backend(self,device='cpu'):
        active=SimpleNamespace(model=SimpleNamespace(device=device,parameters=lambda:[SimpleNamespace(device=SimpleNamespace(type=device))]),
             align=Mock(return_value=[SimpleNamespace(items=[SimpleNamespace(text='こんにちは',start_time=.1,end_time=.5),
                                                          SimpleNamespace(text='世界',start_time=.5,end_time=.9)])]))
        factory=Mock(return_value=active)
        torch=SimpleNamespace(float32='f32',float16='f16',bfloat16='bf16',cuda=SimpleNamespace(is_available=lambda:True))
        return active,factory,torch

    def test_cpu_and_cuda_alignment_preserve_transcript_audio_and_native_times(self):
        for device in ('cpu','cuda'):
            active,factory,torch=self.fake_backend(device)
            with patch.dict(sys.modules,{'torch':torch,'qwen_asr':SimpleNamespace(Qwen3ForcedAligner=SimpleNamespace(from_pretrained=factory))}):
                result=forced_alignment.align(body(),device,'bfloat16','Qwen/Qwen3-ForcedAligner-0.6B')
            self.assertEqual(result['device'],device)
            self.assertEqual(result['source_sha256'],hashlib.sha256(audio()).hexdigest())
            self.assertEqual(result['text'],'こんにちは、世界。')
            self.assertEqual(result['items'],native_items())
            self.assertEqual(factory.call_args.kwargs['device_map'],device)
            self.assertTrue(factory.call_args.kwargs['local_files_only'])

    def test_cuda_request_rejects_cpu_model_before_alignment(self):
        active,factory,torch=self.fake_backend('cpu')
        with patch.dict(sys.modules,{'torch':torch,'qwen_asr':SimpleNamespace(Qwen3ForcedAligner=SimpleNamespace(from_pretrained=factory))}):
            with self.assertRaisesRegex(RuntimeError,'valda enheten'):
                forced_alignment.align(body(),'cuda','float16','Qwen/Qwen3-ForcedAligner-0.6B')
        active.align.assert_not_called()

    def test_fresh_child_runs_only_after_parent_weights_are_released(self):
        handler=SimpleNamespace(headers={'Content-Length':str(len(body()))},rfile=io.BytesIO(body()),send_json=Mock())
        events=[]
        namespace={'model_lock':threading.Lock(),'release_model':lambda:events.append('release'),
                   'DEVICE':'cpu','DTYPE_NAME':'bfloat16','ALIGNER_MODEL':'Qwen/Qwen3-ForcedAligner-0.6B','CHILD_TIMEOUT_SECONDS':840}
        def run(command,**kwargs):
            self.assertEqual(events,['release']);events.append('child')
            self.assertEqual(command[3:6],['cpu','bfloat16','Qwen/Qwen3-ForcedAligner-0.6B'])
            Path(command[-1]).write_text(json.dumps({'status':'ok','device':'cpu'}))
            return SimpleNamespace(returncode=0)
        with patch.object(forced_alignment.subprocess,'run',side_effect=run):forced_alignment.handle(handler,namespace)
        self.assertEqual(events,['release','child']);self.assertEqual(handler.send_json.call_args.args[0],200)

    def test_failed_child_cannot_return_stale_success(self):
        handler=SimpleNamespace(headers={'Content-Length':str(len(body()))},rfile=io.BytesIO(body()),send_json=Mock())
        ns={'model_lock':threading.Lock(),'release_model':Mock(),'DEVICE':'cpu','DTYPE_NAME':'bfloat16',
            'ALIGNER_MODEL':'Qwen/Qwen3-ForcedAligner-0.6B','CHILD_TIMEOUT_SECONDS':840}
        with patch.object(forced_alignment.subprocess,'run',return_value=SimpleNamespace(returncode=-9)):
            forced_alignment.handle(handler,ns)
        self.assertEqual(handler.send_json.call_args.args[0],500)


class JapaneseWorkerTests(unittest.TestCase):
    def test_normal_gui_job_reads_whole_map_then_english_and_japanese_with_measured_alignment(self):
        import copy
        import language_map
        mapped=language_map.summarize(38.,[
            {'start':1.,'end':10.,'language':'en','language_probability':.95,'text':'Map English.',
             'no_speech_prob':.01,'avg_logprob':-.1},
            {'start':20.,'end':24.,'language':'ja','language_probability':.95,'text':'地図の文字',
             'no_speech_prob':.01,'avg_logprob':-.1}])
        mapped['generator_exhausted']=True;original=copy.deepcopy(mapped)
        job={'id':-930,'audio_stream':2};models=Mock();models.remote=None;events=[]
        def scan(*args, **kwargs):events.append('EOF');job['language_map']=mapped;return mapped
        def primary(*args,**kwargs):
            self.assertEqual(events[0],'EOF');events.append('kotoba')
            return ([SimpleNamespace(start=2.1,end=2.9,text='こんにちは、世界。',words=None)],None)
        models.create_whisper.return_value.transcribe.side_effect=primary
        def qwen(method,*args):
            self.assertEqual(events[0],'EOF')
            if method is worker.qwen_request_json:
                events.append('english')
                return {'status':'ok','device':'cpu','reader':'parakeet-en-v2','text':'Hello.',
                        'items':[{'text':'Hello.','start':1.,'end':2.}]}
            self.assertIs(method,worker.qwen_forced_align);events.append('align')
            self.assertEqual(args[1],'こんにちは、世界。')
            return {'items':[{'text':'こんにちは','start':2.1,'end':2.5},{'text':'世界','start':2.5,'end':2.9}]}
        models.qwen.side_effect=qwen
        def identify(job,media,models,device,unit,clip):
            return {'language':'English' if unit['start']<20 else 'Japanese','text':'Independent language evidence'}
        def extract(command,**kwargs):
            self.assertIn('0:2',command)
            with wave.open(str(command[-1]),'wb') as wav:
                wav.setparams((1,2,16000,0,'NONE','not compressed'))
                wav.writeframes(b'\0'*round(float(command[command.index('-t')+1])*32000))
        with ExitStack() as stack:
            for name in ('select_audio_track','update_job','check_cancelled','save_asr_trace','release_cloud_gpu_memory'):
                stack.enter_context(patch.object(worker,name))
            stack.enter_context(patch.object(worker,'scan_full_language_map',side_effect=scan))
            stack.enter_context(patch.object(worker,'routing_speech_spans',return_value=[{'start':1.,'end':10.},{'start':20.,'end':24.}]))
            stack.enter_context(patch.object(worker,'identify_routing_unit',side_effect=identify))
            stack.enter_context(patch.object(worker.subprocess,'run',side_effect=extract))
            stack.enter_context(patch.object(worker,'QWEN_ASR_URL','http://qwen.invalid'))
            rows=worker.transcribe_language_regions(job,Path('original'),None,models,'cpu',38.)
        self.assertEqual(events,['EOF','english','kotoba','align'])
        self.assertEqual([r['source'] for r in rows],['Hello.','こんにちは、世界。'])
        self.assertEqual(rows[1]['source_alignment'],'qwen3-forced-aligner')
        self.assertEqual(job['language_reader_plan']['status'],'complete');self.assertEqual(mapped,original)
    def test_worker_rejects_wrong_device_audio_text_model_or_language_without_fallback(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(worker,'QWEN_ASR_URL','https://rental.invalid/qwen'), \
                patch.object(worker,'cloud_base_url',return_value='https://rental.invalid'):
            clip=Path(folder)/'clip.wav';clip.write_bytes(audio());text='こんにちは、世界。'
            result={'status':'ok','device':'cuda','model':'Qwen/Qwen3-ForcedAligner-0.6B','language':'ja','text':text,
                    'source_sha256':hashlib.sha256(audio()).hexdigest(),'text_sha256':hashlib.sha256(text.encode()).hexdigest(),'items':native_items()}
            with patch.object(worker,'qwen_request_json',return_value=result):
                self.assertEqual(worker.qwen_forced_align(clip,text,'cloud-vast'),result)
            for field,value in [('device','cpu'),('source_sha256','bad'),('text','別の文'),('text_sha256','bad'),('model','other'),('language','en')]:
                with self.subTest(field=field),patch.object(worker,'qwen_request_json',return_value={**result,field:value}),self.assertRaises(RuntimeError):
                    worker.qwen_forced_align(clip,text,'cloud-vast')

    def test_cpu_native_gpu_and_cloud_asr_are_released_before_alignment_and_keep_failed_source(self):
        for device in ('cpu',worker.native_whisper.DEVICE_ID,'cloud-vast'):
            with self.subTest(device=device),tempfile.TemporaryDirectory() as folder:
                models=Mock();events=[];job={}
                native=[SimpleNamespace(start=.1,end=.9,text='こんにちは、世界。',words=None)]
                models.create_whisper.return_value.transcribe.return_value=(native,None)
                models.release_whisper.side_effect=lambda:events.append('release')
                def align(method,clip,text,selected_device):
                    self.assertEqual(events,['release']);self.assertEqual(text,native[0].text)
                    self.assertEqual(selected_device,device)
                    return {'items':native_items()}
                models.qwen.side_effect=align
                with patch.object(worker.subprocess,'run'),patch.object(worker,'release_cloud_gpu_memory'):
                    result=worker.read_language_region(job,Path('original'),models,device,region(),Path(folder)/'clip.wav')
                    self.assertEqual(language_readers.timed_rows(result,region())[0]['source'],'こんにちは、世界。')
                    self.assertFalse(models.create_whisper.return_value.transcribe.call_args.kwargs['word_timestamps'])
                    if device=='cloud-vast':models.create_whisper.assert_called_once_with('kotoba-tech/kotoba-whisper-v2.0-faster')
                    models.qwen.side_effect=RuntimeError('alignment unavailable')
                    with self.assertRaises(RuntimeError):worker.read_language_region(job,Path('original'),models,device,region(),Path(folder)/'clip.wav')
                self.assertEqual(job['language_reader_plan']['alignments'][-1]['text'],native[0].text)
                self.assertEqual(job['language_reader_plan']['alignments'][-1]['status'],'failed')

    def test_empty_primary_never_generates_alignment_words(self):
        models=Mock();models.create_whisper.return_value.transcribe.return_value=([],None)
        with tempfile.TemporaryDirectory() as folder,patch.object(worker.subprocess,'run'),patch.object(worker,'release_cloud_gpu_memory'):
            result=worker.read_language_region({},Path('original'),models,'cpu',region(),Path(folder)/'clip.wav')
        self.assertEqual(result,{'text':'','items':[]});models.qwen.assert_not_called()
