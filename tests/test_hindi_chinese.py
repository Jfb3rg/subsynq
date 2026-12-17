import base64
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock,patch
import chinese_reader
import speech_inventory
import language_readers
import reader_timing
import forced_alignment
import language_inventory
import model_pause
import models_card
import sensevoice
import worker
import test_japanese_alignment as fixture


def inventory(languages):
    return {'status':'complete','method':language_inventory.METHOD,'generator_exhausted':True,
            'transcribe_calls':1,'duration_seconds':1.,'languages':languages,'audio_sha256':'0'*64}


class HindiChineseTests(TestCase):
    def test_automatic_languages_share_one_chinese_weight_and_waiting_languages_are_not_selected(self):
        readers=language_inventory.readers(inventory(['hi','zh','yue']))
        self.assertEqual([r['id'] for r in readers],['whisper-hindi','sensevoice-chinese'])
        self.assertEqual(language_readers.READERS['zh']['name'],language_readers.READERS['yue']['name'])
        for language in ('ar','id','bn','pt'):
            with self.assertRaises(ValueError):language_inventory.readers(inventory([language]))
        with self.assertRaises(ValueError):language_inventory.readers({**inventory(['hi']),'generator_exhausted':False})

    def test_normal_whole_track_dispatch_reaches_new_specialists_only_after_eof(self):
        from test_language_regions import fixture_region
        job={'id':-1402};models=Mock();events=[];mapped=inventory(['hi','zh'])
        def scan(*args,**kwargs):
            self.assertTrue(kwargs['inventory_only']);events.append('EOF');return mapped
        def read(job,media,models,device,region,clip,**kwargs):
            clip.write_bytes(b'original PCM')
            self.assertEqual(events[0],'EOF');events.append(region['reader']['id'])
            if region['language']=='hi':return {'text':'नमस्ते','items':[{'text':'नमस्ते','start':.1,'end':.3}],
                'language_observations':[{'start':0.,'end':.5,'language':'hi'},{'start':.5,'end':1.,'language':'zh'}]}
            return {'text':'你好。','items':[{'text':'你','start':.05,'end':.15,'language':'yue'},
                    {'text':'好。','start':.15,'end':.3,'language':'yue'}],
                    'alignment':'qwen3-forced-aligner','preserve_word_boundaries':True,'native_language_items':True}
        regions=[fixture_region('hi',0.,.5),fixture_region('zh',.5,1.)]
        with patch('speech_inventory.route',return_value=(regions,Path('pcm'))),patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'select_audio_track'), \
                patch.object(worker,'scan_full_language_map',side_effect=scan),patch.object(worker,'read_language_region',side_effect=read), \
                patch.object(worker,'check_cancelled'),patch.object(worker,'update_job'),patch.object(worker,'save_asr_trace'), \
                patch.object(worker,'release_cloud_gpu_memory'):
            rows=worker._transcribe_language_regions(job,Path('original'),None,models,'cpu',1.)
        self.assertEqual(events,['EOF','whisper-hindi','sensevoice-chinese'])
        self.assertEqual([row['source_language'] for row in rows],['hi','yue'])
        self.assertEqual([row['source_reader'] for row in rows],['whisper-hindi','sensevoice-chinese'])
        self.assertNotIn('text',mapped)

    def test_missing_cuda_never_constructs_an_automatic_cpu_sensevoice_model(self):
        factory=Mock()
        modules={'torch':SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False)),
            'yaml':Mock(),'funasr':Mock(),'funasr.models':Mock(),'funasr.models.sense_voice':Mock(),
            'funasr.models.sense_voice.model':SimpleNamespace(SenseVoiceSmall=factory),
            'funasr.frontends':Mock(),'funasr.frontends.wav_frontend':SimpleNamespace(WavFrontend=Mock()),
            'funasr.tokenizer':Mock(),'funasr.tokenizer.sentencepiece_tokenizer':SimpleNamespace(SentencepiecesTokenizer=Mock()),
            'funasr.utils':SimpleNamespace(fbank=SimpleNamespace(_HAS_TORCHAUDIO=True))}
        with patch.dict('sys.modules',modules),self.assertRaisesRegex(RuntimeError,'ingen CPU-reserv'):
            sensevoice.load('cuda')
        factory.assert_not_called()

    def test_hindi_uses_its_own_model_files_and_device_without_generic_v2(self):
        for device,backend,precision in [('cpu','cpu','int8'),(worker.native_whisper.DEVICE_ID,'cuda','float16'),('cloud-vast',None,None)]:
            models=Mock();word=SimpleNamespace(word='नमस्ते',start=.1,end=.7)
            models.create_whisper.return_value.transcribe.return_value=([SimpleNamespace(text='नमस्ते',words=[word])],None)
            region={'start':0.,'end':1.,'language':'hi','reader':language_readers.READERS['hi']}
            with tempfile.TemporaryDirectory() as folder,patch.object(worker.subprocess,'run'):
                result=worker.read_language_region({},Path('original'),models,device,region,Path(folder)/'clip.wav')
            self.assertEqual(models.create_whisper.call_args.args[0],
                language_readers.READERS['hi']['local_path'] if backend else language_readers.READERS['hi']['name'])
            if backend:
                self.assertEqual(models.create_whisper.call_args.kwargs['device'],backend)
                self.assertEqual(models.create_whisper.call_args.kwargs['compute_type'],precision)
            self.assertEqual(models.create_whisper.return_value.transcribe.call_args.kwargs['language'],'hi')
            models.qwen.assert_not_called()
            self.assertEqual(language_readers.timed_rows(result,region)[0]['source'],'नमस्ते')
            self.assertIs(reader_timing.align_result(worker,{},models,device,region,Path('clip'),result),result)

    def test_hindi_finetune_is_not_paused_by_the_generic_v2_choice(self):
        with tempfile.TemporaryDirectory() as folder:
            config=Path(folder)
            (config/'models.json').write_text(json.dumps({'models':[{'id':'whisper-large-v2','name':'large-v2'},
                {'id':'whisper-hindi','name':language_readers.READERS['hi']['name']}]}))
            (config/'model-pauses.json').write_text(json.dumps({'whisper-large-v2':True}))
            model_pause.require(config,name=language_readers.READERS['hi']['name'])
            with self.assertRaises(model_pause.ModelPaused):model_pause.require(config,name='large-v2')

    def test_chinese_request_validates_complete_audio_spans_and_exact_tagged_transcript(self):
        body={'audio':base64.b64encode(fixture.audio()).decode(),'spans':[{'start':0,'end':16000}]}
        self.assertEqual(sensevoice.decode(json.dumps(body).encode())[2],body['spans'])
        for spans in (None,[{'start':False,'end':16000}],[{'start':0,'end':16001}],
                      [{'start':0,'end':10000},{'start':9000,'end':15000}]):
            with self.assertRaises(ValueError):sensevoice.decode(json.dumps({**body,'spans':spans}).encode())
        for language in ('zh','yue','en'):
            self.assertEqual(sensevoice.transcript(f'<|{language}|><|NEUTRAL|><|Speech|><|woitn|>你好。'),(language,'你好。'))
        for raw in ('你好','<|xx|><|NEUTRAL|><|Speech|><|woitn|>word',
                    '<|zh|><|NEUTRAL|><|Speech|><|woitn|>你好<|en|>'):
            with self.assertRaises(ValueError):sensevoice.transcript(raw)

    def test_existing_align_route_dispatches_chinese_without_running_generic_qwen_asr(self):
        body=json.dumps({'specialist_operation':'sensevoice-chinese'}).encode()
        handler=SimpleNamespace(headers={'Content-Length':str(len(body))},rfile=io.BytesIO(body),send_json=Mock())
        with patch.object(sensevoice,'handle') as handle:forced_alignment.handle(handler,{})
        handle.assert_called_once_with(handler,{},body)

    def test_chinese_client_binds_cpu_cuda_model_revision_audio_and_native_span_text(self):
        spans=[{'start':0,'end':16000}];locked=sensevoice.spec();text='你好。'
        for device in ('cpu',worker.native_whisper.DEVICE_ID,'cloud-vast'):
            answer={'status':'ok','reader':'sensevoice-chinese','device':'cpu' if device=='cpu' else 'cuda',
                    'model':locked['repo'],'revision':locked['revision'],'source_sha256':hashlib.sha256(fixture.audio()).hexdigest(),
                    'segments':[{**spans[0],'language':'zh','text':text,'text_sha256':hashlib.sha256(text.encode()).hexdigest()}]}
            with tempfile.TemporaryDirectory() as folder:
                clip=Path(folder)/'clip.wav';clip.write_bytes(fixture.audio())
                with patch.object(worker,'require_active_model'),patch.object(worker,'QWEN_ASR_URL','https://test.invalid'), \
                        patch.object(worker,'cloud_base_url',return_value='https://cloud.invalid'),patch('cloud_runtime.prepare_reader') as transfer, \
                        patch.object(worker,'qwen_request_json',return_value=answer):
                    self.assertEqual(chinese_reader.request(worker,clip,device,spans),answer)
                    self.assertEqual(transfer.call_count,int(device.startswith('cloud-')))
                for field,value in [('device','wrong'),('revision','wrong'),('source_sha256','wrong')]:
                    with patch.object(worker,'require_active_model'),patch.object(worker,'QWEN_ASR_URL','https://test.invalid'),patch.object(worker,'qwen_request_json',return_value={**answer,field:value}):
                        with self.assertRaises(ValueError):chinese_reader.request(worker,clip,'cpu',spans)

    def test_native_chinese_speech_languages_select_the_matching_aligner_then_keep_word_boundaries(self):
        spans=[{'start':0,'end':8000},{'start':8000,'end':16000}]
        parts=[{**spans[0],'language':'zh','text':'你好。'},{**spans[1],'language':'yue','text':'你好呀。'}]
        job={'id':-1400};models=Mock();calls=[]
        region={'start':0.,'end':1.,'language':'zh','reader':language_readers.READERS['zh']}
        def qwen(method,*args):
            if method is chinese_reader.request:return {'segments':parts}
            self.assertIs(method,worker.qwen_forced_align)
            clip,text,device,language=args;calls.append((text,device,language))
            self.assertTrue(clip.is_file())
            return {'items':[{'text':c,'start':.03+i*.1,'end':.1+i*.1} for i,c in enumerate(text) if c!='。']}
        models.qwen.side_effect=qwen
        with tempfile.TemporaryDirectory() as folder,patch.object(worker,'get_speech_timestamps',return_value=spans), \
                patch.object(worker,'check_cancelled'),patch.object(worker,'release_cloud_gpu_memory'):
            clip=Path(folder)/'clip.wav';clip.write_bytes(fixture.audio())
            reading=chinese_reader.read(worker,job,models,'cloud-vast',region,clip)
            rows=language_readers.timed_rows(reading,region)
            self.assertEqual(list(Path(folder).iterdir()),[clip])
        self.assertEqual(calls,[('你好。','cloud-vast','zh'),('你好呀。','cloud-vast','yue')])
        self.assertEqual([r['source'] for r in rows],['你好。','你好呀。'])
        self.assertEqual([r['source_language'] for r in rows],['zh','yue'])
        self.assertTrue(all(r['source_reader']=='sensevoice-chinese' for r in rows))
        self.assertEqual([o['language'] for o in reading['language_observations']],['zh','yue'])

    def test_chinese_specialist_does_not_convert_an_english_observation_into_chinese_words(self):
        span={'start':0,'end':16000};job={'id':-1401};models=Mock();models.qwen.return_value={'segments':[{**span,'language':'en','text':'Hello'}]}
        with tempfile.TemporaryDirectory() as folder,patch.object(worker,'get_speech_timestamps',return_value=[span]),patch.object(worker,'release_cloud_gpu_memory'):
            clip=Path(folder)/'clip.wav';clip.write_bytes(fixture.audio())
            result=chinese_reader.read(worker,job,models,'cpu',{'start':0.,'end':1.},clip)
        self.assertEqual(result['items'],[]);self.assertEqual(result['text'],'')
        self.assertEqual(result['language_observations'][0]['language'],'en')
        self.assertEqual(models.qwen.call_count,1)

    def test_silence_never_starts_chinese_model_or_aligner_and_bad_vad_never_guesses_times(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(worker,'release_cloud_gpu_memory'):
            clip=Path(folder)/'clip.wav';clip.write_bytes(fixture.audio());models=Mock()
            with patch.object(worker,'get_speech_timestamps',return_value=[]):
                self.assertEqual(chinese_reader.read(worker,{},models,'cpu',{},clip)['items'],[])
            models.qwen.assert_not_called()
            with patch.object(worker,'get_speech_timestamps',return_value=[{'start':0,'end':16001}]):
                with self.assertRaises(ValueError):chinese_reader.read(worker,{},models,'cpu',{},clip)

    def test_gui_has_one_chinese_model_and_hindi_pause_buttons_without_language_selector(self):
        models=[{'id':key,'name':key,'state':'present'} for key in ('whisper-hindi','sensevoice-chinese')]
        with patch.dict(os.environ,{'SUBSYNQ_PIPELINE':'standard'}):html=models_card.render_models_page({'models':models},'token')
        self.assertIn('Hindispecialist',html);self.assertIn('Mandarin/kantonesiska',html)
        self.assertEqual(html.count("action='/models/pause'"),4)
        self.assertNotIn("<select",html)

    def test_hindi_vowel_marks_cannot_be_lost_when_comparing_specialist_rereads(self):
        from specialist_reread import unresolved_specialist_rows
        row={'id':1,'source':'कि','source_language':'hi','source_reader':'whisper-hindi'}
        record={'id':1,'current':'कि','reader':'whisper-hindi','native_rows':[{'source':'का'}],
                'readings':[{'name':'whisper-hindi','text':'का'}]}
        self.assertEqual(unresolved_specialist_rows([row],[record],[1]),{1})
