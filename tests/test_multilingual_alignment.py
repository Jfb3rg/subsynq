import base64
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock,patch
import forced_alignment
import language_readers
import speech_inventory
import language_inventory
import reader_timing
import worker
import test_japanese_alignment as fixtures


class MultilingualAlignmentTests(TestCase):
    samples={'en':'Hello, world!','fr':'Bonjour, monde !','de':'Hallo, Welt!',
             'es':'Hola, mundo!','ru':'Привет, мир!','ja':'こんにちは、世界。'}

    def test_supported_codes_match_published_aligner_not_larger_asr_language_list(self):
        self.assertEqual(set(forced_alignment.LANGUAGES),set('zh en yue fr de it ja ko pt ru es'.split()))
        for language in ('sv','no','da','ta','uk','xx'):
            with self.assertRaises(ValueError):forced_alignment.decode_request(fixtures.body(language=language))

    def test_service_passes_exact_language_name_for_all_supported_languages_on_cpu_and_cuda(self):
        fixture=fixtures.AlignmentServiceTests()
        for code,name in forced_alignment.LANGUAGES.items():
            for device in ('cpu','cuda'):
                active,factory,torch=fixture.fake_backend(device)
                with self.subTest(code=code,device=device),patch.dict('sys.modules',{
                        'torch':torch,'qwen_asr':SimpleNamespace(Qwen3ForcedAligner=SimpleNamespace(from_pretrained=factory))}):
                    result=forced_alignment.align(fixtures.body(language=code),device,'bfloat16','Qwen/Qwen3-ForcedAligner-0.6B')
                self.assertEqual(active.align.call_args.kwargs['language'],name)
                self.assertEqual(result['language'],code)
                self.assertEqual(result['source_sha256'],hashlib.sha256(fixtures.audio()).hexdigest())

    def test_worker_binds_language_text_audio_and_device_for_each_current_language(self):
        for code,text in self.samples.items():
            with self.subTest(code=code),tempfile.TemporaryDirectory() as folder:
                clip=Path(folder)/'audio.wav';clip.write_bytes(fixtures.audio())
                result={'language':code,'text':text,'device':'cpu','model':'Qwen/Qwen3-ForcedAligner-0.6B',
                        'source_sha256':hashlib.sha256(fixtures.audio()).hexdigest(),
                        'text_sha256':hashlib.sha256(text.encode()).hexdigest(),'items':[]}
                with patch.object(worker,'QWEN_ASR_URL','http://qwen.invalid'),patch.object(worker,'qwen_request_json',return_value=result) as request:
                    self.assertEqual(worker.qwen_forced_align(clip,text,'cpu',code),result)
                    sent=json.loads(request.call_args.args[0].data)
                self.assertEqual(sent['language'],code);self.assertEqual(sent['text'],text)
                for field,value in [('language','xx'),('text','changed'),('device','cuda'),('source_sha256','bad'),('text_sha256','bad')]:
                    with patch.object(worker,'QWEN_ASR_URL','http://qwen.invalid'),patch.object(worker,'qwen_request_json',return_value={**result,field:value}):
                        with self.assertRaises(RuntimeError):worker.qwen_forced_align(clip,text,'cpu',code)

    def test_timing_step_keeps_primary_text_and_uses_measured_times_after_releasing_asr(self):
        for code,text,words in [('en','Hello, world!',['Hello','world']),('fr','Bonjour, monde !',['Bonjour','monde']),
                                ('de','Hallo, Welt!',['Hallo','Welt']),('es','Hola, mundo!',['Hola','mundo']),
                                ('ru','Привет, мир!',['Привет','мир'])]:
            region={'start':0.,'end':10.,'owner_start':0.,'owner_end':10.,'language':code,
                    'reader':language_readers.READERS[code]}
            original={'text':text,'items':[]};job={'id':-1100};models=Mock();events=[]
            models.release_whisper.side_effect=lambda:events.append('release_asr')
            def qwen(method,clip,source,device,language):
                self.assertEqual(events,['release_asr']);self.assertEqual(source,text);self.assertEqual(language,code)
                return {'items':[{'text':w,'start':2.+i,'end':2.5+i} for i,w in enumerate(words)]}
            models.qwen.side_effect=qwen
            with patch.object(worker,'update_job'),patch.object(worker,'check_cancelled'),patch.object(worker,'release_cloud_gpu_memory'):
                aligned=reader_timing.align_result(worker,job,models,'cpu',region,Path('original'),original)
            self.assertEqual(original,{'text':text,'items':[]});self.assertEqual(aligned['text'],text)
            self.assertEqual([w['start'] for w in aligned['items']],[2.,3.])
            rows=language_readers.timed_rows(aligned,region)
            self.assertEqual(rows[0]['source_alignment'],'qwen3-forced-aligner')
            self.assertEqual(job['language_reader_plan']['alignments'][0]['status'],'aligned')

    def test_unsupported_languages_keep_native_timing_and_empty_speech_never_calls_aligner(self):
        for code in ('sv','no','da'):
            reading={'text':'Source','items':[{'text':'Source','start':1.,'end':2.}]};models=Mock()
            self.assertIs(reader_timing.align_result(worker,{},models,'cpu',{'language':code},Path('audio'),reading),reading)
            models.qwen.assert_not_called()
        models=Mock();reading={'text':'','items':[]}
        self.assertIs(reader_timing.align_result(worker,{},models,'cpu',{'language':'en'},Path('audio'),reading),reading)
        models.qwen.assert_not_called()

    def test_changed_missing_or_invalid_timed_words_are_never_replaced_with_native_or_v3_times(self):
        region={'start':0.,'end':10.,'language':'en','reader':language_readers.READERS['en']}
        for items in [[{'text':'Wrong','start':1.,'end':2.}],[],[{'text':'Hello','start':2.,'end':2.}],
                      [{'text':'Hello','start':2.,'end':12.}]]:
            job={'id':-1101};models=Mock();models.qwen.return_value={'items':items}
            with patch.object(worker,'update_job'),patch.object(worker,'check_cancelled'),patch.object(worker,'release_cloud_gpu_memory'):
                with self.assertRaises(ValueError):reader_timing.align_result(worker,job,models,'cpu',region,Path('audio'),{'text':'Hello','items':[]})
            self.assertEqual(job['language_reader_plan']['alignments'][0]['status'],'failed')

    def test_french_and_english_missing_native_times_are_aligned_after_both_primary_reads(self):
        from test_language_regions import fixture_region
        inventory={'status':'complete','method':language_inventory.METHOD,'generator_exhausted':True,
                   'transcribe_calls':1,'duration_seconds':10.,'languages':['en','fr'],'audio_sha256':'0'*64}
        job={'id':-1102};models=Mock();events=[]
        def read(job,media,models,device,region,clip,**kwargs):
            clip.write_bytes(b'original PCM')
            events.append('read_'+region['language'])
            if region['language']=='fr':return {'text':'Bonjour.','items':[],
                'language_observations':[{'start':0.,'end':5.,'language':'en'},{'start':5.,'end':10.,'language':'fr'}]}
            return {'text':'Hello.','items':[]}
        def align(method,clip,text,device,language):
            self.assertEqual(events[:2],['read_fr','read_en']);events.append('align_'+language)
            return {'items':[{'text':'Bonjour' if language=='fr' else 'Hello','start':1.2,'end':1.8}]}
        models.qwen.side_effect=align
        regions=[fixture_region('fr',5.,10.),fixture_region('en',0.,5.)]
        with tempfile.TemporaryDirectory() as folder,patch.object(speech_inventory,'route',return_value=(regions,Path('pcm'))),patch.object(worker,'read_language_region',side_effect=read), \
                patch.object(worker,'check_cancelled'),patch.object(worker,'update_job'),patch.object(worker,'save_asr_trace'), \
                patch.object(worker,'release_cloud_gpu_memory'):
            rows=speech_inventory.read_inventory(worker,job,Path('original'),models,'cpu',inventory,folder)
        self.assertEqual(events,['read_fr','read_en','align_fr','align_en'])
        self.assertEqual([r['source'] for r in rows],['Hello.','Bonjour.'])
        self.assertEqual([r['start'] for r in rows],[1.2,6.2])
        self.assertTrue(all(w['align_language'] for w in job['language_reader_plan']['windows']))

    def test_source_reread_uses_same_timing_step_when_original_window_required_alignment(self):
        import test_standard_specialist_reread as reread_fixtures
        fixture=reread_fixtures.SpecialistRereadTests()
        with tempfile.TemporaryDirectory() as folder:
            media=Path(folder)/'original';media.touch();job=fixture.job(media)
            job['language_reader_plan']['windows'][1]['align_language']=True
            rows=[fixture.row()];reading={'text':'Palabra.','items':[{'text':'Palabra.','start':2.1,'end':2.8}]}
            with patch.object(reader_timing,'align_result',side_effect=lambda *args:args[-1]) as align:
                fixture.run_review(job,rows,Mock(return_value=reading))
            align.assert_called_once()
            self.assertEqual(align.call_args.args[4]['language'],'es')
            self.assertEqual(job['reread_rows'][0]['timed_reading']['text'],'Palabra.')
            self.assertFalse(job['reread_rows'][0]['independent_confirmation'])
