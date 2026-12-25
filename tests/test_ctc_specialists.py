import base64
from contextlib import ExitStack
import hashlib
import http.client
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
from unittest import TestCase
from unittest.mock import Mock,patch
from urllib.parse import urlencode
import aligned_source
import ctc_specialists
import speech_inventory
import language_readers
import reader_timing
import jobs
import language_inventory
import models_card
import server
import worker
import test_japanese_alignment as fixtures


class CTCSpecialistTests(TestCase):
    def test_pinned_models_have_different_real_blank_ids_and_only_one_weight_each(self):
        locked=ctc_specialists.specs()
        self.assertEqual(locked['ctc-tamil-aligner']['blank'],0)
        self.assertEqual(locked['ctc-spanish-mx']['blank'],35)
        self.assertEqual(locked['ctc-tamil-aligner']['files']['pytorch_model.bin']['bytes'],377731607)
        self.assertEqual(locked['ctc-spanish-mx']['files']['model.safetensors']['bytes'],1261955032)
        self.assertNotIn('pytorch_model.bin',locked['ctc-spanish-mx']['files'])
    def test_complete_pcm_and_required_tamil_text_are_checked_before_model(self):
        body={'audio':base64.b64encode(fixtures.audio()).decode(),'text':'கா கி'}
        audio,samples,text=ctc_specialists.decode(json.dumps(body).encode(),'/ctc/align-tamil')
        self.assertEqual(audio,fixtures.audio());self.assertEqual(len(samples),32000);self.assertEqual(text,'கா கி')
        for change in ({'text':''},{'audio':'bad'},{'audio':base64.b64encode(fixtures.audio()[:-2]).decode()}):
            with self.assertRaises(Exception):ctc_specialists.decode(json.dumps({**body,**change}).encode(),'/ctc/align-tamil')
    def test_service_dispatch_does_not_start_qwen_asr(self):
        import io
        import forced_alignment
        from types import SimpleNamespace
        for operation in ctc_specialists.OPERATIONS:
            body=json.dumps({'ctc_operation':operation,'audio':base64.b64encode(fixtures.audio()).decode(),'text':'கா'}).encode()
            handler=SimpleNamespace(headers={'Content-Length':str(len(body))},rfile=io.BytesIO(body),path='/align',send_json=Mock())
            with patch.object(ctc_specialists,'handle') as handle:forced_alignment.handle(handler,{})
            handle.assert_called_once()
            self.assertEqual(handle.call_args.kwargs['operation'],operation)
            self.assertEqual(handle.call_args.kwargs['body'],body)
    def test_ctc_response_is_bound_to_audio_text_model_revision_and_cpu_or_cuda(self):
        for key in ctc_specialists.specs():
            for device in ('cpu','cloud-vast'):
                spec=ctc_specialists.specs()[key];text='கா கி' if key=='ctc-tamil-aligner' else 'hola'
                result={'status':'ok','text':text,'items':[],'language':'ta' if key=='ctc-tamil-aligner' else 'es',
                        'model_key':key,'model':spec['repo'],'revision':spec['revision'],
                        'device':'cpu' if device=='cpu' else 'cuda','source_sha256':hashlib.sha256(fixtures.audio()).hexdigest(),
                        'text_sha256':hashlib.sha256(text.encode()).hexdigest()}
                with tempfile.TemporaryDirectory() as folder:
                    clip=Path(folder)/'audio.wav';clip.write_bytes(fixtures.audio())
                    with patch.object(worker,'QWEN_ASR_URL','https://ctc.invalid'),patch.object(worker,'cloud_base_url',return_value='https://rental.invalid'), \
                            patch('cloud_runtime.prepare_reader') as upload,patch.object(worker,'qwen_request_json',return_value=result):
                        self.assertEqual(worker.ctc_request(clip,device,key,text if key=='ctc-tamil-aligner' else None),result)
                        self.assertEqual(upload.call_count,int(device.startswith('cloud-')))
                    for field,value in [('device','wrong'),('revision','wrong'),('model_key','wrong'),('source_sha256','bad'),('text_sha256','bad'),('language','wrong')]:
                        with patch.object(worker,'QWEN_ASR_URL','https://ctc.invalid'),patch.object(worker,'qwen_request_json',return_value={**result,field:value}):
                            with self.assertRaises(RuntimeError):worker.ctc_request(clip,'cpu',key,text if key=='ctc-tamil-aligner' else None)
    def test_tamil_combining_signs_are_preserved_and_changed_vowels_rejected(self):
        text='கா கி';items=[{'text':'கா','start':.1,'end':.4},{'text':'கி','start':.5,'end':.9}]
        self.assertEqual(' '.join(i['text'] for i in aligned_source.source_items(text,items,include_marks=True)),text)
        with self.assertRaises(ValueError):aligned_source.source_items(text,[{**items[0],'text':'கி'},items[1]],include_marks=True)
    def test_tamil_pipeline_calls_its_ctc_aligner_and_never_qwen_forced_aligner(self):
        job={'id':-1201};models=Mock();text='கா கி';region={'start':0.,'end':2.,'language':'ta','reader':language_readers.READERS['ta']}
        result={'items':[{'text':'கா','start':.1,'end':.4},{'text':'கி','start':.5,'end':.9}]}
        def qwen(method,clip,source,device):
            self.assertIs(method,worker.ctc_align_tamil);self.assertEqual(source,text);return result
        models.qwen.side_effect=qwen
        with patch.object(worker,'update_job'),patch.object(worker,'check_cancelled'),patch.object(worker,'release_cloud_gpu_memory'):
            timed=reader_timing.align_result(worker,job,models,'cpu',region,Path('original'),{'text':text,'items':[]})
        self.assertEqual(timed['text'],text);self.assertEqual(timed['alignment'],'vakyansh-ctc')
        self.assertEqual(language_readers.timed_rows(timed,region)[0]['source'],text)
    def test_spanish_specialists_are_both_selected_automatically_after_complete_inventory(self):
        inventory={'status':'complete','method':language_inventory.METHOD,'generator_exhausted':True,
                   'transcribe_calls':1,'languages':['es'],'duration_seconds':10.,'audio_sha256':'0'*64}
        self.assertEqual([r['id'] for r in language_inventory.readers(inventory)],['whisper-spanish','ctc-spanish-mx'])
        self.assertEqual(language_readers.reader_for('es','ctc-spanish-mx')['id'],'ctc-spanish-mx')
        self.assertIsNone(language_readers.reader_for('es','unknown'))
        with self.assertRaises(ValueError):language_inventory.readers({**inventory,'generator_exhausted':False})
        self.assertEqual([r['id'] for r in language_inventory.readers({**inventory,'languages':['en']})],['parakeet-en-v2'])
    def test_both_spanish_readers_get_original_on_every_device_and_ignore_legacy_preference(self):
        from test_language_regions import fixture_region
        inventory={'status':'complete','method':language_inventory.METHOD,'generator_exhausted':True,
                   'transcribe_calls':1,'languages':['es'],'duration_seconds':10.,'audio_sha256':'0'*64}
        for device in ('cpu','cuda','cloud-vast'):
            for legacy in (None,'general','mexican','bad'):
                job={'id':-1202,'spanish_variant':legacy};models=Mock();seen=[]
                def read(job,media,models,actual,region,clip,**kwargs):
                    clip.write_bytes(b'original PCM')
                    seen.append((region['reader']['id'],actual));self.assertEqual((region['start'],region['end']),(0.,10.))
                    return {'text':'hola','items':[{'text':'hola','start':1.,'end':2.}]}
                regions=[fixture_region('es',0.,10.),fixture_region('es',0.,10.,'ctc-spanish-mx',alternative_only=True)]
                with tempfile.TemporaryDirectory() as folder,patch.object(speech_inventory,'route',return_value=(regions,Path('pcm'))),patch.object(worker,'read_language_region',side_effect=read), \
                        patch.object(worker,'check_cancelled'),patch.object(worker,'update_job'),patch.object(worker,'save_asr_trace'), \
                        patch.object(worker,'release_cloud_gpu_memory'),patch.object(reader_timing,'align_result',side_effect=lambda *args:args[-1]):
                    rows=speech_inventory.read_inventory(worker,job,Path('original'),models,device,inventory,folder)
                self.assertEqual(seen,[('whisper-spanish',device),('ctc-spanish-mx',device)])
                self.assertEqual(rows[0]['source_reader'],'whisper-spanish');self.assertNotIn('alternatives',rows[0])
                self.assertEqual(len(job['language_reader_plan']['spanish_alternative_rows']),1)
    def test_mexican_and_english_use_spanish_specialist_language_metadata_without_duplicate_cues(self):
        from test_language_regions import fixture_region
        inventory={'status':'complete','method':language_inventory.METHOD,'generator_exhausted':True,
                   'transcribe_calls':1,'languages':['en','es'],'duration_seconds':10.,'audio_sha256':'0'*64}
        job={'id':-1203};models=Mock();seen=[]
        def read(job,media,models,device,region,clip,**kwargs):
            clip.write_bytes(b'original PCM')
            reader=region['reader']['id'];seen.append(reader)
            if reader=='whisper-spanish':
                return {'text':'hola','items':[{'text':'hola','start':2.,'end':3.}],
                    'language_observations':[{'start':0.,'end':3.,'language':'en'},{'start':3.,'end':10.,'language':'es'}]}
            text='Hello' if region['language']=='en' else 'hola';a=1. if text=='Hello' else 2.
            return {'text':text,'items':[{'text':text,'start':a,'end':a+1}]}
        regions=[fixture_region('en',0.,3.),fixture_region('es',3.,10.),fixture_region('es',3.,10.,'ctc-spanish-mx',alternative_only=True)]
        with tempfile.TemporaryDirectory() as folder,patch.object(speech_inventory,'route',return_value=(regions,Path('pcm'))),patch.object(worker,'read_language_region',side_effect=read), \
                patch.object(worker,'check_cancelled'),patch.object(worker,'update_job'),patch.object(worker,'save_asr_trace'), \
                patch.object(worker,'release_cloud_gpu_memory'),patch.object(reader_timing,'align_result',side_effect=lambda *args:args[-1]):
            rows=speech_inventory.read_inventory(worker,job,Path('original'),models,'cpu',inventory,folder)
        self.assertEqual(seen,['parakeet-en-v2','whisper-spanish','ctc-spanish-mx'])
        self.assertEqual([r['source'] for r in rows],['Hello','hola'])
        self.assertEqual([r['source_reader'] for r in rows],['parakeet-en-v2','whisper-spanish'])
    def test_empty_hitz_window_keeps_other_specialists_own_timed_source(self):
        from test_language_regions import fixture_region
        inventory={'status':'complete','method':language_inventory.METHOD,'generator_exhausted':True,
                   'transcribe_calls':1,'languages':['es'],'duration_seconds':10.,'audio_sha256':'0'*64}
        job={'id':-1204, 'language_routing':{'strict_speech':[{'start':1.,'end':2.}]}}
        def read(job,media,models,device,region,clip,**kwargs):
            clip.write_bytes(b'original PCM')
            return {'text':'','items':[]} if region['reader']['id']=='whisper-spanish' else {'text':'hola','items':[{'text':'hola','start':1.,'end':2.}]}
        regions=[fixture_region('es',0.,10.),fixture_region('es',0.,10.,'ctc-spanish-mx',alternative_only=True)]
        with tempfile.TemporaryDirectory() as folder,patch.object(speech_inventory,'route',return_value=(regions,Path('pcm'))),patch.object(worker,'read_language_region',side_effect=read), \
                patch.object(worker,'check_cancelled'),patch.object(worker,'update_job'),patch.object(worker,'save_asr_trace'), \
                patch.object(worker,'release_cloud_gpu_memory'),patch.object(reader_timing,'align_result',side_effect=lambda *args:args[-1]):
            with patch.object(speech_inventory,'independent_support',return_value=lambda row,owner:None):
                rows=speech_inventory.read_inventory(worker,job,Path('original'),Mock(),'cpu',inventory,folder)
        self.assertEqual(rows[0]['source'],'hola');self.assertEqual(rows[0]['source_reader'],'ctc-spanish-mx')
        self.assertEqual(rows[0]['asr_source_sha256'],hashlib.sha256(b'hola').hexdigest())

    def test_mexican_language_evidence_requires_current_source_hash_and_actual_reader_id(self):
        source='hola';row={'id':0,'source':source,'source_language':'es','source_reader':'ctc-spanish-mx',
                             'asr_source_sha256':hashlib.sha256(source.encode()).hexdigest()}
        with patch.object(worker,'STANDARD_PIPELINE',True):
            self.assertEqual(worker.source_audit_language_context({},[row])['verified_local_languages'],{'0':'es'})
            self.assertIsNone(worker.source_audit_language_context({},[{**row,'source_reader':None}]))
            self.assertIsNone(worker.source_audit_language_context({},[{**row,'source':'changed'}]))

    def test_changed_tamil_vowel_is_not_an_agreeing_specialist_reread(self):
        from specialist_reread import unresolved_specialist_rows
        row={'id':1,'source':'கா','source_language':'ta','source_reader':'qwen-tamil'}
        record={'id':1,'current':'கா','reader':'qwen-tamil','native_rows':[{'source':'கி'}],
                'readings':[{'name':'qwen-tamil','text':'கி'}]}
        self.assertEqual(unresolved_specialist_rows([row],[record],[1]),{1})


class AutomaticSpanishGUITests(TestCase):
    def test_new_jobs_have_no_dialect_preference_and_never_read_legacy_file(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{'SUBSYNQ_PIPELINE':'standard'}):
            database=Path(folder)/'subsynq.db';jobs.initialize_jobs(database)
            with sqlite3.connect(database) as db:db.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
            (Path(folder)/'reader-preferences.json').write_text('invalid legacy preference')
            first=jobs.enqueue_job(database,'/extra/one','one',2)
            with sqlite3.connect(database) as db:
                self.assertNotIn('spanish_variant',[r[1] for r in db.execute('pragma table_info(subtitle_jobs)')])
                row=db.execute('SELECT id,audio_track,execution_mode FROM subtitle_jobs').fetchone()
            self.assertEqual(row,(first,2,'auto'))
    def test_gui_has_model_and_pause_buttons_but_no_spanish_selector_even_with_legacy_status(self):
        with patch.dict(os.environ,{'SUBSYNQ_PIPELINE':'standard'}):
            html=models_card.render_models_page({'models':[{'id':'ctc-spanish-mx','name':'Mexico','label':'CIEMPIESS/UNAM','state':'present'}],'spanish_variant':'mexican'},'test-token')
        self.assertNotIn('/models/spanish-reader',html);self.assertNotIn('spanish_variant',html)
        self.assertIn('CIEMPIESS/UNAM',html);self.assertIn("action='/models/pause'",html)
    def test_removed_route_cannot_save_a_hidden_dialect_preference(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(server,'CONFIG',Path(folder)),patch.object(server,'auth_settings',return_value=('','')),patch.dict(os.environ,{'SUBSYNQ_PIPELINE':'standard'}):
            httpd=ThreadingHTTPServer(('127.0.0.1',0),server.Handler);thread=threading.Thread(target=httpd.serve_forever,daemon=True);thread.start()
            try:
                client=http.client.HTTPConnection('127.0.0.1',httpd.server_port)
                client.request('POST','/models/spanish-reader',urlencode({'token':server.SCAN_TOKEN,'spanish_variant':'mexican'}),{'Content-Type':'application/x-www-form-urlencoded'})
                response=client.getresponse();self.assertEqual(response.status,404);response.read();client.close()
                self.assertFalse((Path(folder)/'reader-preferences.json').exists())
            finally:httpd.shutdown();httpd.server_close();thread.join()
