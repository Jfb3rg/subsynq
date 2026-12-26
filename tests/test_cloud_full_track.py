import ast
from contextlib import nullcontext
import hashlib
import io
import json
import os
from pathlib import Path
import ssl
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import urllib.error
import urllib.request
import wave

sys.path[:0]=['/app','/ai']
import cloud_runtime
import cloud_full_track
import cloud_cpu_service as gateway
from cloud_runtime_gateway import install_runtime_gateway
import full_track_whisper
import worker


class PackageTests(unittest.TestCase):
    def test_native_child_bodies_and_public_call_arguments_survive_staging(self):
        original=ast.parse(cloud_runtime.source_file('qwen_asr_service.py'))
        runtime=cloud_runtime.package()
        self.assertEqual(runtime,cloud_runtime.package())
        files=json.loads(runtime['payload']);children=ast.parse(files['cloud_children.py'])
        for name in ('child_main','run_child','result_payload'):
            before=next(n for n in original.body if isinstance(n,ast.FunctionDef) and n.name==name)
            after=next(n for n in children.body if isinstance(n,ast.FunctionDef) and n.name==name)
            if name=='run_child':
                for node in ast.walk(after):
                    if isinstance(node,ast.Name) and node.id=='service_file':node.id='__file__'
            self.assertEqual(ast.dump(ast.Module(body=before.body,type_ignores=[])),
                             ast.dump(ast.Module(body=after.body,type_ignores=[])))
        self.assertLess(len(runtime['payload']),256*1024)
        self.assertEqual(hashlib.sha256(runtime['payload']).hexdigest(),runtime['sha256'])
        compile(runtime['qwen_source'],'staged-qwen','exec')
        for name in ('resident_asr.py','parakeet_process.py'):
            self.assertEqual(files[name],cloud_runtime.source_file(name))
            compile(files[name],name,'exec')

    def test_reader_manifest_names_exact_existing_cpu_converted_weights(self):
        files=json.loads((Path(cloud_runtime.__file__).parent/'reader_files.json').read_text())
        self.assertEqual(set(files),{'whisper-french','whisper-german','whisper-spanish','kotoba-japanese','whisper-danish','whisper-russian','ctc-tamil-aligner','ctc-spanish-mx','whisper-hindi','sensevoice-chinese','whisper-italian','mrx-dialogue-check'})
        for reader,record in files.items():
            if reader=='mrx-dialogue-check':
                from mrx_audio import MODEL_FILE, MODEL_SHA256
                self.assertEqual(record['files'], {MODEL_FILE: {'bytes': 31287081, 'sha256': MODEL_SHA256}})
                continue
            if reader=='sensevoice-chinese':
                self.assertEqual(record['files']['model.pt']['bytes'],936291369)
                self.assertIn('am.mvn',record['files']);continue
            if reader.startswith('ctc-'):
                name='pytorch_model.bin' if reader=='ctc-tamil-aligner' else 'model.safetensors'
                self.assertEqual(record['files'][name]['bytes'],377731607 if reader=='ctc-tamil-aligner' else 1261955032)
                self.assertEqual(len(record['files'][name]['sha256']),64)
                self.assertIn('vocab.json',record['files']);continue
            self.assertEqual(record['files']['model.bin']['bytes'],1512927867 if reader=='kotoba-japanese' else 3086913037 if reader=='whisper-hindi' else 3087284237)
            self.assertEqual(len(record['files']['model.bin']['sha256']),64)
            self.assertIn('tokenizer.json',record['files'])

    def test_spanish_runtime_uses_the_same_pinned_reader_as_local_cpu(self):
        from language_readers import READERS
        files=json.loads((Path(cloud_runtime.__file__).parent/'reader_files.json').read_text())
        reader=READERS['es'];record=files[reader['id']]
        self.assertEqual(record['revision'],reader['revision'])
        self.assertEqual(record['local_path'],reader['local_path'])


class CloudTransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cert,cls.key=worker.make_chain_certificate()

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.runtime=cloud_runtime.package()
        self.reader_manifest={}
        self.manifest=self.root/'cloud_readers.json'
        self.manifest.write_text('{}')
        self.model=Mock();self.model.model.device='cuda'
        self.calls=[]
        def transcribe(path,**options):
            with wave.open(path) as wav:duration=wav.getnframes()/wav.getframerate()
            self.calls.append({'bytes':Path(path).stat().st_size,'duration':duration,'options':options})
            row=SimpleNamespace(start=0.,end=min(.5,duration),text='Hello.',language='en',language_probability=.95,
                all_language_probs=[['<|en|>',.95]],words=[SimpleNamespace(word='Hello.',start=0.,end=min(.5,duration),probability=.9)],
                no_speech_prob=.01,avg_logprob=-.1)
            return iter([row]),SimpleNamespace(duration=duration,language='en',language_probability=.95,transcription_options=None)
        self.model.transcribe.side_effect=transcribe
        class Handler(gateway.Handler):pass
        namespace=dict(vars(gateway));namespace.update(Handler=Handler,DEVICE='cuda',
            activate_whisper=lambda name:self.model,track=lambda name:nullcontext(),whisper_lock=threading.Lock())
        self.patches=[patch.object(gateway,'TOKEN','T'*24),
            patch.dict(os.environ,{'SUBSYNQ_CLOUD_RUNTIME_SHA256':self.runtime['sha256']}),
            patch.object(cloud_full_track,'MANIFEST',self.manifest),
            patch.object(cloud_full_track,'cached_revision',return_value=cloud_runtime.model_revisions.PINNED['large-v3']),
            patch.object(cloud_full_track,'ROOT',self.root/'models'),
            patch.object(full_track_whisper,'capture_segment_languages',return_value=nullcontext())]
        for item in self.patches:item.start();self.addCleanup(item.stop)
        install_runtime_gateway(namespace,root=self.root)
        from http.server import ThreadingHTTPServer
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        cert=self.root/'server.pem';cert.write_text(self.cert+self.key)
        context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);context.load_cert_chain(cert)
        self.server.socket=context.wrap_socket(self.server.socket,server_side=True)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.addCleanup(self.stop)
        self.base='https://127.0.0.1:'+str(self.server.server_port)+'/'+'T'*24
        worker.install_tls_opener(worker.pinned_tls_context(self.cert));self.addCleanup(worker.reset_opener)

    def stop(self):
        self.server.shutdown();self.server.server_close();self.thread.join(timeout=5)

    def audio(self,frames=16000):
        path=self.root/'whole.wav'
        with wave.open(str(path),'wb') as wav:
            wav.setparams((1,2,16000,0,'NONE','not compressed'))
            remaining=frames*2
            while remaining:
                count=min(1024*1024,remaining);wav.writeframesraw(bytes(count));remaining-=count
        return path

    def options(self):
        return {'language':None,'multilingual':True,'vad_filter':False,'condition_on_previous_text':True,'word_timestamps':True}

    def test_music_uses_the_versioned_tls_endpoint_and_verified_cuda_response(self):
        import cloud_mrx
        from mrx_audio import MODEL_SHA256
        cloud_runtime.install(self.base)
        pcm = bytes(3 * 32000)
        bounds = (0, len(pcm) // 2)

        def gpu_result(model, body):
            raw, start, end, digest = list(cloud_mrx.decode(body))[0]
            self.assertEqual((raw, start, end), (pcm, *bounds))
            self.assertEqual(model.name, 'mrx.int8.onnx')
            return {'status': 'ok', 'device': 'cuda', 'model_sha256': MODEL_SHA256,
                    'scores': [{'sha256': digest, 'start': start, 'end': end, 'music': .9, 'dialogue_db': -40.}]}

        with patch.object(cloud_runtime, 'prepare_reader') as prepare, \
                patch.object(cloud_full_track, 'ready', return_value=True), \
                patch.object(cloud_mrx, 'run', side_effect=gpu_result):
            self.assertEqual(cloud_runtime.music_measurements(self.base, [(pcm, *bounds)]),
                             [{'music': .9, 'dialogue_db': -40.}])
            prepare.assert_called_once_with(self.base, 'mrx-dialogue-check')

    def test_real_tls_upload_larger_than_old_32mb_is_one_complete_remote_call(self):
        cloud_runtime.install(self.base)
        audio=self.audio(57051819)
        self.assertGreater(audio.stat().st_size,gateway.MAX_AUDIO_BYTES)
        result=cloud_runtime.transcribe(self.base,audio,self.options())
        self.assertEqual(len(self.calls),1)
        self.assertEqual(self.calls[0]['bytes'],audio.stat().st_size)
        self.assertEqual(result['duration'],3565.7386875)
        self.assertTrue(result['generator_exhausted']);self.assertEqual(result['device'],'cuda')
        rows,info=worker.RemoteCloudWhisperModel.decode_response(result)
        self.assertEqual(rows[0].language,'en');self.assertEqual(rows[0].words[0].word,'Hello.')
        self.assertEqual(info.duration,result['duration'])

    def test_language_inventory_never_transfers_generic_v3_words_or_times(self):
        cloud_runtime.install(self.base)
        result=cloud_runtime.transcribe(self.base,self.audio(),self.options(),inventory_only=True)
        self.assertEqual(result['languages'],['en'])
        self.assertEqual(result['segments'],[])
        self.assertNotIn('Hello.',json.dumps(result))
        self.assertEqual(result['prompt_history_resets'],[])

    def test_runtime_hash_mismatch_and_missing_install_prevent_inference(self):
        with self.assertRaises(RuntimeError):cloud_runtime.request(self.base,'/runtime',b'{}')
        with self.assertRaises(RuntimeError):cloud_runtime.transcribe(self.base,self.audio(),self.options())
        self.assertEqual(self.calls,[])
        self.assertFalse((self.root/'subsynq-runtime.sha256').exists())

    def test_language_only_refinement_has_pinned_audio_cuda_and_no_transcript(self):
        cloud_runtime.install(self.base)
        self.model.detect_language.return_value=('fr',.96,[('fr',.96)])
        with patch('faster_whisper.audio.decode_audio',return_value=[0.]):
            answer=cloud_runtime.identify_language(self.base,self.audio())
        self.assertEqual(answer,{'language':'fr','probability':.96})
        self.assertEqual(self.calls,[])
        self.model.model.device='cpu'
        with patch('faster_whisper.audio.decode_audio',return_value=[0.]),self.assertRaises(RuntimeError):
            cloud_runtime.identify_language(self.base,self.audio())

    def test_language_batch_uses_one_request_for_distinct_clips_and_preserves_order(self):
        cloud_runtime.install(self.base)
        first = self.audio(16000)
        second = first.with_name('second.wav')
        self.audio(24000).rename(second)
        first = self.audio(16000)
        self.model.detect_language.side_effect = [('fr', .96, []), ('en', .94, [])]
        with patch('faster_whisper.audio.decode_audio', return_value=[0.]), \
                patch.object(cloud_runtime, 'request', wraps=cloud_runtime.request) as transport:
            answer = cloud_runtime.identify_language_batch(self.base, [first, second])
        for label, clip, code, probability in zip(answer, (first, second), ('fr', 'en'), (.96, .94), strict=True):
            self.assertEqual(label, dict(language=code, probability=probability,
                                         source_sha256=hashlib.sha256(clip.read_bytes()).hexdigest(),
                                         validation=dict(schema='model-response-v1', status='valid', reasons=[],
                                                         model='large-v3', role='language-label', device='cuda')))
        transport.assert_called_once()
        self.assertEqual(transport.call_args.args[1], '/full/languages')
        self.assertEqual(self.model.detect_language.call_count, 2)
        self.assertEqual(self.calls, [])

    def test_language_batch_refuses_a_mismatched_hash_before_any_inference(self):
        import base64
        cloud_runtime.install(self.base)
        pcm = base64.b64encode(self.audio().read_bytes()).decode('ascii')
        forged = {'clips': [{'audio': pcm, 'sha256': 'wrong'}]}
        with self.assertRaisesRegex(RuntimeError, 'SHA256'):
            cloud_runtime.request(self.base, '/full/languages', json.dumps(forged).encode())
        self.model.detect_language.assert_not_called()

    def test_cpu_response_from_selected_cuda_rental_is_rejected_before_transcription(self):
        cloud_runtime.install(self.base);self.model.model.device='cpu'
        with self.assertRaisesRegex(RuntimeError,'fel enhet'):
            cloud_runtime.transcribe(self.base,self.audio(),self.options())
        self.assertEqual(self.calls,[])

    def test_unconditioned_policy_is_rejected_before_remote_inference(self):
        cloud_runtime.install(self.base)
        options=self.options();options['condition_on_previous_text']=False
        with self.assertRaises(RuntimeError):
            cloud_runtime.transcribe(self.base,self.audio(),options)
        self.assertEqual(self.calls,[])

    def test_audio_hash_mismatch_and_truncated_body_never_reach_model(self):
        cloud_runtime.install(self.base);audio=self.audio()
        with self.assertRaisesRegex(RuntimeError,'SHA256'):
            cloud_runtime.full_track(self.base,audio,audio.stat().st_size,'0'*64,self.options())
        handler=SimpleNamespace(headers={'Content-Length':'100'},rfile=io.BytesIO(b'short'))
        with self.assertRaisesRegex(ValueError,'avbröts'):
            cloud_full_track.receive(handler,self.root/'partial',100)
        self.assertEqual(self.calls,[])

    def test_existing_model_files_are_streamed_verified_and_reused(self):
        cloud_runtime.install(self.base)
        model_root=self.root/'existing';model_root.mkdir()
        records={}
        for name,data in [('config.json',b'{}'),('model.bin',b'known model weights')]:
            (model_root/name).write_bytes(data);records[name]={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
        manifest={'whisper-french':{'local_path':str(model_root),'revision':'pinned','files':records}}
        self.manifest.write_text(json.dumps(manifest))
        with patch.object(cloud_runtime,'__file__',str(self.root/'cloud_runtime.py')):
            (self.root/'reader_files.json').write_text(json.dumps(manifest))
            cloud_runtime.prepare_reader(self.base,'whisper-french')
            self.assertTrue(cloud_full_track.ready('whisper-french'))
            (model_root/'model.bin').unlink()
            cloud_runtime.prepare_reader(self.base,'whisper-french')
        self.assertEqual((self.root/'models/whisper-french/model.bin').read_bytes(),b'known model weights')
        with self.assertRaises(RuntimeError):
            cloud_runtime.request(self.base,'/full/model/whisper-french/model.bin',b'invalid')
        self.assertTrue(cloud_full_track.ready('whisper-french'))

    def test_remote_reader_never_uses_local_cpu_factory(self):
        model=worker.RemoteCloudWhisperModel(self.base,'test')
        with patch.object(worker,'WhisperModel') as local:
            rows,info=model.transcribe_full_track(self.audio(),**self.options())
        local.assert_not_called();self.assertEqual(len(self.calls),1);self.assertEqual(rows[0].language,'en')

    def test_alignment_crosses_pinned_tls_gateway_and_cpu_answer_is_rejected(self):
        import base64
        clip=self.audio();text='こんにちは。';seen=[]
        def forward(handler,method,port,path,body):
            seen.append(path);data=json.loads(body)
            self.assertEqual(data['text'],text)
            answer={'status':'ok','device':'cuda' if len(seen)==1 else 'cpu',
                    'model':'Qwen/Qwen3-ForcedAligner-0.6B','language':'ja','text':text,
                    'source_sha256':hashlib.sha256(base64.b64decode(data['audio'])).hexdigest(),
                    'text_sha256':hashlib.sha256(text.encode()).hexdigest(),
                    'items':[{'text':'こんにちは','start':.1,'end':.5}]}
            handler.respond(200,answer)
        with patch.object(worker,'QWEN_ASR_URL',self.base+'/qwen'), \
                patch.object(worker,'cloud_base_url',return_value=self.base), \
                patch.object(gateway.Handler,'forward',new=forward):
            result=worker.qwen_forced_align(clip,text,'cloud-vast')
            self.assertEqual(result['text'],text)
            with self.assertRaisesRegex(RuntimeError,'ingen CPU-reserv'):
                worker.qwen_forced_align(clip,text,'cloud-vast')
        self.assertEqual(seen,['/align','/align'])

    def test_spanish_model_transfer_and_primary_use_only_simulated_remote_cuda(self):
        reader='whisper-spanish';model_root=self.root/'spanish';model_root.mkdir()
        records={}
        for name,data in [('config.json',b'{}'),('model.bin',b'verified spanish fixture')]:
            (model_root/name).write_bytes(data)
            records[name]={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
        manifest={reader:{'local_path':str(model_root),'revision':'pinned','files':records}}
        remote=worker.RemoteCloudWhisperModel(self.base,'test','HiTZ/whisper-large-v3-es')
        remote.ensure_runtime()
        self.manifest.write_text(json.dumps(manifest))
        (self.root/'reader_files.json').write_text(json.dumps(manifest))
        def fake_child(audio, options, name, gw):
            return cloud_full_track.infer_clip(audio, options, name, gw['DEVICE'])

        with patch.object(cloud_runtime,'__file__',str(self.root/'cloud_runtime.py')):
            with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'LANGUAGE_READERS',True), \
                    patch('faster_whisper.WhisperModel',return_value=self.model) as rental_factory, \
                    patch('ctranslate2.get_cuda_device_count',return_value=1), \
                    patch.multiple(gateway,DEVICE='cuda',whisper=None,whisper_loaded=None), patch.dict(os.environ,{}), \
                    patch.object(cloud_full_track,'run_clip',side_effect=fake_child), \
                    patch.object(worker,'WhisperModel') as local:
                # The default stub responds in English, which cannot support a Spanish request.
                with self.assertRaisesRegex(RuntimeError,'annat språk'):
                    remote.transcribe(self.audio(),language='es',word_timestamps=True)
                original = self.model.transcribe.side_effect
                def spanish(*args, **kwargs):
                    segments, info = original(*args, **kwargs)
                    row = next(segments)
                    row.language = info.language = 'es'
                    row.text = row.words[0].word = 'Hola.'
                    return iter([row]), info
                self.model.transcribe.side_effect = spanish
                rows,info=remote.transcribe(self.audio(),language='es',word_timestamps=True)
                self.assertEqual(info.language,'es')
                self.assertTrue(cloud_full_track.ready(reader))
                self.assertEqual(self.calls[-1]['options']['language'],'es')
                self.assertEqual(rental_factory.call_args.args,(str(self.root/'models'/reader),))
                self.assertEqual(len(rows),1)
                self.model.model.device='cpu'
                with self.assertRaisesRegex(RuntimeError,'fel enhet'):
                    remote.transcribe(self.audio(),language='es',word_timestamps=True)
        local.assert_not_called()
        self.assertEqual(len(self.calls),2)


if __name__=='__main__':unittest.main()
