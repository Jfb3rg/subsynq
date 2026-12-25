from contextlib import nullcontext
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import wave
import cloud_full_track as clip
import cloud_cpu_service as gateway
import cloud_runtime
import parakeet_process
import worker
import reader_language_evidence


class ClipTests(unittest.TestCase):
    def audio(self, folder):
        path = Path(folder)/'clip.wav'
        with wave.open(str(path),'wb') as wav:
            wav.setparams((1,2,16000,0,'NONE','not compressed'));wav.writeframes(bytes(32000))
        return path

    def test_configured_witness_options_are_preserved(self):
        options = dict(language=None, beam_size=5, condition_on_previous_text=False,
                       temperature=0, no_speech_threshold=None, log_prob_threshold=None)
        self.assertEqual(clip.parse_options(json.dumps(options),vars(gateway)),options)
        for bad in [True, 'off', float('nan'), float('inf')]:
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                clip.parse_options(json.dumps({'no_speech_threshold':bad}),vars(gateway))
        with self.assertRaises(ValueError):
            clip.parse_options(json.dumps({'unknown_native_option':0}),vars(gateway))

    def test_saved_errors_retry_only_missing_steps_without_mutating_original(self):
        saved={'readings':{'fr':{'specialist':'Bonjour','qwen':'Bonjour','error':'network'}},
               'witness':{'qwen':'Bonjour','error':"no_speech_threshold is not allowed"}}
        cache=Mock();cache.get.return_value=saved
        got=reader_language_evidence.cached(cache,{})
        self.assertEqual(got['readings']['fr'],{'specialist':'Bonjour','qwen':'Bonjour'})
        self.assertEqual(got['witness'],{'qwen':'Bonjour'})
        self.assertIn('error',saved['witness'])
        self.assertNotIn('v2',got['witness'])

    def test_parakeet_child_reuses_checkpoint_for_two_requests(self):
        model = Mock()
        with patch.object(parakeet_process,'load_parakeet',return_value=model) as load, \
                patch.object(parakeet_process,'parakeet_reading') as decode, \
                patch.object(parakeet_process,'serve_requests',side_effect=lambda _,read:(read('one'),read('two'))):
            parakeet_process.serve('cuda',99)
        load.assert_called_once_with('cuda')
        self.assertEqual([call.args for call in decode.call_args_list],[(model,'one','cuda'),(model,'two','cuda')])

    def test_parakeet_reuses_the_process_and_reaps_it_on_timeout(self):
        self.addCleanup(parakeet_process.release)
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder)/'parakeet-child.py'
            script.write_text('import os,sys,time,json,pathlib\n'
                              'device,signal=sys.argv[1:]\n'
                              'for line in sys.stdin:\n'
                              '    audio,response=json.loads(line)\n'
                              '    if audio=="stuck": time.sleep(30)\n'
                              '    pathlib.Path(response).write_text(json.dumps(dict(status="ok",device=device,pid=os.getpid(),audio=audio)))\n'
                              '    os.write(int(signal),b"1")\n')
            prepare = Mock()
            with patch.object(parakeet_process,'__file__',str(script)):
                first=parakeet_process.read('one','cuda',2,prepare)
                second=parakeet_process.read('two','cuda',2,prepare)
                self.assertEqual(first['pid'],second['pid'])
                prepare.assert_called_once()
                with self.assertRaisesRegex(RuntimeError,'för lång tid och avbröts'):
                    parakeet_process.read('stuck','cuda',.1,prepare)
                with self.assertRaises(ProcessLookupError):os.kill(first['pid'],0)
                self.assertIsNone(parakeet_process.reader)
                recovered=parakeet_process.read('retry','cuda',2,prepare)
                self.assertNotEqual(recovered['pid'],first['pid'])
                self.assertEqual(recovered['device'],'cuda')

    def test_child_timeout_kills_and_reaps_the_actual_process(self):
        with tempfile.TemporaryDirectory() as folder:
            audio=self.audio(folder);script=Path(folder)/'sleep.py'
            script.write_text('import json,os,sys,time,pathlib\naudio,_,_=json.loads(sys.stdin.readline())\n'
                              'with open(audio+".pid","a") as saved: saved.write(str(os.getpid())+"\\n")\ntime.sleep(30)\n')
            state={'whisper':None,'whisper_loaded':None,'DEVICE':'cuda'}
            with patch.object(clip,'__file__',str(script)),patch.object(clip,'CLIP_TIMEOUT_SECONDS',.5):
                with self.assertRaisesRegex(RuntimeError,'modellprocessen avslutades'):
                    clip.run_clip(str(audio),{},'large-v3',state)
            pids=Path(str(audio)+'.pid').read_text().splitlines()
            self.assertEqual(len(set(pids)),2)
            for pid in pids:
                with self.assertRaises(ProcessLookupError):os.kill(int(pid),0)
            self.assertIsNone(state['whisper'])

    def test_timeout_retries_the_same_clip_and_options_on_cuda(self):
        with tempfile.TemporaryDirectory() as folder:
            audio=self.audio(folder);script=Path(folder)/'retry.py'
            script.write_text('import json,os,sys,time,pathlib\n'
                              'name,device,signal=sys.argv[1:]\n'
                              'audio,options,response=json.loads(sys.stdin.readline())\n'
                              'first=pathlib.Path(audio+".first")\n'
                              'if not first.exists():\n'
                              '    first.write_text(str(os.getpid()))\n'
                              '    time.sleep(30)\n'
                              'pathlib.Path(response).write_text(json.dumps(dict(status="ok",device=device,name=name,audio=audio,options=options)))\n'
                              'os.write(int(signal),b"1")\n'
                              'sys.stdin.read()\n')
            state={'whisper':None,'whisper_loaded':None,'DEVICE':'cuda'}
            options={'no_speech_threshold':None,'temperature':0}
            with patch.object(clip,'__file__',str(script)),patch.object(clip,'CLIP_TIMEOUT_SECONDS',.5):
                data=clip.run_clip(str(audio),options,'whisper-french',state)
            try:
                self.assertEqual(data,dict(status='ok',device='cuda',name='whisper-french',audio=str(audio),options=options))
                first_pid=int(Path(str(audio)+'.first').read_text())
                with self.assertRaises(ProcessLookupError):os.kill(first_pid,0)
                self.assertNotEqual(first_pid,state['whisper'].process.pid)
            finally:
                state['whisper'].unload_model()

    def test_same_model_reuses_child_until_a_model_change(self):
        with tempfile.TemporaryDirectory() as folder:
            audio=self.audio(folder);sha=hashlib.sha256(audio.read_bytes()).hexdigest();script=Path(folder)/'answer.py'
            script.write_text('import sys,json,os,pathlib\nname,device,signal=sys.argv[1:]\n'
                              'for line in sys.stdin:\n'
                              '    audio,options,response=json.loads(line)\n'
                              '    pathlib.Path(response).write_text(json.dumps(dict(status="ok",device=device,model=name,options=options,pid=os.getpid())))\n'
                              '    os.write(int(signal),b"1")\n')
            old=Mock();state={'whisper':old,'whisper_loaded':'large-v2','DEVICE':'cuda'}
            self.addCleanup(lambda: state['whisper'].unload_model() if isinstance(state['whisper'], clip.WhisperClipProcess) else None)
            options={'no_speech_threshold':None,'log_prob_threshold':None,'temperature':0}
            with patch.object(clip,'__file__',str(script)):
                data=clip.run_clip(str(audio),options,'large-v3',state)
                resident=state['whisper'].process
                repeated=clip.run_clip(str(audio),{'temperature':.2},'large-v3',state)
                self.assertEqual(repeated['pid'],data['pid'])
                self.assertEqual(repeated['options'],{'temperature':.2})
                changed=clip.run_clip(str(audio),options,'large-v2',state)
                self.assertIsNotNone(resident.poll())
                self.assertNotEqual(changed['pid'],data['pid'])
                self.assertEqual(changed['model'],'large-v2')
            self.assertEqual(data['options'],options);self.assertEqual(data['device'],'cuda')
            resident=state['whisper'].process
            with patch.object(gateway,'whisper',state['whisper']),patch.object(gateway,'local_json',return_value={}):
                result=gateway.release_gpu_memory()
            state['whisper']=None
            self.assertTrue(result['whisper'])
            self.assertIsNotNone(resident.poll())
            old.model.unload_model.assert_called_once_with();self.assertIsNone(state['whisper_loaded'])
            self.assertEqual(hashlib.sha256(audio.read_bytes()).hexdigest(),sha)

    def test_all_native_cloud_models_use_remote_runtime_not_local_constructor(self):
        with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'LANGUAGE_READERS',True), \
                patch.object(worker,'WhisperModel') as local,patch('cloud_runtime.install'), \
                patch('cloud_runtime.transcribe',return_value={'segments':[]}) as remote:
            for name in clip.CLIP_MODELS:
                worker.RemoteCloudWhisperModel('https://cloud/t','test',name).transcribe('/not-opened',no_speech_threshold=None)
                self.assertEqual(remote.call_args.kwargs['native_model'],name)
            local.assert_not_called()

    def test_clip_endpoint_preserves_audio_sha_and_option_thresholds(self):
        with tempfile.TemporaryDirectory() as folder:
            audio=self.audio(folder);body=audio.read_bytes();options={'no_speech_threshold':None,'log_prob_threshold':None}
            handler=Mock();handler.headers={'Content-Length':str(len(body)),'X-SubSynq-Options':json.dumps(options),
                'X-SubSynq-Audio-SHA256':hashlib.sha256(body).hexdigest()};handler.rfile=io.BytesIO(body)
            state={**vars(gateway),'DEVICE':'cuda','whisper':None,'whisper_loaded':None,'track':lambda *a:nullcontext()}
            with patch.object(clip,'run_clip',return_value={'status':'ok','device':'cuda','model':'large-v2'}) as child:
                clip.handle(handler,'/full/clip/large-v2',state)
            self.assertEqual(child.call_args.args[1],options)
            response=handler.respond.call_args.args;self.assertEqual(response[0],200)
            self.assertEqual(response[1]['source_sha256'],hashlib.sha256(body).hexdigest())
