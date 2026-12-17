from contextlib import ExitStack
import http.client
import json
from http.server import ThreadingHTTPServer
import tempfile
import threading
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock,patch
from urllib.parse import urlencode
import model_pause
import models_card
import server
import worker

class ModelPauseTests(TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.config=Path(self.tmp.name)
  self.models=[{'id':id,'name':name,'kind':kind,'label':id,'size_gb':1,'state':'present','enabled':True} for id,name,kind in [
   ('whisper-large-v3','large-v3','faster-whisper'),('whisper-large-v2','large-v2','faster-whisper'),
   ('whisper-spanish','HiTZ/whisper-large-v3-es','hf-files'),('qwen3-asr','Qwen/Qwen3-ASR-1.7B','hf'),
   ('qwen3-aligner','Qwen/Qwen3-ForcedAligner-0.6B','hf'),('qwen3-tamil','lemuralabs/tamil-asr-qwen3','hf'),
   ('silero-vad','silero_vad_v6.onnx','bundled'),('gemma-review','gemma4:12b','ollama'),
   ('translategemma-translation','translategemma:12b','ollama')]]
  self.models[1]['paused']=True
  (self.config/'models.json').write_text(json.dumps({'models':self.models}))
  (self.config/'models-status.json').write_text(json.dumps({'models':self.models,'state':'ready'}))
 def test_choices_survive_reload_preserve_other_choices_and_never_change_weights(self):
  weight=self.config/'model.bin';weight.write_bytes(b'unchanged')
  model_pause.set_paused(self.config,'whisper-spanish',True)
  model_pause.set_paused(self.config,'gemma-review',True)
  with self.assertRaises(model_pause.ModelPaused):model_pause.require(self.config,name='HiTZ/whisper-large-v3-es')
  model_pause.set_paused(self.config,'whisper-spanish',False)
  model_pause.require(self.config,name='HiTZ/whisper-large-v3-es')
  with self.assertRaises(model_pause.ModelPaused):model_pause.require(self.config,model_id='gemma-review')
  self.assertEqual(weight.read_bytes(),b'unchanged')
  self.assertEqual(model_pause.choices(self.config),{'whisper-spanish':False,'gemma-review':True})
 def test_default_paused_v2_can_be_resumed_by_user_without_assigning_an_active_role(self):
  with self.assertRaises(model_pause.ModelPaused):model_pause.require(self.config,name='large-v2')
  model_pause.set_paused(self.config,'whisper-large-v2',False)
  model_pause.require(self.config,name='large-v2')
  self.assertEqual(models_card._standard_function(self.models[1])[0],4)
 def test_each_model_has_a_csrf_protected_button_in_cards_and_table(self):
  with patch.dict('os.environ',{'SUBSYNQ_PIPELINE':'standard'}):
   html=models_card.render_models_page({'models':self.models},'test-token')
  self.assertEqual(html.count("action='/models/pause'"),2*len(self.models))
  self.assertEqual(html.count("name='token' value='test-token'"),2*len(self.models)+1)
  for model in self.models:self.assertEqual(html.count("name='id' value='"+model['id']+"'"),2)
  self.assertIn('Återuppta',html);self.assertIn('Ingen aktiv uppgift',html)
 def test_status_api_overlay_does_not_reenable_a_paused_model(self):
  model_pause.set_paused(self.config,'whisper-spanish',True)
  with patch.dict('os.environ',{'SUBSYNQ_PIPELINE':'standard'}):
   model=next(m for m in models_card.load_status(self.config)['models'] if m['id']=='whisper-spanish')
  self.assertTrue(model['paused']);self.assertFalse(model['enabled']);self.assertEqual(model['state'],'present')
 def test_pause_route_rejects_bad_tokens_ids_values_and_accepts_user_choice(self):
  with patch.object(server,'CONFIG',self.config),patch.object(server,'auth_settings',return_value=('', '')),patch.dict('os.environ',{'SUBSYNQ_PIPELINE':'standard'}):
   httpd=ThreadingHTTPServer(('127.0.0.1',0),server.Handler);thread=threading.Thread(target=httpd.serve_forever,daemon=True);thread.start()
   try:
    def post(data):
     client=http.client.HTTPConnection('127.0.0.1',httpd.server_port);client.request('POST','/models/pause',urlencode(data),{'Content-Type':'application/x-www-form-urlencoded'});response=client.getresponse();status=response.status;response.read();client.close();return status
    self.assertEqual(post({'id':'whisper-spanish','paused':'1','token':'bad'}),403)
    self.assertEqual(post({'id':'missing','paused':'1','token':server.SCAN_TOKEN}),400)
    self.assertEqual(post({'id':'whisper-spanish','paused':'maybe','token':server.SCAN_TOKEN}),400)
    self.assertEqual(post({'id':'whisper-spanish','paused':'1','token':server.SCAN_TOKEN}),303)
    self.assertTrue(model_pause.choices(self.config)['whisper-spanish'])
    self.assertEqual(post({'id':'whisper-spanish','paused':'0','token':server.SCAN_TOKEN}),303)
    self.assertFalse(model_pause.choices(self.config)['whisper-spanish'])
   finally:httpd.shutdown();httpd.server_close();thread.join()
 def test_every_model_role_is_checked_without_launching_another_model(self):
  require=model_pause.require
  with patch.object(worker,'STANDARD_PIPELINE',True),patch('model_pause.require',side_effect=lambda config,**kw:require(self.config,**kw)),patch.object(worker.MODEL_JOB,'model_pause_error',None,create=True):
   for model in self.models:
    model_pause.set_paused(self.config,model['id'],True)
    with self.subTest(model=model['id']),self.assertRaises(worker.JobCancelled):worker.require_active_model(name=model['name'])
    worker.MODEL_JOB.model_pause_error=None
 def test_paused_specialist_never_extracts_audio_or_loads_weights(self):
  model_pause.set_paused(self.config,'whisper-spanish',True);require=model_pause.require
  with patch.object(worker,'STANDARD_PIPELINE',True),patch('model_pause.require',side_effect=lambda config,**kw:require(self.config,**kw)),patch.object(worker.MODEL_JOB,'model_pause_error',None,create=True),patch.object(worker.subprocess,'run') as extract:
   models=Mock();region={'reader':{'kind':'whisper','name':'HiTZ/whisper-large-v3-es'}}
   with self.assertRaises(worker.JobCancelled):worker.read_language_region({},Path('media'),models,'cpu',region,Path('audio'))
   extract.assert_not_called();models.create_whisper.assert_not_called()
 def test_paused_vad_never_runs_or_silently_falls_back(self):
  model_pause.set_paused(self.config,'silero-vad',True);require=model_pause.require
  with patch.object(worker,'STANDARD_PIPELINE',True),patch('model_pause.require',side_effect=lambda config,**kw:require(self.config,**kw)),patch.object(worker.MODEL_JOB,'model_pause_error',None,create=True),patch.object(worker,'local_speech_timestamps') as infer:
   with self.assertRaises(worker.JobCancelled):worker.get_speech_timestamps([])
   infer.assert_not_called()
 def test_pause_survives_an_optional_caller_swallowing_the_first_error(self):
  model_pause.set_paused(self.config,'gemma-review',True);require=model_pause.require
  with patch.object(worker,'STANDARD_PIPELINE',True),patch('model_pause.require',side_effect=lambda config,**kw:require(self.config,**kw)),patch.object(worker.MODEL_JOB,'model_pause_error',None,create=True),patch.object(worker.urllib.request,'urlopen') as network:
   try:worker.call_ollama({'model':'gemma4:12b'})
   except RuntimeError:pass
   with self.assertRaises(worker.JobCancelled):worker.check_cancelled(-123)
   network.assert_not_called()
