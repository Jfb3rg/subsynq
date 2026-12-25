from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock,patch
import language_readers
import chinese_reader
from specialist_reread import unresolved_specialist_rows
import worker
import io
import wave

class TextFindingTests(TestCase):
 def evidence(self):
  row={'id':1,'source':'Palabra.','source_reader':'whisper-spanish','source_language':'es',
       'start':0.,'end':1.,'asr_words':[dict(text='Palabra.',start=.1,end=.8)]}
  record={'id':1,'current':'Palabra.','reader':'whisper-spanish','start':0.,'end':1.,'native_rows':[deepcopy(row)],
          'readings':[{'name':'whisper-spanish','text':'Palabra.'}]}
  return row,record
 def test_matching_single_specialist_can_support_withdrawal_without_independent_confirmation(self):
  row,r=self.evidence();before=deepcopy((row,r))
  self.assertEqual(unresolved_specialist_rows([row],[r],[1]),set());self.assertEqual((row,r),before)
 def test_word_conflict_missing_failed_stale_or_wrong_model_stays_unresolved(self):
  row,r=self.evidence()
  for records in [[],[{**r,'error':'failed'}],[{**r,'current':'Stale.'}],[{**r,'native_rows':[]}],[{**r,'native_rows':[{'source':'Palabra.'}]}],
   [{**r,'reader':'large-v3'}],[{**r,'readings':[{'name':'whisper-spanish','text':'Otra.'}]}],
   [r,{**r,'error':'other context failed'}]]:
   with self.subTest(records=records):self.assertEqual(unresolved_specialist_rows([row],records,[1]),{1})
 def test_both_changed_source_and_zero_text_do_not_clear_finding(self):
  row,r=self.evidence()
  self.assertEqual(unresolved_specialist_rows([{**row,'source':'Changed.'}],[r],[1]),{1})
  self.assertEqual(unresolved_specialist_rows([{**row,'source':''}],[{**r,'current':''}],[1]),{1})

class AllSpecialistsTests(TestCase):
 def test_every_registered_specialist_is_dispatched_by_language_without_mapper_words(self):
  texts={'it':'Buongiorno.','en':'Hello.','sv':'Hej.','no':'Hei.','nn':'Eg heiter Kari.','fr':'Bonjour.','de':'Hallo.','es':'Hola.','da':'Hej.','ru':'Привет.','ja':'こんにちは。','ta':'தமிழ்','hi':'नमस्ते','zh':'你好。','yue':'你好呀。'}
  for language,reader in language_readers.READERS.items():
   with self.subTest(language=language):
    text=texts[language];result={'text':text,'items':[{'text':text,'start':.2,'end':.8}]}
    region={'start':0.,'end':2.,'language':language,'reader':reader}
    model=Mock();segment=SimpleNamespace(start=.2,end=.8,text=text,words=[SimpleNamespace(word=text,start=.2,end=.8)])
    model.transcribe.return_value=([segment],SimpleNamespace())
    session=Mock();session.create_whisper.return_value=model
    session.qwen.return_value={**result,'device':'cpu','reader':reader['id']}
    audio=io.BytesIO()
    with wave.open(audio,'wb') as wav:
     wav.setparams((1,2,16000,0,'NONE','not compressed'));wav.writeframes(bytes(32000))
    with patch.object(worker,'QWEN_ASR_URL','http://qwen-asr:8091'),patch.object(Path,'read_bytes',return_value=audio.getvalue()),patch.object(worker,'require_active_model'),patch.object(worker.subprocess,'run'),patch.object(worker,'release_cloud_gpu_memory'),patch.object(chinese_reader,'read',return_value=result):
     heard=worker.read_language_region({},Path('media'),session,'cpu',region,Path('clip.wav'))
    rows=language_readers.timed_rows(heard,region)
    self.assertEqual(rows[0]['source'],text);self.assertEqual(rows[0]['source_reader'],reader['id'])
    if reader['kind']=='whisper':
     self.assertEqual(session.create_whisper.call_args.args[0],reader.get('local_path',reader['name']))
     self.assertEqual(session.create_whisper.call_args.kwargs['device'],'cpu')
    else:session.create_whisper.assert_not_called()
 def test_tamil_text_without_real_word_times_is_not_a_ready_subtitle(self):
  region={'start':0.,'end':2.,'language':'ta','reader':language_readers.READERS['ta']}
  with self.assertRaisesRegex(ValueError,'tidsatta ord'):
   language_readers.timed_rows({'text':'தமிழ்','items':[]},region)
 def test_no_primary_is_generic_v3_or_v2_and_no_unsupported_language_is_guessed(self):
  for reader in language_readers.READERS.values():self.assertNotIn(reader['name'],('large-v3','large-v2'))
  for language in ['ar','uk']:
   with self.assertRaises(ValueError):language_readers.plan({'status':'complete','duration_seconds':2.,'regions':[{'start':0.,'end':2.,'language':language,'status':'candidate'}]})

 def test_dispatch_rejects_a_wrong_language_or_changed_model_before_extracting(self):
  for language,reader in [('fr',language_readers.READERS['en']),
                          ('no',language_readers.READERS['fr']),
                          ('fr',{**language_readers.READERS['fr'],'name':'large-v3'}),
                          ('fr',language_readers.GENERALIST)]:
   with self.subTest(language=language,reader=reader['id']), \
        patch.object(worker,'require_active_model'), patch.object(worker.subprocess,'run') as extract:
    models=Mock()
    region={'start':0.,'end':2.,'language':language,'reader':reader}
    with self.assertRaisesRegex(ValueError,'språkplanen'):
     worker.read_language_region({},Path('original'),models,'cpu',region,Path('clip'))
    extract.assert_not_called()
    self.assertEqual(models.mock_calls,[])

class SpecialistLanguageContextTests(TestCase):
 def test_audit_receives_each_specialists_language_without_single_majority_or_word_approval(self):
  import hashlib
  rows=[{'id':1,'source':'Hello.','source_language':'en','source_reader':'parakeet-en-v2'},
        {'id':2,'source':'Bonjour.','source_language':'fr','source_reader':'whisper-french'}]
  for row in rows:row['asr_source_sha256']=hashlib.sha256(row['source'].encode()).hexdigest()
  with patch.object(worker,'STANDARD_PIPELINE',True):context=worker.source_audit_language_context({},rows)
  self.assertEqual(context['verified_local_languages'],{'1':'en','2':'fr'});self.assertIsNone(context['base_language'])
  self.assertFalse(context['source_words_approved'])
  import json
  request={'prompt':json.dumps({'rows':[]}), 'system':'Audit.'}
  worker.add_source_language_context(request,rows,context)
  self.assertIn('no single base language',request['system']);self.assertNotIn('confirmed base language',request['system'])
 def test_changed_text_or_wrong_specialist_never_inherits_old_audio_language_proof(self):
  import hashlib
  good={'id':1,'source':'Hola.','source_language':'es','source_reader':'whisper-spanish',
        'asr_source_sha256':hashlib.sha256(b'Hola.').hexdigest()}
  for row in [{**good,'source':'Changed.'},{**good,'source_reader':'large-v3'},{**good,'source_language':'xx'}]:
   with self.subTest(row=row),patch.object(worker,'STANDARD_PIPELINE',True):
    self.assertIsNone(worker.source_audit_language_context({},[row]))

class WholeTrackSelectionTests(TestCase):
 def tracks(self):
  return [{'index':1,'language':'fr','default':True,'channels':6},
          {'index':2,'language':'en','default':False,'channels':2},
          {'index':3,'language':'sv','default':False,'channels':2}]
 def test_default_track_does_not_change_to_english_or_swedish_before_whole_file(self):
  with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'probe_media',return_value={'audio':self.tracks()}),patch.object(worker,'read_track_language',side_effect=AssertionError('old short probe')) as probe:
   job={};choice=worker.select_audio_track(job,Path('media'),Mock(),100.,'/tmp')
  self.assertEqual(choice['index'],1);self.assertIsNone(choice['language']);self.assertEqual(choice['readings'],{});probe.assert_not_called()
 def test_explicit_track_wins_and_old_probe_cache_is_not_used_as_language_map(self):
  job={'audio_track':2,'audio_choice':{'index':3,'method':'tag','readings':{'old':'short language probes'}}}
  with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'probe_media',return_value={'audio':self.tracks()}),patch.object(worker,'read_track_language',side_effect=AssertionError('probe')):
   choice=worker.select_audio_track(job,Path('media'),Mock(),100.,'/tmp')
  self.assertEqual(choice['index'],2);self.assertEqual(choice['selection_scope'],'metadata_without_language_probes')
  self.assertEqual(choice['readings'],{})
 def test_commentary_is_skipped_unless_user_explicitly_selects_it(self):
  tracks=self.tracks();tracks[0]['commentary']=True
  self.assertEqual(language_readers.choose_full_audio_track(tracks)['index'],2)
  self.assertEqual(language_readers.choose_full_audio_track(tracks,1)['index'],1)
 def test_stale_manual_and_previous_explicit_choice_are_handled_without_audio_probes(self):
  self.assertTrue(language_readers.choose_full_audio_track(self.tracks(),99)['stale_manual'])
  job={'audio_choice':{'index':2,'method':'manual'}}
  with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'probe_media',return_value={'audio':self.tracks()}):
   self.assertEqual(worker.select_audio_track(job,Path('media'),None,100.,'/tmp')['index'],2)
 def test_current_track_choice_and_replaced_media_override_saved_metadata_choice(self):
  old=language_readers.choose_full_audio_track(self.tracks(),1)
  with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'probe_media',return_value={'audio':self.tracks()}):
   job={'audio_choice':old,'audio_track':2}
   self.assertEqual(worker.select_audio_track(job,Path('media'),None,100.,'/tmp')['index'],2)
   job={'audio_choice':{**old,'method':'manual','index':2},'audio_track':None}
   self.assertEqual(worker.select_audio_track(job,Path('media'),None,100.,'/tmp')['index'],1)
  with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'probe_media',return_value={'audio':[{'index':5,'default':True}]}):
   self.assertEqual(worker.select_audio_track({'audio_choice':old},Path('changed'),None,100.,'/tmp')['index'],5)
 def test_standard_track_label_does_not_claim_a_swedish_english_language_search(self):
  choice=language_readers.choose_full_audio_track(self.tracks())
  label=worker.audio_track_label(choice)
  self.assertIn('filens standardspår',label);self.assertNotIn('svenska eller engelska',label)
