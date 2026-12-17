from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock,patch
import worker
import language_readers

class CueTailTests(unittest.TestCase):
    def test_context_must_confirm_the_neighbors_and_the_exact_shorter_cue(self):
        from cue_tails import plans, supported_tail, unsettled_tail

        reader = language_readers.READERS['fr']
        info = {'source_language': 'fr', 'source_reader': reader['id']}
        words = [{'text': word, 'start': start, 'end': end} for word, start, end in (
            ('Je', 2., 2.2), ('comprends', 2.2, 2.5), ('bien,', 2.5, 2.8),
            ('vraiment', 2.9, 3.2), ('!', 3.2, 3.4))]
        rows = [
            {**info, 'id': 0, 'start': 1., 'end': 1.8, 'source': 'Ça suffit.'},
            {**info, 'id': 1, 'start': 2., 'end': 3.4, 'source': 'Je comprends bien, vraiment!', 'asr_words': words},
            {**info, 'id': 2, 'start': 3.4, 'end': 4.1, 'source': 'On avance.'}]
        routing = {'status': 'complete', 'whole_track_exhausted': True,
                   'strict_speech': [{'start': 1., 'end': 2.64}]}
        job = {'language_routing': routing, 'language_reader_plan': {'windows': [
            {'start': 0., 'end': 5., 'reader': reader}]}}
        plan, = plans(job, rows)
        spoken = [('Ça', .15, .3), ('suffit.', .3, .95), ('Je', 1.15, 1.35),
                  ('comprends', 1.35, 1.65), ('bien!', 1.65, 1.95), ('On', 2.55, 2.7), ('avance.', 2.7, 3.25)]
        raw = {'text': 'Ça suffit. Je comprends bien! On avance.', 'items': [
            {'text': word, 'start': start, 'end': end} for word, start, end in spoken]}
        repaired = supported_tail(plan, raw, {'text': raw['text']})
        self.assertEqual((repaired['source'], repaired['end']), ('Je comprends bien!', 2.8))
        self.assertIsNone(supported_tail(plan, raw, {'text': 'Ça suffit. Je comprends bien, vraiment! On avance.'}))
        self.assertIsNone(supported_tail(plan, raw, {'text': 'Ça suffit. Je comprends bien! On arrête.'}))
        different = {'text': 'Ça suffit. Je comprends bien! Chut, on avance.'}
        self.assertTrue(unsettled_tail(plan, different, raw))
        self.assertFalse(unsettled_tail(plan, different, {'text': 'Ça suffit. Je comprends bien! On arrête.'}))
        routing['strict_speech'].append({'start': 3.01, 'end': 3.16})
        self.assertEqual(list(plans(job, rows)), [])


class SpecialistRereadTests(unittest.TestCase):
 def row(self):
  return {'id':1,'start':3.,'end':4.,'source':'Palabra.','source_language':'es','source_reader':'whisper-spanish'}
 def job(self,media):
  return {'id':-730,'media_path':str(media),'language_reader_plan':{'status':'complete','windows':[
   {'start':0.,'end':1.,'reader':None,'skip_nonspeech':True},
   {'start':1.,'end':8.,'language':'es','reader':dict(language_readers.READERS['es'])}]}}
 def run_review(self,job,rows,read,operation=None):
  with ExitStack() as stack:
   stack.enter_context(patch.object(worker,'STANDARD_PIPELINE',True))
   stack.enter_context(patch.object(worker,'REREAD_ENABLED',True))
   stack.enter_context(patch.object(worker,'SECOND_READER_ENABLED',False,create=True))
   stack.enter_context(patch.object(worker,'SOURCE_VOTE_ENABLED',False,create=True))
   stack.enter_context(patch.object(worker.MODEL_JOB,'device','cpu',create=True))
   for name in ['release_language_model_before_asr','release_cloud_gpu_memory','check_cancelled','update_job']:
    stack.enter_context(patch.object(worker,name))
   old=stack.enter_context(patch.object(worker,'reread_readings',side_effect=AssertionError('legacy ASR')))
   v3=stack.enter_context(patch.object(worker,'reread_whisper',side_effect=AssertionError('generic Whisper')))
   session=Mock();stack.enter_context(patch.object(worker,'SequentialASRModels',return_value=session))
   stack.enter_context(patch.object(worker,'read_language_region',side_effect=read))
   result=operation() if operation else worker.reread_flagged_rows(job,rows,[1])
   old.assert_not_called();v3.assert_not_called()
   return result,session
 def test_selected_specialist_reads_audio_without_source_change_or_fake_votes(self):
  with tempfile.TemporaryDirectory() as temp:
   media=Path(temp)/'media';media.touch();job=self.job(media);rows=[self.row()];before=deepcopy(rows)
   calls=[]
   def read(job,media,session,device,region,clip):
    calls.append((device,region));return {'text':'Otra.','items':[{'text':'Otra.','start':2.1,'end':2.8}]}
   changed,session=self.run_review(job,rows,read)
   self.assertEqual(changed,[]);self.assertEqual(rows,before)
   self.assertEqual(calls[0][0],'cpu');self.assertEqual(calls[0][1]['reader']['id'],'whisper-spanish')
   record=job['reread_rows'][0];self.assertEqual(record['raw_reading']['text'],'Otra.')
   self.assertFalse(record['independent_confirmation']);self.assertEqual(len(record['readings']),1)
   session.close.assert_called()
 def test_missing_specialist_never_substitutes_v3_or_v2(self):
  with tempfile.TemporaryDirectory() as temp:
   media=Path(temp)/'media';media.touch();job=self.job(media);rows=[{**self.row(),'source_language':'xx'}];read=Mock()
   self.run_review(job,rows,read);read.assert_not_called();self.assertIn('error',job['reread_rows'][0])
 def test_failed_specialist_keeps_raw_evidence_and_uncertainty(self):
  with tempfile.TemporaryDirectory() as temp:
   media=Path(temp)/'media';media.touch();job=self.job(media);rows=[self.row()];before=deepcopy(rows)
   self.run_review(job,rows,Mock(return_value={'text':'Otra.','items':[]}))
   self.assertEqual(rows,before);self.assertIn('error',job['reread_rows'][0]);self.assertIn('raw_reading',job['reread_rows'][0])
 def test_withdrawn_text_finding_is_not_permanently_locked_by_old_family_rules(self):
  with tempfile.TemporaryDirectory() as temp:
   media=Path(temp)/'media';media.touch();job=self.job(media);rows=[{**self.row(),'id':i} for i in range(1,5)]
   with patch.object(worker,'assess_source_quality',side_effect=[worker.BrokenSourceRows('Unclear',[1]),None]),patch.object(worker,'kana_review_ids',return_value=[]),patch.object(worker,'one_word_review_ids',return_value=[]):
    result,_=self.run_review(job,rows,Mock(return_value={'text':'Palabra.','items':[{'text':'Palabra.','start':2.1,'end':2.8}]}),lambda:worker.assess_source_with_reread(job,rows))
   self.assertNotIn(1,job['source_reread']['still_unclear']);self.assertEqual(rows[0]['source'],'Palabra.');self.assertEqual(job['source_reread']['withdrawn_text_findings'],[1]);self.assertFalse(job['source_reread']['confirmed_by_reread'])
 def test_translation_retry_routes_to_same_specialist(self):
  with tempfile.TemporaryDirectory() as temp:
   media=Path(temp)/'media';media.touch();job=self.job(media);rows=[self.row()];translated=[{**rows[0],'sv':'Ord.'}]
   with patch.object(worker,'restore_source_punctuation'),patch.object(worker,'translate',return_value=translated),patch.object(worker,'review_and_save_translation',side_effect=[worker.SourceQualityError('Unclear'),None]),patch.object(worker,'refused_translations',return_value={1:['Fel']}),patch.object(worker,'approved_retry_rows',return_value={}),patch.object(worker,'rows_to_reread',return_value=[1]),patch.object(worker,'retry_translation',return_value=translated),patch.object(worker,'QUALITY_REPORTS',Path(temp)):
    result,_=self.run_review(job,rows,Mock(return_value={'text':'Otra.','items':[{'text':'Otra.','start':2.1,'end':2.8}]}),lambda:worker.translate_and_review(job,rows))
   self.assertEqual(result,translated);self.assertEqual(job['reread_rows'][0]['reader'],'whisper-spanish');self.assertEqual(rows[0]['source'],'Palabra.')
 def test_paused_model_is_shown_as_paused_without_removing_it(self):
  import models_card
  self.assertEqual(models_card._state_text({'id':'whisper-large-v2','state':'present','paused':True},'sv'),'Pausad')
 def test_second_audit_still_doubts_matching_specialist_source(self):
  with tempfile.TemporaryDirectory() as temp:
   media=Path(temp)/'media';media.touch();job=self.job(media);rows=[{**self.row(),'id':i} for i in range(1,5)]
   def audit(*args,broken=None,**kw):
    broken.append(1)
   with patch.object(worker,'assess_source_quality',side_effect=audit),patch.object(worker,'kana_review_ids',return_value=[]),patch.object(worker,'one_word_review_ids',return_value=[]):
    result,_=self.run_review(job,rows,Mock(return_value={'text':'Palabra.','items':[{'text':'Palabra.','start':2.1,'end':2.8}]}),lambda:worker.assess_source_with_reread(job,rows))
   self.assertEqual(result,[1]);self.assertFalse(job['source_reread']['withdrawn_text_findings'])
 def test_real_word_conflicts_still_trigger_existing_one_third_limit(self):
  with tempfile.TemporaryDirectory() as temp:
   media=Path(temp)/'media';media.touch();job=self.job(media);rows=[{**self.row(),'id':i} for i in range(1,5)]
   with patch.object(worker,'assess_source_quality',side_effect=[worker.BrokenSourceRows('Unclear',[1,2]),None]),patch.object(worker,'kana_review_ids',return_value=[]),patch.object(worker,'one_word_review_ids',return_value=[]):
    with self.assertRaises(worker.BrokenSourceRows):
     self.run_review(job,rows,Mock(return_value={'text':'Otra.','items':[{'text':'Otra.','start':2.1,'end':2.8}]}),lambda:worker.assess_source_with_reread(job,rows))
   self.assertEqual(job['source_reread']['unresolved_specialist_findings'],[1,2]);self.assertEqual(rows[0]['source'],'Palabra.')
