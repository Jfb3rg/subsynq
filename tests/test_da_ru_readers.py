import unittest
import language_readers as readers
import models_card
class DanishRussianTests(unittest.TestCase):
 def test_specialists_follow_the_language_map(self):
  regions=[{'start':0,'end':10,'language':'da','status':'candidate'},{'start':10,'end':20,'language':'ru','status':'candidate'}]
  original=repr(regions)
  result=readers.plan({'status':'complete','duration_seconds':20,'regions':regions})
  self.assertEqual([r['reader']['id'] for r in result],['whisper-danish','whisper-russian']);self.assertEqual(repr(regions),original)
 def test_exact_source_and_native_times(self):
  for language,text in [('da','Godmorgen verden.'),('ru','Доброе утро.')]:
   words=text.split();items=[{'text':w,'start':i+.1,'end':i+.8} for i,w in enumerate(words)]
   region={'start':0,'end':10,'language':language,'reader':readers.READERS[language]}
   rows=readers.timed_rows({'text':text,'items':items},region)
   self.assertEqual(rows[0]['source'],text);self.assertTrue(readers.offsets_hold(rows[0]))
   self.assertEqual([{k:v for k,v in w.items() if k not in ('source_start','source_end')} for w in rows[0]['asr_words']],items)
   with self.assertRaises(ValueError):readers.timed_rows({'text':text,'items':[{**items[0],'end':.1},items[1]]},region)
 def test_same_pinned_cpu_cloud_profile_and_gui_function(self):
  for language,id in [('da','whisper-danish'),('ru','whisper-russian')]:
   reader=readers.READERS[language]
   self.assertTrue(reader['cloud_reader']);self.assertEqual(len(reader['revision']),40)
   self.assertTrue(reader['local_path'].startswith('/models/hf-files/'))
   self.assertEqual(models_card._standard_function({'id':id})[0],1)
