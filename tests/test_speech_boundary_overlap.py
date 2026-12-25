import unittest
import language_readers as readers
class SpeechBoundaryTests(unittest.TestCase):
 def test_native_word_crossing_detected_onset_retains_exact_text_and_times(self):
  region={'start':0.,'end':40.,'language':'es','reader':readers.READERS['es'],'speech_spans':[{'start':30.,'end':31.812}]}
  items=[{'text':'Esta','start':29.7,'end':30.18},{'text':'gente.','start':30.18,'end':30.42}]
  rows=readers.timed_rows({'text':'Esta gente.','items':items},region)
  self.assertEqual(rows[0]['source'],'Esta gente.');self.assertTrue(readers.offsets_hold(rows[0]))
  self.assertEqual([{k:v for k,v in w.items() if k not in ('source_start','source_end')} for w in rows[0]['asr_words']],items)
  self.assertNotIn('confirmed_source_words',rows[0])
 def test_silence_touching_or_outside_word_never_passes(self):
  region={'start':10.,'end':20.,'language':'en','reader':readers.READERS['en'],'speech_spans':[{'start':13.,'end':15.}]}
  for start,end in [(1.,2.),(2.,3.),(5.,6.)]:
   with self.subTest(start=start,end=end),self.assertRaisesRegex(ValueError,'negativt talkontrollerat'):
    readers.timed_rows({'text':'Word.','items':[{'text':'Word.','start':start,'end':end}]},region)
 def test_native_word_crossing_offset_retains_times_with_absolute_spans(self):
  region={'start':10.,'end':20.,'language':'en','reader':readers.READERS['en'],'speech_spans':[{'start':13.,'end':15.}]}
  rows=readers.timed_rows({'text':'Word.','items':[{'text':'Word.','start':4.9,'end':5.5}]},region)
  self.assertEqual((rows[0]['start'],rows[0]['end']),(14.9,15.5))
