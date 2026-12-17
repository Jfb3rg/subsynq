import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from speech_inventory import check_pause_words


def cue(text, a, b):
    return {'source':text,'start':a,'end':b,'asr_words':[{'text':text,'start':a,'end':b}]}


class PauseWords(unittest.TestCase):
    def run_case(self, early_read, late_read, *, punctuation='', speech=False, device='cpu'):
        early, late = cue('Kom'+punctuation,1,1.4),cue('hit nu',6,7)
        rows=[early,late]
        record={'rows':list(rows),'owner_start':0,'owner_end':10,'reader':{'id':'specialist','kind':'whisper'},'end':10}
        spans=[{'start':6,'end':7}]
        if speech:
            spans.append({'start':1,'end':1.4})
        worker=Mock()
        plan={}
        with patch('speech_inventory.timed_rows', side_effect=[early_read,late_read]):
            check_pause_words(worker,{},None,Mock(),device,None,[],{},rows,plan,Path('.'))
            check_pause_words(worker,{'id':1},None,Mock(),device,None,[record],{'speech':spans,'strict_speech':spans},rows,plan,Path('.'))
        for index, call in enumerate(worker.read_language_region.call_args_list):
            self.assertEqual(bool(call.args[4].get("no_vad")), index == 1)
            self.assertEqual(call.args[3], device)
        return rows,plan

    def test_short_exclamation_and_detected_speech_untouched(self):
        for options in ({'punctuation':'!'},{'speech':True}):
            rows,plan=self.run_case([],[],**options)
            self.assertEqual(len(rows),2)
            self.assertFalse(plan)

    def test_repeated_word_or_unconfirmed_phrase_kept(self):
        for early,late in [([cue('Kom',1,1.4)],[]),([],[])]:
            rows,plan=self.run_case(early,late)
            self.assertEqual(len(rows),2)
            self.assertTrue(rows[0]['pause_word_uncertain'])

    def test_both_devices_require_same_measured_word_and_anchor(self):
        phrase=cue('Kom hit nu',5.7,7)
        phrase['asr_words']=[cue('Kom',5.7,6)['asr_words'][0]]
        for device in ('cpu','cloud-gpu'):
            rows,plan=self.run_case([], [phrase],device=device)
            self.assertEqual(rows,[phrase])
            self.assertEqual(plan['pause_word_checks'][0]['status'],'moved')
