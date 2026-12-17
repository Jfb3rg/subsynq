import sys
sys.path.insert(0,'/ai')
import unittest
import torch
from ctc_specialists import forced_path,text_tokens,greedy_items


class CTCLatticeChecks(unittest.TestCase):
    def logits(self,path,classes=6):
        result=torch.full((len(path),classes),-8.)
        for frame,index in enumerate(path):result[frame,index]=8.
        return result
    def test_ctc_blank_zero_and_repeated_tamil_signs_need_real_blank_frames(self):
        logits=self.logits([0,1,1,0,1,1,0])
        self.assertEqual(forced_path(logits,[1,1],0),[(1,3),(4,6)])
        with self.assertRaises(ValueError):forced_path(self.logits([1,1]),[1,1],0)
    def test_ctc_blank_at_end_and_native_mexican_word_boundaries(self):
        vocab={'h':0,'o':1,'l':2,'a':3,'|':4,'[PAD]':5}
        path=[5,0,0,1,5,2,3,4,1,2,3,5]
        items=greedy_items(self.logits(path),vocab,5,320)
        self.assertEqual([w['text'] for w in items],['hola','ola'])
        self.assertEqual([(w['start'],w['end']) for w in items],[(.02,.14),(.16,.22)])
    def test_tamil_marks_are_real_target_tokens_and_unknown_digits_are_not_deleted(self):
        tokens,words=text_tokens('கா கி',{'க':1,'ா':2,'ி':3,'|':4})
        self.assertEqual(tokens,[1,2,4,1,3]);self.assertEqual(words,[('கா',0,2),('கி',3,5)])
        with self.assertRaises(ValueError):text_tokens('கா 2026',{'க':1,'ா':2,'|':4})
    def test_all_target_letters_are_visited_and_native_word_time_order_is_kept(self):
        path=[0,1,1,0,2,0,3,3,0]
        spans=forced_path(self.logits(path),[1,2,3],0)
        self.assertEqual(spans,[(1,3),(4,5),(6,8)])
        self.assertTrue(all(a<b for a,b in spans))
    def test_nonfinite_or_empty_ctc_input_is_rejected(self):
        for logits,targets in [(torch.tensor([[float('nan'),0.]]),[1]),(torch.zeros((1,2)),[]),
                               (torch.zeros((1,2)),[0]),(torch.zeros((1,2)),[1,1])]:
            with self.assertRaises(ValueError):forced_path(logits,targets,0)


if __name__=='__main__':unittest.main()
