import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

sys.path[:0] = ['/app','/ai']
from test_word545 import cue, words
import dev1_word_check as wc
import worker
from doubtful_report import quality_section


class DiagnosticTiming(unittest.TestCase):
    def test_confidence_and_bounds_are_distinct(self):
        word = NS(word='hej',start=0.,end=.6,probability=.49)
        segment = NS(words=[word])
        self.assertEqual(wc.measured_words(segment,1.,2.,1.),([dict(text='hej',start=1.,end=1.6)],'word_confidence'))
        self.assertFalse(wc.aligned(segment,1.,2.,1.))
        self.assertEqual(wc.measured_words(segment,1.,2.,.99),([], 'word_bounds'))
        self.assertEqual(wc.measured_words(NS(words=[]),1.,2.,1.),([], 'word_times_missing'))
        word.probability=.5
        self.assertTrue(wc.aligned(segment,1.,2.,1.))

    def observe(self, items, *, paused=False, valid=False, text='blue sea', enabled=True):
        row=cue('blue sky',lang='no')
        rec=dict(status='unconfirmed',witness='qwen3-asr',witness_family='qwen',witness_window=[1.,2.],
                 measurement='word_confidence',start=1.,end=2.)
        job={}
        answer=dict(language='en',detected='English',text=text,items=items)
        times=words('blue sea')
        with patch.dict(os.environ, SUBSYNQ_DEV_WORD_TIMING='1' if enabled else '0'), \
                patch.object(wc,'MODE','apply'), patch.object(wc,'_paused',return_value=paused), \
                patch.object(wc,'read_witness',return_value=answer) as read:
            wc.guarded(worker,job,None,'cpu',[row],row,rec,'x',('blue sea','en',times if valid else []),
                       diagnostic=None if valid else times)
        self.assertEqual(read.call_args.args[4], 'qwen3-asr' if paused or not enabled else 'qwen-timed')
        self.assertNotIn('_word_proposals',job)
        self.assertEqual(row['source'],'blue sky')
        return rec

    def test_agreement_with_weak_word_stays_manual(self):
        rec=self.observe(words('blue sea',0.,1.))
        self.assertEqual((rec['status'],rec['decision']),('timing_uncertain','matched_times_low_confidence'))
        checks=worker.display_checks({'language_reader_plan':{'word_checks':[rec]}})
        for lang,label in [('sv','låg ordsäkerhet'),('en','low word confidence')]:
            self.assertIn(label,quality_section({'quality_checks':checks},lang))

    def test_partial_or_disjoint_alignment(self):
        for valid in (False,True):
            self.assertEqual(self.observe(words('blue',0.,.5),valid=valid)['decision'],'times_incomplete')
            self.assertEqual(self.observe(words('blue sea',.6,1.),valid=valid)['decision'],'times_disagree')

    def test_paused_aligner_or_conflicting_text(self):
        self.assertEqual(self.observe([],enabled=False)['decision'],'word_confidence')
        self.assertEqual(self.observe([],paused=True)['decision'],'aligner_paused')
        self.assertEqual(self.observe([],text='blue sky')['status'],'disagreement')

    def test_report_contains_only_checked_interval(self):
        entry=dict(start=1.,end=2.,status='unresolved',reason='disagreement',conflict_start=1.25,
                   conflict_end=1.5,specialist='private text')
        job={'language_reader_plan':{'weak_checks':[entry]}}
        checks=worker.display_checks(job)
        self.assertNotIn('private text',str(checks))
        for lang,label in [('sv','Lyssna vid'),('en','Listen at')]:
            self.assertIn(label+' 00:01.250–00:01.500',quality_section({'quality_checks':checks},lang))
        entry['owner_start']=None
        self.assertNotIn('conflict_start',worker.display_checks(job)[0])
        entry.pop('owner_start')
        entry['conflict_end']=float('nan')
        self.assertNotIn('conflict_start',worker.display_checks(job)[0])
