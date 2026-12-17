import hashlib
import json
from unittest import TestCase
from unittest.mock import patch
import spanish_reader
import worker


def cue(text,reader='whisper-spanish',start=1.,end=7.,cue_id=0):
    words=[{'text':word,'start':start+i*.4,'end':start+i*.4+.3} for i,word in enumerate(text.split())]
    return {'id':cue_id,'start':start,'end':end,'source':text,'source_reader':reader,
            'source_language':'es','asr_source_sha256':hashlib.sha256(text.encode()).hexdigest(),
            'asr_words':words,'source_alignment':'qwen3-forced-aligner'}


class AutomaticSpanishTests(TestCase):
    original='vamos a visitar a mi primo mañana por la tarde'
    other='vamos a visitar a mi prima mañana por la tarde'

    def prepared(self,other=None):
        primary=cue(self.original)
        alternate=cue(other or self.other,'ctc-spanish-mx',start=1.05)
        plan={'spanish_alternative_rows':[alternate]}
        return spanish_reader.attach_alternatives([primary],plan),plan

    def run_choice(self,rows,answer):
        job={'id':-1300}
        with patch.object(worker,'update_job'),patch.object(worker,'check_cancelled'), \
                patch.object(worker,'call_ollama',return_value={'response':json.dumps({'rows':[answer]})}):
            chosen,decisions=spanish_reader.choose(worker,job,rows)
        return chosen,decisions

    def test_selected_alternative_keeps_its_own_words_times_reader_and_source_hash(self):
        rows,plan=self.prepared()
        chosen,decisions=self.run_choice(rows,{'id':0,'choice':'B','a_has_error':True})
        self.assertTrue(decisions[0]['applied'])
        result=chosen[0]
        self.assertEqual(result['source'],self.other)
        self.assertEqual(result['source_reader'],'ctc-spanish-mx')
        self.assertEqual(result['asr_words'],plan['spanish_alternative_rows'][0]['asr_words'])
        self.assertEqual(result['start'],1.05)
        self.assertEqual(result['asr_source_sha256'],hashlib.sha256(self.other.encode()).hexdigest())
        self.assertNotIn('_spanish_candidate',result)
        self.assertEqual(rows[0]['source'],self.original)

    def test_style_preference_without_an_error_cannot_change_primary(self):
        rows,_=self.prepared()
        chosen,decisions=self.run_choice(rows,{'id':0,'choice':'B','a_has_error':False})
        self.assertFalse(decisions[0]['applied'])
        self.assertEqual(chosen[0]['source_reader'],'whisper-spanish')
        self.assertEqual(chosen[0]['source'],self.original)

    def test_existing_word_deletion_guard_is_not_relaxed_for_the_mexican_model(self):
        rows,_=self.prepared('vamos a visitar a mi primo')
        chosen,decisions=self.run_choice(rows,{'id':0,'choice':'B','a_has_error':True})
        self.assertFalse(decisions[0]['applied'])
        self.assertEqual(chosen[0]['source'],self.original)

    def test_agreement_creates_no_new_uncertainty_or_model_call(self):
        rows,_=self.prepared(self.original.upper()+'.')
        with patch.object(worker,'call_ollama') as call,patch.object(worker,'check_cancelled'):
            chosen,decisions=spanish_reader.choose(worker,{'id':-1301},rows)
        call.assert_not_called()
        self.assertFalse(decisions);self.assertNotIn('source_unclear',chosen[0])

    def test_candidate_cannot_take_words_or_timing_from_neighbouring_language(self):
        primary=cue(self.original)
        english={**cue('Hello',start=8.,end=9.,cue_id=1),'source_reader':'parakeet-en-v2','source_language':'en'}
        other=cue(self.other,'ctc-spanish-mx',start=6.8,end=12.)
        other['asr_words']=[{'text':'otro','start':5.5,'end':8.2}]
        rows=spanish_reader.attach_alternatives([primary,english],{'spanish_alternative_rows':[other]})
        self.assertNotIn('alternatives',rows[0]);self.assertNotIn('alternatives',rows[1])

    def test_unavailable_or_invalid_chooser_keeps_primary_without_any_other_asr(self):
        for response in ('not json',json.dumps({'rows':[{'id':0,'choice':'Z','a_has_error':True}]})):
            rows,_=self.prepared()
            with patch.object(worker,'call_ollama',return_value={'response':response}),patch.object(worker,'check_cancelled'),patch.object(worker,'update_job'):
                chosen,decisions=spanish_reader.choose(worker,{'id':-1302},rows)
            self.assertEqual(chosen[0]['source'],self.original);self.assertFalse(decisions)

    def test_cross_window_alternative_words_with_overlapping_times_are_not_promoted(self):
        primary=cue(self.original)
        first=cue(self.other,'ctc-spanish-mx')
        first['asr_words'][1]['start']=first['asr_words'][0]['start']+.1
        rows=spanish_reader.attach_alternatives([primary],{'spanish_alternative_rows':[first]})
        self.assertNotIn('alternatives',rows[0])

    def test_two_choices_that_intrude_on_shared_gap_are_reverted_without_timing_edits(self):
        originals=[cue(self.original,end=5.),cue(self.original,start=6.,end=12.,cue_id=1)]
        first=cue(self.other,'ctc-spanish-mx',start=1.05)
        first['asr_words']=[{'text':w,'start':1.05+i*.3,'end':1.25+i*.3} for i,w in enumerate(self.other.split())]
        first['asr_words'][-1].update(start=3.9,end=5.8)
        second=cue(self.other,'ctc-spanish-mx',start=5.2,end=12.)
        second['asr_words']=[{'text':w,'start':7.+(i-1)*.3,'end':7.2+(i-1)*.3} for i,w in enumerate(self.other.split())]
        second['asr_words'][0].update(start=5.2,end=7.)
        rows=spanish_reader.attach_alternatives(originals,{'spanish_alternative_rows':[first,second]})
        answers=[{'id':i,'choice':'B','a_has_error':True} for i in (0,1)]
        with patch.object(worker,'call_ollama',return_value={'response':json.dumps({'rows':answers})}),patch.object(worker,'check_cancelled'),patch.object(worker,'update_job'):
            chosen,decisions=spanish_reader.choose(worker,{'id':-1304},rows)
        self.assertEqual(len(decisions),2)
        self.assertTrue(all(not d['applied'] and d['reason']=='specialist_timing_overlap' for d in decisions))
        self.assertEqual([(r['source'],r['start'],r['end'],r['source_reader']) for r in chosen],[(self.original,1.,5.,'whisper-spanish'),(self.original,6.,12.,'whisper-spanish')])

    def test_worker_dispatches_to_automatic_choice_without_generic_completion_or_v3(self):
        rows,plan=self.prepared();job={'id':-1303,'language_reader_plan':plan}
        with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(spanish_reader,'choose',return_value=(rows,[])) as choose, \
                patch.object(worker,'complete_cut_off_rows') as complete:
            worker.choose_between_readings(job,rows)
        choose.assert_called_once();complete.assert_not_called()
