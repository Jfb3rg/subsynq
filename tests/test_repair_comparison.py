import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import worker
from repair_comparison import select_repairs
from translation_retry_evidence import approved_rows, rejected_wordings


def row(i, text='Det stämmer.'):
    return {'id':i,'start':float(i),'end':i+.8,'source':'That is correct.',
            'sv':text,'source_reader':'parakeet-en-v2','source_language':'en',
            'asr_words':[{'text':'That','start':float(i),'end':i+.2}]}


def answer(ids, choice='b'):
    return {'done_reason':'stop','response':json.dumps({'rows':[
        {'id':i,'a_acceptable':choice in ('a','equivalent'),
         'b_acceptable':choice in ('b','equivalent'),
         'evidence_sufficient':choice!='uncertain',
         'reason':'The selected version preserves the actual source meaning.'} for i in ids]})}


class RepairComparisonTests(unittest.TestCase):
    def uncertain_report(self):
        rows=[{**row(1),'source_unclear':True}]
        audit={'ids':[1],'bad_ids':[],'flags':[],'reviewed_rows':copy.deepcopy(rows),
               'comparisons':[{'id':1,'source_meaning':'Uncertain speech.',
                    'target_meaning':'A translation of uncertain speech.',
                    'meaning_preserved':False,'scope_preserved':True}],
               'unclear_source_kept':[{'id':1,'category':'source_uncertain'}]}
        report={'rows':rows,'focused_review':True,'reviews':[audit]}
        sources=[{k:v for k,v in r.items() if k!='sv'} for r in rows]
        return report,sources,copy.deepcopy(rows)

    def test_already_tolerated_source_only_warning_is_reused_with_its_warning(self):
        report,sources,rows=self.uncertain_report()
        result=approved_rows(report,sources,rows)
        self.assertEqual(result,{1:rows[0]});self.assertTrue(result[1]['source_unclear'])
        self.assertEqual(rejected_wordings(report),{})

    def test_source_warning_does_not_clear_target_errors_scope_errors_or_remaining_findings(self):
        for issue in ('meaning','grammar','scope','remaining','missing_warning','missing_source_status','changed_source_status'):
            with self.subTest(issue=issue):
                report,sources,rows=self.uncertain_report();audit=report['reviews'][0]
                if issue in ('meaning','grammar'):
                    audit['flags']=[{'id':1,'category':issue}];audit['bad_ids']=[1]
                elif issue=='scope':audit['comparisons'][0]['scope_preserved']=False
                elif issue=='remaining':report['remaining_findings']={'hard':[1]}
                elif issue=='missing_warning':audit.pop('unclear_source_kept')
                elif issue=='missing_source_status':audit['reviewed_rows'][0].pop('source_unclear')
                elif issue=='changed_source_status':sources[0]['source_unclear']=False
                self.assertEqual(approved_rows(report,sources,rows),{})

    def run_compare(self, before, after, replies, **options):
        calls=[];records=[]
        def call(req):
            calls.append(copy.deepcopy(req));return replies[len(calls)-1]
        result=select_repairs(before,after,{r['id'] for r in before},key='sv',language='Swedish',
            model='reviewer',call=call,record=records.append,**options)
        return result,calls,records

    def test_refused_row_does_not_authorise_a_tied_replacement(self):

        before=[row(1,'Hej, Jump!')];after=[{**before[0],'sv':'Hallå, Jump!'}]
        result,_,records=self.run_compare(before,after,[answer([1],'equivalent'),answer([1],'equivalent')],refused={1})
        self.assertEqual(result,before);self.assertEqual(records[0]['adopted_ids'],[]);self.assertEqual(records[0]['refused_ids'],[1])
        self.assertFalse(records[0]['approves_subtitle'])

    def test_without_the_review_having_refused_it_an_equivalent_wording_still_keeps_the_original(self):
        before=[row(1,'Hej, Jump!')];after=[{**before[0],'sv':'Hallå, Jump!'}]
        for options in ({},{'refused':set()},{'refused':{2}}):
            with self.subTest(options=options):
                result,_,records=self.run_compare(before,after,[answer([1],'equivalent'),answer([1],'equivalent')],**options)
                self.assertEqual(result,before);self.assertEqual(records[0]['adopted_ids'],[])

    def test_a_refused_row_never_takes_a_wording_that_is_not_acceptable_in_both_orderings_or_on_thin_evidence(self):
        before=[row(1,'Hej, Jump!')];after=[{**before[0],'sv':'Hallå, Jump!'}]
        cases={'only the original acceptable first':[answer([1],'a'),answer([1],'b')],
               'only the proposal acceptable in one ordering':[answer([1],'equivalent'),answer([1],'b')],
               'neither acceptable':[answer([1],'neither'),answer([1],'neither')],
               'insufficient evidence':[answer([1],'uncertain'),answer([1],'uncertain')],
               'insufficient evidence in one ordering':[answer([1],'equivalent'),answer([1],'uncertain')]}
        for name,replies in cases.items():
            with self.subTest(name=name):
                result,_,records=self.run_compare(before,after,replies,refused={1})
                self.assertEqual(result,before);self.assertEqual(records[0]['adopted_ids'],[])

    def test_adjacent_edits_are_adopted_together_so_a_neighbour_that_is_not_refused_holds_back_the_pair(self):
        before=[row(1,'Hej, Jump!'),row(2,'Det stämmer.')];after=[{**b,'sv':b['sv']+' Ny.'} for b in before]
        result,_,records=self.run_compare(before,after,[answer([1,2],'equivalent'),answer([1,2],'equivalent')],refused={1})
        self.assertEqual(result,before);self.assertEqual(records[0]['adopted_ids'],[])
        result,_,records=self.run_compare(before,after,[answer([1,2],'equivalent'),answer([1,2],'equivalent')],refused={1,2})
        self.assertEqual(result,before)
        result,_,_=self.run_compare(before,after,[answer([1,2],'b'),answer([1,2],'a')],refused={1,2})
        self.assertEqual(result,after)

    def test_the_worker_hands_the_refused_rows_to_the_comparison_but_never_a_row_with_unclear_source(self):
        before=[row(1,'Hej, Jump!'),{**row(2,'Hej, hoppa!'),'source_unclear':True}]
        before.insert(1, row(3, 'Bakgrund.'))
        proposed=[{**b,'sv':b['sv']+' Ny.'} if b['id'] != 3 else b for b in before]
        seen={}
        def spy(b,a,ids,**kw):
            seen.update(kw);return b
        with patch.object(worker,'STANDARD_PIPELINE',True),patch('repair_comparison.select_repairs',side_effect=spy):
            worker.compare_repair_proposal({'id':1},before,proposed,{1,2},refused={1,2})
        self.assertEqual(seen['refused'],{1})

    def test_both_orderings_must_show_real_improvement_and_metadata_stays_exact(self):
        before=[row(1,'Det är fel.')];after=[{**before[0],'sv':'Det stämmer.'}]
        original=copy.deepcopy((before,after))
        result,calls,records=self.run_compare(before,after,[answer([1],'b'),answer([1],'a')])
        self.assertEqual(result,after);self.assertEqual((before,after),original)
        a,b=[json.loads(c['prompt'])['rows'][0] for c in calls]
        self.assertEqual((a['a'],a['b']),(b['b'],b['a']))
        self.assertEqual(records[0]['adopted_ids'],[1]);self.assertFalse(records[0]['approves_subtitle'])
        self.assertNotIn('reviewer reason',calls[0]['prompt'])

    def test_equivalent_style_changes_keep_the_original(self):
        before=[row(1)];after=[{**before[0],'sv':'Det är korrekt.'}]
        result,_,records=self.run_compare(before,after,[answer([1],'equivalent')]*2)
        self.assertEqual(result,before);self.assertEqual(records[0]['adopted_ids'],[])

    def test_disagreement_or_uncertainty_does_not_approve_a_change(self):
        before=[row(1)];after=[{**before[0],'sv':'En annan text.'}]
        for responses in ([answer([1],'b')]*2,[answer([1],'uncertain')]*2,[answer([1],'neither')]*2):
            with self.subTest(responses=responses):
                result,_,_=self.run_compare(before,after,responses)
                self.assertEqual(result,before)

    def test_invalid_or_incomplete_verdict_keeps_original_without_approval(self):
        before=[row(1)];after=[{**before[0],'sv':'Ny text.'}]
        bad=answer([1]);v=json.loads(bad['response']);v['rows'][0]['a_acceptable']='true'
        invalid=[{'done_reason':'stop','response':'{}'},answer([99]),
                 {'response':answer([1])['response']},
                 {'done_reason':'length','response':answer([1])['response']},
                 {'done_reason':'stop','response':json.dumps(v)}]
        for response in invalid:
            with self.subTest(response=response):
                result,_,records=self.run_compare(before,after,[response])
                self.assertEqual(result,before);self.assertEqual(records[0]['status'],'invalid')
                self.assertFalse(records[0]['approves_subtitle'])

    def test_connected_edits_are_not_partly_applied_from_incompatible_contexts(self):
        before=[row(1),row(2)];after=[{**r,'sv':'Ändrad text.'} for r in before]
        first=json.loads(answer([1,2],'b')['response']);second=json.loads(answer([1,2],'a')['response'])
        second['rows'][1].update(evidence_sufficient=False,a_acceptable=False,b_acceptable=False)
        result,_,_=self.run_compare(before,after,[{'done_reason':'stop','response':json.dumps(first)},
                                                {'done_reason':'stop','response':json.dumps(second)}])
        self.assertEqual(result,before)

    def test_changed_source_times_metadata_or_unrequested_target_stops_before_inference(self):
        before=[row(1)]
        for field,value in [('source','Changed source.'),('start',99.),('source_reader','other'),
                            ('asr_words',[]),('id',2)]:
            with self.subTest(field=field):
                with self.assertRaises(ValueError):self.run_compare(before,[{**before[0],field:value}],[])
        with self.assertRaises(ValueError):
            select_repairs(before,[{**before[0],'sv':'Ny text.'}],set(),key='sv',language='Swedish',
                           model='reviewer',call=lambda _:self.fail('Unexpected inference'))

    def test_large_connected_input_is_not_truncated_or_approved(self):
        before=[row(1,'A'*9000)];after=[{**before[0],'sv':'B'*9000}]
        result,calls,records=self.run_compare(before,after,[])
        self.assertEqual(calls,[]);self.assertEqual(result,before)
        self.assertEqual(records[0]['status'],'input_too_long')

    def test_cache_requires_same_source_context_targets_and_model_scope(self):
        before=[row(1),row(2)];after=[{**before[0],'sv':'Ny text.'},before[1]];cache={}
        _,calls,_=self.run_compare(before,after,[answer([1],'b'),answer([1],'a')],cache=cache,cache_scope='model-v1')
        self.assertEqual(len(calls),2)
        result,calls,records=self.run_compare(before,after,[],cache=cache,cache_scope='model-v1')
        self.assertEqual(result,after);self.assertEqual(calls,[]);self.assertTrue(records[0]['reused'])
        changed=copy.deepcopy(before);changed[1]['sv']='Ändrad granntext.'
        changed_after=[{**changed[0],'sv':'Ny text.'},changed[1]]
        _,calls,_=self.run_compare(changed,changed_after,[answer([1],'b'),answer([1],'a')],cache=cache,cache_scope='model-v1')
        self.assertEqual(len(calls),2)
        _,calls,_=self.run_compare(before,after,[answer([1],'b'),answer([1],'a')],cache=cache,cache_scope='model-v2')
        self.assertEqual(len(calls),2)

    def test_unchanged_repairs_do_not_spend_model_calls_or_claim_approval(self):
        data=[row(1)];result,calls,records=self.run_compare(data,copy.deepcopy(data),[])
        self.assertEqual(result,data);self.assertEqual((calls,records),([],[]))

    def test_worker_uses_same_reviewer_and_keeps_the_model_loaded_on_cpu(self):
        before=[row(1)];after=[{**before[0],'sv':'Ny text.'}]
        with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'REVIEW_MODEL_NAME','reviewer'),\
             patch.object(worker,'shown_model_name',return_value='reviewer'),\
             patch.object(worker,'repair_flagged_translation',return_value=after),\
             patch.object(worker,'check_cancelled'),patch.object(worker,'MODEL_JOB') as state,\
             patch.object(worker,'release_language_model_before_asr') as release,\
             patch.object(worker,'call_ollama',side_effect=[answer([1],'b'),answer([1],'a')]) as model:
            state.device='cpu';state.engine_slow=False
            result=worker.checked_translation_repair({'id':-1},before,[{'id':1}])
        self.assertEqual(result,after)
        self.assertEqual(release.call_count,0)
        self.assertFalse(json.loads(model.call_args.args[0]['prompt'])['rows'][0]['source_unclear'])
        self.assertIn(worker.SWEDISH_UNITS_RULE,model.call_args.args[0]['system'])
        self.assertIn(worker.LATIN_ONLY_RULE,model.call_args.args[0]['system'])

    def test_unresolved_source_is_not_given_a_comparison_approval(self):
        before=[{**row(1),'source_unclear':True}];after=[{**before[0],'sv':'Ny text.'}];records=[]
        with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'call_ollama') as model:
            result=worker.compare_repair_proposal({},before,after,{1},record=records.append)
        model.assert_not_called();self.assertEqual(result,before)
        self.assertTrue(result[0]['source_unclear']);self.assertFalse(records[0]['approves_subtitle'])
        self.assertEqual(records[0]['status'],'source_unclear')

    def test_ordinary_pipeline_does_not_run_the_comparison(self):
        before=[row(1)];after=[{**before[0],'sv':'Ny text.'}]
        with patch.object(worker,'STANDARD_PIPELINE',False),patch.object(worker,'call_ollama') as model:
            self.assertEqual(worker.compare_repair_proposal({},before,after,{1}),after)
        model.assert_not_called()

    def test_comparison_cannot_bypass_the_existing_final_quality_gate(self):
        before=[row(0,'Taket är blått.')];before[0]['source']='The roof is red.'
        proposed=[{**before[0],'sv':'Taket är röda.'}]
        history=[]
        def assess(rows, *, audit=None, **kwargs):
            bad={'id':0,'category':'meaning' if not history else 'grammar',
                 'source_quote':'red','target_quote':'blått' if not history else 'röda',
                 'reason':'A real target defect remains.'}
            audit.append({'ids':[0],'bad_ids':[0],'flags':[bad]});history.append(1)
        with tempfile.TemporaryDirectory() as folder,patch.object(worker,'QUALITY_REPORTS',Path(folder)),\
             patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'LIGHT_REVIEW',False),patch.object(worker,'check_cancelled'),\
             patch.object(worker,'release_language_model_before_asr'),\
             patch.object(worker,'shown_model_name',side_effect=lambda name:name),\
             patch.object(worker,'assess_translation_quality',side_effect=assess),\
             patch.object(worker,'repair_flagged_translation',return_value=proposed),\
             patch.object(worker,'call_ollama',side_effect=[answer([0],'b'),answer([0],'a')]):
            with self.assertRaises(worker.SourceQualityError):
                worker.review_and_save_translation({'id':-1},before)
            saved=json.loads((Path(folder)/'job--1.json').read_text())
        self.assertEqual(len(history),2);self.assertEqual(saved['status'],'unusable')
        self.assertEqual(saved['repair_reviews'][0]['bad_ids'],[0])
        self.assertFalse(saved['repair_steps'][0]['approves_subtitle'])
        self.assertEqual(before[0]['sv'],'Taket är blått.')


if __name__=='__main__':unittest.main()
