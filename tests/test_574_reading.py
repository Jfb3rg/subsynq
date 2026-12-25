import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import worker as w
from speech_timing import written_metrics
from subtitle_layout import format_srt


class Evidence(unittest.TestCase):
    def test_actual_ms_and_exact_rates(self):
        for ms in (999, 1000, 1199, 1200, 1201, 1280):
            for chars in (9, 16, 17, 20, 21, 37):
                srt = format_srt([(0, ms/1000, '<i>'+'A'*chars+'</i>')])
                counts, _ = written_metrics(srt)
                deficit = max(0, 1200-ms, (chars*1000+15)//16-ms)
                self.assertEqual((counts['missing_ms'],counts['worst_ms']), (deficit,deficit))
                self.assertEqual((counts['under_one_second'],counts['short'],counts['fast'],counts['very_fast']),
                                 (ms<1000,ms<1200,chars*1000>16*ms,chars*1000>20*ms))

    def test_conflicting_meaning_evidence(self):
        item = dict(id=4, meaning_preserved=False, scope_preserved=True,
                    source_meaning='A characteristic of a person.', target_meaning='A physical building.')
        sample = [dict(id=4)]
        verdict = dict(comparisons=[item])
        flag = dict(id=4,category='meaning')
        w.validate_translation_comparisons(verdict, sample, [flag], require_scope=True)
        for changes,category in [({}, 'grammar'), (dict(target_meaning=item['source_meaning']), 'meaning'),
                                 (dict(target_meaning='N/A'), 'meaning')]:
            with self.assertRaises(ValueError):
                w.validate_translation_comparisons(dict(comparisons=[dict(item,**changes)]),
                    sample,[dict(flag,category=category)],require_scope=True)


class Budget(unittest.TestCase):
    def setUp(self):
        import specialist_translation as st
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.multiple(w, QUALITY_REPORTS=self.root, STANDARD_PIPELINE=True, SV_GUARD=False, REDIVIDE=False))
        self.enterContext(patch.dict(os.environ, SUBSYNQ_SHORT_FORM='1', SUBSYNQ_TRANSLATION_REVIEW='once'))
        self.enterContext(patch.object(w, 'check_cancelled'))
        self.enterContext(patch.object(w, 'readable_display', return_value=True))
        self.job = {'id':15,'reading_context':dict(spans=[{'start':0.,'end':1.28}],duration=1.28)}
        self.rows = [dict(id=4,start=0.,end=1.28,source='We have to leave immediately.',source_language='en')]
        self.rows = st.translate_rows(self.rows,model='test',target_key='sv',target_language='Swedish',
                       identify_language=lambda row:'en',cancelled=lambda:None, language_basis={4:'specialist'},
                       call=lambda req:dict(done_reason='stop',response='Vi måste ge oss av med en enda gång.'))
        self.candidate = 'Vi måste gå nu.'
        self.calls = []
        self.evidence = True
        self.flags = []

    def audit(self,rows,audit,**kwargs):
        self.pending = kwargs.get('unresolved_ids')
        audit.append(dict(reviewed_rows=copy.deepcopy(rows),flags=self.flags))

    def reply(self, request):
        body = json.loads(request['prompt'])
        self.calls.append(body)
        if 'requested_ids' in body:
            self.assertEqual(body['requested_ids'],[4])
            self.assertEqual(body['reading_budget'],{'4':20})
            self.assertEqual(body['flags'],self.flags)
            answer = dict(id=4,sv=self.candidate)
        else:
            answer = dict(id=4,reason='Both versions retain the same obligation and urgency.',
                          a_acceptable=True, b_acceptable=True, evidence_sufficient=self.evidence)
        return dict(done_reason='stop',response=json.dumps(dict(rows=[answer])))

    def run_once(self,mode='once'):
        with patch.object(w,'assess_translation_quality',side_effect=self.audit) as review, \
                patch.object(w,'call_ollama',side_effect=self.reply):
            w.review_light(self.job,self.rows,mode)
            self.assertEqual(review.call_count,int(mode=='once'))
        return json.loads((self.root/'job-15.json').read_text())

    def test_unresolved_source_disables_both_trials(self):
        self.job['source_reread'] = dict(still_unclear=[4])
        with patch.object(w,'FOCUSED_REVIEW',True), patch.dict(os.environ, SUBSYNQ_REVIEW_TRIAL='source'):
            data = self.run_once()
        self.assertEqual(self.pending,{4})
        self.assertNotIn('unresolved_findings',self.rows[0])
        self.assertEqual(self.calls, [])

    def test_preview_has_no_side_effects_and_keeps_real_srt_budget(self):
        import reading_budget
        original=copy.deepcopy((self.job,self.rows))
        budget = reading_budget.plan(w,self.job,self.rows,'sv',dict(reviews=[dict(reviewed_rows=self.rows)]),())
        self.assertEqual((self.job,self.rows),original)
        self.assertEqual(budget,{4:20})
        data=self.run_once()
        self.assertEqual(len(self.calls),3)
        self.assertEqual(self.calls[1]['rows'][0]['a'],self.calls[2]['rows'][0]['b'])
        self.assertEqual(self.rows[0]['sv'],self.candidate)
        self.assertEqual(data['reading_budget']['changed'],1)
        self.assertEqual(data['reviewed_flags'],[])
        self.assertEqual(self.rows[0]['source'],original[1][0]['source'])

    def test_no_evidence_no_edit(self):
        before=self.rows[0]['sv']
        self.evidence=False
        data=self.run_once()
        self.assertEqual(self.rows[0]['sv'],before)
        self.assertEqual(data['reading_budget']['unchanged'],1)

    def test_do_not_introduce_a_quantity_or_negation(self):
        self.candidate='Gå inte om 7 s.'
        before=self.rows[0]['sv']
        self.run_once()
        self.assertEqual(self.rows[0]['sv'],before)
        self.assertEqual(len(self.calls),1)

    def test_minimum_only_uncertainty_protection_and_no_speech(self):
        import reading_budget as rb
        import specialist_translation as st
        report=dict(reviews=[dict(reviewed_rows=self.rows)])
        tiny=dict(self.rows[0],end=.64,sv='Hej då!')
        tiny['translation_origins']={'sv':dict(tiny['translation_origins']['sv'],target_sha256=st.text_sha256(tiny['sv']))}
        small=dict(reading_context=dict(duration=.64,spans=[dict(start=0.,end=.64)]))
        for job, rows, blocked in [(small,[tiny],[]),({},self.rows,[]),(self.job,self.rows,[4]),
                              (self.job,[dict(self.rows[0],source_unclear=True)],[]),
                              (self.job,[dict(self.rows[0],locked=True)],[]),
                              (self.job,[dict(self.rows[0],source='changed')],[])]:
            self.assertEqual(rb.plan(w,job,rows,'sv',report,blocked),{})
        self.assertEqual(rb.plan(w,self.job,self.rows,'sv',dict(reviews=[]),[]),{})

    def test_no_question_when_paused_or_default(self):
        self.run_once('off')
        with patch.dict(os.environ,SUBSYNQ_SHORT_FORM='0'):
            self.run_once()
        self.assertEqual(self.calls,[])

    def test_ordinary_repair_and_budget_are_one_request_not_two_reviews(self):
        self.flags=[dict(id=4,category='meaning',source_quote='leave',target_quote='ge oss av',
                         reason='Kontrollera handlingen och tidpunkten.')]
        data=self.run_once()
        self.assertEqual(data['repair_attempts'],1)
        self.assertEqual(sum('requested_ids' in c for c in self.calls),1)
        self.assertEqual(data['reading_budget']['unchanged'],1)

    def test_mixed_request_cannot_invent_a_quantity(self):
        self.flags=[dict(id=4,category='meaning',source_quote='leave',target_quote='ge oss av',
                         reason='Kontrollera handlingen och tidpunkten.')]
        self.candidate='Vi går om 7 s.'
        data=self.run_once()
        self.assertEqual(len(self.calls),1)
        self.assertTrue(any(step['status']=='unsupported_fact' for step in data['repair_steps'] if step.get('stage')=='reading_budget'))
        self.assertEqual(data['reading_budget']['unchanged'],1)

    def test_later_spelling_change_excludes_the_target(self):
        self.rows[0]['sv'] += ' Nu.'
        data = self.run_once()
        self.assertEqual(data['budget_excluded'],[dict(id=4,reason='origin_unverified')])
        self.assertEqual(self.calls,[])

    def test_compact_source_finding_retained_and_translated_in_the_report(self):
        import translation_qa, doubtful_report
        f=dict(id=4,trial='source',category='source_uncertain',reason='Unclear source')
        self.assertEqual(translation_qa.outstanding_findings([dict(flags=[f])],self.rows,'sv',[],self.rows,[4]),[f])
        report={'review_counts':{'sv':dict(state='source_checked',source_checked=1,missing=0,overlap=1)},
                'reading_summary':{'sv':dict(missing_ms=1033,worst_ms=1033,under_one_second=0,short=0,fast=1,very_fast=1)}}
        for lang,label in [('sv','källkontrollerade'),('en','source checked')]:
            view=doubtful_report.review_section(report,lang)
            self.assertIn(label,view)
            self.assertIn('1033 ms',view)
