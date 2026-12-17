import json
import sys
import unittest
from unittest.mock import patch

sys.path[:0]=['/app','/ai']
import worker
from translation_qa import target_grammar_notes


class TargetGrammarEvidenceTests(unittest.TestCase):
    def test_contrastive_subject_order_has_conditional_normative_support_not_approval(self):
        for target in ('Men det gör inte du.','Det förstår inte jag.','Så kunde inte vi göra.'):
            with self.subTest(target=target):
                note=target_grammar_notes(target)['word_order']
                self.assertIn(note['target_quote'],target)
                self.assertIn('Satsadverbial §8',note['reference'])
                self.assertIn('Verify the actual subject',note['rule'])
                self.assertIn('check those independently',note['rule'])
                self.assertNotIn('approved',note)

    def test_source_uncertainty_reaches_audit_without_excusing_a_real_meaning_error(self):
        rows=[{'id':0,'start':0.,'end':.8,'source':'They lead the city.',
               'sv':'De leder produktionen.','source_unclear':True}]
        flag={'id':0,'category':'meaning','source_quote':'city','target_quote':'produktionen',
              'reason':'Staden har ändrats till en produktion i översättningen.'}
        reply={'response':json.dumps({'comparisons':[{'id':0,'source_meaning':'Lead a city.',
            'target_meaning':'Lead a production.','meaning_preserved':False,'scope_preserved':True}],
            'flags':[flag]})}
        audit=[]
        with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'FOCUSED_REVIEW',True),\
             patch.object(worker,'call_ollama',return_value=reply) as call:
            worker.assess_translation_quality(rows,audit=audit,whole_file=True)
        self.assertTrue(json.loads(call.call_args.args[0]['prompt'])['rows'][0]['source_unclear'])
        self.assertTrue(audit[0]['reviewed_rows'][0]['source_unclear'])
        self.assertEqual(audit[0]['flags'],[flag])
        self.assertIn('source_unclear marks unresolved uncertainty',call.call_args.args[0]['system'])

    def test_grammar_repair_gets_actual_word_order_fact_and_source_status(self):
        rows=[{'id':0,'source':'But not you.','sv':'Men det gör inte du.','source_unclear':True}]
        with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'check_cancelled'),\
             patch.object(worker,'call_ollama',return_value={'response':json.dumps({'rows':[{'id':0,'sv':rows[0]['sv']}]})}) as call:
            result=worker.repair_target_grammar({'id':-1},rows,{0})
        packet=json.loads(call.call_args.args[0]['prompt'])
        self.assertTrue(packet['source_context'][0]['source_unclear'])
        self.assertIn('word_order',packet['rows'][0]['target_grammar'])
        self.assertEqual(result,rows)

    def test_agreement_construction_keeps_personal_complement_and_actual_negation(self):
        for target in ('Hon håller med honom.','Håll med oss.',
                       'Håller du inte med mig?','Vi har aldrig hållit med dem.',
                       'Hon höll aldrig med er.'):
            with self.subTest(target=target):
                evidence=target_grammar_notes(target)
                self.assertEqual(evidence['predicate'],'agreement with a person or group')
                self.assertIn(evidence['target_quote'],target)
                self.assertNotIn('negated',evidence)
                self.assertIn('complete actual target',evidence['polarity'])

    def test_unrelated_prepositions_and_provision_constructions_are_not_agreement(self):
        for target in ('Han håller mig med mat.','Han håller sig med hästar.',
                       'Hon arbetar med oss.','Håll oss i handen.','Håll meddelandet kort.'):
            with self.subTest(target=target):self.assertIsNone(target_grammar_notes(target))

    def test_swedish_lexical_fact_reaches_reviewer_without_rewriting_or_auto_flagging(self):
        rows=[{'id':0,'start':1.,'end':2.,'source':'Agree with us.','sv':'Håll med oss.'}]
        calls=[]
        def call(req):
            calls.append(req)
            return {'response':json.dumps({'comparisons':[{'id':0,'source_meaning':'Ask for agreement.',
                'target_meaning':'Ask for agreement.','meaning_preserved':True,'scope_preserved':True}],'flags':[]})}
        history=[]
        with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'FOCUSED_REVIEW',True), \
                patch.object(worker,'call_ollama',side_effect=call):
            worker.assess_translation_quality(rows,audit=history)
        packet=json.loads(calls[0]['prompt'])['rows'][0]
        self.assertEqual(packet['source'],rows[0]['source']);self.assertEqual(packet['sv'],rows[0]['sv'])
        self.assertEqual(packet['target_grammar']['predicate'],'agreement with a person or group')
        self.assertEqual(history[0]['bad_ids'],[])
        self.assertEqual(rows[0]['sv'],'Håll med oss.')

    def test_swedish_notes_are_not_attached_to_an_english_target(self):
        rows=[{'id':0,'start':1.,'end':2.,'source':'Agree with us.','en':'Håll med oss.'}]
        with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'FOCUSED_REVIEW',False), \
                patch.object(worker,'call_ollama',return_value={'response':'{"flags":[]}'}) as call:
            worker.assess_translation_quality(rows,target_key='en',target_language='English')
        self.assertNotIn('target_grammar',json.loads(call.call_args.args[0]['prompt'])['rows'][0])


if __name__=='__main__':unittest.main()
