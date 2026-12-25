from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import worker
from repair_comparison import choose_candidate
from translation_facts import proposal_issue, valid_fact
from translation_qa import is_address_choice, ReviewVerdictError


def finding(i, source, target, reason='Relationens generation har ändrats.'):
    return dict(id=i, category='meaning', source_quote=source, target_quote=target, reason=reason)


def verdict(rows, flags):
    return dict(flags=flags, comparisons=[
        dict(id=r['id'], meaning_preserved=False, scope_preserved=True,
             source_meaning=r['source'], target_meaning=r['sv']) for r in rows])


def inspect(data, rows):
    return worker.review_findings(data, rows, 'sv', {}, focused=True, scope=True)


class Evidence(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=i, source=s, sv=t) for i,s,t in (
            (12,'My great-aunt left.', 'Min moster gick.'),
            (15,'Here is my great-aunt.', 'Här är min moster.'))]
        self.flags = [finding(r['id'],'great-aunt','moster') for r in self.rows]

    def test_local_fact_with_distinct_sentences_keeps_both_findings(self):
        obj = verdict(self.rows,self.flags)
        saved = deepcopy(obj)
        self.assertEqual(inspect(obj,self.rows), (self.flags,[],[]))
        self.assertEqual(obj,saved)

    def test_repeated_quote_scope_or_wrong_owner_invalidates_support(self):
        for source in ('My great-aunt and your great-aunt.', 'Another aunt.'):
            rows = [self.rows[0],dict(self.rows[1],source=source)]
            with self.assertRaises(ReviewVerdictError):
                inspect(verdict(rows,self.flags),rows)
        data = verdict(self.rows,self.flags)
        data['comparisons'][1]['scope_preserved']=False
        with self.assertRaises(ReviewVerdictError):
            inspect(data,self.rows)

    def test_quote_and_fact_are_bound_to_actual_id_and_unique_occurrence(self):
        flag = dict(self.flags[0],fact=dict(role='relation',source='great-aunt',target='moster'))
        row = self.rows[0]
        self.assertTrue(valid_fact(flag,row['source'],row['sv']))
        for key,bad in [('role','guess'),('target','dad'),('source',''),('role',None)]:
            obj = dict(flag,fact={**flag['fact'],key:bad})
            with self.assertRaises(ReviewVerdictError):
                inspect(verdict([row],[obj]),[row])

    def test_same_cited_role_contradiction_kept(self):
        flags = self.flags[:1]*2+[dict(self.flags[0],reason='Riktningen har ändrats.')]
        with self.assertRaisesRegex(ReviewVerdictError,'motstridiga'):
            inspect(verdict(self.rows[:1],flags),self.rows[:1])

    def test_other_role_or_omitted_fact_cannot_hide_conflict(self):
        first = self.flags[0]
        for extra in ({}, {'fact': dict(role='number', source='great-aunt', target='moster')}):
            flags = [dict(first, fact=dict(role='relation',source='great-aunt',target='moster')),
                     dict(first, reason='Annan betydelse.', **extra)]
            with self.assertRaisesRegex(ReviewVerdictError, 'motstridiga'):
                inspect(verdict(self.rows[:1],flags),self.rows[:1])

    def test_different_spans_cannot_share_even_one_word(self):
        from translation_qa import merge_review_findings
        first = finding(7,'big dog barks','stor hund skäller')
        one = dict(first, fact=dict(role='actor',source='big dog',target='stor hund'))
        two = dict(first, reason='Annan betydelse.', fact=dict(role='term',source='dog barks',target='hund skäller'))
        with self.assertRaisesRegex(ReviewVerdictError,'motstridiga'):
            merge_review_findings([one,two])
        two['fact'].update(source='barks',target='skäller')
        self.assertEqual(merge_review_findings([one,two]),[one,two])

    def test_whole_row_repair_cannot_lose_generation(self):
        row = dict(id=1,source='His great-uncle came.',sv='Han kom.')
        with patch.object(worker,'STANDARD_PIPELINE',True), patch.object(worker,'call_ollama') as call:
            actual = worker.compare_repair_proposal({},[row],[dict(row,sv='Hans farbror kom.')],{1},
                flags=[finding(1,'great-uncle','Han')])
            self.assertEqual(actual,[row])
            call.assert_not_called()
        self.assertEqual(proposal_issue('My great-aunt left.', 'Min mammas moster gick.',
                                        'Min moster gick.', shortening=True), 'reference_changed')

    def test_third_person_never_disappears_as_style(self):
        for reason in ('Tilltal är formellt.', 'Subjekt och tilltal är formellt.', 'Plural är informellt.'):
            f = finding(7,'Sie','du',reason)
            self.assertFalse(is_address_choice(f,'Sie arbeiten hier.', 'Här arbetar du.'))
            self.assertFalse(is_address_choice(f,'Gut. Sie arbeiten hier.', 'Här arbetar du.'))
            self.assertFalse(is_address_choice(dict(f,target_quote='De'),'Sehen Sie das?', 'De kan se vad du gör.'))

    def test_style_must_not_erase_a_negative_comparison(self):
        rows=[dict(id=4,source='Kommen Sie?',sv='Kommer ni?')]
        f=finding(4,'Sie','ni','Tilltalet är formellt i källan.')
        self.assertTrue(is_address_choice(f,rows[0]['source'],rows[0]['sv']))
        with self.assertRaises(ReviewVerdictError) as failure:
            inspect(verdict(rows,[f]),rows)
        self.assertEqual(failure.exception.code,'CONTRADICTION')
        self.assertFalse(is_address_choice(dict(f,fact=dict(role='number')),rows[0]['source'],rows[0]['sv']))

    def test_review_uses_one_pass_for_verified_local_relations(self):
        rows=[dict(r,start=i,end=i+1) for i,r in enumerate(self.rows)]
        audit=[]
        with patch.object(worker,'FOCUSED_REVIEW',True), patch.object(worker,'STANDARD_PIPELINE',True), \
                patch.object(worker,'call_ollama',return_value={'response':json.dumps(verdict(rows,self.flags))}) as call:
            with self.assertRaises(worker.SourceQualityError):  # both defects still require action
                worker.assess_translation_quality(rows,audit=audit)
        self.assertEqual(call.call_count,1)
        self.assertEqual(audit[-1]['bad_ids'],[12,15])
        self.assertEqual(audit[-1]['review_evidence']['remaining'],2)
        self.assertIn('fact',call.call_args.args[0]['format']['properties']['flags']['items']['properties'])


class Alternatives(unittest.TestCase):
    def test_relation_uses_generation_side_gender_and_owner(self):
        source='Her great-uncle arrived.'
        before='Hennes morbror kom.'
        for bad in ('Hennes farbror kom.','Hennes gammelfaster kom.','Deras gammelfarbror kom.',
                    'En gammelfarbror kom.', 'Hennes zorfem kom.', 'Hennes farfars bror kom.'):
            self.assertTrue(proposal_issue(source,before,bad),bad)
        self.assertIsNone(proposal_issue(source,before,'Hennes mor- eller farförälders bror kom.'))

    def test_cited_term_requires_support_but_compounds_and_glossary_survive(self):
        f=dict(finding(2,'signal','stämma'), fact=dict(role='term',source='signal',target='stämma'))
        for term,known,expected in [('okordx',[],None),('ljudsignal',['ljud'],'ljudsignal'),('EnhetX',['EnhetX'],'EnhetX')]:
            chosen,info=choose_candidate('stämma',[('bounded',term)],[f],source='signal',trusted=known)
            self.assertEqual(chosen,expected)
            if not chosen:self.assertEqual(info['rejected'],{'novel_unverified':1})

    def test_alternative_is_checked_without_an_extra_model_call(self):
        row=dict(id=9,source='My uncle came.',sv='Min bror kom.')
        f=finding(9,'uncle','bror')
        answer=dict(rows=[dict(id=9,intended_meaning='A male sibling of a parent arrived.',
                      edits=[dict(before='bror',after='zzxord')],
                      alternative=[dict(before='bror',after='förälders bror')])])
        def call(req):
            return {'response':json.dumps(answer),'done_reason':'stop'}
        with patch.object(worker,'check_cancelled'), patch.object(worker,'call_ollama',side_effect=call) as model:
            result=worker.repair_translation_spans({'id':-1},[row],[f])
        self.assertEqual(model.call_count,1)
        self.assertEqual(result[0]['sv'],'Min förälders bror kom.')

    def test_shortening_protects_reference(self):
        for new in ('Han kommer.', 'De kommer.', 'Kommer.'):
            self.assertEqual(proposal_issue('She arrives.','Hon kommer nu.',new,shortening=True),'reference_changed')
        self.assertIsNone(proposal_issue('She arrives.','Hon kommer nu.','Hon kommer.',shortening=True))
