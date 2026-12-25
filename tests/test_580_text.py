import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import worker
from specialist_translation import context_request, continuation_from_joined, fragment_of
from sentence_facts import amounts, critical_contradiction, semantic_risk
from translation_qa import outstanding_findings
from test_578_review import row, flag


class Text(unittest.TestCase):
    def test_occurrence_survives_both_prompt_formats_and_window_reduction(self):
        rows = [row(i, text, '', speaker=i%2) for i,text in enumerate(
            ['x'*1800,'Do we go?', 'Right.', 'Which side?', 'Right.','x'*1800])]
        def request(index,fixed=False):
            return context_request('translategemma:12b',rows[index],'en','sv',rows,
                         {i:i for i in range(len(rows))},{i:'en' for i in range(len(rows))},fixed=fixed)[0]
        for fixed in (True,False):
            a,b = request(2,fixed),request(4,fixed)
            self.assertNotEqual(a,b)
            self.assertEqual(a,request(2,fixed))
            self.assertIn('ID=2 ',a['prompt'])
            self.assertIn('ID=4 ',b['prompt'])
            rows[2]['speaker']=8
            self.assertNotEqual(a,request(2,fixed))
            rows[2]['speaker']=0

    def test_join_needs_a_voice_and_an_intact_boundary(self):
        a,b = row(0,'I need',''),row(1,'to go.','')
        check=lambda:fragment_of(a,[a,b],{0:0,1:1},{0:'en',1:'en'},'en')
        self.assertIsNone(check())
        a['speaker']=b['speaker']=0
        self.assertEqual(check()[0],'after')
        for field in ('source_unclear','break_before','clip_boundary'):
            b[field]=True
            self.assertIsNone(check())
            del b[field]
        b['asr_words']=[dict(speaker=0),dict(speaker=2)]
        self.assertIsNone(check())
        self.assertIsNone(continuation_from_joined('Betala 50','Betala 50 000 kr nu.'))
        self.assertIsNone(continuation_from_joined('Betala 5','Betala -5 kronor.'))
        self.assertEqual(continuation_from_joined('Betala nu','Betala nu i dag.'),'i dag.')

    def test_question_and_negation_scope(self):
        self.assertFalse(worker.punctuation_supported({'source':'you left early'},'You left early?'))
        self.assertFalse(worker.punctuation_supported({'source':'do not stop moving'},'Do not stop. Moving.'))
        self.assertTrue(worker.punctuation_supported({'source':'can we go'},'Can we go?'))
        for source,before,after in [
            ('Elle met Robin','Elle träffade Robin.','Robin träffade Elle.'),
            ('Go only if ready','Gå bara om du är redo.','Gå om du är redo.'),
            ('Come before me','Kom före mig.','Kom efter mig.'),
            ('You may leave','Du kanske går.','Du måste gå.'),
            ('Did you ask?','Frågade du?','Du frågade.'),
            ('I do not like it','I do not like it','I like it'),
        ]:
            self.assertTrue(semantic_risk(source,before,after),after)
        self.assertIsNone(semantic_risk('Maybe tomorrow','Kanske i morgon.','Möjligen imorgon.'))

    def test_unambiguous_amounts_and_clock(self):
        for a,b in [('1 hour','60 minuter'),('2 kg','2000 g'),('2:15 PM','14:15'),
                    ('1.5 km','1500 m'),('50 000 EUR','50000 euro')]:
            self.assertEqual(amounts(a,'en'),amounts(b,'sv'))
        self.assertTrue(critical_contradiction('Pay 15 EUR','Betala 50 euro','sv','en'))
        for a,b in [('15 EUR','50 kr'),('1,500 EUR','1,50 EUR'),('15 EUR?','50 EUR'),('1 or 2 EUR','2 EUR')]:
            self.assertFalse(critical_contradiction(a,b,'sv','en'))
        self.assertFalse(critical_contradiction('15 EUR','50 EUR','sv','unknown'))

    def test_vanished_quote_not_proof(self):
        before=[row(1,'Pay 15 EUR','Betala 50 EUR')]
        problem=flag(1,'15 EUR','50 EUR')
        checks=[dict(flags=[problem])]
        for value in ('35 EUR','ingenting'):
            after=[dict(before[0],sv='Betala '+value)]
            self.assertEqual(outstanding_findings(checks,after,'sv',[],before),[problem])
        after=[dict(before[0],sv='Betala 15 EUR')]
        self.assertEqual(outstanding_findings(checks,after,'sv',[],before),[])

    def test_verified_contradiction_stops_before_file_change(self):
        src='Pay 15 EUR.'
        r=row(0,src,'Betala 50 EUR.',source_language='en',asr_source_sha256=hashlib.sha256(src.encode()).hexdigest())
        job=dict(id=9,reading_context=dict(duration=5))
        with tempfile.TemporaryDirectory() as d,patch.object(worker,'save_doubtful_report'), \
             patch.object(worker.publication,'publish') as publish,patch.object(worker,'update_job'):
            media=Path(d)/'video.mkv'
            media.touch()
            with self.assertRaises(worker.ExportQualityError):
                worker.write_srt(job,media,[dict(r,end=3.)])
            publish.assert_not_called()
            self.assertEqual(job['export_checks']['sv']['reason'],'amount_contradiction')
