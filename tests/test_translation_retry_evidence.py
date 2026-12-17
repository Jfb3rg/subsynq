import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
import worker
from translation_retry_evidence import approved_rows, rejected_wordings


SOURCE = [{'id':0,'start':1.,'end':2.,'source':'Please wait.'},
          {'id':1,'start':3.,'end':4.,'source':'Go home.'}]
OLD = [{**SOURCE[0],'sv':'Vänta aldrig.'}, {**SOURCE[1],'sv':'Gå bort.'}]
FIXED = [{**SOURCE[0],'sv':'Vänta här.'}, {**SOURCE[1],'sv':'Gå bort.'}]


def audit(rows, bad=(), *, snapshot=True):
    return {'ids':[r['id'] for r in rows],'bad_ids':list(bad),
            'flags':[{'id':i} for i in bad],
            'comparisons':[{'id':r['id'],'meaning_preserved':r['id'] not in bad,
                            'scope_preserved':True} for r in rows],
            **({'reviewed_rows':copy.deepcopy(rows)} if snapshot else {})}


def report(*, snapshot=True):
    return {'rows':copy.deepcopy(FIXED),'original_rows':copy.deepcopy(OLD),'focused_review':True,
            'reviews':[audit(OLD,[0,1],snapshot=snapshot)],
            'repair_reviews':[audit(FIXED,[1],snapshot=snapshot)],
            'remaining_findings':{'hard':[1],'soft':[]}}


class RetryEvidenceTests(unittest.TestCase):
    def test_rejected_wording_does_not_poison_clean_repaired_wording(self):
        for snapshot in (False,True):
            with self.subTest(snapshot=snapshot):
                q=report(snapshot=snapshot)
                self.assertEqual(rejected_wordings(q),{0:['Vänta aldrig.'],1:['Gå bort.']})
                self.assertEqual(approved_rows(q,SOURCE,OLD),{0:FIXED[0]})

    def test_same_wording_cannot_be_reapproved_by_a_later_conflicting_opinion(self):
        q=report();q['rows']=copy.deepcopy(OLD)
        q['repair_reviews']=[audit(OLD)];q['remaining_findings']={}
        self.assertEqual(approved_rows(q,SOURCE,OLD),{})

    def test_unreviewed_changed_wording_cannot_inherit_a_clean_previous_verdict(self):
        q=report();q['rows'][0]['sv']='En helt ny text.'
        self.assertEqual(approved_rows(q,SOURCE,OLD),{})

    def test_remaining_finding_vetoes_otherwise_clean_repair(self):
        q=report();q['remaining_findings']['soft']=[0]
        self.assertEqual(approved_rows(q,SOURCE,OLD),{})

    def test_source_time_reader_and_hash_changes_invalidate_reuse(self):
        for field,value in [('source','Different.'),('start',1.5),('end',2.5),
                            ('source_reader','other'),('source_language','fr'),('asr_source_sha256','changed')]:
            q=report();q['rows'][0][field]=value
            with self.subTest(field=field):self.assertEqual(approved_rows(q,SOURCE,OLD),{})

    def test_unrecorded_caller_wording_cannot_be_replaced_with_a_saved_repair(self):
        candidate=copy.deepcopy(OLD);candidate[0]['sv']='En annan version.'
        self.assertEqual(approved_rows(report(),SOURCE,candidate),{})

    def test_invalid_reviewer_answer_is_not_a_rejection_or_an_approval(self):
        q=report();q['repair_reviews']=[{'status':'reviewer_error','ids':[0],
            'flags':[{'id':0}],'reviewed_rows':copy.deepcopy(FIXED)}]
        self.assertEqual(approved_rows(q,SOURCE,OLD),{})
        self.assertEqual(rejected_wordings(q)[0],['Vänta aldrig.'])

    def test_cluster_and_extra_rounds_use_their_exact_immutable_snapshot(self):
        q=report();q['cluster_review']=[audit(FIXED[:1])]
        changed=[{**FIXED[0],'sv':'Stanna och vänta.'}]
        q['extra_repair_reviews']=[[audit(changed,[0])]]
        self.assertEqual(approved_rows(q,SOURCE,OLD),{0:FIXED[0]})
        self.assertEqual(rejected_wordings(q)[0],['Vänta aldrig.','Stanna och vänta.'])
        q['rows'][0]=changed[0]
        self.assertEqual(approved_rows(q,SOURCE,OLD),{})

    def test_legacy_complex_rounds_do_not_guess_which_changed_text_was_reviewed(self):
        q=report(snapshot=False);q['cluster_review']=[audit(FIXED,snapshot=False)]
        with self.assertRaises(ValueError):approved_rows(q,SOURCE,OLD)

    def test_missing_or_wrong_comparison_coverage_never_approves(self):
        for change in ([],[{'id':0,'meaning_preserved':'true'}]):
            q=report();q['repair_reviews'][0]['comparisons']=change
            with self.subTest(change=change),self.assertRaises(ValueError):approved_rows(q,SOURCE,OLD)

    def test_actual_orchestrator_retains_saved_repair_and_retries_only_unresolved_cue(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(worker,'QUALITY_REPORTS',Path(folder)), \
                patch.object(worker,'check_cancelled'),patch.object(worker,'restore_source_punctuation'), \
                patch.object(worker,'REREAD_ENABLED',False), \
                patch.object(worker,'translate',side_effect=[copy.deepcopy(OLD),[{**SOURCE[1],'sv':'Gå hem.'}]]) as translate:
            calls=[]
            def review(job,rows,**kwargs):
                calls.append(copy.deepcopy(rows))
                if len(calls)==1:
                    (Path(folder)/'job-4.json').write_text(json.dumps(report()))
                    raise worker.SourceQualityError('one unresolved target')
            with patch.object(worker,'review_and_save_translation',side_effect=review):
                result=worker.translate_and_review({'id':4},copy.deepcopy(SOURCE))
            self.assertEqual(translate.call_args_list[1].args[1],[SOURCE[1]])
            self.assertEqual(translate.call_args_list[1].kwargs['refused'],{0:['Vänta aldrig.'],1:['Gå bort.']})
            self.assertEqual(result[0],FIXED[0])
            self.assertEqual(result[1]['sv'],'Gå hem.')
            self.assertEqual(calls[1],result)
            self.assertEqual([(r['start'],r['end']) for r in result],[(r['start'],r['end']) for r in SOURCE])

    def test_worker_records_actual_reviewed_wording_before_caller_mutates_it(self):
        rows=copy.deepcopy(FIXED);history=[]
        with patch.object(worker,'FOCUSED_REVIEW',False), \
                patch.object(worker,'call_ollama',return_value={'response':'{"flags":[]}'}):
            worker.assess_translation_quality(rows,audit=history)
        rows[0]['sv']='Changed after audit.'
        self.assertEqual(history[0]['reviewed_rows'][0]['sv'],'Vänta här.')


if __name__=='__main__':unittest.main()
