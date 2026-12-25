import io
import json
import tempfile
import unittest
from unittest.mock import patch, Mock
from pathlib import Path

import worker
from comparison_budget import charge
from repair_comparison import select_repairs, keep_whole_groups
from test_578_review import row, answer


class Review(unittest.TestCase):
    def setUp(self):
        self.rows = [row(i, 'Turn back now!', 'Vänd!') for i in range(3)]
        self.proposed = [dict(r, sv='Vänd om nu!') if i != 1 else r for i, r in enumerate(self.rows)]
        self.cache = {}

    def choose(self, replies, **kw):
        self.call = Mock(side_effect=replies)
        return select_repairs(self.rows, self.proposed, {0, 2}, key='sv', language='Swedish',
                              model='review', call=self.call, cache=self.cache, **kw)

    def test_bad_item_does_not_invalidate_or_poison_an_independent_edit(self):
        first = answer([0,2], 'b')
        data = json.loads(first['response'])
        data['rows'][0]['reason'] = 1
        first['response'] = json.dumps(data)
        got = self.choose([first, answer([0,2], 'a')])
        self.assertEqual(got, [self.rows[0], self.rows[1], self.proposed[2]])
        self.assertEqual(len(self.cache), 1)
        self.assertEqual(self.choose([answer([0], 'b'),answer([0], 'a')]), self.proposed)
        self.assertEqual(self.choose([]), self.proposed)
        self.call.assert_not_called()
        self.rows[1]['speaker'] = 0
        self.assertEqual(self.choose([answer([0,2],'a'), answer([0,2],'b')]), self.rows)
        self.assertEqual(self.call.call_count, 2)

    def test_group_before_filter(self):
        both = [dict(r,sv='Nu!') for r in self.rows]
        self.assertEqual(keep_whole_groups(self.rows,both,self.proposed,'sv'), self.rows)

    def test_durable_debit_includes_failed_attempts_and_targets(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d)/'jobs'
            def debit(ids, **kw):
                return charge(db,7,'sv',ids,**kw)
            self.assertEqual(self.choose([{}, answer([0,2],'b'), answer([0,2],'a')],
                                         allowance=dict(charge=debit)), self.proposed)
            self.assertFalse(debit([0], extra=True, needed=2))
            for i in range(23):
                self.assertTrue(charge(db,7,'en',[i], extra=True))
            self.assertFalse(debit([17],extra=True))
            self.assertTrue(debit([17],extra=False))
            self.assertTrue(charge(db,8,'en',[3],extra=True))

    def test_transport_never_accepts_truncation_or_another_model(self):
        with patch.object(worker,'MODEL_JOB',job_id=None,device='',cloud_models=None), \
             patch.object(worker,'STANDARD_PIPELINE',False),patch.object(worker,'require_text_model'), \
             patch.object(worker,'log_model_timing'),patch('urllib.request.urlopen') as send:
            for field in [dict(done=False),dict(prompt_truncated=True),dict(truncated=True),
                          dict(model='other'),dict(error='bad')]:
                send.return_value = io.BytesIO(json.dumps(dict(dict(done=True,model='actual',done_reason='stop',response='ok'),**field)).encode())
                with self.assertRaises(RuntimeError):
                    worker._send_ollama(dict(model='actual',prompt='test'))
            send.return_value = io.BytesIO(b'{"done_reason":"unload"}')
            self.assertEqual(worker._send_ollama(dict(model='actual',keep_alive=0))['done_reason'],'unload')

    def test_model_alias_sharing_and_no_raw_cache_for_comparisons(self):
        with patch.object(worker,'MODEL_JOB',job_id=1,device='',active_model='one',comparing=True), \
             patch.object(worker,'STANDARD_PIPELINE',False),patch.object(worker,'require_text_model'), \
             patch.object(worker,'check_cancelled'),patch.object(worker,'shown_model_name',return_value='same'), \
             patch.object(worker,'log_model_timing'),patch.object(worker,'call_ollama') as unload, \
             patch('urllib.request.urlopen',return_value=io.BytesIO(b'{"done_reason":"stop","model":"same","done":true}')):
            worker._send_ollama(dict(model='two',prompt='new'))
            unload.assert_not_called()
            with patch.object(worker,'STANDARD_PIPELINE',True):
                self.assertIsNone(worker.call_cache_key(dict(options=dict(seed=1,temperature=0))))

    def test_E5_missing_or_reordered_part_keeps_group(self):
        for partial in [self.proposed[1:],self.proposed[::-1]]:
            self.assertEqual(keep_whole_groups(self.rows,self.proposed,partial,'sv'),self.rows)
            self.assertEqual(keep_whole_groups(self.rows,partial,self.proposed,'sv'),self.rows)

    def test_E6_opaque_finding_stays_open_after_quote_disappears(self):
        from translation_qa import outstanding_findings
        from test_578_review import flag
        before = [row(3,'Open the door','Stäng dörren')]
        issue = flag(3,'Open','Stäng')
        def check(actual):
            return outstanding_findings([dict(flags=[issue])],[dict(before[0],sv=actual)],'sv',[],before)
        self.assertEqual(check('Dörren'),[issue])
        issue['required_fact']='Öppna'
        self.assertEqual(check('Lås dörren'),[issue])
        self.assertEqual(check('Öppna dörren'),[])

    def test_F1_coverage_and_neighbour_outside_sample(self):
        for key in ('sv','en'):
            for count in (12,42,80):
                before=[dict(row(i,'OK','Ja'),en='Yes',speaker=0) for i in range(80)]
                after=[dict(r) for r in before]
                after[min(count,79)]['speaker']=1
                audit=dict(reviews=[dict(reviewed_rows=before[:count])],review_mode='once')
                worker.record_review({},audit,before,after,key)
                result=audit['review_counts']
                self.assertEqual(result['reviewed'],count)
                self.assertEqual(result['current'],count-1-(count==80))
                self.assertEqual(result['stale_context'],1)

    def test_F5_F6_retry_snapshot_with_full_word_evidence(self):
        from translation_retry_evidence import reviewed_snapshot, approved_rows
        src = dict(self.rows[0],speaker=0,asr_words=[dict(start=.02,end=.7,text='Go')])
        token = reviewed_snapshot(src,'sv')
        data = dict(rows=[src],target_key='sv',reviews=[dict(ids=[0],bad_ids=[],flags=[],reviewed_rows=[token])])
        def check(**overrides):
            return approved_rows(json.loads(json.dumps(dict(data,**overrides))),[src],[src])
        self.assertEqual(check(),{0:src})
        self.assertFalse(check(target_key='en'))
        self.assertFalse(check(context_changed=[0]))
        self.assertFalse(check(open_findings=[dict(id=0)]))
        src['asr_words'][0]['end']=.9
        self.assertFalse(check())
