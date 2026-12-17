import copy
import json
import sys
import unittest
from unittest.mock import patch

sys.path[:0]=['/app','/ai']
import worker
from translation_retry_evidence import approved_rows


def rows(count):
    return [{'id':i,'start':float(i),'end':float(i)+.8,'source':f'Source {i}.','sv':f'Mål {i}.'}
            for i in range(count)]


def verdict(sample):
    return {'flags':[],'comparisons':[{'id':r['id'],'source_meaning':'A source meaning.',
             'target_meaning':'The same meaning.','meaning_preserved':True,'scope_preserved':True} for r in sample]}


class SurroundingReviewTests(unittest.TestCase):
    def run_audit(self, data, callback, **kwargs):
        history=[]
        with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'FOCUSED_REVIEW',True), \
                patch.object(worker,'release_language_model_before_asr'), \
                patch.object(worker,'call_ollama',side_effect=callback):
            worker.assess_translation_quality(data,audit=history,**kwargs)
        return history

    def test_standard_removes_canonical_translation_bias_without_discarding_a_real_flag(self):
        data = [
            {'id':0,'start':0.,'end':.8,'source':'What sort of help?','sv':'Vad för hjälp?'},
            {'id':1,'start':1.,'end':1.8,'source':'How about a mechanic?','sv':'En mekaniker?'},
            {'id':2,'start':2.,'end':2.8,'source':'The door is open.','sv':'Dörren är stängd.'},
        ]
        before = copy.deepcopy(data)
        def call(req):
            self.assertNotIn('How about murder?', req['system'])
            self.assertNotIn('Return JSON flags only.', req['system'])
            self.assertIn('A short question or answer can inherit', req['system'])
            self.assertIn('do not transfer its defect', req['system'])
            sample = json.loads(req['prompt'])['rows']
            answer = verdict(sample)
            answer['comparisons'][2].update(
                source_meaning='The door is open.', target_meaning='The door is closed.',
                meaning_preserved=False)
            answer['flags'] = [{'id':2,'category':'meaning','source_quote':'open',
                'target_quote':'stängd','reason':'Dörrens tillstånd har ändrats från öppet till stängt.'}]
            return {'response':json.dumps(answer)}
        history = self.run_audit(data, call, whole_file=True)
        self.assertEqual(data, before)
        self.assertEqual([flag['id'] for item in history for flag in item.get('flags',[])], [2])
        self.assertEqual(history[0]['reviewed_rows'][1]['sv'], 'En mekaniker?')

    def test_split_single_cue_keeps_both_actual_neighbors_readonly(self):
        data=rows(4);before=copy.deepcopy(data);seen=[]
        def call(req):
            packet=json.loads(req['prompt']);sample=packet['rows']
            if len(sample)>1:return {'response':'invalid JSON'}
            i=sample[0]['id'];seen.append(i)
            expected=[data[j] for j in (i-1,i+1) if 0<=j<len(data)]
            self.assertEqual(packet['surrounding_context'],expected)
            enum=req['format']['properties']['comparisons']['items']['properties']['id']['enum']
            self.assertEqual(enum,[i])
            return {'response':json.dumps(verdict(sample))}
        history=self.run_audit(data,call)
        self.assertEqual(seen,[0,1,2,3]);self.assertEqual(data,before)
        valid=[a for a in history if a.get('status') not in ('split','reviewer_error')]
        self.assertEqual([a['ids'] for a in valid],[[0],[1],[2],[3]])
        self.assertEqual(valid[1]['surrounding_context'],[data[0],data[2]])

    def test_block_edges_keep_only_missing_immediate_neighbors(self):
        data=rows(13);packets=[]
        def call(req):
            p=json.loads(req['prompt']);packets.append(p)
            return {'response':json.dumps(verdict(p['rows']))}
        self.run_audit(data,call)
        self.assertEqual([r['id'] for r in packets[0]['rows']],list(range(12)))
        self.assertEqual(packets[0]['surrounding_context'],[data[12]])
        self.assertEqual([r['id'] for r in packets[1]['rows']],[10,11,12])
        self.assertEqual(packets[1]['surrounding_context'],[data[9]])

    def test_focused_subset_preserves_continuation_outside_its_existing_window(self):
        data=rows(5);packets=[]
        def call(req):
            p=json.loads(req['prompt']);packets.append(p)
            return {'response':json.dumps(verdict(p['rows']))}
        self.run_audit(data,call,only_ids={1})
        self.assertEqual([r['id'] for r in packets[0]['rows']],[0,1,2])
        self.assertEqual(packets[0]['surrounding_context'],[data[3]])

    def test_context_only_id_cannot_be_flagged_or_approved(self):
        data=rows(13);history=[]
        def call(req):
            p=json.loads(req['prompt']);answer=verdict(p['rows']);neighbor=p['surrounding_context'][0]
            answer['flags']=[{'id':neighbor['id'],'category':'meaning','source_quote':neighbor['source'],
                             'target_quote':neighbor['sv'],'reason':'A context-only id must not become a verdict.'}]
            return {'response':json.dumps(answer)}
        with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'FOCUSED_REVIEW',True), \
                patch.object(worker,'release_language_model_before_asr'),patch.object(worker,'call_ollama',side_effect=call):
            with self.assertRaises(worker.TranslationReviewResponseError):
                worker.assess_translation_quality(data,audit=history)
        self.assertTrue(all(a.get('status') in ('split','reviewer_error') for a in history))
        q={'rows':data[:2],'focused_review':True,'reviews':[{
            'ids':[0],'bad_ids':[],'flags':[],'comparisons':verdict(data[:1])['comparisons'],
            'reviewed_rows':copy.deepcopy(data[:1]),'surrounding_context':copy.deepcopy(data[1:2])}]}
        source=[{k:v for k,v in r.items() if k!='sv'} for r in data[:2]]
        self.assertEqual(set(approved_rows(q,source,data[:2])),{0})

    def test_saved_context_snapshot_does_not_change_with_later_target_edits(self):
        data=rows(13)
        history=self.run_audit(data,lambda req:{'response':json.dumps(verdict(json.loads(req['prompt'])['rows']))})
        data[12]['sv']='A different target later.'
        self.assertEqual(history[0]['surrounding_context'][0]['sv'],'Mål 12.')


if __name__=='__main__':unittest.main()
