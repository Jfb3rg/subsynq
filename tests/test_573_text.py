import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import cpu_performance as p
import specialist_translation as st
import job_performance as view


class Text(unittest.TestCase):
    def test_same_bytes_and_metadata(self):
        for size in (32,220):
            rows=[dict(id=i,source=('This is...' if i==1 else 'a'+str(i)*size),
                       start=i,end=i+.8) for i in range(30)]
            pos = {r['id']:i for i,r in enumerate(rows)}
            langs = {i:'de' if i==14 else 'en' for i in pos}
            passage=[]
            for row in rows:
                args=('m',row,langs[row['id']],'sv',rows,pos,langs)
                self.assertEqual(st.context_request(*args),st.context_request(*args,passage=passage))
                self.assertEqual(st.context_request(*args,rejected=['x']),st.context_request(*args,rejected=['x'],passage=passage))
            rows[-2]['source']='Changed context.'
            self.assertEqual(st.context_request(*args),st.context_request(*args,passage=passage))

    def test_only_verified_tokens_on_adjacent_calls(self):
        with tempfile.TemporaryDirectory() as root:
            meter=p.Meter(Path(root)/'job-1.json','test',{'id':1},1,'0.8.573','cpu')
            job=SimpleNamespace(job_id=1,attempt=1,device='cpu',context_profile_verified=True)
            data=dict(done_reason='stop',prompt_eval_count=200,prompt_eval_cached_count=180,prompt_eval_duration=100000000,
                      weights_loaded=False,engine_instance='a',model_digest='123')
            with patch.object(p,'_active',meter),p.text_role('translate'):
                for update in ({},{},{'engine_instance':'b'},{'engine_instance':None},{'prompt_eval_cached_count':210}):
                    p.text_request(job,'model_complete',{'model':'x'},dict(data,**update))
            m=meter.a['metrics']
            self.assertEqual((m['text_cached_tokens'],m['text_prefix_unknown'],m['text_translate_calls']),(180,2,5))
            self.assertIn('180',view._models(meter.a,'sv'))
