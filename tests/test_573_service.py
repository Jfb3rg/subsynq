import base64
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock
import urllib.request
import wave

sys.path[:0]=['/app','/ai']
import cloud_runtime
import cloud_gpu
import service_pair as sp
import pair_client as client

G=1024**3
MEM=dict(pressure=[0],current_bytes=G,limit_bytes=8*G,available_bytes=4*G,
         file_bytes=0,inactive_file_bytes=0,oom_kill=0,oom=0)
REV='c'*40


def body(text='One', language='en', sample=1):
    f=io.BytesIO()
    with wave.open(f,'wb') as w:
        w.setparams((1,2,16000,0,'NONE',''))
        w.writeframes(bytes([sample,0])*1600)
    return json.dumps(dict(text=text,language=language,audio=base64.b64encode(f.getvalue()).decode())).encode()


class Child:
    starts=0
    closed=0

    def __init__(self,command):
        Child.starts+=1
        self.op=command[-4]
        self.used=False

    def request(self,path,hint,again,timeout):
        assert self.used==again and timeout==420
        self.used=True
        data=Path(path).read_bytes()
        result=dict(status='ok',text=json.loads(data)['text'] if self.op=='align' else data.decode())
        return dict(answer=result,loaded=not again,revision=REV,base=MEM,reserve=G//4,gpu=None,read_ms=19,load_ms=0 if again else 11)

    def close(self):
        Child.closed+=1


class Service(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ,SUBSYNQ_REUSE_SERVICE='both'))
        self.enterContext(patch('resident_asr.ResidentASRProcess',Child))
        self.enterContext(patch.object(sp,'sample',return_value=MEM))
        Child.starts=Child.closed=0
        self.server=sp.Pairs()
        self.addCleanup(self.server.close)
        self.ns=dict(model_lock=threading.Lock(),DEVICE='cpu',DTYPE_NAME='float32',ALIGNER_MODEL='test',
                     release_model=Mock(),CHILD_TIMEOUT_SECONDS=420,MAX_AUDIO_BYTES=1024,SEQUENTIAL=True,
                     language_model=lambda lang:('asr',lang),answer_identity=lambda r,*a:r)
        self.header=self.server.server+'.'+'1'*32+'.'

    def send(self,value,token='-',op='align',language=None):
        data=[]
        handler=SimpleNamespace(path='/'+op,headers={'Content-Length':len(value),'X-SubSynq-Language':language},
                                rfile=io.BytesIO(value),send_json=lambda s,d:data.append((s,d)))
        self.server.handle(handler,self.ns,self.header+token)
        status,result=data[0]
        if status!=200:
            raise ValueError('rejected')
        self.assertEqual(result['pair']['binding'],hashlib.sha256(value).hexdigest())
        return result

    def test_two_calls_then_no_third(self):
        for op,first,second in [('align',body(),body('Two',sample=2)),('identify',b'One',b'Two')]:
            x=self.send(first,op=op)
            self.assertTrue(self.server.health()['pair_active'])
            token=x['pair']['offer']
            y=self.send(second,token,op)
            self.assertEqual((x['text'],y['text'],y['pair']['use']),('One','Two',2))
            self.assertFalse(self.server.health()['pair_active'])
            with self.assertRaises(ValueError):
                self.send(first,token,op)
        self.assertEqual((Child.starts,Child.closed),(2,2))

    def test_reject_profile_and_selectors_even_on_same_route(self):
        for payload in (body(language='de'),b'{"specialist_operation":"sensevoice-chinese"}',
                        b'{"ctc_operation":"x"}',b'{"language":"en","language":"en"}',
                        b'{"specialist_operation":"sensevoice-chinese","ctc_operation":"x"}'):
            x=self.send(body())
            with self.assertRaises(ValueError):
                self.send(payload,x['pair']['offer'])
            self.assertFalse(self.server.health()['pair_active'])
        with self.assertRaises(ValueError):
            self.send(body(),'a'*32)
        self.assertEqual(Child.closed,Child.starts)

    def test_expiry_delayed_close_and_busy_work(self):
        lock=self.ns['model_lock']
        token=self.send(body())['pair']['offer']
        self.server.expire(lock,token)
        self.assertFalse(self.server.health()['pair_active'])
        new=self.send(body())['pair']['offer']
        self.server.expire(lock,token)
        self.assertEqual(self.server.pending['token'],new)
        self.server.pending['expires']=0
        with self.assertRaises(ValueError):
            self.send(body(),new)
        self.assertEqual(Child.closed,2)

    def test_concurrent_single_offer_is_consumed_once(self):
        from concurrent.futures import ThreadPoolExecutor
        token=self.send(body())['pair']['offer']
        with ThreadPoolExecutor(2) as pool:
            calls=[pool.submit(self.send,body(),token) for _ in range(2)]
        self.assertEqual(sum(f.exception() is None for f in calls),1)
        self.assertEqual(Child.closed,1)

    def test_pressure_refusal_and_unload(self):
        token=self.send(body())['pair']['offer']
        with patch.object(sp,'sample',return_value=dict(MEM,pressure=[99])):
            self.assertEqual(self.send(body(),token)['pair']['use'],1)
        self.assertEqual((Child.starts,Child.closed),(2,2))
        token=self.send(body())['pair']['offer']
        self.server.post(SimpleNamespace(headers={},ordinary_post=Mock()),self.ns)
        with self.assertRaises(ValueError):
            self.send(body(),token)
        self.assertEqual(Child.starts,Child.closed)

    def test_budget(self):
        for n in (-1,0,1):
            pressure=dict(MEM,limit_bytes=2*G,current_bytes=G-n,available_bytes=G+G//2+n)
            self.assertEqual(sp.fits(pressure,pressure,G//2),n>=0)
        self.assertFalse(sp.fits({},MEM,G))
        self.assertFalse(sp.fits(MEM,MEM,G,dict(device_free_bytes=0)))
        self.assertTrue(sp.fits(MEM,MEM,G,dict(device_free_bytes=3*G,device_total_bytes=8*G,peak_allocated_bytes=G)))

    def test_client_missing_ack_does_not_retry(self):
        worker=SimpleNamespace(MODEL_JOB=SimpleNamespace(job_id=4,device='cpu',attempt=2,phase='source_review'),
            qwen_health=lambda:dict(self.server.health(),device='cpu'),QWEN_ASR_URL='http://invalid',qwen_request_json=Mock(return_value={}))
        send=Mock(side_effect=TimeoutError())
        with self.assertRaisesRegex(RuntimeError,'kvittens') as error:
            with client.sequence(worker,'align','cpu') as advance:
                advance('en','en')
                client.send(urllib.request.Request('http://invalid',data=body()),'align','en',send)
        self.assertIsInstance(error.exception.__context__,TimeoutError)
        send.assert_called_once()
        worker.qwen_request_json.assert_called_once()

    def test_client_full_round_trip_and_missing_support(self):
        worker=SimpleNamespace(MODEL_JOB=SimpleNamespace(job_id=4,device='cpu',attempt=2,phase=None),
                                qwen_health=lambda:dict(self.server.health(),device='cpu'))
        def send(req,attempts):
            self.assertEqual(attempts,1)
            return self.server.request(self.ns,'align',req.get_header(sp.HEADER.capitalize()),req.data,None)
        with client.sequence(worker,'align','cpu') as advance:
            for i,text in enumerate(('One','Two')):
                self.assertEqual(advance('en','en' if not i else None),bool(i))
                result=client.send(urllib.request.Request('http://invalid',data=body(text)),'align','en',send)
                self.assertEqual(result['text'],text)
                self.assertNotIn('pair',result)
        self.assertEqual(Child.starts,1)
        worker.qwen_health=lambda:{'status':'ready'}
        with client.sequence(worker,'align','cpu') as advance:
            advance('en','en')
            self.assertEqual(client.send(None,'align','en',lambda req:'ordinary'),'ordinary')

    def test_staged_cuda_reader_uses_its_own_globals(self):
        runtime=cloud_runtime.package()
        files=json.loads(runtime['payload'])
        self.assertIn('service_pair.py',files)
        import types
        module=types.ModuleType('cloud_inference')
        exec(files['cloud_inference.py'],vars(module))
        import ast
        tree=ast.parse(cloud_gpu.compact_python(runtime['qwen_source'],rename_locals=True))
        fn=next(item for item in tree.body if getattr(item,'name',None)=='load_model')
        ns=dict(model=None,model_id=None,language_model=lambda lang:('q',lang),ASR_MODEL='q',
                DEVICE='cuda',DTYPE_NAME='float16',DTYPES={'float16':'float16'},Qwen3ASRModel=Mock(),time=Mock())
        with patch.dict(sys.modules,cloud_inference=module):
            exec(compile(ast.Module(body=[fn],type_ignores=[]),'service','exec'),ns)
            self.assertIs(ns['load_model'](with_alignment=False),ns['model'])
            self.assertIs(ns['load_model'](with_alignment=False),ns['model'])
        ns['Qwen3ASRModel'].from_pretrained.assert_called_once()

    def test_silero_startup_precedes_runtime_install(self):
        import ast
        import types
        runtime=cloud_runtime.package()
        tree=ast.parse(cloud_gpu.compact_python(runtime['qwen_source'],rename_locals=True))
        functions={f.name:f for f in tree.body if isinstance(f,ast.FunctionDef)}
        ns=dict(DEVICE='cpu')
        with patch.dict(sys.modules,cloud_inference=None,cloud_children=None,service_pair=None):
            exec(compile(ast.Module(body=[functions['gpu_vad'],functions['silero_scores']],type_ignores=[]),'service','exec'),ns)
            with self.assertRaisesRegex(RuntimeError,'CUDA'):
                ns['gpu_vad'](bytes(2048))
        # The staged ordinary branch must still use the real top-level service state.
        module=types.ModuleType('cloud_inference')
        exec(json.loads(runtime['payload'])['cloud_inference.py'],vars(module))
        method=next(f for f in next(c for c in tree.body if getattr(c,'name',None)=='Handler').body
                    if getattr(f,'name',None)=='ordinary_post')
        ns.update(MAX_AUDIO_BYTES=100,SEQUENTIAL=True,tempfile=__import__('tempfile'),
                  model_lock=threading.Lock(),time=__import__('time'),run_child=lambda *a:{'status':'ok'},
                  answer_identity=lambda response,*a:response)
        req=SimpleNamespace(path='/identify',headers={'Content-Length':'4'},rfile=io.BytesIO(b'test'),send_json=Mock())
        with patch.dict(sys.modules,cloud_inference=module):
            exec(compile(ast.Module(body=[method],type_ignores=[]),'service','exec'),ns)
            ns['ordinary_post'](req)
        req.send_json.assert_called_once_with(200,{'status':'ok'})
        self.assertIn('last_used',ns)
