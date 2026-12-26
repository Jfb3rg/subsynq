"""Quota, real transport envelopes and serial ownership. No model or network."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import urllib.request
import wave

import memory_pressure as memory
import pair_client as client
import service_pair as service

G = 1024**3
MEM = dict(pressure=[0], current_bytes=G, limit_bytes=8*G, available_bytes=4*G,
           file_bytes=0, inactive_file_bytes=0, oom_kill=0, oom=0)


class Threads(unittest.TestCase):
    def test_quota_and_affinity_are_independent_limits(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(os, 'sched_getaffinity', return_value=set(range(12))):
            root = Path(temp)
            for value, expected in [('max 100000',12),('600000 100000',6),('350000 100000',3),
                                    ('25000 100000',1),('100 0',12),('bad',12)]:
                (root/'cpu.max').write_text(value)
                self.assertEqual(memory.cpu_budget(20,root),expected)
            (root/'cpu.max').unlink()
            (root/'cpu').mkdir()
            (root/'cpu/cpu.cfs_quota_us').write_text('500000')
            (root/'cpu/cpu.cfs_period_us').write_text('100000')
            self.assertEqual(memory.cpu_budget(20,root),5)
            self.assertEqual(memory.cpu_budget(2,root),2)

    def test_respect_smaller_operator_limit_in_children(self):
        torch = Mock()
        torch.get_num_threads.side_effect = [20, 3]
        with patch.dict(os.environ, OMP_NUM_THREADS='3',MKL_NUM_THREADS='7'), patch.object(memory,'cpu_budget',return_value=6):
            self.assertEqual(memory.configure_cpu(torch),3)
            torch.set_num_threads.assert_called_once_with(3)
            self.assertEqual(os.getenv('MKL_NUM_THREADS'),'3')


def wav(n=1600, value=1):
    f = io.BytesIO()
    with wave.open(f,'wb') as out:
        out.setparams((1,2,16000,0,'NONE',''))
        out.writeframes(bytes([value,0])*n)
    return f.getvalue()


def group(*clips):
    return json.dumps(dict(clips=[dict(audio=base64.b64encode(c).decode(),
                                      sha256=hashlib.sha256(c).hexdigest()) for c in clips])).encode()


class Child:
    starts = closed = 0

    def __init__(self,command):
        self.op = command[-5]
        self.used = False
        Child.starts += 1

    def request(self,path,hint,again,timeout):
        assert self.used == again
        self.used = True
        data = Path(path).read_bytes()
        if self.op == 'languages':
            labels = [dict(language='English',source_sha256=c['sha256']) for c in json.loads(data)['clips']]
            answer = dict(status='ok',languages=labels)
        else:
            answer = dict(status='ok',language=hint or 'English',text=hashlib.sha256(data).hexdigest())
        return dict(answer=answer,loaded=not again,revision='d'*40,base=MEM,reserve=G//4,gpu=dict(device_free_bytes=5*G,device_total_bytes=8*G,peak_allocated_bytes=G),read_ms=1,load_ms=0 if again else 11)

    def close(self):
        Child.closed += 1


class Series(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ,SUBSYNQ_REUSE_SERVICE='both',SUBSYNQ_QWEN_SEQUENTIAL='1'))
        self.enterContext(patch('resident_asr.ResidentASRProcess',Child))
        self.enterContext(patch.object(service,'sample',return_value=MEM))
        Child.starts = Child.closed = 0
        self.server = service.Pairs()
        self.addCleanup(self.server.close)
        self.ns = dict(model_lock=__import__('threading').Lock(), DEVICE='cpu', DTYPE_NAME='float32', SEQUENTIAL=True,
                       release_model=Mock(), CHILD_TIMEOUT_SECONDS=420, MAX_AUDIO_BYTES=20*1024**2,
                       language_model=lambda hint: ('model',hint), answer_identity=lambda result,*args: result)
        self.w = SimpleNamespace(MODEL_JOB=SimpleNamespace(job_id=7,device='cpu',attempt=1,phase='asr'),
                                 qwen_health=lambda:dict(self.server.health(),device=self.ns['DEVICE']),
                                 QWEN_ASR_URL='http://invalid',qwen_request_json=self.unload,
                                 JobCancelled=type('Cancel',(RuntimeError,),{}), check_cancelled=Mock())
        self.uses = []

    def unload(self,req,**kwargs):
        self.server.close()
        return dict(self.server.health(),model_loaded=False,status='ready')

    def series(self,op='identify'):
        return client.series(self.w,{'id':7},self.w.MODEL_JOB.device,op)

    def send(self,data,language=None,op='identify',change=None):
        def transport(req,**kw):
            value = req.get_header(service.HEADER.capitalize())
            answer = self.server.request(self.ns,op,value,req.data,language)
            self.uses.append(answer['pair']['use'])
            if change:
                change(answer['pair'])
            return answer
        req = urllib.request.Request('http://invalid/'+op,data=data)
        return client.send(req,op,language,transport)

    def test_new_audio_per_read_four_then_restart_and_release(self):
        with self.series():
            for n in range(5):
                sample = wav(value=n)
                self.assertEqual(self.send(sample)['text'],hashlib.sha256(sample).hexdigest())
        self.assertEqual(self.uses,[1,2,3,4,1])
        self.assertEqual((Child.starts,Child.closed),(2,2))
        self.assertFalse(self.server.health()['pair_active'])

    def test_language_hint_change_or_longer_audio_restarts(self):
        with self.series():
            for hint,n in [(None,100),('English',100),('English',110),('English',105),(None,100)]:
                self.send(wav(n),hint)
        self.assertEqual(self.uses,[1,1,1,2,1])
        self.assertEqual(Child.closed,Child.starts)

    def test_audio_budget_not_just_number_of_requests(self):
        with self.series():
            for _ in range(3):
                self.send(wav(21*16000))
        self.assertEqual(self.uses,[1,2,1])

    def test_pressure_change_refuses_continuation(self):
        with self.series():
            self.send(wav())
            with patch.object(service,'sample',return_value=dict(MEM,pressure=[1])):
                self.send(wav())
        self.assertEqual(self.uses,[1,1])
        self.assertEqual(Child.closed,2)

    def test_proof_or_owner_mismatch_closes_child(self):
        with self.assertRaises(RuntimeError), self.series():
            self.send(wav(),change=lambda x:x.update(binding='a'*64))
        self.assertFalse(self.server.health()['pair_active'])
        with self.assertRaises(RuntimeError), self.series():
            self.send(wav())
            self.w.MODEL_JOB.attempt += 1
            self.send(wav())
        self.assertEqual(Child.closed,Child.starts)

    def test_cancellation_releases_without_waiting_for_timeout(self):
        with self.assertRaises(self.w.JobCancelled), self.series():
            self.send(wav())
            raise self.w.JobCancelled()
        self.assertFalse(self.server.health()['pair_active'])
        self.assertIsNone(client.state.series)

    def test_unavailable_or_resident_identify_uses_ordinary_call(self):
        original = Mock(return_value='normal')
        for device in ('cpu','nvidia-cuda','cloud-runpod'):
            self.w.MODEL_JOB.device = device
            self.w.qwen_health = lambda: {} if not device.startswith('cloud-') else dict(self.server.health(),device='cuda')
            with self.series():
                self.assertEqual(client.send(None,'identify',None,original),'normal')
        self.assertEqual(Child.starts,0)

    def test_language_groups_on_cpu_local_and_cloud_cuda(self):
        for device in ('cpu','nvidia-cuda','cloud-runpod'):
            self.w.MODEL_JOB.device = device
            self.ns.update(DEVICE='cpu' if device=='cpu' else 'cuda',SEQUENTIAL=not device.startswith('cloud-'))
            with patch.dict(os.environ,SUBSYNQ_QWEN_SEQUENTIAL=str(int(self.ns['SEQUENTIAL']))):
                with self.series('languages'):
                    for n in (2,1):
                        answer = self.send(group(*[wav()]*n),op='languages')
                        self.assertEqual(len(answer['languages']),n)
                        self.assertNotIn('text',answer)
        self.assertEqual(self.uses,[1,2]*3)
        self.assertEqual(Child.closed,3)

    def test_restart_between_reads_and_on_exit(self):
        with self.series():
            for _ in range(2):
                self.send(wav())
                self.server.close()
                self.server = service.Pairs()
                self.addCleanup(self.server.close)
        self.assertEqual(self.uses,[1,1])

    def test_overlong_read_runs_alone(self):
        with self.series():
            self.send(wav())
            ordinary = Mock(return_value='normal')
            req = urllib.request.Request('http://invalid/identify',data=wav(31*16000))
            self.assertEqual(client.send(req,'identify',None,ordinary),'normal')
            self.assertFalse(self.server.health()['pair_active'])
            self.send(wav())
        self.assertEqual(self.uses,[1,1])

    def test_failed_release_prevents_transition_but_not_cancellation(self):
        self.w.qwen_request_json = Mock(side_effect=RuntimeError('offline'))
        with self.assertRaisesRegex(RuntimeError,'offline'), self.series():
            self.send(wav())
        with self.assertRaises(self.w.JobCancelled), self.series():
            self.send(wav())
            raise self.w.JobCancelled('cancel')
        models, remote = Mock(), Mock()
        models.release_qwen.side_effect = RuntimeError('offline')
        with self.assertRaises(self.w.JobCancelled):
            try:
                raise self.w.JobCancelled()
            finally:
                client.release_after_series(models,remote)
        remote.assert_called_once()
        with self.assertRaisesRegex(RuntimeError,'offline'):
            client.release_after_series(models,remote)

    def test_child_exit_returns_temporary_error_only_on_reuse(self):
        from resident_asr import ReaderExited
        with self.series():
            self.send(wav())
            session = client.state.series
            for token, status in [(session.offer,503), ('-',500)]:
                handler = SimpleNamespace(path='/identify',headers={'Content-Length':len(wav())},
                                          rfile=io.BytesIO(wav()),send_json=Mock())
                with patch.object(Child,'request',side_effect=ReaderExited('exit')):
                    self.server.handle(handler,self.ns,'.'.join(('s1',session.server,session.scope,token)))
                self.assertEqual(handler.send_json.call_args.args[0],status)
                self.assertFalse(self.server.health()['pair_active'])

    def test_expired_upload_does_not_consume_a_continuation(self):
        with self.series():
            self.send(wav())
            self.server.pending['expires'] = 0
            handler = SimpleNamespace(path='/identify',headers={'Content-Length':len(wav())},
                                      rfile=io.BytesIO(wav()),send_json=Mock())
            current = client.state.series
            header = '.'.join(('s1',current.server,current.scope,current.offer))
            self.server.handle(handler,self.ns,header)
            self.assertEqual(handler.send_json.call_args.args[0],503)
            self.assertFalse(self.server.health()['pair_active'])
            self.send(wav())
        self.assertEqual(self.uses,[1,1])


class WorkingSet(unittest.TestCase):
    def read(self, reset, peak, pressure):
        import sys
        import parakeet_process
        model = SimpleNamespace(transcribe=lambda **kw:[SimpleNamespace(language='English',text='ok')])
        torch = SimpleNamespace(float32='float32')
        fake = SimpleNamespace(Qwen3ASRModel=Mock(), Qwen3ForcedAligner=Mock())
        fake.Qwen3ASRModel.from_pretrained.return_value = model
        samples = [dict(peak_rss_bytes=6*G,rss_bytes=3*G),dict(peak_rss_bytes=peak)]
        with patch.dict(sys.modules,torch=torch,qwen_asr=fake), patch.object(service,'begin_read',return_value=reset), \
                patch.object(service,'evidence',return_value='d'*40), \
                patch.object(service,'sample',side_effect=[MEM,dict(MEM,pressure=pressure)]), \
                patch.object(parakeet_process,'memory_status',side_effect=samples):
            return service.Reader('identify','cpu','float32','qwen',series=True).read('input.wav',None,False)

    def test_peak_is_for_reads_only(self):
        result = self.read(True,4*G,[0])
        self.assertEqual((result['start_peak'],result['read_peak'],result['reserve']),(6*G,4*G,G))

    def test_no_offer_on_unknown_peak_or_pressure(self):
        for args in [(False,6*G,[0]),(True,None,[0]),(True,2*G,[0]),(True,4*G,[1])]:
            result = self.read(*args)
            self.assertIsNone(result['reserve'])
            self.assertEqual(result['answer']['text'],'ok')
