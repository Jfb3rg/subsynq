from contextlib import contextmanager
import hashlib
import re
import secrets
import threading
import urllib.request

import cpu_performance as performance
from service_pair import enabled, HEADER

state = threading.local()


def send(request, operation, language, ordinary, **kwargs):
    pair = getattr(state, 'pair', None)
    if not pair or pair.operation != operation:
        return ordinary(request, **kwargs)
    return pair.send(request, language, ordinary, **kwargs)


class Session:
    def __init__(self, worker, operation, device):
        self.worker, self.operation, self.device = worker, operation, device
        self.scope = secrets.token_hex(16)
        self.server = self.offer = self.revision = self.language = None
        self.failed = self.outstanding = self.receiving = False
        self.owner = self.identity()

    def identity(self):
        job = self.worker.MODEL_JOB
        return tuple(getattr(job,k,None) or ('asr' if k=='phase' else None) for k in ('job_id','attempt','phase','device'))

    def send(self, request, language, ordinary, **kwargs):
        health = self.worker.qwen_health() or {}
        if not self.server:
            if (health.get('pair_protocol') != 1 or self.operation not in (health.get('pair_operations') or [])
                    or health.get('device') != ('cpu' if self.device in ('cpu','cloud-cpu') else 'cuda')
                    or not re.fullmatch('[a-f0-9]{32}',str(health.get('pair_server')))):
                return ordinary(request,**kwargs)
            self.server, self.language = health['pair_server'], language
        if self.failed or self.owner != self.identity() or self.server != health.get('pair_server') or self.language != language:
            raise RuntimeError('Modellövergången saknar mottagare.')
        token = self.offer or '-'
        request.add_header(HEADER,'.'.join((self.server,self.scope,token)))
        self.outstanding = self.failed = True
        result = ordinary(request, attempts=1)
        proof = result.pop('pair',None) or {}
        offer, use, rev = (proof.get(k) for k in ('offer','use','revision'))
        if (result.get('status') != 'ok' or proof.get('server') != self.server or proof.get('scope') != self.scope
                or proof.get('token') != token or proof.get('binding') != hashlib.sha256(request.data).hexdigest()
                or type(use) is not int or use not in (1,2) or proof.get('closed') is not (offer is None)
                or use == 2 and (not self.offer or self.revision != rev)
                or offer is not None and (self.offer or not re.fullmatch('[a-f0-9]{32}',str(offer))
                                         or not re.fullmatch('[a-f0-9]{40}',str(rev)))):
            raise RuntimeError('Modellövergången kunde inte verifieras.')
        self.outstanding = offer is not None
        self.failed = False
        self.offer, self.revision = offer, rev
        performance.add('pair_'+self.operation+('_reused' if use==2 else '_single'))
        return result

    def finish(self):
        if not self.server:
            return
        if self.outstanding:
            request = urllib.request.Request(self.worker.QWEN_ASR_URL+'/unload',data=b'')
            ack = self.worker.qwen_request_json(request,attempts=1,timeout=45)
            if (ack.get('pair_server') != self.server or ack.get('pair_active') is not False
                    or ack.get('model_loaded') is not False):
                raise RuntimeError('Saknar kvittens på stängd modellprocess.')
        if self.device.startswith('cloud-'):
            ack = self.worker.release_cloud_gpu_memory() or {}
            if (ack.get('pair_server') != self.server or ack.get('pair_active') is not False
                    or ack.get('qwen') is None or not self.worker.qwen_health()):
                raise RuntimeError('Molntjänsten bekräftade inte frigöringen.')
        if self.failed:
            raise RuntimeError('Avbruten modellövergång.')


@contextmanager
def sequence(worker, operation, device):
    session = None

    def advance(language, next_language):
        nonlocal session
        if (session and session.offer and not session.receiving and not session.failed
                and session.owner == session.identity() and session.target == language):
            session.receiving = True
            return True
        close()
        if enabled(operation) and language and language == next_language:
            candidate = Session(worker,operation,device)
            if all(candidate.owner) and candidate.owner[-1] == device:
                candidate.target = next_language
                state.pair = session = candidate
        return False

    def close():
        nonlocal session
        if session:
            previous = session
            state.pair = session = None
            previous.finish()

    try:
        yield advance
    finally:
        close()
