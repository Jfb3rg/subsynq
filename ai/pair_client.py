from contextlib import contextmanager
import hashlib
import re
import secrets
import threading
import sys
import urllib.request

import cpu_performance as performance
from service_pair import enabled, HEADER

state = threading.local()


def send(request, operation, language, ordinary, **kwargs):
    pair = getattr(state, 'pair', None) or getattr(state, 'series', None)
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

    def close_pending(self, attempts=1):
        if self.outstanding:
            request = urllib.request.Request(self.worker.QWEN_ASR_URL+'/unload',data=b'')
            ack = self.worker.qwen_request_json(request,attempts=attempts,timeout=45)
            if (not self.closed_server(ack) or ack.get('pair_active') is not False
                    or ack.get('model_loaded') is not False):
                raise RuntimeError('Saknar kvittens på stängd modellprocess.')
            self.outstanding = False
            self.offer = None

    def closed_server(self, ack):
        return ack.get('pair_server') == self.server

    def finish(self):
        if not self.server:
            return
        self.close_pending()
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


class SerialReads(Session):
    """One HTTP request per clip, even on a hit. Never share results."""
    use = 0

    def close_pending(self, attempts=3):
        super().close_pending(attempts)

    def closed_server(self, ack):
        if super().closed_server(ack):
            return True
        # Verify the replacement service independently if it restarted on exit.
        server = ack.get('pair_server')
        if not isinstance(server, str) or not re.fullmatch('[a-f0-9]{32}', server):
            return False
        health = self.worker.qwen_health() or {}
        return health.get('pair_server') == server and health.get('pair_active') is False

    def prepare_retry(self, request):
        # The worker has already classified the failure and charged the attempt.
        # An ordinary POST closes any pending child under the same dispatch lock.
        self.worker.check_cancelled(self.owner[0])
        if self.owner != self.identity():
            raise RuntimeError('Modellseriens jobb eller försök har ändrats.')
        request.remove_header(HEADER.capitalize())
        performance.add('series_'+self.operation+'_fallback')

    def send(self, request, language, ordinary, **kwargs):
        if self.owner != self.identity():
            raise RuntimeError('Modellseriens jobb eller försök har ändrats.')
        if self.failed:
            self.close_pending()
            return ordinary(request, **kwargs)
        health = self.worker.qwen_health() or {}
        server = health.get('pair_server')
        if server != self.server and health.get('pair_active') is False and re.fullmatch('[a-f0-9]{32}', str(server)):
            # Fresh server, no continuation from the previous process.
            self.outstanding = False
            self.offer = None
        if (health.get('pair_protocol') != 1
                or self.operation not in (health.get('series_operations') or [])
                or self.operation == 'identify' and len(request.data) > 30 * 32000 + 1024
                or health.get('device') != ('cpu' if self.device == 'cpu' else 'cuda')
                or not re.fullmatch('[a-f0-9]{32}', str(server))):
            self.close_pending()
            return ordinary(request, **kwargs)
        if self.outstanding and server != self.server:
            raise RuntimeError('Qwen-tjänsten byttes under pågående modellserie.')
        if health.get('pair_active') is False or language != self.language:
            # On profile change '-' makes the server close before it loads.
            self.offer = None
        token = self.offer or '-'
        self.server, self.language = server, language
        request.add_header(HEADER, '.'.join(('s1', server, self.scope, token)))
        request._series_retry = self.prepare_retry
        self.outstanding = self.failed = True
        result = ordinary(request, **kwargs)
        if not request.has_header(HEADER.capitalize()):
            # A normal response after a transport retry must be validated in
            # exactly the same way as other isolated reads.
            if 'pair' in result:
                raise RuntimeError('Oväntat seriesvar efter omförsök.')
            self.outstanding = False
            self.offer = None
            return result
        proof = result.pop('pair', None) or {}
        offer, use, rev = (proof.get(k) for k in ('offer','use','revision'))
        limit = 2 if self.operation == 'languages' else 4
        if (result.get('status') != 'ok' or proof.get('server') != server
                or proof.get('scope') != self.scope or proof.get('token') != token
                or proof.get('binding') != hashlib.sha256(request.data).hexdigest()
                or proof.get('closed') is not (offer is None)
                or type(use) is not int or not 1 <= use <= limit
                or use > 1 and (not self.offer or use != self.use + 1 or self.revision != rev)
                or offer is not None and (use == limit or offer == token
                    or not isinstance(offer, str) or not re.fullmatch('[a-f0-9]{32}', offer)
                    or not isinstance(rev, str) or not re.fullmatch('[a-f0-9]{40}', rev))):
            raise RuntimeError('Modellseriens svar kunde inte verifieras.')
        self.outstanding, self.failed = offer is not None, False
        self.offer, self.use, self.revision = offer, use, rev
        performance.add('series_'+self.operation+('_reused' if use > 1 else '_single'))
        return result


@contextmanager
def series(worker, job, device, operation):
    # The resident cloud /identify already reuses weights until stage release.
    # The enclosing model owner still owns final local and remote release.
    if (not enabled('identify') or not getattr(worker, 'MODEL_JOB', None)
            or getattr(state, 'pair', None) or getattr(state, 'series', None)
            or operation == 'identify' and device not in ('cpu', 'nvidia-cuda')):
        yield
        return
    session = SerialReads(worker, operation, device)
    if not all(session.owner) or session.owner[0] != job['id'] or session.owner[-1] != device:
        yield
        return
    state.series = session
    try:
        yield
    finally:
        state.series = None
        closing_error = sys.exc_info()[1]
        try:
            session.close_pending()
        except Exception:
            if closing_error is None:
                raise
            print('Kunde inte bekräfta avlastning av avbruten Qwen-serie.', file=sys.stderr)


def release_after_series(models, release_remote):
    """Always attempt both releases. Preserve an in-flight cancellation."""
    original = sys.exc_info()[1]
    try:
        try:
            models.release_qwen()
        finally:
            release_remote()
    except Exception:
        if original is None:
            raise
        print('Kunde inte bekräfta avlastningen efter avbruten språkgranskning.', file=sys.stderr)
