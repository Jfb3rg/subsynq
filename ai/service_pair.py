"""Bounded uploads and serial handoffs. No audio, words or predictions survive a request."""
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile
import threading
import time

HEADER = 'X-SubSynq-Pair'
GIB = 1024**3
# One request body must arrive whole within this time, and only this many bodies are held in memory at once.
UPLOAD_SECONDS = 120
upload_slots = threading.BoundedSemaphore(4)


class Upload:
    """Stands in for a request's rfile. read() returns the whole body or raises. It is always called before a model lock is
    taken, so a stalled sender never delays /unload."""
    def __init__(self, stream, link, patience):
        self.stream, self.link, self.patience = stream, link, patience
        self.held = self.late = False

    def read(self, size):
        if not self.held and not upload_slots.acquire(timeout=self.patience):
            self.late = True
            raise TimeoutError('Tjänsten är upptagen.')
        self.held = True
        body, end, before = bytearray(), time.monotonic()+UPLOAD_SECONDS, self.link.gettimeout()
        try:
            while len(body) < size:
                left = end-time.monotonic()
                if left <= 0:
                    raise TimeoutError
                self.link.settimeout(left)
                part = self.stream.read1(min(65536, size-len(body)))
                if not part:
                    raise ValueError('Avbruten överföring.')
                body += part
        except TimeoutError:
            self.late = True
            raise TimeoutError('Överföringen tog för lång tid.') from None
        finally:
            self.link.settimeout(before)
        return bytes(body)


@contextmanager
def upload(handler, patience):
    """Bound the request's body. The slot is kept until the request ends, since the body stays in memory that long.
    A late upload never reached a model, so whichever route reports it answers 503: the client may send it again."""
    if getattr(handler, 'connection', None) is None:        # called directly: there is no sender to wait for
        yield
        return
    stream, send = handler.rfile, handler.send_json
    handler.rfile = bounded = Upload(stream, handler.connection, patience)
    handler.send_json = lambda status, data: send(503 if bounded.late else status, data)
    try:
        yield
    finally:
        handler.rfile, handler.send_json = stream, send
        if bounded.held:
            upload_slots.release()


def enabled(operation):
    return operation in ('align', 'identify') and os.getenv('SUBSYNQ_REUSE_SERVICE') in (operation, 'both')


def sample():
    import parakeet_process
    data = parakeet_process.owner_memory()
    from memory_pressure import pressure
    snapshot = pressure()
    if snapshot and None not in snapshot:
        data['pressure'] = list(snapshot)
    return data


def fits(before, current, extra, cuda=None):
    if (not before.get('pressure') or before['pressure'] != current.get('pressure')
            or None in before['pressure']):
        return False
    keys = ('oom','oom_kill','available_bytes','limit_bytes','current_bytes','inactive_file_bytes','file_bytes')
    if any(type(s.get(k)) is not int or s[k] < 0 for s in (before,current) for k in keys):
        return False
    if (any(before[k] != current[k] for k in ('limit_bytes','oom','oom_kill'))
            or type(extra) is not int or extra <= 0):
        return False
    if cuda is not None:
        free, total, peak = (cuda.get(k) for k in ('device_free_bytes','device_total_bytes','peak_allocated_bytes'))
        if (any(type(n) is not int or n <= 0 for n in (free,total,peak))
                or not max(GIB,total//10)+peak <= free <= total):
            return False
    for s in (before,current):
        limit, used, cold = s['limit_bytes'], s['current_bytes'], s['inactive_file_bytes']
        if (not 0 <= cold <= s['file_bytes'] <= used <= limit
                or limit-used+cold < max(GIB//2,(limit+9)//10)+extra or s['available_bytes'] < GIB+extra):
            return False
    return True


class ExpiredSeries(RuntimeError):
    """No continuation was consumed. The caller may use an ordinary request."""


def series_operations():
    if not enabled('identify'):
        return []
    # The cloud service already retains /identify weights. Language requests
    # run in isolated children even when SEQUENTIAL is off.
    return ['languages', 'identify'] if os.getenv('SUBSYNQ_QWEN_SEQUENTIAL', '1') == '1' else ['languages']


def audio_sizes(op, body):
    """Bound a series by both total samples and the longest serial read."""
    import base64
    import io
    import wave
    if op == 'languages':
        request = json.loads(body)
        clips = request.get('clips')
        if set(request) != {'clips'} or not isinstance(clips, list) or not 1 <= len(clips) <= 8:
            raise ValueError('Ogiltig språkgrupp.')
        buffers = [base64.b64decode(clip['audio'], validate=True) for clip in clips]
    else:
        buffers = [body]
    sizes = []
    for raw in buffers:
        with wave.open(io.BytesIO(raw)) as wav:
            n = wav.getnframes()
            if ((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000)
                    or n <= 0 or len(wav.readframes(n)) != n*2):
                raise ValueError('Ogiltigt ljud i modellserien.')
            sizes.append(n)
    return sum(sizes), max(sizes)


def begin_read():
    """Only in a dedicated series child. Keep the startup high-water mark
    separately. Linux 5 resets only this process's RSS peak, never the cgroup."""
    try:
        Path('/proc/self/clear_refs').write_text('5\n')
        return True
    except OSError:
        return False


def selector(body):
    def unique(fields):
        obj = dict(fields)
        if len(obj) != len(fields):
            raise ValueError('Duplicerat fält för tidsättning.')
        return obj
    obj = json.loads(body, object_pairs_hook=unique)
    if 'specialist_operation' in obj and ('ctc_operation' in obj or obj['specialist_operation'] != 'sensevoice-chinese'):
        raise ValueError('Ogiltigt val av specialist.')
    if 'ctc_operation' in obj and not obj['ctc_operation']:
        raise ValueError('Ogiltig CTC-operation.')
    return obj


def evidence(active, device, precision):
    model = active.model
    if (str(model.device).split(':')[0] != device or any(p.device.type != device for p in model.parameters())):
        raise RuntimeError('Modellen kör på fel enhet.')
    rev = getattr(model.config, '_commit_hash', None)
    if str(model.dtype).split('.')[-1] == precision and re.fullmatch('[a-f0-9]{40}', str(rev)):
        return rev


class Reader:
    def __init__(self, op, device, dtype, name, service=None, *, series=False):
        self.series = series
        self.op, self.device, self.dtype, self.name = op, device, dtype, name
        self.service, self.active, self.revision = service, None, None

    def read(self, path, language, again):
        import parakeet_process
        import torch
        if self.device not in ('cpu','cuda') or self.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('Den valda enheten saknas.')
        first = time.monotonic()
        already = False
        if again:
            if not self.revision or evidence(self.active,self.device,self.dtype) != self.revision:
                raise RuntimeError('Modellens revision ändrades.')
            if self.service and self.service['model'] is not self.active:
                raise RuntimeError('Serverns modell byttes ut.')
            if self.device == 'cuda' and not fits(self.base,sample(),self.reserve,parakeet_process.cuda_memory()):
                return dict(status='ok', refused=True)
        elif self.service:
            already = self.service['model'] is not None and self.service['model_id'] == self.name
            self.active = self.service['load_model'](with_alignment=False, language=('tamil' if self.name != self.service['ASR_MODEL'] else language))
        else:
            from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner
            opts = dict(device_map=self.device, dtype=getattr(torch,self.dtype), local_files_only=True)
            self.active = (Qwen3ForcedAligner.from_pretrained(self.name, **opts) if self.op == 'align' else
                           Qwen3ASRModel.from_pretrained(self.name, max_inference_batch_size=1, max_new_tokens=256, **opts))
        loaded = time.monotonic()
        self.revision = evidence(self.active,self.device,self.dtype)
        memory = parakeet_process.memory_status()
        resident = memory.get('rss_bytes')
        if not again:
            self.start_peak = memory.get('peak_rss_bytes')
            if self.series:
                self.measured = bool(self.start_peak and resident and self.start_peak >= resident and begin_read())
                self.baseline = resident
        if self.series:
            resident = self.baseline if self.measured else None
            before = sample()
        if self.op == 'languages':
            from qwen_languages import run
            output = str(path)+'.labels'
            run(path, output, None, lambda **kw: self.active, self.device, self.name)
            result = json.loads(Path(output).read_text())
        elif self.op == 'align':
            from forced_alignment import align
            result = align(Path(path).read_bytes(), self.device, self.dtype, self.name, active=self.active)
        else:
            entry = self.active.transcribe(audio=path,language=language,return_time_stamps=False)[0]
            result = dict(status='ok', language=entry.language, text=entry.text.strip(), items=[])
        done = time.monotonic()
        # Reserve peak *additional* working memory, never count resident
        # weights a second time. Failure to measure disallows an offer.
        peak = parakeet_process.memory_status().get('peak_rss_bytes')
        self.reserve = max(256*1024**2,peak-resident) if peak and resident and peak >= resident else None
        self.base = sample()
        gpu = parakeet_process.cuda_memory() if self.device == 'cuda' else None
        if self.series and (not fits(before, self.base, self.reserve, gpu)
                            or self.device == 'cuda' and not gpu):
            self.reserve = None
        return dict(status='ok', answer=result, revision=self.revision, base=self.base, reserve=self.reserve,
                    start_peak=self.start_peak, read_peak=peak if self.series and self.measured else None,
                    gpu=gpu, loaded=not (already or again), load_ms=round((loaded-first)*1000),
                    read_ms=round((done-loaded)*1000))


class Pairs:
    def __init__(self):
        self.dispatch = threading.Lock()
        self.server = secrets.token_hex(16)
        self.child = self.reader = self.pending = self.timer = None
        self.busy = False

    def health(self):
        ops = [op for op in ('align','identify') if enabled(op)]
        if not ops:
            return {}
        return dict(pair_protocol=1, pair_operations=ops, pair_server=self.server,
                    series_operations=series_operations(),
                    pair_active=self.busy or self.child is not None or self.reader is not None)

    def close(self):
        if self.timer:
            self.timer.cancel()
        self.timer = self.pending = None
        if self.child:
            self.child.close()
            self.child = None
        if self.reader:
            self.reader.service['release_model']()
            self.reader = None

    def expire(self, lock, token):
        with lock:
            if self.pending and self.pending['token'] == token:
                self.close()

    def request(self, ns, op, value, body, language):
        import forced_alignment
        from resident_asr import ResidentASRProcess, ReaderExited
        start = time.monotonic()
        series = value.startswith('s1.')
        server, scope, token = value.removeprefix('s1.').split('.')
        permitted = op in series_operations() if series else enabled(op)
        if series and server != self.server:
            raise ExpiredSeries()
        if not permitted or server != self.server or not re.fullmatch('[0-9a-f]{32}', scope):
            raise ValueError('Fel tjänst eller kontroll.')
        if series:
            if op == 'languages' and language or op == 'identify' and not ns['SEQUENTIAL']:
                raise ValueError('Fel körväg för modellserien.')
            samples, longest = audio_sizes(op, body)
        if op == 'align':
            data = selector(body)
            if set(data) != {'audio','text','language'}:
                raise ValueError('Ogiltig tidsättningsprofil.')
            audio, text = forced_alignment.decode_request(body)
            language = hint = data['language']
            name = ns['ALIGNER_MODEL']
        else:
            if language and (len(language)>40 or not language.replace('-','').isalpha()):
                raise ValueError('Ogiltig språkledtråd.')
            name, hint = ns['language_model'](language)
            audio, text = body, ''
        device, dtype = ns['DEVICE'], ns['DTYPE_NAME']
        key = (scope,op,name,device,dtype,language,hint,series)
        old = self.pending
        if token != '-' and (not old or token != old['token'] or key != old['key'] or start >= old['expires']):
            if series and (not old or start >= old['expires']):
                raise ExpiredSeries()
            raise ValueError('Ogiltig eller förbrukad fortsättning.')
        if self.timer:
            self.timer.cancel()
        self.pending = None
        again = token != '-' and fits(old['base'], sample(), old['reserve'],old['gpu'])
        if again and series:
            again = (longest <= old['longest'] and old['samples'] + samples <= 60*16000
                     and start - old['started'] < 420)
        elif again:
            again = len(audio) <= old['size'] and len(text.encode()) <= old['text_size']
        with tempfile.TemporaryDirectory(prefix='subsynq-pair-') as folder:
            path = Path(folder)/('input.wav' if op=='identify' else 'request.json')
            path.write_bytes(body)
            while True:
                if not again:
                    self.close()
                    if op == 'identify' and not ns['SEQUENTIAL']:
                        ns['release_parakeet']()
                        self.reader = Reader(op,device,dtype,name,ns)
                    else:
                        ns['release_model']()
                        cmd = [sys.executable,'-u',__file__,op,device,dtype,name]
                        self.child = ResidentASRProcess(cmd + (['series'] if series else []))
                ns['loaded_since_start'] = True
                try:
                    info = (self.child.request(str(path),hint,again,timeout=ns['CHILD_TIMEOUT_SECONDS'])
                            if self.child else self.reader.read(str(path),hint,again))
                except ReaderExited:
                    if not (again and series):
                        raise
                    # The normal transport retry owns the remaining attempts,
                    # cancellation check and fresh read. Never retry bad results.
                    raise ExpiredSeries() from None
                if not info.get('refused'):
                    break
                if not again:
                    raise RuntimeError('Minneskontrollen misslyckades.')
                again = False
        if again and (info['loaded'] or info['revision'] != old['revision']):
            raise ValueError('Modellbytet kunde inte verifieras.')
        answer = info.pop('answer')
        if op == 'identify':
            answer = ns['answer_identity'](answer, language, body, '/identify')
        offer = None
        use = old['use'] + 1 if again else 1
        more = token == '-'
        if series:
            started = old['started'] if again else start
            total = samples + (old['samples'] if again else 0)
            more = (use < (2 if op == 'languages' else 4) and total < 60*16000 and longest <= 30*16000
                    and time.monotonic() - started < 420 and (device != 'cuda' or info.get('gpu')))
        if more and info['revision'] and fits(info['base'],sample(),info['reserve'],info['gpu']):
            offer = secrets.token_hex(16)
            self.pending = dict(info, key=key, use=use, token=offer, size=len(audio), text_size=len(text.encode()),
                                expires=time.monotonic()+5)
            if series:
                self.pending.update(started=started, samples=total, longest=old['longest'] if again else longest)
            self.timer = threading.Timer(5,self.expire,(ns['model_lock'],offer))
            self.timer.daemon = True
            self.timer.start()
        else:
            self.close()
        ms = round((time.monotonic()-start)*1000)
        model = 'aligner' if op=='align' else 'asr'
        event = 'load' if info['loaded'] else 'reuse'
        family = 'qwen3_aligner' if op=='align' else ('qwen3_asr' if hint or not language else 'qwen3_asr_finetune')
        answer['perf'] = dict(schema='subsynq.service_perf/1',service='qwen-asr', route='/'+op,
            device=device,process_start=not again and (op!='identify' or ns['SEQUENTIAL']),
            loads={model:info['loaded']},ms=dict(service=ms,read=info['read_ms'],load=info['load_ms']),
            models=[dict(model=family,event=event,load_ms=info['load_ms'])],
            released=[] if offer else [dict(model=family,confirmed=True,
                                           reason='process_exit' if op!='identify' or ns['SEQUENTIAL'] else 'model_switch')])
        if series:
            answer['perf']['series'] = dict(use=use, start_peak=info.get('start_peak'),
                                            read_peak=info.get('read_peak'))
        answer['pair'] = dict(server=server, scope=scope, token=token, offer=offer, use=use,
                              revision=info['revision'], closed=not offer, binding=hashlib.sha256(body).hexdigest())
        return answer

    def post(self, handler, ns):
        header = handler.headers.get(HEADER)
        if header is not None:
            return self.handle(handler, ns, header)
        # The whole body arrives before the dispatch lock, so /unload only ever waits for models, never for a sender.
        # A size the ordinary route refuses is left unread for it to refuse.
        stream = getattr(handler, 'rfile', None)
        try:
            size = int(handler.headers.get('Content-Length') or 0)
            if size > 0 and size <= self.limit(handler.path.partition('?')[0], ns):
                body = stream.read(size)
                if len(body) != size:
                    raise ValueError('Avbruten överföring.')
                handler.rfile = io.BytesIO(body)
        except Exception as error:
            handler.send_json(500, dict(status='error', error=str(error)[:500]))
            return
        try:
            with self.dispatch:
                with ns['model_lock']:
                    self.close()
                return handler.ordinary_post()
        finally:
            handler.rfile = stream

    @staticmethod
    def limit(route, ns):
        from forced_alignment import MAX_BODY
        return {'/vad': 64*1024**2, '/align': MAX_BODY}.get(route, ns['MAX_AUDIO_BYTES'] if route in (
            '/transcribe', '/identify', '/languages', '/specialist/parakeet-en-v2') else 0)

    def handle(self, handler, ns, value):
        from forced_alignment import MAX_BODY
        # A stalled upload is not an accepted call. Let the idle timer
        # expire while bytes arrive, then check the token under the locks.
        try:
            size = int(handler.headers.get('Content-Length',0))
            op = handler.path[1:]
            if not 0 < size <= (MAX_BODY if op=='align' else ns['MAX_AUDIO_BYTES']):
                raise ValueError('Ogiltig storlek.')
            body = handler.rfile.read(size)
            if len(body) != size:
                raise ValueError('Avbruten överföring.')
        except Exception:
            # End the pair this upload belonged to. One that failed late must not end somebody else's.
            with ns['model_lock']:
                if self.pending and value.rpartition('.')[2] == self.pending['token']:
                    self.close()
            handler.send_json(400,dict(status='error',error='Ogiltigt modellunderlag.'))
            return
        with self.dispatch, ns['model_lock']:
            self.busy = True
            try:
                result = self.request(ns,op,value,body,handler.headers.get('X-SubSynq-Language'))
                handler.send_json(200,result)
            except ExpiredSeries:
                self.close()
                handler.send_json(503,dict(status='error',error='Modellserien har löpt ut.'))
            except Exception as error:
                self.close()
                print('Modellövergången avbröts:', type(error).__name__, file=sys.stderr, flush=True)
                message = ('Qwen-processen tog för lång tid och avbröts.'
                           if isinstance(error, TimeoutError) else 'Modellövergången avbröts.')
                handler.send_json(500,dict(status='error',error=message))
            finally:
                self.busy = False


if __name__ == '__main__':
    from resident_asr import serve_requests
    serve_requests(int(sys.argv[-1]), Reader(*sys.argv[1:5], series=sys.argv[5:-1] == ['series']).read)
