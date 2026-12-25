import contextlib
import hashlib
import hmac
import json
import os
import re
import tempfile
import threading
import time
import uuid

SCHEMA = 'full-operation-v1'
CONTACT_SECONDS = 300  # The client gives up after 90; an orphan must not keep the GPU.
STALL_SECONDS = 1800
CANCEL_SECONDS = 60
RESULT_SECONDS = 900
SOCKET_SECONDS = 45  # A silent upload ends inside the cancel limit.
MAX_BODY = 64*1024
ACTIVE = ('reserved', 'receiving', 'running', 'cancelling')


class OperationCancelled(Exception):
    pass


class OperationError(Exception):
    def __init__(self, code, kind, message):
        super().__init__(message)
        self.code, self.kind = code, kind


class Operation:
    def __init__(self, key, binding, now):
        self.id, self.binding = key, binding
        self.state, self.phase = 'reserved', None
        self.contact = self.progress = now
        self.windows = self.processed = self.total = 0
        self.cancelled = threading.Event()
        self.cancel_started = self.finished = None
        self.error = self.reason = self.path = self.result = self.digest = None


class Operations:
    def __init__(self, gateway, execute, *, max_bytes, options, clock=time.monotonic, folder=None, interval=5):
        self.gateway, self.execute, self.max_bytes = gateway, execute, max_bytes
        self.options, self.clock, self.folder, self.interval = options, clock, folder, interval
        self.generation = uuid.uuid4().hex
        self.lock = threading.Lock()
        self.items = {}
        self.unusable = False
        self.watching = False
        self.stopping = threading.Event()
        self.watcher = None

    def shutdown(self):
        self.stopping.set()
        with self.lock:
            for item in self.items.values():
                self._cancel(item, 'shutdown')
        if self.watcher:
            self.watcher.join(2)

    # Every method named _x expects self.lock to be held.
    def _drop(self, item):
        item.result = None
        if item.path:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(item.path)
            item.path = None

    def _finish(self, item, state, error=None):
        item.state, item.phase, item.finished = state, None, self.clock()
        if error:
            item.error = str(error)[:500]

    def _cancel(self, item, reason):
        if item.state not in ACTIVE:
            if item.state == 'done':
                self._drop(item)
                item.state, item.reason = 'cancelled', reason
            return
        if item.cancelled.is_set():
            return
        item.reason = reason
        item.cancelled.set()
        if item.state == 'reserved':
            self._drop(item)
            self._finish(item, 'cancelled')
        else:
            item.state, item.cancel_started = 'cancelling', self.clock()

    def _sweep(self):
        now = self.clock()
        for item in self.items.values():
            if item.state == 'done' and now-item.finished >= RESULT_SECONDS:
                self._drop(item)
                item.state = 'expired'
            elif item.state == 'cancelling':
                if now-item.cancel_started >= CANCEL_SECONDS and not self.unusable:
                    self.unusable = True
                    print('Helspårsoperationen kunde inte avbrytas i tid; servern är obrukbar.', flush=True)
            elif item.state == 'running' and now-item.progress >= STALL_SECONDS:
                self._cancel(item, 'stalled')
            elif item.state in ACTIVE and now-item.contact >= CONTACT_SECONDS:
                self._cancel(item, 'contact_lost')
        return any(i.state in ACTIVE or i.state == 'done' for i in self.items.values())

    def _watch(self):
        if not self.watching:
            self.watching = True
            self.watcher = threading.Thread(target=self.watch, daemon=True)
            self.watcher.start()

    def watch(self):
        while not self.stopping.wait(self.interval):
            with self.lock:
                if not self._sweep():
                    self.watching = False
                    return

    def _status(self, item):
        now = self.clock()
        return {'status': 'ok', 'schema': SCHEMA, 'generation': self.generation, 'operation': item.id,
                'state': item.state, 'phase': item.phase, 'reason': item.reason, 'error': item.error,
                'unusable': self.unusable, 'windows': item.windows, 'processed_samples': item.processed,
                'total_samples': item.total,
                'stalled_seconds': max(0., now-item.progress) if item.state in ('running', 'cancelling') else 0.,
                **({'result_sha256': item.digest} if item.state == 'done' else {})}

    def _find(self, key, generation):
        if generation != self.generation:
            raise OperationError(409, 'generation_lost', 'Molnserverns operationsgeneration har bytts. Ingen omkörning görs.')
        item = self.items.get(key)
        if item is None:
            raise OperationError(404, 'unknown_operation', 'Okänd helspårsoperation.')
        item.contact = self.clock()
        return item

    def register(self, key, binding):
        if not isinstance(key, str) or not re.fullmatch(r'[0-9a-f]{32}', key):
            raise OperationError(400, 'invalid', 'Ogiltigt operations-ID.')
        if not isinstance(binding, dict) or set(binding) != {'attempt', 'audio_sha256', 'audio_bytes', 'model', 'role', 'options'}:
            raise OperationError(400, 'invalid', 'Ogiltigt operationsunderlag.')
        if (not isinstance(binding['attempt'], str) or not re.fullmatch(r'[0-9a-f]{64}', binding['attempt'])
                or not isinstance(binding['audio_sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', binding['audio_sha256'])
                or type(binding['audio_bytes']) is not int or not 0 < binding['audio_bytes'] <= self.max_bytes
                or binding['model'] != 'large-v3' or binding['role'] not in ('full', 'inventory')):
            raise OperationError(400, 'invalid', 'Ogiltigt operationsunderlag.')
        if binding['options'] != self.options:
            raise OperationError(400, 'invalid', 'Helfilsavläsningen kräver hela originalljudet och native språkbesked.')
        with self.lock:
            self._sweep()
            item = self.items.get(key)
            if item is not None:
                if item.binding != binding:
                    raise OperationError(409, 'conflict', 'Samma operations-ID har ett annat underlag.')
                item.contact = self.clock()
                return self._status(item)
            if self.unusable:
                raise OperationError(503, 'unusable', 'Molnservern är obrukbar efter ett avbrott som inte kunde slutföras.')
            if any(i.state in ACTIVE for i in self.items.values()):
                raise OperationError(409, 'busy', 'En annan helspårsoperation pågår på servern.')
            item = self.items[key] = Operation(key, binding, self.clock())
            self._watch()
            return self._status(item)

    def upload(self, key, generation, handler, receive):
        with self.lock:
            item = self._find(key, generation)
            if item.state != 'reserved':
                # The client asks for status before it sends anything again.
                raise OperationError(409, 'already_received', 'Överföringen är redan mottagen eller avslutad.')
            item.state = 'receiving'
            fd, item.path = tempfile.mkstemp(prefix='subsynq-operation-', suffix='.wav', dir=self.folder)
            path = item.path
        os.close(fd)
        owner = self

        class Source:
            headers = handler.headers

            class rfile:
                @staticmethod
                def read(size):
                    if item.cancelled.is_set():
                        raise OperationCancelled
                    item.contact = owner.clock()
                    return handler.rfile.read(size)

        error = None
        try:
            connection = getattr(handler, 'connection', None)
            if connection is not None:
                connection.settimeout(SOCKET_SECONDS)
            receive(Source, path, self.max_bytes, item.binding['audio_bytes'], item.binding['audio_sha256'])
        except (OperationCancelled, ValueError, OSError) as failure:
            error = failure
        with self.lock:
            item.contact = item.progress = self.clock()
            if item.cancelled.is_set():
                self._drop(item)
                self._finish(item, 'cancelled')
                return self._status(item)
            if error is not None:
                self._drop(item)
                item.state = 'reserved'
                raise OperationError(400, 'upload_failed', str(error)[:300])
            item.state, item.phase = 'running', 'waiting'
            threading.Thread(target=self.run, args=(item,), daemon=True).start()
            return self._status(item)

    def run(self, item):
        print('Helspårsoperation startar', flush=True)
        started, body, error = time.monotonic(), None, None
        try:
            data = self.execute(item.path, item.binding['audio_bytes'], item.binding['audio_sha256'],
                                item.binding['options'], item.binding['role'] == 'inventory',
                                self.gateway, Progress(self, item))
            body = json.dumps(data, ensure_ascii=False)
        except OperationCancelled:
            pass
        except BaseException as failure:
            error = failure if str(failure) else type(failure).__name__
        with self.lock:
            self._drop(item)
            if item.cancelled.is_set():
                self._finish(item, 'cancelled')
            elif body is None:
                self._finish(item, 'failed', error)
            else:
                item.result, item.digest = body, hashlib.sha256(body.encode()).hexdigest()
                self._finish(item, 'done')
            state = item.state
        print(f'Helspårsoperation slut: {state}, {time.monotonic()-started:.1f}s', flush=True)

    def status(self, key, generation):
        with self.lock:
            item = self._find(key, generation)
            self._sweep()
            return self._status(item)

    def cancel(self, key, generation):
        with self.lock:
            item = self._find(key, generation)
            self._cancel(item, 'requested')
            self._sweep()
            return self._status(item)

    def fetch(self, key, generation):
        with self.lock:
            item = self._find(key, generation)
            self._sweep()
            if item.state == 'expired':
                raise OperationError(410, 'expired', 'Det färdiga resultatet har gått ut. Ingen omkörning görs.')
            if item.state != 'done':
                raise OperationError(409, 'not_ready', 'Operationen har inget resultat att lämna.')
            return {**self._status(item), 'result': item.result}

    def acknowledge(self, key, generation, digest):
        with self.lock:
            item = self._find(key, generation)
            self._sweep()
            if item.state in ('done', 'expired', 'acknowledged') and digest == item.digest:
                self._drop(item)
                item.state = 'acknowledged'
                return self._status(item)
            raise OperationError(409, 'not_ready', 'Kvittensen gäller inte det färdiga resultatet.')


class Progress:
    def __init__(self, owner, item):
        self.owner, self.item = owner, item

    def check(self):
        if self.item.cancelled.is_set():
            raise OperationCancelled

    def advance(self, phase=None):
        self.check()
        with self.owner.lock:
            self.item.progress = self.owner.clock()
            if phase:
                self.item.phase = phase

    @contextlib.contextmanager
    def model_lock(self, lock):
        while not lock.acquire(timeout=.5):
            self.check()
        try:
            self.advance('loading')
            yield
        finally:
            lock.release()

    @contextlib.contextmanager
    def windows(self, model, samples):
        self.item.total = samples
        self.advance('reading')
        native = model.encode

        def encode(*args, **kwargs):
            self.advance()
            self.item.windows += 1
            return native(*args, **kwargs)
        model.encode = encode
        try:
            yield
        finally:
            model.encode = native

    def segments(self, rows, rate=16000):
        for row in rows:
            self.advance()
            with contextlib.suppress(TypeError, ValueError, OverflowError):
                self.item.processed = max(self.item.processed, min(self.item.total, round(float(row.end)*rate)))
            yield row
        self.check()
        self.item.processed = self.item.total


def handle(handler, path, operations, receive):
    code, answer = respond_to(handler, path, operations, receive)
    if code != 200:
        # An unread upload body would otherwise be parsed as the next request.
        handler.close_connection = True
    with contextlib.suppress(OSError):  # A lost receipt is asked for again.
        handler.respond(code, answer)


def respond_to(handler, path, operations, receive):
    try:
        if not hmac.compare_digest(handler.headers.get('X-SubSynq-Runtime') or '', os.environ['SUBSYNQ_CLOUD_RUNTIME_SHA256']):
            raise OperationError(409, 'runtime_mismatch', 'Operationen gäller en annan runtimeversion.')
        action = path[len('/full/operations/'):]
        generation = handler.headers.get('X-SubSynq-Generation')
        if action == 'upload':
            answer = operations.upload(handler.headers.get('X-SubSynq-Operation'), generation, handler, receive)
        else:
            body = json.loads(handler.read_body(MAX_BODY))
            if not isinstance(body, dict):
                raise OperationError(400, 'invalid', 'Ogiltig operationsbegäran.')
            key = body.get('operation')
            if action == 'register':
                answer = operations.register(key, body.get('binding'))
            elif action == 'status':
                answer = operations.status(key, generation)
            elif action == 'result':
                answer = operations.fetch(key, generation)
            elif action == 'cancel':
                answer = operations.cancel(key, generation)
            elif action == 'acknowledge':
                answer = operations.acknowledge(key, generation, body.get('result_sha256'))
            else:
                raise OperationError(404, 'invalid', 'Okänd operationsrutt.')
    except OperationError as error:
        return error.code, {'status': 'error', 'kind': error.kind, 'error': str(error)[:500],
                            'generation': operations.generation, 'unusable': operations.unusable}
    except (ValueError, TypeError, OSError) as error:
        return 400, {'status': 'error', 'kind': 'invalid', 'error': str(error)[:300]}
    return 200, answer
