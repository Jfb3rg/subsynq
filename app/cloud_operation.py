import contextlib
import contextvars
from dataclasses import dataclass
import hashlib
import json
import math
import queue
import threading
import time
import uuid

POLL_SECONDS = 10
STATUS_TIMEOUT = 30
TRANSFER_TIMEOUT = 90

TRANSFER_START_SECONDS = 120
TRANSFER_BYTES_PER_SECOND = 64*1024
TRANSFER_MAX_SECONDS = 7200
BLOCK_BYTES = 16*1024
RECEIVING_SECONDS = 60
RESULT_SECONDS = 600
CONTACT_SECONDS = 90
WARN_SECONDS = 900
STALL_SECONDS = 1800
CANCEL_SECONDS = 60
UPLOAD_ATTEMPTS = 3
TERMINAL = ('done', 'failed', 'cancelled', 'expired', 'acknowledged')
_clock = time.monotonic
_sleep = time.sleep


class CloudRequestError(RuntimeError):
    code = None  # HTTP status; None means that no answer arrived.
    kind = None  # The operation service's own reason.
    unusable = False  # The server must be closed by the supervisor.


def transfer_seconds(size):
    return min(TRANSFER_MAX_SECONDS, TRANSFER_START_SECONDS+math.ceil(size/TRANSFER_BYTES_PER_SECOND))


@dataclass
class Watch:
    check: object = None
    attempt: object = None
    on_status: object = None
    on_warning: object = None
    on_unusable: object = None
    unusable: bool = False


_watch = contextvars.ContextVar('subsynq_cloud_operation', default=None)


@contextlib.contextmanager
def watch(check=None, *, attempt=None, on_status=None, on_warning=None, on_unusable=None):
    value = Watch(check, attempt, on_status, on_warning, on_unusable)
    token = _watch.set(value)
    try:
        yield value
    finally:
        _watch.reset(token)


def failure(message, kind=None, *, unusable=False):
    error = CloudRequestError(message)
    error.kind, error.unusable = kind, unusable
    return error


class Stop:
    """The job's own check for a file transfer, asked at most once a second unless forced.

    Uses `check`, else the one from watch(). `raised` keeps the original exception, since the transport may have wrapped it."""
    def __init__(self, check=None):
        watching = _watch.get()
        self.ask = check or (watching.check if watching else None)
        self.asked = self.raised = None

    def __call__(self, force=False):
        now = _clock()
        if self.ask is None or not force and self.asked is not None and now-self.asked < 1:
            return
        self.asked = now
        try:
            self.ask()
        except BaseException as error:
            self.raised = error
            raise

    def wait(self, seconds):
        end = _clock()+seconds
        while (left := end-_clock()) > 0:
            self()
            _sleep(min(1, left))
        self(force=True)


def interruptible(call, check, end, late, feed=None):
    box, done = {}, threading.Event()

    def work():
        try:
            box['answer'] = call()
        except BaseException as error:
            box['error'] = error
        finally:
            done.set()
    threading.Thread(target=contextvars.copy_context().run, args=(work,), name='cloud-request', daemon=True).start()
    while not done.is_set():
        check()
        if _clock() >= end:
            raise failure(late, 'upload_timeout' if feed else 'contact_lost')
        if feed is None or not feed():
            done.wait(.05)
    if 'error' in box:
        raise box['error']
    return box['answer']


class Upload:
    timeout = TRANSFER_TIMEOUT

    def __init__(self, source, check):
        self.source, self.check = source, check
        self.blocks = queue.Queue(2)
        self.block = None
        self.whole = False

    def read(self, size=-1):
        block = self.blocks.get()
        if isinstance(block, BaseException):
            raise block
        return block

    def feed(self):
        if self.whole:
            return False
        if self.block is None:
            self.block = self.source.read(BLOCK_BYTES)
        try:
            self.blocks.put(self.block, timeout=.05)
        except queue.Full:
            return True
        self.whole, self.block = not self.block, None
        return True

    def send(self, call, end):
        try:
            return interruptible(lambda: call(self), self.check, end,
                                 'Överföringen till molntjänsten överskred sin totala tidsgräns.', self.feed)
        except BaseException:

            with contextlib.suppress(queue.Empty):
                while True:
                    self.blocks.get_nowait()
            self.blocks.put_nowait(OSError('Överföringen är avbruten.'))
            raise


class Client:
    def __init__(self, request, base, runtime, binding, key, watching):
        self.request, self.base, self.key, self.watching = request, base, key, watching
        self.binding = binding
        self.headers = {'Content-Type': 'application/json', 'X-SubSynq-Runtime': runtime}
        self.contact = self.checked = _clock()
        self.deadline = None
        self.warned = False

    def check(self, force=False):
        now = _clock()
        if self.watching.check is not None and (force or now-self.checked >= 1):
            self.checked = now
            self.watching.check()

    def wait(self, seconds):
        end = _clock()+seconds
        while True:
            self.check()
            left = end-_clock()
            if left <= 0:
                return
            _sleep(min(1, left))

    def call(self, action, timeout=STATUS_TIMEOUT, **body):
        def ask():
            return self.request(self.base, '/full/operations/'+action,
                                json.dumps({'operation': self.key, **body}).encode(), self.headers, timeout=timeout)

        answer = ask() if action != 'result' else interruptible(
            ask, self.check, _clock()+RESULT_SECONDS, 'Molnresultatet kom inte fram i tid; ingen lokal reserv används.')
        self.contact = _clock()
        if answer.get('operation') != self.key or not isinstance(answer.get('state'), str):
            raise failure('Molntjänsten lämnade ett ogiltigt operationssvar.', 'invalid')
        generation = answer.get('generation')
        if self.headers.setdefault('X-SubSynq-Generation', generation) != generation:
            raise failure('Molnserverns operationsgeneration har bytts. Ingen omkörning görs.', 'generation_lost')
        return answer

    def persistent(self, action, **body):
        delay = 1
        while True:
            if self.deadline is not None:
                left = self.deadline-_clock()
                if left <= 0:
                    raise failure('Överföringen till molntjänsten överskred sin totala tidsgräns.', 'upload_timeout')
                body['timeout'] = min(STATUS_TIMEOUT, max(1, left))
            try:
                return self.call(action, **body)
            except CloudRequestError as error:
                # An answer from the operation service, or a refused registration, is final.
                if error.kind or (error.code is not None and action == 'register'):
                    raise
                if _clock()-self.contact >= CONTACT_SECONDS:
                    raise failure(f'Kontakten med molntjänsten bröts i över {CONTACT_SECONDS} sekunder; '
                                  'ingen lokal reserv används.', 'contact_lost') from error
            self.wait(delay)
            delay = min(delay*2, POLL_SECONDS)

    def upload(self, audio, state):
        size, last = self.binding['audio_bytes'], None
        self.deadline = _clock()+transfer_seconds(size)
        for _ in range(UPLOAD_ATTEMPTS):
            if state['state'] == 'reserved':
                try:
                    with open(audio, 'rb') as source:
                        Upload(source, self.check).send(lambda body: self.request(
                            self.base, '/full/operations/upload', body,
                            {**self.headers, 'Content-Type': 'audio/wav', 'Content-Length': str(size),
                             'X-SubSynq-Operation': self.key}, timeout=TRANSFER_TIMEOUT), self.deadline)
                except CloudRequestError as error:
                    if error.kind not in (None, 'upload_failed', 'already_received'):
                        raise
                    last = error
                self.contact = _clock()  # The transfer itself was contact; now ask what arrived.
                state = self.persistent('status')

            moved, seen = _clock(), state.get('received_bytes')
            while state['state'] == 'receiving':
                if _clock()-moved >= RECEIVING_SECONDS:
                    raise failure(f'Molntjänsten tog inte emot något ljud på {RECEIVING_SECONDS} sekunder. '
                                  'Ljudet skickas inte om.', 'upload_stalled')
                self.wait(1)
                state = self.persistent('status')
                if state.get('received_bytes') != seen:
                    moved, seen = _clock(), state.get('received_bytes')
            if state['state'] != 'reserved':
                self.deadline = None
                return state
        raise failure('Ljudöverföringen till molntjänsten misslyckades: '+str(last)[:300], 'upload_failed') from last

    def warn(self, state):
        if self.warned or state.get('stalled_seconds', 0) < WARN_SECONDS:
            return
        self.warned = True
        try:
            health = self.request(self.base, '/health', timeout=STATUS_TIMEOUT, accept=None).get('status')
        except CloudRequestError as error:
            health = type(error).__name__
        text = f'Molnets helspårsläsning har saknat framsteg i {WARN_SECONDS//60} minuter (serverhälsa: {str(health)[:80]}).'
        (self.watching.on_warning or print)(text)

    def follow(self, state):
        delay = .25
        while state['state'] not in TERMINAL:
            if self.watching.on_status is not None:
                self.watching.on_status(state)
            if state.get('unusable'):
                raise failure('Molnservern är obrukbar efter ett avbrott som inte kunde slutföras.', 'unusable', unusable=True)
            self.warn(state)
            if state.get('stalled_seconds', 0) >= STALL_SECONDS:
                raise failure(f'Molnets helspårsläsning saknade framsteg i {STALL_SECONDS//60} minuter och avbryts.', 'stalled')
            self.wait(delay)
            delay = min(delay*2, POLL_SECONDS)
            state = self.persistent('status')
        return state

    def collect(self, state):
        if state['state'] != 'done':
            reason = {'expired': 'Det färdiga molnresultatet har gått ut. Ingen omkörning görs.',
                      'acknowledged': 'Molnresultatet är redan hämtat och kvitterat. Ingen omkörning görs.',
                      'cancelled': 'Molnets helspårsläsning avbröts på servern.'}.get(
                          state['state'], 'Molntjänsten avvisade överföringen: '+str(state.get('error'))[:500])
            if state.get('reason') == 'upload_timeout':
                reason = 'Överföringen till molntjänsten överskred sin totala tidsgräns.'
            if state.get('reason') == 'stalled':
                reason = f'Molnets helspårsläsning saknade framsteg i {STALL_SECONDS//60} minuter och avbröts.'
            raise failure(reason, state.get('reason') or state['state'], unusable=state.get('unusable') is True)
        text = self.persistent('result', timeout=TRANSFER_TIMEOUT).get('result')
        if not isinstance(text, str) or hashlib.sha256(text.encode()).hexdigest() != state.get('result_sha256'):
            raise failure('Molnresultatet är ofullständigt eller ändrat.', 'invalid')
        return json.loads(text)

    def acknowledge(self, digest):
        for _ in range(3):
            try:
                self.call('acknowledge', result_sha256=digest)
                return
            except CloudRequestError as error:
                if error.kind:
                    return
        # The verified result is complete. The server drops its copy by itself.

    def abandon(self, *, wait=True):
        end, sent = _clock()+CANCEL_SECONDS+5, False
        while True:
            try:
                state = self.call('status' if sent else 'cancel', timeout=max(1, min(10, end-_clock())))
                sent = True
                if state.get('unusable'):
                    return 'unusable'
                if state['state'] in TERMINAL:
                    return None
            except CloudRequestError as error:
                if error.kind in ('unknown_operation', 'generation_lost'):
                    return None  # That process, its model lock and its files are gone.
                if error.kind:
                    return error.kind
            if not wait or _clock() >= end:
                return 'cancel_unconfirmed'
            _sleep(1)


def run(request, base, runtime, audio, *, size, digest, options, role):
    watching = _watch.get() or Watch()
    attempt = hashlib.sha256(str(watching.attempt or uuid.uuid4().hex).encode()).hexdigest()
    binding = {'attempt': attempt, 'audio_sha256': digest, 'audio_bytes': size, 'model': 'large-v3',
               'role': role, 'options': options}
    # The base URL holds the session's own token, so another rental gets another ID.
    key = hashlib.sha256(json.dumps([base, binding], sort_keys=True).encode()).hexdigest()[:32]
    client = Client(request, base, runtime, binding, key, watching)
    client.check(force=True)
    try:
        state = client.persistent('register', binding=binding)
        state = client.follow(client.upload(audio, state))
        result = client.collect(state)
    except BaseException as error:
        # Without a generation nothing was uploaded; the server drops the bare reservation itself.
        reason = None
        if 'X-SubSynq-Generation' in client.headers:
            reason = client.abandon(wait=isinstance(error, Exception))
        if getattr(error, 'unusable', False) or getattr(error, 'kind', None) == 'unusable':
            reason = 'unusable'
        if reason:
            watching.unusable = True
            if isinstance(error, CloudRequestError):
                error.unusable = True
            if watching.on_unusable is not None:
                watching.on_unusable(reason)
        raise
    client.acknowledge(state['result_sha256'])
    return result
