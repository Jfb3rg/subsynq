"""Transport for the first translation: how far a failed request came, what may be asked again, and one hard time limit.

No retries, budgets or database here; the caller decides. Nothing in this module logs an address, a question or an answer.
"""
import copy
import errno
import functools
import http.client
import io
import json
import math
import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.request

CATEGORIES = ('dns', 'refused', 'unreachable', 'runner', 'timeout', 'ambiguous', 'tls', 'http', 'unknown')
RETRYABLE = frozenset(CATEGORIES[:4])       # the question provably never left, or the engine itself says that its model process died

PROBE_SECONDS = 3           # one availability question
PROBE_PAUSE = 1             # between two of them
STEP_SECONDS = .25          # the longest sleep between two calls of check()
PROBE_BYTES = 1024 * 1024

_DNS = {getattr(socket, name) for name in ('EAI_AGAIN', 'EAI_NONAME', 'EAI_NODATA', 'EAI_FAIL') if hasattr(socket, name)}
_UNREACHABLE = {errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN, errno.EHOSTDOWN}
# Only sentences that name an ended model process, from the start of the engine's own error text. "unexpected EOF" is not one of them.
_RUNNER = re.compile(r'(?:an error was encountered while running the model: )?(?:llama |model )?runner '
                     r'(?:process has terminated|process no longer running|terminated unexpectedly|has unexpectedly stopped)\b', re.I)
# The same question would meet the same limit; a killed process is what the kernel leaves behind when memory runs out.
_MEMORY = re.compile(r'memory|\bOOM\b|malloc|\balloc|killed|resource limit', re.I)


# --- Classification

def classify(error, detail=''):
    """One of CATEGORIES. Only those in RETRYABLE allow the same question again. `detail` is the engine's own error text for an HTTPError."""
    if isinstance(error, urllib.error.HTTPError):
        text = detail.strip() if isinstance(detail, str) else ''
        return 'runner' if error.code == 500 and _RUNNER.match(text) and not _MEMORY.search(text) else 'http'
    phase = getattr(error, 'transport_phase', None)
    cause = error.reason if isinstance(error, urllib.error.URLError) else error
    if isinstance(cause, ssl.SSLCertVerificationError):
        return 'tls'
    if isinstance(cause, ssl.SSLError):
        return 'ambiguous' if phase == 'sent' else 'tls'
    if isinstance(cause, TimeoutError):
        return 'timeout'
    found = _before_sending(cause)
    if found:
        if _tls_behind(error):
            return 'tls'
        # A name lookup and a refusal only happen while connecting. An unreachable network can also show up on an open connection.
        return found if phase == 'connect' or phase is None and found != 'unreachable' else 'ambiguous'
    if isinstance(cause, http.client.InvalidURL):
        return 'unknown'
    if isinstance(cause, (ConnectionError, http.client.HTTPException)) or phase == 'sent' and isinstance(cause, OSError):
        return 'ambiguous'
    return 'unknown'


def _before_sending(cause):
    if isinstance(cause, socket.gaierror):
        return 'dns' if cause.errno in _DNS else None
    if isinstance(cause, ConnectionRefusedError):
        return 'refused'
    return 'unreachable' if isinstance(cause, OSError) and cause.errno in _UNREACHABLE else None


def _tls_behind(error):
    seen, queue = [], [error]
    while queue:
        item = queue.pop()
        if not isinstance(item, BaseException) or any(item is known for known in seen):
            continue
        if isinstance(item, ssl.SSLError):
            return True
        seen.append(item)
        queue += [getattr(item, 'reason', None), item.__cause__, item.__context__]
    return False


# --- One request

def open_request(request, *, deadline=None, timeout=900):
    """Use instead of urllib.request.urlopen, as a context manager; `request` is a Request or an address.

    Without `deadline` this is urlopen itself, with `timeout` per socket operation. With `deadline` (absolute time.monotonic() seconds) everything ends
    at the earlier of `deadline` and `timeout` seconds from now: name lookup, connecting, TLS, sending, headers, and every later read() of the answer
    or of a raised HTTPError. It then raises TimeoutError, bare or as the reason of a URLError. The active opener's certificate check applies, and
    redirects are refused. Errors carry `transport_phase`: 'connect' (the question was not sent), 'sent' (it may have been), or no such attribute."""
    if deadline is None:
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except Exception as error:
            _mark(error, 'sent' if getattr(request, 'redirect_dict', None) else 'connect' if _failed_connecting(error) else None)
            raise
    end = deadline if timeout is None else min(deadline, time.monotonic() + timeout)
    if not math.isfinite(end):
        raise ValueError('Tidsgränsen måste vara ett ändligt tal.')
    limit = _Limit(end)
    try:
        limit.left()
        return _limited_opener(limit).open(request, timeout=None)
    except Exception as error:
        _mark(error, 'sent' if limit.sent else 'connect')
        raise


def _mark(error, phase):
    if phase and not isinstance(error, urllib.error.HTTPError):
        error.transport_phase = phase


def _failed_connecting(error):
    """True when the error came out of socket.create_connection, so no connection existed to send on."""
    cause = error.reason if isinstance(error, urllib.error.URLError) else error
    trace = getattr(cause, '__traceback__', None)
    while trace is not None:
        if trace.tb_frame.f_code is socket.create_connection.__code__:
            return True
        trace = trace.tb_next
    return False


class _Limit:
    def __init__(self, end):
        self.end, self.sent = end, False

    def left(self):
        left = self.end - time.monotonic()
        if left <= 0:
            raise TimeoutError('Tidsgränsen är nådd.')
        return left

    def arm(self, sock):
        sock.settimeout(self.left())


def _limited_opener(limit):
    """The active opener's handlers and certificate check, on connections that share one end time."""
    active = urllib.request._opener or urllib.request.build_opener()
    opener = urllib.request.OpenerDirector()
    opener.addheaders = list(active.addheaders)
    for handler in active.handlers:
        if isinstance(handler, urllib.request.HTTPSHandler):
            handler = _HTTPSHandler(limit, handler._context)
        elif isinstance(handler, urllib.request.HTTPHandler):
            handler = _HTTPHandler(limit)
        elif isinstance(handler, urllib.request.HTTPRedirectHandler):
            handler = _NoRedirect()
        elif isinstance(handler, urllib.request.ProxyHandler):
            handler = urllib.request.ProxyHandler(handler.proxies)      # a copy would still open through the active opener
        else:
            handler = copy.copy(handler)        # add_handler writes to it, and the active opener is shared by every thread
        opener.add_handler(handler)
    return opener


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None         # ends as an HTTPError with the 3xx code


class _HTTPHandler(urllib.request.HTTPHandler):
    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def http_open(self, request):
        return self.do_open(functools.partial(_Connection, limit=self.limit), request)


class _HTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, limit, context):
        super().__init__(context=context)
        self.limit, self.verified = limit, context

    def https_open(self, request):
        if self.verified.verify_mode != ssl.CERT_REQUIRED:
            raise urllib.error.URLError(ssl.SSLError('Certifikatkontrollen är avstängd.'))
        return self.do_open(functools.partial(_SecureConnection, limit=self.limit, verified=self.verified), request)


class _Connection(http.client.HTTPConnection):
    def __init__(self, *args, limit, **kwargs):
        super().__init__(*args, **kwargs)
        self.limit = limit

    def connect(self):
        self.sock = _Socket(_connect(self.host, self.port, self.limit), self.limit)
        if self._tunnel_host:
            self._tunnel()
        self.sock.question = True


class _SecureConnection(_Connection):
    default_port = http.client.HTTPS_PORT

    def __init__(self, *args, verified, **kwargs):
        super().__init__(*args, **kwargs)
        self.verified = verified

    def connect(self):
        super().connect()
        plain = self.sock.sock
        self.limit.arm(plain)
        try:
            secure = self.verified.wrap_socket(plain, server_hostname=self._tunnel_host or self.host)
        except BaseException:
            plain.close()
            raise
        self.sock = _Socket(secure, self.limit)
        self.sock.question = True


class _Socket:
    """What http.client uses of a socket. Every operation gets only the time that is left, so a slow trickle of bytes cannot extend it."""

    def __init__(self, sock, limit):
        self.sock, self.limit, self.question = sock, limit, False

    def sendall(self, data):
        view = memoryview(data).cast('B')
        while view:
            self.limit.arm(self.sock)
            if self.question:
                self.limit.sent = True          # before the call: a failed send may still have delivered bytes
            view = view[self.sock.send(view[:65536]):]

    def makefile(self, mode='rb', *args, **kwargs):
        return io.BufferedReader(_Reader(self.sock, self.limit))

    def close(self):
        self.sock.close()       # the socket itself stays open until the answer's reader is closed


class _Reader(io.RawIOBase):
    def __init__(self, sock, limit):
        self.sock, self.limit, self.raw = sock, limit, sock.makefile('rb', buffering=0)

    def readable(self):
        return True

    def readinto(self, buffer):
        self.limit.arm(self.sock)
        return self.raw.readinto(buffer)

    def close(self):
        if not self.closed:
            self.raw.close()
        super().close()


def _connect(host, port, limit):
    last = None
    for family, kind, protocol, _, address in _addresses(host, port, limit):
        sock = None
        try:
            sock = socket.socket(family, kind, protocol)
            limit.arm(sock)
            sock.connect(address)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return sock
        except OSError as error:
            if sock is not None:
                sock.close()
            last = error
    try:
        raise last or OSError('Namnuppslagningen gav ingen adress.')
    finally:
        last = None


def _addresses(host, port, limit):
    """getaddrinfo has no time limit of its own, so a real lookup runs in a thread that is left behind when time is up."""
    try:
        return socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM, 0, socket.AI_NUMERICHOST)
    except socket.gaierror:
        pass
    answer = {}

    def look_up():
        try:
            answer['found'] = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
        except Exception as error:
            answer['error'] = error
    thread = threading.Thread(target=look_up, daemon=True, name='name-lookup')
    thread.start()
    thread.join(limit.left())
    if 'error' in answer:
        raise answer['error']
    if 'found' not in answer:
        raise TimeoutError('Namnuppslagningen hann inte bli klar.')
    return answer['found']


# --- Waiting for the engine

def wait_ready(url, deadline, check, *, on_error=None):
    """True once the engine behind the generate address `url` answers, False when `deadline` has passed. Sends no text and loads no model.

    False comes at once when waiting cannot help: a certificate that does not match, or an address or permission that is refused (HTTP 3xx, 400-404).
    `check()` runs before every question, during the pauses and before True; whatever it raises ends the wait. `on_error(category)` hears of each
    failed question. A question under way is not interrupted, but takes at most PROBE_SECONDS."""
    if not url.endswith('/api/generate'):
        raise ValueError('Adressen är inte modelltjänstens generate-adress.')
    # The rented server's gateway only passes on /api/ps; it has no /api/version.
    kind = 'ps' if url.startswith('https://') and url.endswith('/ollama/api/generate') else 'version'
    probe = url[:-len('generate')] + kind
    while True:
        check()
        if time.monotonic() >= deadline:
            return False
        category, permanent = _probe(probe, kind, deadline)
        if category is None:
            check()
            return time.monotonic() < deadline
        if on_error is not None:
            on_error(category)
        if permanent:
            check()
            return False
        again = min(deadline, time.monotonic() + PROBE_PAUSE)
        while (left := again - time.monotonic()) > 0:
            time.sleep(min(STEP_SECONDS, left))
            check()


def _probe(address, kind, deadline):
    """(None, False) for a real answer, otherwise (category, whether waiting is pointless)."""
    try:
        with open_request(address, deadline=deadline, timeout=PROBE_SECONDS) as response:
            answer = json.loads(response.read(PROBE_BYTES))
    except urllib.error.HTTPError as error:
        with error:
            return classify(error), 300 <= error.code <= 404
    except (OSError, http.client.HTTPException, ValueError) as error:
        category = classify(error)
        return category, category == 'tls'
    value = answer.get('models' if kind == 'ps' else 'version') if isinstance(answer, dict) else None
    ready = isinstance(value, list) if kind == 'ps' else isinstance(value, str) and bool(value)
    return (None, False) if ready else ('unknown', False)
