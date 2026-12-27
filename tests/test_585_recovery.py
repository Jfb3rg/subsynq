"""585: how far a request came, what may be asked again, and one hard time limit. Real sockets on 127.0.0.1; no model, no outside network."""
import contextlib
import errno
import http.client
import io
import json
import os
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'app'), str(ROOT / 'ai')]
import gpu_policy
import translation_recovery as tr

RUNNER_DEAD = 'llama runner process has terminated: exit status 2'


def answer(body=b'{}', status='200 OK', extra=''):
    return f'HTTP/1.1 {status}\r\nContent-Length: {len(body)}\r\n{extra}\r\n'.encode() + body


class Server:
    """Hands each connection to `script(connection, request_bytes)`; keeps the raw requests."""

    def __init__(self, test, script, context=None):
        self.script, self.context, self.requests = script, context, []
        self.listener = socket.create_server(('127.0.0.1', 0))
        self.port = self.listener.getsockname()[1]
        self.stopped = threading.Event()
        test.addCleanup(self.stop)
        threading.Thread(target=self.serve, daemon=True).start()

    def stop(self):
        self.stopped.set()
        self.listener.close()

    def serve(self):
        while True:
            try:
                connection, _ = self.listener.accept()
            except OSError:
                return
            threading.Thread(target=self.handle, args=(connection,), daemon=True).start()

    def handle(self, connection):
        with contextlib.suppress(OSError):
            if self.context:
                connection = self.context.wrap_socket(connection, server_side=True)
            with connection:
                data = b''
                while b'\r\n\r\n' not in data:
                    data += connection.recv(65536) or b'\r\n\r\n'
                head, _, body = data.partition(b'\r\n\r\n')
                length = next((int(line.split(b':')[1]) for line in head.split(b'\r\n') if line.lower().startswith(b'content-length')), 0)
                while len(body) < length:
                    body += connection.recv(65536)
                self.requests.append((head, body))
                self.script(connection, body)

    def drip(self, connection, first, piece=b'x', pause=.05):
        """Keeps every single read short of a per-read limit, for ever."""
        connection.sendall(first)
        while not self.stopped.wait(pause):
            connection.sendall(piece)


class Base(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, urllib.request, '_opener', urllib.request._opener)
        environment = patch.dict('os.environ')
        environment.start()
        self.addCleanup(environment.stop)
        for name in list(os.environ):
            if name.lower().endswith('_proxy'):
                del os.environ[name]
        urllib.request.install_opener(None)

    def server(self, script, context=None):
        return Server(self, script, context)

    def fail(self, address, *, limit=5., within=None, read=True, **options):
        """The error of one request with a deadline."""
        started = time.monotonic()
        with self.assertRaises(Exception) as caught:
            with tr.open_request(address, deadline=started + limit, **options) as response:
                if read:
                    response.read()
        if within is not None:
            self.assertLess(time.monotonic() - started, within)
        return caught.exception


def post(port, scheme='http', path='/api/generate', body=b'{"prompt":"x"}'):
    return urllib.request.Request(f'{scheme}://127.0.0.1:{port}{path}', data=body, headers={'Content-Type': 'application/json'})


def closed_port():
    with socket.create_server(('127.0.0.1', 0)) as listener:
        return listener.getsockname()[1]


def tagged(error, phase):
    error.transport_phase = phase
    return error


class ClassifyTests(unittest.TestCase):
    def http(self, code, detail):
        return tr.classify(urllib.error.HTTPError('http://x', code, 'x', {}, io.BytesIO(b'{}')), detail)

    def test_only_four_categories_allow_a_new_attempt(self):
        self.assertEqual(tr.RETRYABLE, {'dns', 'refused', 'unreachable', 'runner'})

    def test_a_runner_crash_needs_status_500_and_an_explicit_sentence(self):
        for text in (RUNNER_DEAD, 'model runner terminated unexpectedly', 'llama runner process no longer running: 2',
                     'an error was encountered while running the model: ' + RUNNER_DEAD):
            self.assertEqual(self.http(500, text), 'runner', text)
            self.assertEqual(self.http(502, text), 'http')
        for text in ('', None, 'unexpected EOF', 'an error was encountered while running the model: unexpected EOF', 'runner timed out',
                     'Backend svarade inte: ' + RUNNER_DEAD, 'no such model: "llama runner process has terminated"'):
            self.assertEqual(self.http(500, text), 'http', text)
        for code in (400, 401, 404, 429, 500, 502, 503, 504):
            self.assertEqual(self.http(code, 'unexpected EOF'), 'http')

    def test_a_runner_that_ran_out_of_memory_is_not_asked_again(self):
        for end in ('signal: killed', 'cudaMalloc failed', 'error loading model: unable to allocate CUDA0 buffer', 'out of memory'):
            self.assertEqual(self.http(500, 'llama runner process has terminated: ' + end), 'http', end)

    def test_errors_before_sending(self):
        refused, unreachable = ConnectionRefusedError(errno.ECONNREFUSED, 'x'), OSError(errno.EHOSTUNREACH, 'x')
        name = socket.gaierror(socket.EAI_AGAIN, 'x')
        for cause, expected in ((refused, 'refused'), (name, 'dns'), (unreachable, 'unreachable')):
            self.assertEqual(tr.classify(tagged(urllib.error.URLError(cause), 'connect')), expected)
            self.assertEqual(tr.classify(tagged(urllib.error.URLError(cause), 'sent')), 'ambiguous')
        self.assertEqual(tr.classify(urllib.error.URLError(refused)), 'refused')
        self.assertEqual(tr.classify(urllib.error.URLError(name)), 'dns')
        self.assertEqual(tr.classify(urllib.error.URLError(unreachable)), 'ambiguous', 'the phase is not known')

    def test_everything_else_stops(self):
        for error, expected in ((TimeoutError(), 'timeout'), (urllib.error.URLError(TimeoutError()), 'timeout'),
                                (ConnectionResetError(), 'ambiguous'), (BrokenPipeError(), 'ambiguous'),
                                (http.client.RemoteDisconnected(), 'ambiguous'), (http.client.IncompleteRead(b''), 'ambiguous'),
                                (urllib.error.URLError(ssl.SSLCertVerificationError()), 'tls'), (ssl.SSLError(), 'tls'),
                                (tagged(ssl.SSLEOFError(), 'sent'), 'ambiguous'), (urllib.error.URLError('refused'), 'unknown'),
                                (ValueError(), 'unknown'), (RuntimeError(), 'unknown'), (http.client.InvalidURL(), 'unknown'),
                                (socket.gaierror(socket.EAI_FAMILY, 'x'), 'unknown')):
            self.assertEqual(tr.classify(error), expected, repr(error))
            self.assertNotIn(expected, tr.RETRYABLE)

    def test_a_certificate_error_behind_a_refusal_wins(self):
        error = ConnectionRefusedError()
        error.__context__ = ssl.SSLCertVerificationError()
        self.assertEqual(tr.classify(error), 'tls')


class PhaseTests(Base):
    def test_refused_and_unknown_name_with_and_without_a_deadline(self):
        port = closed_port()
        lookup = socket.getaddrinfo

        def unknown(host, *args, **kwargs):
            if host == 'engine.invalid':
                raise socket.gaierror(socket.EAI_NONAME, 'x')
            return lookup(host, *args, **kwargs)
        for options in ({}, {'deadline': time.monotonic() + 5}):
            with self.assertRaises(urllib.error.URLError) as caught:
                tr.open_request(post(port), **options)
            self.assertEqual((caught.exception.transport_phase, tr.classify(caught.exception)), ('connect', 'refused'))
            with patch('socket.getaddrinfo', unknown), self.assertRaises(urllib.error.URLError) as caught:
                tr.open_request('http://engine.invalid/', **options)
            self.assertEqual((caught.exception.transport_phase, tr.classify(caught.exception)), ('connect', 'dns'))

    def test_an_unreachable_network_is_only_safe_while_connecting(self):
        for options in ({}, {'deadline': time.monotonic() + 5}):
            with patch('socket.socket.connect', side_effect=OSError(errno.ENETUNREACH, 'x')), self.assertRaises(urllib.error.URLError) as caught:
                tr.open_request(post(1), **options)
            self.assertEqual(tr.classify(caught.exception), 'unreachable')
        server = self.server(lambda connection, body: connection.sendall(answer()))
        with patch('socket.socket.send', side_effect=OSError(errno.EHOSTUNREACH, 'x')):
            error = self.fail(post(server.port))
        self.assertEqual((error.transport_phase, tr.classify(error)), ('sent', 'ambiguous'))

    def test_a_connection_lost_after_the_question_is_ambiguous(self):
        for reply in (b'', b'HTTP/1.1 200 OK\r\nContent-Length: 50\r\n\r\n{"resp'):
            server = self.server(lambda connection, body, reply=reply: connection.sendall(reply))
            error = self.fail(post(server.port))
            self.assertEqual(tr.classify(error), 'ambiguous')
            self.assertEqual(len(server.requests), 1)

    def test_a_refusal_behind_a_redirect_is_never_safe(self):
        target = f'Location: http://127.0.0.1:{closed_port()}/\r\n'
        server = self.server(lambda connection, body: connection.sendall(answer(status='302 Found', extra=target)))
        with self.assertRaises(urllib.error.URLError) as caught:
            tr.open_request(post(server.port))
        self.assertEqual((caught.exception.transport_phase, tr.classify(caught.exception)), ('sent', 'ambiguous'))
        error = self.fail(post(server.port))
        self.assertEqual((error.code, tr.classify(error)), (302, 'http'))
        error.close()

    def test_question_and_answer_arrive_whole(self):
        body = json.dumps({'prompt': 'å' * 400_000}).encode()
        server = self.server(lambda connection, got: connection.sendall(answer(b'z' * 300_000)))
        with tr.open_request(post(server.port, body=body), deadline=time.monotonic() + 10) as response:
            self.assertEqual((response.status, len(response.read())), (200, 300_000))
        self.assertEqual(server.requests[0][1], body)
        with tr.open_request(f'http://127.0.0.1:{server.port}/api/ps', deadline=time.monotonic() + 10) as response:
            self.assertEqual(len(response.read()), 300_000)
        self.assertTrue(server.requests[1][0].startswith(b'GET /api/ps'))

    def test_an_error_answer_can_be_read(self):
        server = self.server(lambda connection, body: connection.sendall(
            answer(json.dumps({'error': RUNNER_DEAD}).encode(), '500 Internal Server Error')))
        error = self.fail(post(server.port))
        with error:
            self.assertEqual(tr.classify(error, json.loads(error.read())['error']), 'runner')

    def test_without_a_deadline_it_is_urlopen(self):
        with patch('urllib.request.urlopen', return_value='reply') as opening:
            self.assertEqual(tr.open_request('http://x', timeout=7), 'reply')
        opening.assert_called_once_with('http://x', timeout=7)


class DeadlineTests(Base):
    def test_a_slow_trickle_ends_on_time_in_headers_body_and_error_body(self):
        for first in (b'HTTP/1.1 200 OK\r\nX-Slow: ', b'HTTP/1.1 200 OK\r\nContent-Length: 100000\r\n\r\n'):
            server = self.server(lambda connection, body, first=first: server.drip(connection, first))
            self.assertEqual(tr.classify(self.fail(post(server.port), limit=.4, within=1.5)), 'timeout')
        server = self.server(lambda connection, body: server.drip(connection, b'HTTP/1.1 500 X\r\nContent-Length: 100000\r\n\r\n'))
        started = time.monotonic()
        error = self.fail(post(server.port), limit=.4)
        with error, self.assertRaises(TimeoutError):
            error.read()
        self.assertLess(time.monotonic() - started, 1.5)

    def test_a_receiver_that_does_not_read_ends_on_time(self):
        with socket.create_server(('127.0.0.1', 0)) as listener:
            error = self.fail(post(listener.getsockname()[1], body=b'x' * 30_000_000), limit=.4, within=2)
        self.assertEqual((error.transport_phase, tr.classify(error)), ('sent', 'timeout'))

    def test_a_name_lookup_that_hangs_ends_on_time(self):
        lookup, hold = socket.getaddrinfo, threading.Event()
        self.addCleanup(hold.set)

        def slow(host, port, family=0, kind=0, protocol=0, flags=0):
            if flags & socket.AI_NUMERICHOST:
                return lookup(host, port, family, kind, protocol, flags)
            hold.wait(10)
            return []
        with patch('socket.getaddrinfo', slow):
            error = self.fail('http://engine.invalid/', limit=.3, within=1.5)
        self.assertEqual((error.transport_phase, tr.classify(error)), ('connect', 'timeout'))

    def test_a_passed_deadline_sends_nothing_and_the_earlier_limit_counts(self):
        server = self.server(lambda connection, body: server.stopped.wait(10))
        self.assertEqual(tr.classify(self.fail(post(server.port), limit=-1)), 'timeout')
        self.assertEqual(server.requests, [])
        self.assertEqual(tr.classify(self.fail(post(server.port), limit=60, timeout=.3, within=1.5)), 'timeout')
        with self.assertRaises(ValueError):
            tr.open_request(post(server.port), deadline=float('nan'))


@unittest.skipUnless(shutil.which('openssl'), 'openssl is not installed')
class PinnedTlsTests(Base):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory(prefix='subsynq585-')
        cls.addClassCleanup(folder.cleanup)
        cls.pairs = []
        for name in ('server', 'other'):
            cert, key = (str(Path(folder.name) / f'{name}.{kind}') for kind in ('crt', 'key'))
            subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '2', '-subj', '/CN=test',
                            '-keyout', key, '-out', cert], check=True, capture_output=True, timeout=60)
            cls.pairs.append((cert, key))

    def install(self, pair=0, **changes):
        # The same settings as worker.pinned_tls_context.
        context = ssl.create_default_context(cafile=self.pairs[pair][0])
        context.check_hostname = False
        context.verify_flags &= ~ssl.VERIFY_X509_STRICT
        for name, value in changes.items():
            setattr(context, name, value)
        urllib.request.install_opener(urllib.request.build_opener(urllib.request.HTTPSHandler(context=context)))

    def secure(self, script):
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(*self.pairs[0])
        return self.server(script, context)

    def test_the_active_pinned_certificate_is_used_and_the_opener_is_left_alone(self):
        server = self.secure(lambda connection, body: connection.sendall(answer(b'{"ok":1}')))
        self.install()
        active = urllib.request._opener
        parents = [handler.parent for handler in active.handlers]
        with tr.open_request(post(server.port, 'https'), deadline=time.monotonic() + 5) as response:
            self.assertEqual(json.load(response), {'ok': 1})
        self.assertIs(urllib.request._opener, active)
        self.assertEqual([handler.parent for handler in active.handlers], parents)

    def test_another_certificate_the_system_store_and_no_check_are_all_refused(self):
        server = self.secure(lambda connection, body: connection.sendall(answer()))
        for prepare in (lambda: self.install(1), lambda: urllib.request.install_opener(None), lambda: self.install(verify_mode=ssl.CERT_NONE)):
            prepare()
            error = self.fail(post(server.port, 'https'))
            self.assertEqual((error.transport_phase, tr.classify(error)), ('connect', 'tls'))
        self.assertEqual(server.requests, [])

    def test_a_slow_trickle_and_a_silent_handshake_end_on_time(self):
        self.install()
        server = self.secure(lambda connection, body: server.drip(connection, b'HTTP/1.1 200 OK\r\nContent-Length: 100000\r\n\r\n'))
        self.assertEqual(tr.classify(self.fail(post(server.port, 'https'), limit=.5, within=2)), 'timeout')
        with socket.create_server(('127.0.0.1', 0)) as silent:
            error = self.fail(post(silent.getsockname()[1], 'https'), limit=.4, within=2)
        self.assertEqual((error.transport_phase, tr.classify(error)), ('connect', 'timeout'))


class GpuPolicyTests(Base):
    URL, REQUEST = 'https://cloud.invalid/token/ollama/api/generate', {'model': 'a:1', 'prompt': 'private'}

    def opener(self, vram=10, unload=None):
        self.calls = []

        def opening(message, *, deadline=None, timeout=900):
            body = None if isinstance(message, str) else json.loads(message.data)
            self.calls.append((body, deadline, timeout))
            if body is None:
                return io.BytesIO(json.dumps({'models': [{'name': 'a:1', 'size': 10, 'size_vram': vram}]}).encode())
            if body.get('keep_alive') == 0 and unload:
                raise unload
            return io.BytesIO(b'{"done":true,"model":"a:1"}')
        return opening

    def test_preload_and_status_share_the_deadline_and_carry_no_text(self):
        result = gpu_policy.require_cloud_gpu(self.URL, self.REQUEST, 'a:1', deadline=123., opener=self.opener())
        self.assertEqual(result['options']['num_gpu'], 999)
        self.assertEqual([call[1:] for call in self.calls], [(123., 900), (123., 30)])
        self.assertNotIn('private', json.dumps(self.calls))

    def test_a_failed_check_unloads_within_the_same_deadline_and_keeps_its_own_error(self):
        with self.assertRaisesRegex(RuntimeError, 'CPU-reserv'):
            gpu_policy.require_cloud_gpu(self.URL, self.REQUEST, 'a:1', deadline=123., opener=self.opener(5, TimeoutError()))
        self.assertEqual(self.calls[-1], ({'model': 'a:1', 'keep_alive': 0}, 123., 30))

    def test_a_deadline_alone_uses_the_limited_transport_and_none_keeps_urlopen(self):
        with patch.object(tr, 'open_request', side_effect=self.opener()):
            gpu_policy.require_cloud_gpu(self.URL, self.REQUEST, 'a:1', lambda: None, deadline=5.)
        self.assertEqual([call[1] for call in self.calls], [5., 5.])
        engine = self.opener()
        with patch('urllib.request.urlopen', side_effect=lambda message, timeout: engine(message, timeout=timeout)):
            gpu_policy.require_cloud_gpu(self.URL, self.REQUEST, 'a:1')
        self.assertEqual([call[1:] for call in self.calls], [(None, 900), (None, 30)])


class WaitTests(Base):
    LOCAL, CLOUD = 'http://translate-engine:11434/api/generate', 'https://203.0.113.5:8443/token/ollama/api/generate'

    def setUp(self):
        super().setUp()
        self.now, self.asked, self.checks = 100., [], 0
        clock = patch.multiple(tr.time, monotonic=lambda: self.now, sleep=self.sleep)
        clock.start()
        self.addCleanup(clock.stop)

    def sleep(self, seconds):
        self.assertLessEqual(seconds, tr.STEP_SECONDS)
        self.now += seconds

    def check(self):
        self.checks += 1

    def wait(self, replies, url=LOCAL, limit=20., check=None, **options):
        replies = iter(replies)

        def opening(address, *, deadline, timeout):
            self.asked.append((address, deadline, timeout))
            reply = next(replies, None)
            if reply is None:
                reply = urllib.error.URLError(ConnectionRefusedError())
            if isinstance(reply, Exception):
                raise reply
            return io.BytesIO(reply)
        with patch.object(tr, 'open_request', opening):
            return tr.wait_ready(url, 100. + limit, check or self.check, **options)

    def test_the_local_and_the_rented_engine_are_asked_where_they_answer(self):
        self.assertTrue(self.wait([b'{"version":"1"}']))
        self.assertTrue(self.wait([b'{"models":[]}'], self.CLOUD))
        self.assertEqual(self.asked, [('http://translate-engine:11434/api/version', 120., tr.PROBE_SECONDS),
                                      ('https://203.0.113.5:8443/token/ollama/api/ps', 120., tr.PROBE_SECONDS)])
        with self.assertRaises(ValueError):
            self.wait([], 'http://x/other')

    def test_it_waits_until_the_engine_is_back(self):
        heard = []
        bad_gateway = urllib.error.HTTPError('x', 502, 'x', {}, io.BytesIO())
        self.assertTrue(self.wait([ConnectionRefusedError(), bad_gateway, b'{"status":"error"}', b'[]', b'<html>', b'{"models":[]}'],
                                  self.CLOUD, on_error=heard.append))
        self.assertEqual(heard, ['refused', 'http', 'unknown', 'unknown', 'unknown'])

    def test_it_gives_up_at_the_deadline(self):
        self.assertFalse(self.wait([], limit=5.))
        self.assertEqual((self.now, len(self.asked)), (105., 5))
        self.assertFalse(self.wait([b'{"version":"1"}'], limit=-1.))
        self.assertEqual(len(self.asked), 5)

    def test_a_wrong_certificate_or_permission_is_not_waited_for(self):
        for error in (urllib.error.URLError(ssl.SSLCertVerificationError()), urllib.error.HTTPError('x', 404, 'x', {}, io.BytesIO())):
            self.assertFalse(self.wait([error], self.CLOUD))
        self.assertEqual((self.now, len(self.asked)), (100., 2))

    def test_a_stop_during_the_wait_ends_it(self):
        class Stopped(Exception):
            pass

        def check():
            if self.now >= 101.5:
                raise Stopped
        with self.assertRaises(Stopped):
            self.wait([], check=check)
        self.assertLessEqual(self.now, 101.75)

    def test_a_stop_while_the_engine_answers_ends_it(self):
        def check():
            if self.asked:
                raise KeyError('stop')
        with self.assertRaises(KeyError):
            self.wait([b'{"version":"1"}'], check=check)


if __name__ == '__main__':
    unittest.main()
