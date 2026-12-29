"""0.8.586: a stalled upload never holds a model lock. Real HTTP service and sockets, simulated models."""
import hashlib
import http.client
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
import types
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from http.server import ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = ['/app', '/ai', str(ROOT/'app'), str(ROOT/'ai'), str(ROOT.parent/'ai')]
import cloud_gpu
import cloud_runtime
import service_pair

AI = next(path for path in (Path('/ai'), ROOT/'ai', ROOT.parent/'ai') if (path/'qwen_asr_service.py').is_file())
G = 1024**3
MEM = dict(pressure=[0], current_bytes=G, limit_bytes=8*G, available_bytes=4*G,
           file_bytes=0, inactive_file_bytes=0, oom_kill=0, oom=0)
BODY = b'ljud'*1024


def fakes():
    return {'torch': SimpleNamespace(float32='float32', float16='float16', bfloat16='bfloat16',
                                     cuda=SimpleNamespace(is_available=lambda: False, init=Mock())),
            'qwen_asr': SimpleNamespace(Qwen3ASRModel=Mock(), Qwen3ForcedAligner=Mock())}


class Child:
    """Stands in for the resident reader process."""
    def __init__(self, command):
        pass

    def request(self, path, hint, again, timeout):
        return dict(answer=dict(status='ok', text='svar'), loaded=not again, revision='c'*40, base=MEM, reserve=G//4,
                    gpu=None, read_ms=1, load_ms=1)

    def close(self):
        pass


class Service(unittest.TestCase):
    policy = ''

    def load(self):
        spec = importlib.util.spec_from_file_location('qwen_service_586', AI/'qwen_asr_service.py')
        service = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(service)
        return service

    def setUp(self):
        self.enterContext(patch.dict(sys.modules, fakes()))
        self.enterContext(patch.dict(os.environ, SUBSYNQ_REUSE_SERVICE=self.policy, SUBSYNQ_QWEN_SEQUENTIAL='1'))
        self.enterContext(patch('resident_asr.ResidentASRProcess', Child))
        self.enterContext(patch.object(service_pair, 'sample', return_value=MEM))
        self.start(self.load())

    def start(self, service):
        self.service, self.read = service, []

        def run_child(path, wav, language):
            self.assertTrue(service.model_lock.locked())
            self.read.append(Path(wav).read_bytes())
            return dict(status='ok', text='svar')

        def gpu_vad(payload):
            self.assertTrue(service.model_lock.locked())
            self.read.append(payload)
            return dict(device='cuda', scores=[])
        service.run_child, service.gpu_vad, service.release_model = run_child, gpu_vad, Mock()
        service.Handler.log_message = lambda *_: None
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), service.Handler)
        self.server.daemon_threads = True
        self.server.handle_error = lambda *_: None      # senders that hang up are part of these tests
        thread = threading.Thread(target=self.server.serve_forever, kwargs=dict(poll_interval=.01), daemon=True)
        thread.start()

        def stop():
            self.server.shutdown()
            self.server.server_close()
            if service.pairs:
                service.pairs.close()
        self.addCleanup(stop)

    def begin(self, path, body=BODY, sent=None, length=None, headers=''):
        """Send the headers and the first `sent` bytes, then leave the connection open."""
        link = socket.create_connection(self.server.server_address, timeout=10)
        self.addCleanup(link.close)
        link.sendall(f'POST {path} HTTP/1.0\r\nContent-Length: {len(body) if length is None else length}\r\n{headers}\r\n'.encode())
        link.sendall(body if sent is None else body[:sent])
        return link

    @staticmethod
    def answer(link):
        reply = http.client.HTTPResponse(link)
        reply.begin()
        return reply.status, json.loads(reply.read())

    def call(self, path, body=b'', **options):
        return self.answer(self.begin(path, body, **options))

    def wait(self, condition):
        end = time.monotonic()+5
        while not condition():
            self.assertLess(time.monotonic(), end)
            time.sleep(.005)

    def slots(self):
        return service_pair.upload_slots._value

    def test_unload_and_other_requests_pass_a_stalled_upload(self):
        for path in ('/vad', '/transcribe', '/identify', '/languages', '/align'):
            with self.subTest(path=path):
                self.read.clear()
                self.service.release_model.reset_mock()
                stalled = self.begin(path, sent=100)
                self.wait(lambda: self.slots() == 3)
                start = time.monotonic()
                status, reply = self.call('/unload')
                self.assertEqual((status, reply['model_loaded']), (200, False))
                self.service.release_model.assert_called()
                self.assertEqual(self.call('/identify', b'annat')[0], 200)
                self.assertLess(time.monotonic()-start, 3)
                self.assertEqual(self.read, [b'annat'])
                stalled.sendall(BODY[100:])
                self.assertEqual(self.answer(stalled)[0], 500 if path == '/align' else 200)   # no valid timing request
                self.assertEqual(self.read[1:], [] if path == '/align' else [BODY])
                self.wait(lambda: self.slots() == 4)

    def test_answer_is_bound_to_the_whole_upload(self):
        body = os.urandom(300_001)
        link = self.begin('/transcribe', body, sent=70_000)
        for start in range(70_000, len(body), 50_000):
            link.sendall(body[start:start+50_000])
        status, reply = self.answer(link)
        self.assertEqual((status, reply['source_sha256'], reply['source_bytes']),
                         (200, hashlib.sha256(body).hexdigest(), len(body)))
        self.assertEqual(self.read, [body])

    def test_a_dripping_sender_meets_one_absolute_limit(self):
        self.enterContext(patch.object(service_pair, 'UPLOAD_SECONDS', .4))
        for path, expected in (('/vad', 503), ('/transcribe', 503), ('/align', 503)):
            with self.subTest(path=path):
                link, start = self.begin(path, sent=1), time.monotonic()
                for _ in range(5):          # never .4 seconds between two bytes
                    time.sleep(.05)
                    link.sendall(b'x')
                status, reply = self.answer(link)
                self.assertEqual(status, expected)
                self.assertIn('för lång tid', reply['error'])
                self.assertLess(time.monotonic()-start, 2)
                self.wait(lambda: self.slots() == 4)
        self.assertEqual(self.read, [])
        self.assertEqual(self.call('/transcribe', BODY)[0], 200)

    def test_a_cut_upload_never_reaches_a_model(self):
        for path in ('/vad', '/transcribe', '/align'):
            link = self.begin(path, sent=2048)      # a whole number of VAD windows, but not what was announced
            link.shutdown(socket.SHUT_WR)
            status, reply = self.answer(link)
            self.assertEqual(status, 500)
            self.assertIn('Avbruten', reply['error'])
        self.assertEqual(self.read, [])
        self.wait(lambda: self.slots() == 4)

    def test_sizes_are_refused_unread_with_the_same_answer(self):
        limit = self.service.MAX_AUDIO_BYTES
        for path, length, text in (('/vad', 0, 'VAD-underlag'), ('/vad', 64*1024**2+1, 'VAD-underlag'),
                                   ('/transcribe', 0, 'Ogiltig storlek'), ('/transcribe', limit+1, 'Ogiltig storlek'),
                                   ('/transcribe', -1, 'Ogiltig storlek'), ('/transcribe', 'x', 'invalid literal')):
            with self.subTest(path=path, length=length):
                status, reply = self.call(path, length=length)
                self.assertEqual(status, 500)
                self.assertIn(text, reply['error'])
        self.assertEqual(self.call('/okand', length=10)[0], 404)
        self.assertEqual((self.read, self.slots()), ([], 4))

    def test_buffering_is_bounded_but_unload_is_not_held_back(self):
        stalled = [self.begin('/vad', sent=1) for _ in range(4)]
        self.wait(lambda: self.slots() == 0)
        fifth = self.begin('/transcribe')
        self.assertEqual(self.call('/unload')[0], 200)
        self.assertEqual(self.read, [])
        stalled[0].close()
        self.assertEqual(self.answer(fifth)[0], 200)
        for link in stalled[1:]:
            link.close()
        self.wait(lambda: self.slots() == 4)

    def test_a_full_service_says_try_again(self):
        self.service.CHILD_TIMEOUT_SECONDS = .1
        stalled = [self.begin('/vad', sent=1) for _ in range(4)]
        self.wait(lambda: self.slots() == 0)
        self.assertEqual(self.call('/transcribe', BODY)[0], 503)
        self.assertEqual(self.read, [])
        for link in stalled:
            link.close()
        self.wait(lambda: self.slots() == 4)

    def test_a_received_upload_still_waits_for_the_model(self):
        with self.service.model_lock:
            waiting = self.begin('/transcribe')
            unload = self.begin('/unload', b'')
            time.sleep(.1)
            self.assertEqual(self.read, [])
            self.service.release_model.assert_not_called()
        self.assertEqual((self.answer(waiting)[0], self.answer(unload)[0]), (200, 200))

    def test_a_model_that_times_out_is_not_reported_as_a_late_upload(self):
        def late(*_):
            raise TimeoutError('modellen')
        self.service.run_child = late
        self.assertEqual(self.call('/transcribe', BODY)[0], 500)     # 503 would make the worker read the clip again


class PairService(Service):
    """The same guarantees when consecutive questions may share a process, plus the ownership of an offer."""
    policy = 'both'

    def pair(self, token='-', scope='1', **options):
        return dict(headers=f'{service_pair.HEADER}: {self.service.pairs.server}.{scope*32}.{token}\r\n', **options)

    def offer(self):
        self.service.pair_ready()
        status, reply = self.call('/identify', BODY, **self.pair())
        self.assertEqual(status, 200)
        return reply['pair']['offer']

    def test_unload_passes_a_stalled_continuation_which_is_then_refused(self):
        token = self.offer()
        link = self.begin('/identify', **self.pair(token, sent=10))
        self.wait(lambda: self.slots() == 3)
        status, reply = self.call('/unload')
        self.assertEqual((status, reply['pair_active']), (200, False))
        link.sendall(BODY[10:])
        self.assertEqual(self.answer(link)[0], 500)
        self.wait(lambda: not self.service.pairs.health()['pair_active'])

    def test_token_and_expiry_are_checked_after_the_upload(self):
        token = self.offer()
        link = self.begin('/identify', **self.pair(token, sent=10))
        self.wait(lambda: self.slots() == 3)
        with self.service.model_lock:
            self.service.pairs.pending['expires'] = 0
        link.sendall(BODY[10:])
        self.assertEqual(self.answer(link)[0], 500)
        self.wait(lambda: not self.service.pairs.health()['pair_active'])

    def test_a_failed_upload_ends_only_its_own_pair(self):
        token = self.offer()
        for options in (self.pair('-', '2'), self.pair('f'*32, '2'), {}):
            link = self.begin('/identify', sent=10, **options)
            link.shutdown(socket.SHUT_WR)
            self.assertIn(self.answer(link)[0], (400, 500))
            self.assertEqual(self.service.pairs.pending['token'], token)
        link = self.begin('/identify', **self.pair(token, sent=10))
        link.shutdown(socket.SHUT_WR)
        self.assertEqual(self.answer(link)[0], 400)
        self.wait(lambda: not self.service.pairs.health()['pair_active'])

    def test_a_late_continuation_may_be_sent_again(self):
        token = self.offer()
        self.enterContext(patch.object(service_pair, 'UPLOAD_SECONDS', .1))
        self.assertEqual(self.answer(self.begin('/identify', **self.pair(token, sent=10)))[0], 503)

    def test_continuation_still_reuses_the_process(self):
        token = self.offer()
        status, reply = self.call('/identify', BODY, **self.pair(token))
        self.assertEqual((status, reply['pair']['use'], reply['pair']['closed']), (200, 2, True))


def rented(case, *, extension):
    """The compacted copies that reach a rented server: the start script alone, or together with the installed runtime."""
    source = cloud_runtime.source_file('qwen_asr_service.py')
    if extension:
        runtime = cloud_runtime.package()
        files, source = json.loads(runtime['payload']), runtime['qwen_source']
        for name in ('cloud_inference', 'cloud_children'):
            module = types.ModuleType(name)
            exec(compile(files[name+'.py'], name, 'exec'), vars(module))
            case.enterContext(patch.dict(sys.modules, {name: module}))
    else:
        source = cloud_runtime.without_trials(cloud_runtime.resident_service(source))
    service = types.ModuleType('qwen_service_586_rented')
    service.__file__ = str(AI/'qwen_asr_service.py')
    exec(compile(cloud_gpu.compact_python(source, rename_locals=True), 'rented', 'exec'), vars(service))
    return service


class RentedService(Service):
    def load(self):
        return rented(self, extension=True)


class RentedPairService(PairService):
    def load(self):
        return rented(self, extension=True)


class StartingService(Service):
    """Before the runtime is installed there is no bounded reader. The gateway has the whole body already, but the lock
    must still never be held while a body arrives."""
    def load(self):
        return rented(self, extension=False)

    def setUp(self):
        super().setUp()
        self.enterContext(patch.dict(sys.modules, service_pair=None, cloud_inference=None, cloud_children=None))

    def test_unload_and_other_requests_pass_a_stalled_upload(self):
        for path in ('/vad', '/transcribe'):
            self.read.clear()
            stalled = self.begin(path, sent=100)
            time.sleep(.2)
            self.assertEqual(self.call('/unload')[0], 200)
            self.assertEqual(self.read, [])
            stalled.sendall(BODY[100:])
            self.assertEqual(self.answer(stalled)[0], 200)
            self.assertEqual(self.read, [BODY])

    test_a_dripping_sender_meets_one_absolute_limit = None
    test_a_cut_upload_never_reaches_a_model = None
    test_buffering_is_bounded_but_unload_is_not_held_back = None
    test_a_full_service_says_try_again = None


if __name__ == '__main__':
    unittest.main()
