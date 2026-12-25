from contextlib import nullcontext
import hashlib
import inspect
import json
import os
from pathlib import Path
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

sys.path[:0] = ['/app', '/ai']
import cloud_cpu_service as gateway
import cloud_full_track
import cloud_operation
import cloud_operations
import cloud_runtime
from cloud_runtime_gateway import install_runtime_gateway
import full_track_whisper
from model_revisions import PINNED
import worker

OPTIONS = dict(full_track_whisper.FULL_TRACK_OPTIONS)
TOKEN = 'T'*24


class Clock:
    def __init__(self):
        self.now = 1000.

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        time.sleep(.001)


class JobCancelled(RuntimeError):
    pass


class OperationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cert, cls.key = worker.make_chain_certificate()

    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix='subsynq579-test-')
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.uploads = self.root/'uploads'
        self.uploads.mkdir()
        self.clock = Clock()
        self.runtime = cloud_runtime.package()
        self.lock = threading.Lock()
        self.release = threading.Event()  # Lets a deliberately stuck model finish at teardown.
        self.addCleanup(self.release.set)
        self.readings = 0
        self.model = Mock()
        self.model.model.device = 'cuda'
        self.native_encode = self.model.encode
        self.model.transcribe.side_effect = self.transcribe
        self.script = lambda model: iter([self.segment(0, 1)])

        class Handler(gateway.Handler):
            pass
        self.namespace = dict(vars(gateway), Handler=Handler, DEVICE='cuda', whisper_lock=self.lock,
                              activate_whisper=lambda name, revision=None: self.model, track=lambda name: nullcontext(),
                              whisper_revision=PINNED['large-v3'])
        self.new_generation()
        for item in (patch.object(gateway, 'TOKEN', TOKEN),
                     patch.object(cloud_full_track, 'cached_revision', return_value=PINNED['large-v3']),
                     patch.dict(os.environ, SUBSYNQ_CLOUD_RUNTIME_SHA256=self.runtime['sha256']),
                     patch.object(full_track_whisper, 'capture_segment_languages', return_value=nullcontext()),
                     patch.object(cloud_operation, '_clock', self.clock),
                     patch.object(cloud_operation, '_sleep', self.clock.sleep)):
            item.start()
            self.addCleanup(item.stop)
        install_runtime_gateway(self.namespace, root=self.root)
        pem = self.root/'server.pem'
        pem.write_text(self.cert+self.key)
        with patch.object(gateway, 'Handler', Handler):
            self.server = gateway.build_server(('127.0.0.1', 0), str(pem), str(pem))
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()

        def stop():
            self.server.shutdown()
            self.server.server_close()
            thread.join(5)
        self.addCleanup(stop)
        self.base = f'https://127.0.0.1:{self.server.server_port}/{TOKEN}'
        worker.install_tls_opener(worker.pinned_tls_context(self.cert))
        self.addCleanup(worker.reset_opener)
        cloud_runtime.install(self.base)

    def new_generation(self):
        self.namespace['full_operations'] = cloud_operations.Operations(
            self.namespace, cloud_full_track.read_full_track, max_bytes=cloud_full_track.MAX_TRACK_BYTES,
            options=OPTIONS, clock=self.clock, folder=self.uploads, interval=.02)
        self.addCleanup(self.namespace['full_operations'].shutdown)
        return self.namespace['full_operations']

    @property
    def operations(self):
        return self.namespace['full_operations']

    def segment(self, start, end):
        return SimpleNamespace(start=float(start), end=float(end), text='Hello.', language='en', language_probability=.95,
                               all_language_probs=[['<|en|>', .95]], no_speech_prob=.01, avg_logprob=-.1,
                               words=[SimpleNamespace(word='Hello.', start=float(start), end=float(end), probability=.9)])

    def transcribe(self, path, **options):
        self.readings += 1
        with wave.open(path) as wav:
            duration = wav.getnframes()/wav.getframerate()
        return self.script(self.model), SimpleNamespace(duration=duration, language='en', language_probability=.95,
                                                        transcription_options=None)

    def audio(self, seconds=1, name='track.wav'):
        path = self.root/name
        with wave.open(str(path), 'wb') as wav:
            wav.setparams((1, 2, 16000, 0, 'NONE', ''))
            wav.writeframes(bytes(32000*seconds))
        return path

    def read(self, audio=None, **kwargs):
        return cloud_runtime.transcribe(self.base, audio or self.audio(), OPTIONS, **kwargs)

    def binding(self, audio, attempt='a', **changes):
        data = audio.read_bytes()
        return {'attempt': hashlib.sha256(attempt.encode()).hexdigest(), 'audio_sha256': hashlib.sha256(data).hexdigest(),
                'audio_bytes': len(data), 'model': 'large-v3', 'role': 'full', 'options': OPTIONS, **changes}

    def post(self, action, body=None, data=None, **headers):
        return cloud_runtime.request(self.base, '/full/operations/'+action, data or json.dumps(body).encode(),
                                     {'X-SubSynq-Runtime': self.runtime['sha256'],
                                      'X-SubSynq-Generation': self.operations.generation, **headers}, timeout=10)

    def upload(self, key, audio):
        data = audio.read_bytes()
        return self.post('upload', data=data, **{'X-SubSynq-Operation': key, 'Content-Length': str(len(data))})

    def until(self, condition):
        end = time.monotonic()+5
        while not condition():
            self.assertLess(time.monotonic(), end, 'Tillståndet nåddes inte.')
            time.sleep(.005)

    def assert_clean(self):
        self.until(lambda: not self.lock.locked())
        self.until(lambda: not list(self.uploads.iterdir()))
        self.assertIs(self.model.encode, self.native_encode)

    def paced(self, windows, seconds):
        def script(model):
            for index in range(windows):
                end = self.clock.now+seconds
                model.encode(index)
                while self.clock.now < end and not self.release.is_set():
                    time.sleep(.001)
                yield self.segment(index, index+1)
        return script

    def test_a_reading_longer_than_900_seconds_is_one_analysis_with_progress(self):
        self.script = self.paced(20, 100)
        seen = []
        started = self.clock.now
        with cloud_operation.watch(on_status=seen.append):
            result = self.read(self.audio(20))
        self.assertGreater(self.clock.now-started, 1900)
        self.assertEqual((self.readings, len(result['segments'])), (1, 20))
        self.assertEqual(result['validation']['status'], 'valid')
        processed = [s['processed_samples'] for s in seen if s['phase'] == 'reading']
        self.assertEqual(processed, sorted(processed))
        self.assertGreater(len(set(processed)), 10)
        self.assertEqual(seen[-1]['total_samples'], 320000)
        self.assert_clean()

    def test_every_lost_receipt_still_gives_one_upload_and_one_analysis(self):
        self.script = self.paced(3, 30)
        real, lost, sent = cloud_runtime.request, set(), []

        def flaky(base, path, *args, **kwargs):
            answer = real(base, path, *args, **kwargs)
            action = path.rsplit('/', 1)[-1]
            sent.append(action)
            if action not in lost:
                lost.add(action)
                raise cloud_runtime.CloudRequestError('Kvittot försvann.')
            return answer
        with patch.object(cloud_runtime, 'request', flaky):
            result = self.read(self.audio(3))
        self.assertEqual(lost, {'register', 'upload', 'status', 'result', 'acknowledge'})
        self.assertEqual((sent.count('upload'), self.readings), (1, 1))
        self.assertEqual(len(result['segments']), 3)
        self.assertEqual([i.state for i in self.operations.items.values()], ['acknowledged'])
        self.assertIsNone(next(iter(self.operations.items.values())).result)

    def test_status_and_cancel_answer_while_another_reading_owns_the_model_lock(self):
        audio = self.audio()
        with self.lock:
            self.post('register', {'operation': 'a'*32, 'binding': self.binding(audio)})
            self.assertEqual(self.upload('a'*32, audio)['state'], 'running')
            started = time.monotonic()
            self.assertEqual(self.post('status', {'operation': 'a'*32})['phase'], 'waiting')
            self.post('cancel', {'operation': 'a'*32})
            self.assertLess(time.monotonic()-started, 2)
            self.until(lambda: self.post('status', {'operation': 'a'*32})['state'] == 'cancelled')
            self.assertEqual(list(self.uploads.iterdir()), [])
        self.assertEqual(self.readings, 0)

    def test_a_cancelled_job_keeps_its_own_exception_and_frees_lock_files_and_slot(self):
        self.script = self.paced(500, 5)

        def check():
            if self.readings:
                raise JobCancelled('Avbruten av användaren')
        with self.assertRaisesRegex(JobCancelled, 'användaren'), cloud_operation.watch(check=check) as watching:
            self.read()
        self.assertFalse(watching.unusable)
        self.assert_clean()
        self.script = lambda model: iter([self.segment(0, 1)])
        self.assertEqual(len(self.read()['segments']), 1)

    def test_a_job_cancelled_during_upload_never_reaches_the_model(self):
        calls = []

        def check():
            calls.append(1)
            self.clock.now += 2
            if len(calls) > 3:
                raise JobCancelled
        with self.assertRaises(JobCancelled), cloud_operation.watch(check=check):
            self.read(self.audio(60))
        self.assertEqual(self.readings, 0)
        self.assert_clean()

    def test_a_standstill_warns_after_15_minutes_and_stops_after_30(self):
        def stuck(model):
            model.encode(0)
            while not self.operations.items[key()].cancelled.is_set():
                time.sleep(.001)
            model.encode(1)  # The next native window sees the cancellation.
            yield self.segment(0, 1)

        def key():
            return next(iter(self.operations.items))
        self.script = stuck
        warnings, started = [], self.clock.now
        with self.assertRaisesRegex(cloud_runtime.CloudRequestError, 'saknade framsteg i 30 minuter') as caught:
            with cloud_operation.watch(on_warning=warnings.append):
                self.read()
        self.assertEqual((len(warnings), caught.exception.unusable), (1, False))
        self.assertIn('serverhälsa', warnings[0])
        self.assertLess(self.clock.now-started, 1900)
        self.assertEqual(self.readings, 1)
        self.assert_clean()

    def test_a_model_that_ignores_cancel_for_60_seconds_makes_the_server_unusable(self):
        def deaf(model):
            self.release.wait(20)
            yield self.segment(0, 1)
        self.script = deaf

        def check():
            if self.readings:
                raise JobCancelled
        reasons = []
        with self.assertRaises(JobCancelled), cloud_operation.watch(check=check, on_unusable=reasons.append) as watching:
            self.read()
        self.assertEqual((reasons, watching.unusable), (['unusable'], True))
        self.assertTrue(self.lock.locked())
        with self.assertRaises(cloud_runtime.CloudRequestError) as caught:
            self.read(self.audio(2, 'next.wav'))
        self.assertEqual((caught.exception.kind, caught.exception.unusable), ('unusable', True))
        with self.assertRaisesRegex(cloud_runtime.CloudRequestError, 'obrukbar'):
            cloud_runtime.request(self.base, '/full/models', b'')
        self.release.set()
        self.assert_clean()
        self.assertTrue(self.operations.unusable)  # A late end never makes it trusted again.

    def test_identity_conflicts_other_versions_and_a_second_active_operation_are_refused(self):
        audio, other = self.audio(), self.audio(2, 'other.wav')
        body = {'operation': 'a'*32, 'binding': self.binding(audio)}
        self.assertEqual(self.post('register', body), self.post('register', body))
        cases = [('conflict', {**body, 'binding': self.binding(other)}, {}),
                 ('conflict', {**body, 'binding': self.binding(audio, attempt='b')}, {}),
                 ('busy', {'operation': 'b'*32, 'binding': self.binding(other)}, {}),
                 ('invalid', {'operation': 'c'*32, 'binding': self.binding(audio, model='large-v2')}, {}),
                 ('invalid', {'operation': 'c'*32, 'binding': self.binding(audio, options={**OPTIONS, 'vad_filter': True})}, {}),
                 ('invalid', {'operation': '../x', 'binding': self.binding(audio)}, {}),
                 ('runtime_mismatch', body, {'X-SubSynq-Runtime': '0'*64})]
        for kind, request, headers in cases:
            with self.subTest(kind=kind, request=request['operation']), \
                    self.assertRaises(cloud_runtime.CloudRequestError) as caught:
                self.post('register', request, **headers)
            self.assertEqual(caught.exception.kind, kind)
        for action in ('status', 'result', 'cancel', 'acknowledge'):
            with self.subTest(action=action), self.assertRaises(cloud_runtime.CloudRequestError) as caught:
                self.post(action, {'operation': 'a'*32}, **{'X-SubSynq-Generation': 'old'})
            self.assertEqual(caught.exception.kind, 'generation_lost')
        with self.assertRaises(cloud_runtime.CloudRequestError) as caught:
            cloud_runtime.request(self.base[:-1]+'X', '/full/operations/status', b'{}')
        self.assertEqual(caught.exception.code, 404)  # Another session's token.
        self.assertEqual(self.readings, 0)

    def test_an_incomplete_or_changed_upload_is_never_analysed(self):
        audio = self.audio(30)
        self.post('register', {'operation': 'a'*32, 'binding': self.binding(audio)})
        context = worker.pinned_tls_context(self.cert)
        with context.wrap_socket(socket.create_connection(('127.0.0.1', self.server.server_port))) as raw:
            raw.sendall((f'POST /{TOKEN}/full/operations/upload HTTP/1.1\r\nHost: x\r\nX-SubSynq-Operation: {"a"*32}\r\n'
                         f'X-SubSynq-Runtime: {self.runtime["sha256"]}\r\nX-SubSynq-Generation: {self.operations.generation}\r\n'
                         f'Content-Length: {audio.stat().st_size}\r\n\r\n').encode()+audio.read_bytes()[:200000])
            self.until(lambda: self.post('status', {'operation': 'a'*32})['state'] == 'receiving')
        self.until(lambda: self.post('status', {'operation': 'a'*32})['state'] == 'reserved')
        self.assertEqual(list(self.uploads.iterdir()), [])
        changed = self.root/'changed.wav'
        changed.write_bytes(audio.read_bytes()[:-2]+b'\1\1')
        with self.assertRaisesRegex(cloud_runtime.CloudRequestError, 'SHA256'):
            self.upload('a'*32, changed)
        self.assertEqual(self.readings, 0)
        self.upload('a'*32, audio)  # The same reservation is still usable.
        self.until(lambda: self.post('status', {'operation': 'a'*32})['state'] == 'done')
        self.assertEqual(self.readings, 1)

    def test_a_lost_server_generation_is_never_rerun(self):
        self.script = self.paced(500, 5)

        def restart(state):
            if self.readings:
                self.operations.cancel(state['operation'], state['generation'])
                self.new_generation()
        with self.assertRaises(cloud_runtime.CloudRequestError) as caught, cloud_operation.watch(on_status=restart):
            self.read()
        self.assertEqual((caught.exception.kind, caught.exception.unusable), ('generation_lost', False))
        self.assertEqual((self.readings, self.operations.items), (1, {}))

    def test_a_silent_server_is_given_up_and_reported_for_closing(self):
        self.script = self.paced(500, 5)
        real = cloud_runtime.request

        def silent(base, path, *args, **kwargs):
            if self.readings:
                raise cloud_runtime.CloudRequestError('Ingen kontakt.')
            return real(base, path, *args, **kwargs)
        reasons, started = [], self.clock.now
        with patch.object(cloud_runtime, 'request', silent), self.assertRaises(cloud_runtime.CloudRequestError) as caught, \
                cloud_operation.watch(on_unusable=reasons.append):
            self.read()
        self.assertEqual((caught.exception.kind, reasons), ('contact_lost', ['cancel_unconfirmed']))
        self.assertLess(self.clock.now-started, 90+15+65+15)
        self.clock.now += cloud_operations.CONTACT_SECONDS
        item = next(iter(self.operations.items.values()))
        self.until(item.cancelled.is_set)  # The orphan ends by itself, at its next window.
        self.assertEqual(item.reason, 'contact_lost')
        self.clock.now += 10
        self.assert_clean()

    def test_an_unacknowledged_result_expires_with_its_own_message_and_no_rerun(self):
        with patch.object(cloud_operation.Client, 'acknowledge'), cloud_operation.watch(attempt='job-1-1'):
            self.read()
        item = next(iter(self.operations.items.values()))
        self.assertIsNotNone(item.result)
        self.clock.now += cloud_operations.RESULT_SECONDS
        self.until(lambda: item.result is None)
        with self.assertRaisesRegex(cloud_runtime.CloudRequestError, 'gått ut') as caught, \
                cloud_operation.watch(attempt='job-1-1'):
            self.read()
        self.assertEqual((caught.exception.kind, self.readings), ('expired', 1))
        self.read()  # A new attempt is a new, explicit reading.
        self.assertEqual(self.readings, 2)

    def test_a_restarted_client_with_the_same_attempt_joins_the_running_analysis(self):
        self.script = self.paced(10, 20)
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        audio, joined = self.audio(10), []

        def second(state):
            if self.readings and not joined:
                joined.append(1)  # The first client dies here, without a cancel.
                raise KeyboardInterrupt
        call = lambda: cloud_runtime.full_track(self.base, audio, audio.stat().st_size, digest(audio), OPTIONS)
        with patch.object(cloud_operation.Client, 'abandon', return_value=None), self.assertRaises(KeyboardInterrupt), \
                cloud_operation.watch(attempt='job-1-1', on_status=second):
            call()
        with cloud_operation.watch(attempt='job-1-1'):
            result = call()
        self.assertEqual((self.readings, len(result['segments'])), (1, 10))

    def test_a_model_error_reaches_the_client_and_releases_everything(self):
        self.model.transcribe.side_effect = RuntimeError('CUDA OOM')
        with self.assertRaisesRegex(cloud_runtime.CloudRequestError, 'CUDA OOM') as caught:
            self.read()
        self.assertEqual((caught.exception.kind, caught.exception.unusable), ('failed', False))
        self.assert_clean()

    def test_the_window_hook_is_the_one_the_installed_faster_whisper_uses(self):
        from faster_whisper import WhisperModel
        self.assertIn('self.encode(', inspect.getsource(WhisperModel.generate_segments))


class PackageTests(unittest.TestCase):
    def test_the_packed_environment_fits_and_imports_alone(self):
        runtime = cloud_runtime.package()
        self.assertLess(len(runtime['payload']), 256*1024)
        files = json.loads(runtime['payload'])
        self.assertEqual(files['cloud_operations.py'], cloud_runtime.source_file('cloud_operations.py'))
        with tempfile.TemporaryDirectory(prefix='subsynq579-package-') as folder:
            for name, source in files.items():
                (Path(folder)/name).write_text(source, encoding='utf-8')
            code = (f'import sys; sys.path.insert(0, {folder!r}); import cloud_full_track as f, cloud_operations as o; '
                    'service = f.operations({}); assert o.__file__.startswith(sys.path[0]); '
                    'print(service.options == f.FULL_TRACK_OPTIONS, service.max_bytes)')
            done = subprocess.run([sys.executable, '-I', '-B', '-c', code], capture_output=True, text=True, timeout=30)
        self.assertEqual((done.returncode, done.stdout.split()), (0, ['True', str(4*1024**3)]), done.stderr)


if __name__ == '__main__':
    unittest.main()
