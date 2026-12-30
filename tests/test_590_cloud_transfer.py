import errno
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cloud_full_track
import cloud_operation
import cloud_operations
import cloud_runtime
import test_579_operations as earlier

KEY = 'a'*32
OPTIONS = earlier.OPTIONS


def until(condition, seconds=10):
    end = time.monotonic()+seconds
    while not condition():
        if time.monotonic() > end:
            raise AssertionError('Tillståndet nåddes inte.')
        time.sleep(.002)


class Hour:
    now = 1000.

    def __call__(self):
        return self.now


class Service(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory(prefix='subsynq590-')))
        self.clock, self.data = Hour(), os.urandom(5000)
        self.release = threading.Event()
        self.addCleanup(self.release.set)
        self.runs = 0
        self.service = self.new()

    def new(self):
        def execute(*args):
            self.runs += 1
            return {'ok': True}
        service = cloud_operations.Operations({}, execute, max_bytes=10**10, options=OPTIONS, clock=self.clock,
                                              folder=self.folder, interval=3600)
        self.addCleanup(service.shutdown)
        return service

    def register(self, key=KEY, size=None):
        return self.service.register(key, {
            'attempt': 'b'*64, 'audio_sha256': hashlib.sha256(self.data).hexdigest(), 'audio_bytes': size or len(self.data),
            'model': 'large-v3', 'role': 'full', 'options': OPTIONS})

    def handler(self, rfile, connection=None, size=None):
        return SimpleNamespace(headers={'Content-Length': str(size or len(self.data))}, rfile=rfile, connection=connection)

    def upload(self, handler=None, key=KEY):
        return self.service.upload(key, self.service.generation, handler or self.handler(io.BytesIO(self.data)),
                                   cloud_full_track.receive)

    def ask(self, key=KEY):
        return self.service.status(key, self.service.generation)

    def background(self, handler):
        box = {}

        def work():
            try:
                box['answer'] = self.upload(handler)
            except BaseException as error:
                box['error'] = error
        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        until(lambda: self.ask()['state'] != 'reserved' or not thread.is_alive())
        return thread, box

    def pair(self, size=None):
        server, client = socket.socketpair()
        self.addCleanup(server.close)
        self.addCleanup(client.close)
        rfile = server.makefile('rb')
        self.addCleanup(rfile.close)
        return client, self.handler(rfile, server, size)

    def assert_free(self):
        self.assertEqual(list(self.folder.iterdir()), [])
        self.assertIn(self.register('c'*32)['state'], ('reserved',))

    def test_a_full_disk_before_the_reception_is_a_final_answer(self):
        self.register()
        with patch.object(cloud_operations.tempfile, 'mkstemp', side_effect=OSError(errno.ENOSPC, 'full')), \
                self.assertRaises(cloud_operations.OperationError) as caught:
            self.upload()
        self.assertEqual(caught.exception.kind, 'storage')
        self.assertEqual((self.ask()['state'], self.ask()['reason']), ('failed', 'storage'))
        self.assert_free()

    def test_a_disk_that_fills_up_during_the_reception_is_final_and_leaves_nothing(self):
        self.register()

        def full(source, path, *args):
            Path(path).write_bytes(b'half')
            raise OSError(errno.ENOSPC, 'full')
        with self.assertRaises(cloud_operations.OperationError) as caught:
            self.service.upload(KEY, self.service.generation, self.handler(io.BytesIO(self.data)), full)
        self.assertEqual((caught.exception.kind, self.ask()['state']), ('storage', 'failed'))
        self.assert_free()

    def test_an_unforeseen_receiver_error_never_leaves_the_operation_receiving(self):
        self.register()
        with self.assertRaises(cloud_operations.OperationError):
            self.service.upload(KEY, self.service.generation, self.handler(io.BytesIO(self.data)),
                                lambda *args: (_ for _ in ()).throw(MemoryError()))
        self.assertEqual(self.ask()['state'], 'failed')
        self.assert_free()

    def test_a_reading_thread_that_cannot_start_is_final(self):
        self.register()
        with patch.object(self.service, 'run', None), \
                patch.object(cloud_operations.threading, 'Thread', side_effect=RuntimeError("can't start new thread")), \
                self.assertRaises(cloud_operations.OperationError):
            self.upload()
        self.assertEqual(self.ask()['state'], 'failed')
        self.assert_free()

    def test_a_broken_reception_restores_the_reservation_and_a_whole_one_runs_once(self):
        self.register()
        with self.assertRaises(cloud_operations.OperationError) as caught:
            self.upload(self.handler(io.BytesIO(self.data[:100])))
        self.assertEqual((caught.exception.kind, self.ask()['state']), ('upload_failed', 'reserved'))
        self.assertEqual(list(self.folder.iterdir()), [])
        self.upload()
        until(lambda: self.ask()['state'] == 'done')
        with self.assertRaises(cloud_operations.OperationError) as caught:
            self.upload()
        self.assertEqual((caught.exception.kind, self.runs), ('already_received', 1))

    def test_silence_ends_at_45_seconds_whatever_the_status_questions(self):
        for silent, ended in ((44, False), (45, True), (46, True)):
            with self.subTest(silent=silent):
                self.service = self.new()
                self.register()
                client, handler = self.pair()
                client.sendall(self.data[:1000])
                thread, box = self.background(handler)
                until(lambda: self.ask()['received_bytes'] == 1000)
                for _ in range(silent):
                    self.clock.now += 1
                    self.ask()
                if ended:
                    thread.join(5)
                    self.assertFalse(thread.is_alive())
                    self.assertEqual((box['error'].kind, self.ask()['state']), ('upload_failed', 'reserved'))
                    self.assertEqual(list(self.folder.iterdir()), [])
                else:
                    self.assertEqual(self.ask()['state'], 'receiving')
                    client.sendall(self.data[1000:])
                    thread.join(5)
                    self.assertIn(box['answer']['state'], ('running', 'done'))
                    until(lambda: self.ask()['state'] == 'done')

    def test_a_slow_but_active_reception_is_not_silence(self):
        self.register()
        client, handler = self.pair()
        thread, box = self.background(handler)
        for start in range(0, 5000, 1250):
            client.sendall(self.data[start:start+1250])
            until(lambda: self.ask().get('received_bytes') in (start+1250, 5000) or not thread.is_alive())
            if start < 3750:
                self.clock.now += 40
        thread.join(5)
        self.assertIn(box['answer']['state'], ('running', 'done'))

    def test_single_bytes_and_questions_cannot_stretch_the_total_limit(self):
        self.register()
        client, handler = self.pair()
        thread, box = self.background(handler)
        started, sent = self.clock.now, 0
        while thread.is_alive() and sent < 50:
            client.sendall(self.data[sent:sent+1])
            sent += 1
            until(lambda: self.ask()['received_bytes'] == sent or self.ask()['state'] != 'receiving')
            self.clock.now += 30
            self.ask()
            if self.ask()['state'] != 'receiving':
                thread.join(5)
        self.assertFalse(thread.is_alive())
        limit = cloud_operations.transfer_seconds(len(self.data))
        self.assertLessEqual(self.clock.now-started, limit+30)
        self.assertEqual((self.ask()['state'], self.ask()['reason']), ('cancelled', 'upload_timeout'))
        self.assertFalse(self.ask()['unusable'])
        self.assert_free()

    def test_an_unused_reservation_ends_at_the_same_limit(self):
        self.register()
        self.clock.now += cloud_operations.transfer_seconds(len(self.data))-1
        self.assertEqual(self.ask()['state'], 'reserved')
        self.clock.now += 1
        self.assertEqual((self.ask()['state'], self.ask()['reason']), ('cancelled', 'upload_timeout'))
        self.assert_free()

    def test_a_stop_wakes_a_blocked_read_at_once(self):
        self.register()
        client, handler = self.pair()
        thread, box = self.background(handler)
        started = time.monotonic()
        self.service.cancel(KEY, self.service.generation)
        thread.join(5)
        self.assertLess(time.monotonic()-started, 4)
        self.assertEqual((box['answer']['state'], box['answer']['unusable']), ('cancelled', False))
        self.assert_free()

    def test_a_read_that_cannot_be_woken_makes_the_server_unusable_after_60_seconds(self):
        class Deaf:
            def read1(_, size):
                self.release.wait(20)
                return b''
            read = read1
        for waited, unusable in ((59, False), (60, True), (61, True)):
            with self.subTest(waited=waited):
                self.release.clear()
                self.service = self.new()
                self.register()
                thread, _ = self.background(self.handler(Deaf()))
                self.service.cancel(KEY, self.service.generation)
                self.clock.now += waited
                self.assertEqual((self.ask()['state'], self.ask()['unusable']), ('cancelling', unusable))
                self.release.set()
                thread.join(5)
                self.assertEqual((self.ask()['state'], self.ask()['unusable']), ('cancelled', unusable))

    def test_a_file_that_cannot_be_removed_stops_neither_the_result_nor_the_supervision(self):
        self.register()
        with patch.object(cloud_operations.os, 'unlink', side_effect=OSError(errno.EBUSY, 'busy')):
            self.upload()
            until(lambda: self.ask()['state'] == 'done')
            self.assertEqual(len(list(self.folder.iterdir())), 1)
        self.assertEqual(self.ask()['state'], 'done')
        self.assertEqual(list(self.folder.iterdir()), [])
        self.assertIn('ok', self.service.fetch(KEY, self.service.generation)['result'])

    def test_a_leftover_part_is_never_forgotten_by_the_next_attempt(self):
        self.register()
        with patch.object(cloud_operations.os, 'unlink', side_effect=OSError(errno.EBUSY, 'busy')):
            for kind in ('upload_failed', 'storage'):
                with self.assertRaises(cloud_operations.OperationError) as caught:
                    self.upload(self.handler(io.BytesIO(self.data[:100])))
                self.assertEqual(caught.exception.kind, kind)
            self.assertEqual(len(list(self.folder.iterdir())), 1)
        self.assertEqual(self.ask()['state'], 'failed')
        self.assert_free()

    def test_client_and_server_use_the_same_limit(self):
        for size in (1, 5000, 230*10**6, 4*1024**3):
            self.assertEqual(cloud_operation.transfer_seconds(size), cloud_operations.transfer_seconds(size))
        self.assertEqual(cloud_operations.transfer_seconds(65536), 121)
        self.assertEqual(cloud_operations.transfer_seconds(4*1024**3), cloud_operations.TRANSFER_MAX_SECONDS)

    def test_a_model_file_in_single_bytes_also_ends(self):
        clock = iter(range(0, 10**9, 50))

        class Drops:
            def read1(self, size):
                return b'x'
            read = read1
        with patch.object(cloud_full_track.time, 'monotonic', side_effect=lambda: next(clock)), \
                self.assertRaisesRegex(ValueError, 'tidsgräns'):
            cloud_full_track.receive(self.handler(Drops(), size=10**6), self.folder/'model.partial', 10**7)


class Answers:
    def __init__(self, clock, *, old=False, upload=None, received=None):
        self.clock, self.old, self.on_upload, self.received = clock, old, upload, received
        self.sent, self.stop_at, self.uploads = [], None, 0
        self.state = 'reserved'

    def __call__(self, base, path, data=None, headers=None, *, timeout=None, accept='ok'):
        action = path.rsplit('/', 1)[-1]
        self.sent.append(action)
        if len(self.sent) > 5000:
            raise AssertionError('Klienten väntar utan slut.')
        if action == 'upload':
            self.uploads += 1
            self.state = 'receiving'
            if self.on_upload:
                return self.on_upload(data)
            raise cloud_operation.CloudRequestError('Svaret försvann.')
        if action == 'cancel':
            self.state = 'cancelled'
        answer = {'status': 'ok', 'operation': json.loads(data)['operation'], 'generation': 'g',
                  'state': self.state, 'phase': None, 'reason': None, 'error': None, 'unusable': False, 'stalled_seconds': 0.}
        return answer if self.old else {**answer, 'received_bytes': self.received() if self.received else 0}


class ClientLimits(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.audio = self.root/'track.wav'
        self.audio.write_bytes(bytes(200000))
        self.clock = Hour()
        self.enterContext(patch.object(cloud_operation, '_clock', self.clock))
        self.enterContext(patch.object(cloud_operation, '_sleep', self.sleep))

    def sleep(self, seconds):
        self.clock.now += seconds

    def run_with(self, server, **watch):
        with cloud_operation.watch(**watch):
            return cloud_operation.run(server, 'base', 'runtime', self.audio, size=200000, digest='0'*64, options={}, role='full')

    def failed(self, server):
        started = self.clock.now
        with self.assertRaises(cloud_operation.CloudRequestError) as caught:
            self.run_with(server)
        return caught.exception, self.clock.now-started

    def test_an_old_server_stuck_in_receiving_is_given_up_after_60_seconds(self):
        server = Answers(self.clock, old=True)
        error, waited = self.failed(server)
        self.assertEqual((error.kind, server.uploads), ('upload_stalled', 1))
        self.assertTrue(60 <= waited <= 62, waited)
        self.assertIn('cancel', server.sent)

    def test_a_new_server_without_new_bytes_is_given_up_after_60_seconds(self):
        server = Answers(self.clock)
        error, waited = self.failed(server)
        self.assertEqual((error.kind, server.uploads), ('upload_stalled', 1))
        self.assertTrue(60 <= waited <= 62, waited)

    def test_bytes_that_trickle_in_never_pass_the_total_limit(self):
        server = Answers(self.clock, received=lambda: int(self.clock.now))
        error, waited = self.failed(server)
        self.assertEqual((error.kind, server.uploads), ('upload_timeout', 1))
        limit = cloud_operation.transfer_seconds(200000)
        self.assertTrue(limit <= waited <= limit+5, waited)

    def test_a_transfer_in_progress_ends_at_the_total_limit(self):
        def slow(body):
            while body.read(65536):
                self.clock.now += 20
        error, waited = self.failed(Answers(self.clock, upload=slow))
        self.assertEqual(error.kind, 'upload_timeout')
        self.assertLess(waited, cloud_operation.transfer_seconds(200000)+60)

    def test_a_stop_is_seen_while_the_transfer_is_blocked(self):
        blocked, leave = threading.Event(), threading.Event()
        self.addCleanup(leave.set)

        def stuck(body):
            body.read(65536)
            blocked.set()
            leave.wait(20)
            raise cloud_operation.CloudRequestError('bruten')

        class Stopped(RuntimeError):
            pass

        def check():
            self.clock.now += 1
            if blocked.is_set():
                raise Stopped('användaren')
        server, started = Answers(self.clock, upload=stuck), time.monotonic()
        with self.assertRaisesRegex(Stopped, 'användaren'):
            self.run_with(server, check=check)
        self.assertLess(time.monotonic()-started, 5)
        self.assertEqual((server.sent[-1], server.uploads), ('cancel', 1))

    def test_the_check_runs_in_the_callers_own_thread(self):
        threads = set()

        def whole(body):
            while body.read(65536):
                pass
            raise cloud_operation.CloudRequestError('slut')

        def check():
            self.clock.now += 1
            threads.add(threading.get_ident())
        with self.assertRaises(cloud_operation.CloudRequestError):
            self.run_with(Answers(self.clock, upload=whole), check=check)
        self.assertEqual(threads, {threading.get_ident()})


class EndToEnd(unittest.TestCase):
    for _name in ('setUp', 'new_generation', 'operations', 'segment', 'transcribe', 'audio', 'read', 'binding', 'post',
                  'upload', 'until', 'assert_clean', 'paced'):
        locals()[_name] = earlier.OperationTests.__dict__[_name]
    setUpClass = earlier.OperationTests.__dict__['setUpClass']

    def test_a_full_disk_gives_one_transfer_a_clear_error_and_a_free_server(self):
        real, sent = cloud_runtime.request, []

        def counted(base, path, *args, **kwargs):
            sent.append(path.rsplit('/', 1)[-1])
            return real(base, path, *args, **kwargs)
        with patch.object(cloud_operations.tempfile, 'mkstemp', side_effect=OSError(errno.ENOSPC, 'full')), \
                patch.object(cloud_runtime, 'request', counted), self.assertRaises(cloud_runtime.CloudRequestError) as caught:
            self.read()
        self.assertEqual((caught.exception.kind, caught.exception.unusable, sent.count('upload')), ('storage', False, 1))
        self.assertEqual(len(self.read()['segments']), 1)
        self.assert_clean()

    def test_a_stop_over_tls_wakes_the_reader_and_frees_the_server(self):
        audio = self.audio()
        self.post('register', {'operation': KEY, 'binding': self.binding(audio)})
        context = earlier.worker.pinned_tls_context(self.cert)
        with context.wrap_socket(socket.create_connection(('127.0.0.1', self.server.server_port))) as raw:
            raw.sendall((f'POST /{earlier.TOKEN}/full/operations/upload HTTP/1.1\r\nHost: x\r\nX-SubSynq-Operation: {KEY}\r\n'
                         f'X-SubSynq-Runtime: {self.runtime["sha256"]}\r\nX-SubSynq-Generation: {self.operations.generation}\r\n'
                         f'Content-Length: {audio.stat().st_size}\r\n\r\n').encode()+audio.read_bytes()[:20000])
            self.until(lambda: self.post('status', {'operation': KEY})['received_bytes'] == 20000)
            started = time.monotonic()
            self.post('cancel', {'operation': KEY})
            self.until(lambda: self.post('status', {'operation': KEY})['state'] == 'cancelled')
            self.assertLess(time.monotonic()-started, 4)
        self.assertEqual(len(self.read(self.audio(2, 'next.wav'))['segments']), 1)
        self.assert_clean()

    def test_an_older_client_that_only_knows_the_old_fields_gets_a_final_state(self):
        audio = self.audio()
        self.post('register', {'operation': KEY, 'binding': self.binding(audio)})
        with patch.object(cloud_operations.tempfile, 'mkstemp', side_effect=OSError(errno.ENOSPC, 'full')), \
                self.assertRaises(cloud_runtime.CloudRequestError):
            self.upload(KEY, audio)
        asked = 0
        while (state := self.post('status', {'operation': KEY})['state']) == 'receiving' and asked < 20:
            asked += 1
        self.assertEqual(state, 'failed')


if __name__ == '__main__':
    unittest.main()
