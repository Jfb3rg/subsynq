"""0.8.586: one absolute limit for the whole engine profile, and no question that is not needed. Simulated engine and card."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = ['/app', '/ai', str(ROOT/'app'), str(ROOT/'ai'), str(ROOT.parent/'ai'), str(Path(__file__).resolve().parent)]
import cloud_full_track
import translation_identity as identity
from translation_identity import LOCAL_GPU, ProfileMismatch, profile
from test_585_identity import B, CARD, Engine, REAL, row


class Card(unittest.TestCase):
    """A real child process answers as nvidia-smi, after `pause` seconds, and notes every start."""
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.enterContext(patch.dict(os.environ, PATH=f'{folder.name}:{os.environ["PATH"]}'))
        self.pause(0)

    def pause(self, seconds):
        script = self.folder/'nvidia-smi'
        script.write_text(f'''#!/bin/sh
echo "$1" >> '{self.folder}/starts'
[ {seconds} = 0 ] || sleep {seconds}
case "$1" in --query*) echo 'NVIDIA GeForce RTX 3090, 24576, 580.95.05';; *) echo 'CUDA Version: 13.0';; esac
''')
        script.chmod(0o755)
        (self.folder/'starts').write_text('')

    def starts(self):
        return len((self.folder/'starts').read_text().splitlines())

    def timed(self, call):
        start = time.monotonic()
        result = call()
        return result, time.monotonic()-start


class LocalTests(Card):
    def setUp(self):
        super().setUp()
        urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
        self.addCleanup(urllib.request.install_opener, None)
        self.enterContext(patch.object(identity, 'processor', return_value='Test CPU'))
        self.engine = Engine(self)
        self.url = f'http://127.0.0.1:{self.engine.port}/api/generate'

    def ask(self, device=LOCAL_GPU, **options):
        return profile(self.url, REAL, device, **options)

    def test_slow_card_is_stopped_at_the_callers_limit_and_recovers(self):
        self.pause(5)
        result, took = self.timed(lambda: self.ask(timeout=.4))
        self.assertIsNone(result)
        self.assertLess(took, 2)
        self.assertEqual(self.starts(), 1)      # no time was left for the second command
        self.pause(0)
        self.assertEqual(self.ask()['device'], {'class': LOCAL_GPU, **CARD})

    def test_the_two_commands_share_the_limit(self):
        self.pause(.6)
        result, took = self.timed(lambda: self.ask(timeout=1))
        self.assertIsNone(result)
        self.assertLess(took, 1.5)
        self.assertEqual(self.starts(), 2)

    def test_a_late_last_step_is_never_used(self):
        def slow(value):
            time.sleep(.3)
            return value
        with patch.object(cloud_full_track, 'gpu_profile', side_effect=lambda: slow(dict(CARD))):
            self.assertIsNone(self.ask(timeout=.2))
        with patch.object(identity, 'processor', side_effect=lambda: slow('Test CPU')):
            self.assertIsNone(self.ask('cpu', timeout=.2))
            self.assertIsNotNone(self.ask('cpu'))

    def test_no_time_means_no_questions(self):
        for device in ('cpu', LOCAL_GPU):
            self.assertIsNone(self.ask(device, timeout=0))
        self.assertEqual((self.engine.gets, self.starts()), ([], 0))

    def test_only_needed_questions_are_asked(self):
        # Count logical calls independently of connection failures. The deadline
        # and contradiction tests above and below use the real loopback service.
        def answer(url, **kwargs):
            path = url.rsplit('/', 1)[-1]
            self.engine.gets.append(path)
            body = self.engine.version if path == 'version' else {'models': [row(REAL)]}
            return io.BytesIO(json.dumps(body).encode())
        with patch.object(identity, 'open_request', side_effect=answer):
            installed = self.ask()
            self.assertIsNotNone(installed)
            self.assertEqual(self.engine.gets, ['version', 'tags'])
            self.engine.gets.clear()
            self.assertEqual(self.ask(loaded=True), installed)
            self.assertEqual(self.engine.gets, ['version', 'tags', 'ps'])

    def test_connection_reset_cannot_validate_a_profile(self):
        for loaded in (False, True):
            with patch.object(identity, 'open_request', side_effect=ConnectionResetError()):
                self.assertIsNone(self.ask(loaded=loaded))
        self.assertEqual(self.starts(), 0)

    def test_the_card_is_not_asked_when_the_engine_already_decided(self):
        self.engine.tags = []
        self.assertIsNone(self.ask())
        self.engine.tags, self.engine.version = [row(REAL)], {}
        self.assertIsNone(self.ask())
        self.engine.version = {'version': '0.40.16'}
        for ps in ([], [row(REAL, B)], [row(REAL, vram=0)]):
            self.engine.ps = ps
            with self.assertRaises(ProfileMismatch):
                self.ask(loaded=True)
        self.engine.ps = [row(REAL, vram=60)]
        self.assertIsNone(self.ask(loaded=True))
        self.assertEqual(self.starts(), 0)

    def test_a_proven_contradiction_is_reported_even_when_time_is_up(self):
        self.engine.ps = [row(REAL, B)]
        real = identity.check_loaded

        def late(*arguments):
            time.sleep(.6)
            return real(*arguments)
        with patch.object(identity, 'check_loaded', side_effect=late), self.assertRaises(ProfileMismatch):
            self.ask(loaded=True, timeout=.5)

    def test_an_interrupted_check_leaves_no_limit_behind(self):
        class Stopped(BaseException):
            pass
        with patch.object(subprocess, 'run', side_effect=Stopped), self.assertRaises(Stopped):
            self.ask(timeout=1)
        self.assertIsNone(cloud_full_track.GPU_DEADLINE.get())
        self.assertEqual(cloud_full_track.gpu_profile(), CARD)

    def test_a_check_without_a_caller_limit_keeps_its_own(self):
        done = Mock(side_effect=lambda command, **_: subprocess.CompletedProcess(
            command, 0, 'NVIDIA GeForce RTX 3090, 24576, 580.95.05' if len(command) > 1 else 'CUDA Version: 13.0', ''))
        with patch.object(subprocess, 'run', done):
            self.assertEqual(cloud_full_track.gpu_profile(), CARD)
            self.assertEqual([call.kwargs['timeout'] for call in done.call_args_list], [10, 10])


class ServerTests(Card):
    """The rented server's side of the same question."""
    def ask(self, engine):
        handler = SimpleNamespace(read_body=lambda _: json.dumps({'model': REAL}).encode(), respond=Mock())
        cloud_full_track.text_identity(handler, dict(DEVICE='cuda', MODEL_ALIASES={}, REQUIRED_MODELS=[REAL], OLLAMA_PORT=1,
                                                     local_json=engine))
        handler.respond.assert_called_once()
        status, reply = handler.respond.call_args.args
        self.assertEqual(status, 200)
        return reply

    @staticmethod
    def engine(port, path, timeout):
        return {'version': '0.40.16'} if path == '/api/version' else {'models': [row(REAL)]}

    def test_all_steps_share_one_limit(self):
        limits = []

        def slow(port, path, timeout):
            limits.append(timeout)
            time.sleep(.2)
            return self.engine(port, path, timeout)
        with patch.object(cloud_full_track, 'TEXT_IDENTITY_SECONDS', .5):
            reply, took = self.timed(lambda: self.ask(slow))
        self.assertLess(took, 1.5)
        self.assertEqual(limits, sorted(limits, reverse=True))
        self.assertLessEqual(limits[0], .5)
        self.assertEqual(reply['engine_version'], '0.40.16')
        self.assertIsNone(reply['resident'])    # late, therefore unknown
        self.assertIsNone(reply['gpu'])
        self.assertEqual(self.starts(), 0)

    def test_slow_card_is_unknown_and_recovers(self):
        self.pause(5)
        with patch.object(cloud_full_track, 'TEXT_IDENTITY_SECONDS', .4):
            reply, took = self.timed(lambda: self.ask(self.engine))
        self.assertLess(took, 2)
        self.assertIsNone(reply['gpu'])
        self.assertEqual(len(reply['installed']), 1)
        self.pause(0)
        reply = self.ask(self.engine)
        self.assertEqual((reply['gpu'], len(reply['resident'])), (CARD, 1))


if __name__ == '__main__':
    unittest.main()
