"""0.8.585: the identity of the engine behind a translation. Real gateway over pinned TLS, simulated engine and card."""
import ast
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import ssl
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = ['/app', '/ai', str(ROOT/'app'), str(ROOT/'ai'), str(ROOT.parent/'ai')]
import cloud_cpu_service as gateway
import cloud_full_track
import cloud_runtime
from cloud_runtime_gateway import install_runtime_gateway
import gpu_policy
import translation_identity as identity
from translation_identity import ProfileMismatch, profile

TOKEN = 'T'*24
HOME, REAL, OTHER, OPTIONAL = 'gemma3:12b', 'gemma3:27b', 'gemma4:26b', 'extra:4b'
A, B = 'a'*64, 'b'*64
CARD = {'gpu': 'NVIDIA GeForce RTX 3090', 'vram_mib': 24576, 'driver': '580.95.05', 'cuda': '13.0'}


def certificate(folder):
    cert, key = folder/'cert.pem', folder/'key.pem'
    subprocess.run(['openssl', 'req', '-x509', '-newkey', 'ec', '-pkeyopt', 'ec_paramgen_curve:prime256v1', '-nodes',
                    '-keyout', str(key), '-out', str(cert), '-days', '2', '-config', '/dev/null', '-subj', '/CN=test'],
                   capture_output=True, check=True, timeout=30)
    return cert.read_text(), key.read_text()


def pin(cert):
    context = ssl.create_default_context(cadata=cert)
    context.check_hostname = False
    context.verify_flags &= ~ssl.VERIFY_X509_STRICT
    urllib.request.install_opener(urllib.request.build_opener(
        urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context)))


def row(name, digest=A, size=100, vram=100, **extra):
    return dict(name=name, model=name, digest=digest, size=size, size_vram=vram, **extra)


class Engine:
    """Answers like Ollama. `posts` proves which text or load requests arrived."""
    def __init__(self, case):
        self.version, self.tags, self.ps = {'version': '0.40.16'}, [row(REAL)], []
        self.gets, self.posts = [], []
        engine = self

        class Handler(BaseHTTPRequestHandler):
            def answer(self, data):
                body = data if isinstance(data, bytes) else json.dumps(data).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                engine.gets.append(self.path)
                self.answer({'/api/version': engine.version, '/api/tags': engine.listing(engine.tags),
                             '/api/ps': engine.listing(engine.ps)}[self.path])

            def do_POST(self):
                asked = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                engine.posts.append(asked)
                if asked.get('keep_alive') != 0:
                    engine.ps = [dict(item) for item in engine.tags if item['name'] == asked['model']]
                self.answer({'model': asked['model'], 'done': True, 'done_reason': 'load'})

            def log_message(self, *_):
                pass
        self.port = serve(case, ThreadingHTTPServer(('127.0.0.1', 0), Handler))

    @staticmethod
    def listing(value):
        return {'models': value} if isinstance(value, list) else value


def serve(case, server):
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def stop():
        server.shutdown()
        server.server_close()
        thread.join(5)
    case.addCleanup(stop)
    return server.server_port


class LocalTests(unittest.TestCase):
    device = 'cpu'

    def setUp(self):
        urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
        self.addCleanup(urllib.request.install_opener, None)
        self.engine = Engine(self)
        self.url = f'http://127.0.0.1:{self.engine.port}/api/generate'
        for item in (patch.object(identity, 'processor', return_value='Test CPU'),
                     patch.object(cloud_full_track, 'gpu_profile', side_effect=lambda: dict(CARD))):
            item.start()
            self.addCleanup(item.stop)

    def ask(self, device='cpu', name=REAL, **options):
        return profile(self.url, name, device, **options)

    def test_stable_complete_and_read_only(self):
        first = self.ask()
        self.assertEqual(first, {'schema': identity.SCHEMA, 'model': REAL, 'digest': A, 'engine': 'ollama',
                                 'engine_version': '0.40.16', 'device': {'class': 'cpu', 'cpu': 'Test CPU'}})
        self.engine.ps = [row(REAL, vram=0)]
        self.assertEqual(json.dumps(first), json.dumps(self.ask(loaded=True)))
        self.assertEqual(self.engine.posts, [])
        self.assertEqual(self.ask(identity.LOCAL_GPU)['device'], {'class': identity.LOCAL_GPU, **CARD})

    def test_digest_formats_and_implicit_latest(self):
        self.engine.tags = [row('kort:latest', 'sha256:'+A.upper())]
        self.assertEqual(self.ask(name='kort')['digest'], A)
        for bad in (None, '', 'a'*12, 'sha512:'+A, A+'0', 7):
            self.engine.tags = [row(REAL, bad)]
            self.assertIsNone(self.ask(), bad)

    def test_same_name_with_other_weights_or_engine_is_another_profile(self):
        first = self.ask()
        self.engine.tags = [row(REAL, B)]
        self.assertNotEqual(self.ask(), first)
        self.engine.tags, self.engine.version = [row(REAL)], {'version': '0.40.17'}
        self.assertNotEqual(self.ask(), first)

    def test_incomplete_or_duplicate_answers_are_unknown(self):
        for tags in ([], [row(OTHER)], [row(REAL), row(REAL)], [row(REAL), 'x'], [{'digest': A}], {}, {'models': None},
                     b'<html>', [dict(row(REAL), model=OTHER)]):
            self.engine.tags = tags
            self.assertIsNone(self.ask(), tags)
        self.engine.tags = [row(REAL)]
        for version in ({}, [], {'version': ''}, {'version': '0.0.0'}, {'version': None}, b'x'):
            self.engine.version = version
            self.assertIsNone(self.ask(), version)

    def test_unknown_hardware_device_or_unreachable_engine(self):
        for device in (None, '', 'cloud-cpu-vast', 'amd'):
            self.assertIsNone(self.ask(device))
        with patch.object(identity, 'processor', return_value=None):
            self.assertIsNone(self.ask())
        with patch.object(cloud_full_track, 'gpu_profile', return_value=None):
            self.assertIsNone(self.ask(identity.LOCAL_GPU))
        self.assertIsNone(profile('http://127.0.0.1:1/api/generate', REAL, 'cpu', loaded=True, timeout=1))
        self.assertIsNone(profile('http://127.0.0.1:1/other', REAL, 'cpu'))

    def test_loaded_copy_must_be_the_planned_one_in_the_right_place(self):
        gpu = identity.LOCAL_GPU
        for device, ps in (('cpu', []), ('cpu', [row(OTHER, vram=0)]), ('cpu', [row(REAL, B, vram=0)]),
                           ('cpu', [row(REAL)]), ('cpu', [row(REAL, vram=0)]*2), (gpu, [row(REAL, vram=0)]), (gpu, [row(REAL, B)])):
            self.engine.ps = ps
            with self.subTest(device=device, ps=ps), self.assertRaises(ProfileMismatch):
                self.ask(device, loaded=True)
            self.assertIsNotNone(self.ask(device))
        # A shared local card is an ordinary run with a varying split: no reuse, no stop.
        self.engine.ps = [row(REAL, vram=60)]
        self.assertIsNone(self.ask(gpu, loaded=True))
        for ps in ({}, b'x', [row(REAL, None, vram=0)], [row(REAL, size=None, vram=0)]):
            self.engine.ps = ps
            self.assertIsNone(self.ask(loaded=True), ps)

    def test_contradiction_is_reported_even_when_other_facts_are_missing(self):
        self.engine.version, self.engine.ps = {}, [row(REAL, B, vram=0)]
        with self.assertRaises(ProfileMismatch):
            self.ask(loaded=True)

    def test_device_and_connection_must_belong_together(self):
        for url, device in ((self.url, 'cloud-vast'), ('https://127.0.0.1:1/t/ollama/api/generate', 'cpu')):
            with self.assertRaises(ProfileMismatch):
                profile(url, REAL, device)
        self.assertEqual(self.engine.gets, [])


class CloudTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            cls.cert, cls.key = certificate(Path(folder))
            cls.wrong, _ = certificate(Path(folder))

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.engine = Engine(self)
        self.card, self.parallel = dict(CARD), 2
        self.runtime = cloud_runtime.package()

        class Handler(gateway.Handler):
            pass
        for item in (patch.object(gateway, 'TOKEN', TOKEN), patch.object(gateway, 'OLLAMA_PORT', self.engine.port),
                     patch.object(gateway, 'MODEL_ALIASES', {HOME: REAL}), patch.object(gateway, 'REQUIRED_MODELS', [REAL, OTHER]),
                     patch.object(gateway, 'DEVICE', 'cuda'),
                     patch.dict(os.environ, SUBSYNQ_CLOUD_RUNTIME_SHA256=self.runtime['sha256']),
                     patch.object(cloud_full_track, 'gpu_profile', side_effect=lambda: self.card),
                     patch.object(cloud_full_track, 'text_parallel', side_effect=lambda: self.parallel)):
            item.start()
            self.addCleanup(item.stop)
        self.namespace = dict(vars(gateway), Handler=Handler)
        install_runtime_gateway(self.namespace, root=self.root)
        self.addCleanup(lambda: self.namespace['full_operations'].shutdown() if 'full_operations' in self.namespace else None)
        pem = self.root/'server.pem'
        pem.write_text(self.cert+self.key)
        with patch.object(gateway, 'Handler', Handler):
            server = gateway.build_server(('127.0.0.1', 0), str(pem), str(pem))
        server.handle_error = lambda *_: None       # the refused certificate below is expected
        self.base = f'https://127.0.0.1:{serve(self, server)}/{TOKEN}'
        self.url = self.base+'/ollama/api/generate'
        pin(self.cert)
        self.addCleanup(urllib.request.install_opener, None)
        cloud_runtime.install(self.base)

    def ask(self, device='cloud-vast', name=REAL, **options):
        return profile(self.url, name, device, **options)

    def test_providers_share_one_profile_and_nothing_private_is_included(self):
        first = self.ask()
        self.assertEqual(first, self.ask('cloud-runpod'))
        self.assertEqual((first['digest'], first['engine_version']), (A, '0.40.16'))
        self.assertEqual(first['device'], {'class': 'cloud-gpu', **CARD, 'parallel': 2, 'runtime': self.runtime['sha256']})
        for private in (TOKEN, '127.0.0.1', 'vast', 'runpod', HOME):
            self.assertNotIn(private, json.dumps(first))
        self.assertEqual(self.engine.posts, [])

    def test_gate_and_profile_agree_after_the_real_preload(self):
        with self.assertRaises(ProfileMismatch):
            self.ask(loaded=True)       # nothing is loaded yet
        gpu_policy.require_cloud_gpu(self.url, {'model': HOME, 'prompt': 'hemlig'}, REAL)
        self.assertEqual([post['model'] for post in self.engine.posts], [REAL])
        self.assertNotIn('hemlig', json.dumps(self.engine.posts))
        self.assertEqual(self.ask(loaded=True), self.ask())

    def test_alias_is_never_accepted_as_the_real_model(self):
        self.engine.tags.append(row(HOME, B))
        with self.assertRaises(ProfileMismatch):
            self.ask(name=HOME)
        self.assertEqual(self.engine.gets, [])

    def test_model_outside_the_plan_reveals_nothing(self):
        self.engine.tags.append(row(OPTIONAL, B))
        self.assertIsNone(self.ask(name=OPTIONAL))
        self.assertEqual(self.engine.gets, [])
        answer = cloud_runtime.text_identity(self.base, REAL)
        self.assertNotIn(OPTIONAL, json.dumps(answer))
        for body in (b'{}', b'[]', json.dumps({'model': REAL, 'url': 'http://x'}).encode(), b'{"model":7}', b'x'*2000):
            with self.assertRaises(cloud_runtime.CloudRequestError):
                cloud_runtime.request(self.base, '/full/text-identity', body)

    def test_loaded_model_must_match_and_be_fully_on_the_gpu(self):
        for ps in ([], [row(OTHER)], [row(REAL, B)], [row(REAL, vram=99)], [row(REAL, size=None)], [row(REAL)]*2):
            self.engine.ps = ps
            with self.subTest(ps=ps), self.assertRaises(ProfileMismatch):
                self.ask(loaded=True)
        self.engine.ps = b'broken'
        self.assertIsNone(self.ask(loaded=True))

    def test_every_hardware_and_engine_fact_separates_profiles(self):
        first = self.ask()
        for key, value in (('gpu', 'NVIDIA GeForce RTX 4090'), ('vram_mib', 24564), ('driver', '580.1'), ('cuda', '12.8')):
            self.card = dict(CARD, **{key: value})
            self.assertNotEqual(self.ask(), first)
        self.card, self.parallel = dict(CARD), 1
        self.assertNotEqual(self.ask(), first)
        for card, parallel in ((None, 2), (dict(CARD, driver=''), 2), (dict(CARD), None)):
            self.card, self.parallel = card, parallel
            self.assertIsNone(self.ask())

    def test_wrong_runtime_certificate_or_lost_server(self):
        with patch.object(cloud_runtime, 'package', return_value={'sha256': 'f'*64}), self.assertRaises(ProfileMismatch):
            self.ask()
        pin(self.wrong)
        with self.assertRaises(ProfileMismatch):
            self.ask()
        pin(self.cert)
        (self.root/'subsynq-runtime.sha256').unlink()
        self.assertIsNone(self.ask())
        self.assertIsNone(profile('https://127.0.0.1:1/t/ollama/api/generate', REAL, 'cloud-vast', timeout=1))


class MachineTests(unittest.TestCase):
    def smi(self, query, banner='| NVIDIA-SMI 580.95.05    Driver Version: 580.95.05    CUDA Version: 13.0 |'):
        def run(command, **_):
            return subprocess.CompletedProcess(command, 0, query if len(command) > 1 else banner, '')
        with patch.object(subprocess, 'run', side_effect=run):
            return cloud_full_track.gpu_profile()

    def test_card_is_complete_and_single(self):
        line = 'NVIDIA GeForce RTX 3090, 24576, 580.95.05\n'
        self.assertEqual(self.smi(line), CARD)
        self.assertEqual(self.smi(line, 'CUDA UMD Version: 13.0'), CARD)
        for query, banner in ((line*2, 'CUDA Version: 13.0'), (line, 'CUDA Version: N/A'), ('', 'CUDA Version: 13.0'),
                              ('GPU, [N/A], 580.1\n', 'CUDA Version: 13.0')):
            self.assertIsNone(self.smi(query, banner))
        with patch.object(subprocess, 'run', side_effect=FileNotFoundError):
            self.assertIsNone(cloud_full_track.gpu_profile())

    def test_parallelism_comes_from_the_one_running_engine(self):
        with tempfile.TemporaryDirectory() as folder:
            def process(pid, command, environment):
                path = Path(folder, pid)
                path.mkdir()
                (path/'cmdline').write_bytes(command)
                (path/'environ').write_bytes(environment)
            self.assertIsNone(cloud_full_track.text_parallel(folder))
            process('1', b'bash\0', b'OLLAMA_NUM_PARALLEL=9\0')
            process('2', b'/usr/local/bin/ollama\0serve\0', b'SECRET=x\0OLLAMA_NUM_PARALLEL=2\0')
            process('3', b'/usr/local/bin/ollama\0runner\0', b'OLLAMA_NUM_PARALLEL=2\0')
            self.assertEqual(cloud_full_track.text_parallel(folder), 2)
            process('4', b'ollama\0serve\0', b'')
            self.assertIsNone(cloud_full_track.text_parallel(folder))

    def test_processor_needs_one_clear_model(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'cpuinfo')
            for text, expected in (('model name\t: X\n'*2, 'X'), ('model name: X\nmodel name: Y\n', None), ('', None)):
                path.write_text(text)
                self.assertEqual(identity.processor(path), expected)
            self.assertIsNone(identity.processor(Path(folder, 'missing')))

    def test_device_name_and_package_limits(self):
        source = ast.parse(cloud_runtime.source_file('native_whisper.py'))
        self.assertIn(identity.LOCAL_GPU, [node.value.value for node in source.body if isinstance(node, ast.Assign)
                                           and node.targets[0].id == 'DEVICE_ID'])
        runtime = cloud_runtime.package()
        self.assertLess(len(runtime['payload']), 256*1024)
        self.assertEqual(hashlib.sha256(runtime['payload']).hexdigest(), runtime['sha256'])
        self.assertIn('/full/text-identity', json.loads(runtime['payload'])['cloud_full_track.py'])


if __name__ == '__main__':
    unittest.main()
