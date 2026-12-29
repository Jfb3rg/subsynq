"""0.8.587: GET /pressure on a rented server. The code really shipped by both boot scripts, over pinned TLS, simulated machine."""
import base64
import contextlib
import io
import json
import os
from pathlib import Path
import ssl
import sys
import tarfile
import tempfile
import threading
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = ['/app', '/ai', str(ROOT/'app'), str(ROOT/'ai'), str(ROOT.parent/'ai')]
import cloud_cpu_service as gateway
import cloud_gpu
import cloud_runtime
from test_585_identity import certificate

TOKEN = 'T'*24
MIB = 1024**2
GROUP = '/sys/fs/cgroup/memory.'
MACHINE = {'/proc/meminfo': 'MemTotal:       65536 kB\nMemFree:  1 kB\nMemAvailable:   2048 kB\nHugePages_Total:       0\n',
           GROUP+'current': '7000\n', GROUP+'max': '9000\n',
           GROUP+'stat': 'anon 5000\nfile 0\ninactive_anon 77\ninactive_file 88\n',
           GROUP+'events': 'low 1\nhigh 2\nmax 3\noom 4\noom_kill 0\noom_group_kill 9\n',
           GROUP+'pressure': 'some avg10=0.00 avg60=1.50 avg300=0.00 total=123456\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=99\n'}
MEMORY = {'available': 2048*1024, 'total': 65536*1024, 'current': 7000, 'limit': 9000, 'anon': 5000, 'file': 0,
          'high': 2, 'max': 3, 'oom': 4, 'oom_kill': 0, 'psi': 123456}
VRAM = {'vram_free': 300*MIB, 'vram_total': 1000*MIB}


def reader(files):
    def read(path, *args, **kwargs):
        if str(path).startswith(('/proc/', '/sys/')):
            if path not in files:
                raise FileNotFoundError(path)
            return io.StringIO(files[path])
        return open(path, *args, **kwargs)
    return read


def shipped(device, specialist, cert, key):
    """The files the boot script unpacks on the server."""
    sources = [cloud_runtime.source_file(name) for name in
               ('cloud_cpu_service.py', 'qwen_asr_service.py', 'constraints-qwen.txt', 'constraints-worker.txt')]
    script = cloud_gpu.build_chain_onstart_script(
        TOKEN, ['translategemma:12b', 'gemma4:26b'], device=device, tls_cert=cert, tls_key=key, gateway_source=sources[0],
        qwen_source=sources[1], qwen_constraints=sources[2], whisper_constraints=sources[3], specialist_runtime=specialist)
    encoded = script.split("<<'SUBSYNQ_BUNDLE_EOF'\n", 1)[1].split('SUBSYNQ_BUNDLE_EOF', 1)[0]
    with tarfile.open(fileobj=io.BytesIO(base64.b85decode(encoded.strip())), mode='r:xz') as bundle:
        return script, {item.name: bundle.extractfile(item).read().decode() for item in bundle}


class Report(unittest.TestCase):
    def report(self, files=MACHINE, card=None):
        with patch.object(gateway, 'open', reader(files), create=True), patch.object(gateway, 'card', card):
            return gateway.pressure_report()

    def sample(self, age=0, text='700, 1000, 300\n'):
        return gateway.time.monotonic()-age, text

    def test_the_complete_contract_is_whole_numbers(self):
        report = self.report(card=self.sample())
        self.assertLess(report.pop('age_ms'), 1000)
        self.assertLess(report.pop('group_age_ms'), 1000)
        self.assertIsInstance(report.pop('gpu_seq'), int)
        self.assertEqual(report, {'version': 1, **MEMORY, **VRAM})
        self.assertTrue(all(type(value) is int for value in report.values()))
        self.assertLess(len(json.dumps({key: 2**64 for key in (*report, 'age_ms')})), 4096)

    def test_missing_unlimited_and_broken_values_are_left_out_but_zero_is_kept(self):
        files = {**MACHINE, GROUP+'max': 'max\n', GROUP+'events': 'high x\nmax -3\noom 0\n', '/proc/meminfo': 'MemTotal: 4 kB\n'}
        del files[GROUP+'pressure']
        report = self.report(files)
        del report['age_ms']
        self.assertEqual(report, {'version': 1, 'total': 4096, 'current': 7000, 'anon': 5000, 'file': 0, 'oom': 0})
        self.assertEqual(set(self.report({})), {'version', 'age_ms'})

    def test_the_machines_root_group_is_not_reported_as_the_rentals(self):
        files = {name: text for name, text in MACHINE.items() if name != GROUP+'current'}
        report = self.report(files)
        self.assertEqual(set(report), {'version', 'age_ms', 'available', 'total'})

    def test_vram_needs_one_card_and_a_fresh_sample(self):
        aged = self.report(card=self.sample(age=2))
        self.assertTrue(2000 <= aged['age_ms'] < 3000)
        self.assertEqual({key: aged[key] for key in VRAM}, VRAM)
        for card in (self.sample(age=3.1), self.sample(text='700, 1000, 300\n5, 1000, 995\n'),
                     self.sample(text='700, 1000\n'), self.sample(text='700, 1000, [N/A]\n'), None):
            report = self.report(card=card)
            self.assertFalse(set(VRAM) & set(report), card)
            self.assertLess(report['age_ms'], 1000)

    def test_the_report_reuses_the_monitors_command(self):
        commands = []

        def run(command, **kwargs):
            commands.append(command[1])
            return SimpleNamespace(stdout='700, 1000, 300\n' if 'memory.used' in command[1] else '')

        with patch.object(gateway.subprocess, 'run', side_effect=run), patch.object(gateway, 'card', None):
            self.assertEqual(gateway.vram_sample(), (700, 1000, []))
            self.assertEqual(len(commands), 2)
            with patch.object(gateway, 'open', reader(MACHINE), create=True):
                self.assertEqual(gateway.pressure_report()['vram_free'], 300*MIB)
            self.assertEqual(len(commands), 2)

    def test_health_keeps_its_smallest_limit(self):
        for files, expected in ((MACHINE, 9000), ({'/proc/meminfo': MACHINE['/proc/meminfo'], GROUP+'max': 'max\n'}, 65536*1024),
                                ({'/sys/fs/cgroup/memory/memory.limit_in_bytes': '500\n'}, 500),
                                ({GROUP+'max': str(1 << 60)}, None), ({}, None)):
            with patch.object(gateway, 'open', reader(files), create=True):
                self.assertEqual(gateway.available_memory_bytes(), expected)


class Rented(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.pem = certificate(Path(folder.name))

    @contextlib.contextmanager
    def server(self, device, specialist):
        script, files = shipped(device, specialist, *self.pem)
        self.assertLessEqual(len(script), cloud_gpu.MAX_ONSTART_CHARS-150)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, text in files.items():
                (root/name).write_text(text, encoding='utf-8')
            service = ModuleType('rented_gateway')
            service.open = reader(MACHINE)
            source = files['cloud_cpu_service.py'].replace("Path('/root')", f'Path({folder!r})')
            settings = {'SUBSYNQ_CLOUD_TOKEN': TOKEN, 'SUBSYNQ_CLOUD_DEVICE': device,
                        'SUBSYNQ_CLOUD_RUNTIME_SHA256': cloud_runtime.package()['sha256']}
            with patch.dict(os.environ, settings), patch.dict(sys.modules), patch.object(sys, 'path', [folder, *sys.path]), \
                    patch('subprocess.run', side_effect=AssertionError('no command may be started')):
                exec(compile(source, 'cloud_cpu_service.py', 'exec'), vars(service))
                pem = str(root/'server.pem')
                server = service.build_server(('127.0.0.1', 0), pem, pem)
                threading.Thread(target=server.serve_forever, daemon=True).start()
                context = ssl.create_default_context(cadata=self.pem[0])
                context.check_hostname = False
                context.verify_flags &= ~ssl.VERIFY_X509_STRICT
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context))

                def call(path, token=TOKEN, data=None):
                    try:
                        with opener.open(f'https://127.0.0.1:{server.server_port}/{token}{path}', data, timeout=10) as response:
                            return response.status, response.read()
                    except urllib.error.HTTPError as error:
                        return error.code, error.read()
                try:
                    yield service, call
                finally:
                    server.shutdown()
                    server.server_close()

    def complete(self, service, call, vram):
        if vram:
            service.card = service.time.monotonic(), '700, 1000, 300\n'
        state = dict(service.whisper_state)
        status, body = call('/pressure')
        self.assertEqual(status, 200)
        self.assertLessEqual(len(body), 4096)
        report = json.loads(body)
        self.assertLess(report.pop('age_ms'), 3000)
        if vram:
            self.assertLess(report.pop('group_age_ms'), 3000)
            self.assertIsInstance(report.pop('gpu_seq'), int)
        self.assertEqual(report, {'version': 1, **MEMORY, **(VRAM if vram else {})})
        # No phase, model or request is recorded for a measurement.
        self.assertEqual((service.whisper_state, service.whisper), (state, None))
        if service.VRAM is not None:
            self.assertEqual((service.VRAM.phases, service.VRAM.active), ({}, []))
        self.assertEqual(call('/pressure', token='X'*24)[0], 404)
        self.assertEqual(call('/pressure', data=b'{}')[0], 404)

    def test_ordinary_start_answers_at_once(self):
        for device in ('cpu', 'cuda'):
            with self.subTest(device), self.server(device, False) as (service, call):
                self.complete(service, call, vram=device == 'cuda')

    def test_specialist_start_answers_before_and_after_its_runtime(self):
        with self.server('cuda', True) as (service, call):
            sys.modules.pop('cloud_pressure', None)
            service.card = service.time.monotonic(), '700, 1000, 300\n'
            self.assertEqual(json.loads(call('/pressure')[1]), {'version': 1, 'age_ms': 0})
            self.assertEqual(json.loads(call('/vram')[1]), {'enabled': False})
            package = cloud_runtime.package()
            self.assertEqual(call('/runtime', data=package['payload']+b' ')[0], 400)
            self.assertEqual(json.loads(call('/pressure')[1]), {'version': 1, 'age_ms': 0})
            status, body = call('/runtime', data=package['payload'])
            self.assertEqual((status, json.loads(body)['runtime_sha256']), (200, package['sha256']))
            self.complete(service, call, vram=True)
            report = json.loads(call('/vram')[1])
            self.assertEqual((report['enabled'], report['phases']), (True, {}))
            word = SimpleNamespace(start=0.0, end=1.0, word='a', probability=.5)
            row = SimpleNamespace(start=0.0, end=1.0, text='a', no_speech_prob=.1, avg_logprob=-.2, words=[word])
            self.assertEqual(service.serialize_segments([row]), gateway.serialize_segments([row]))

    def test_an_ordinary_start_never_starts_the_extensions_child_process(self):
        _, files = shipped('cpu', False, *self.pem)
        source = files['qwen_asr_service.py']
        self.assertIn('def run_child', source)
        self.assertNotIn('subprocess.run', source)
        self.assertIn("SUBSYNQ_QWEN_SEQUENTIAL=0", files['bootstrap.sh'])


if __name__ == '__main__':
    unittest.main()
