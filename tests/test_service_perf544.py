import builtins
import importlib.util
import json
import os
from pathlib import Path
import symtable
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

sys.path[:0] = ['/app', '/ai']
import parakeet_process


PAYLOAD = {'status': 'ok', 'language': 'English', 'text': 'hello there', 'items': []}


def load_service(name, asr=None, aligner=None, sequential=True):
    fake_torch = SimpleNamespace(float32='float32', float16='float16', bfloat16='bfloat16',
                                 cuda=SimpleNamespace(is_available=lambda: False))
    spec = importlib.util.spec_from_file_location(name, Path('/ai/qwen_asr_service.py'))
    service = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'torch': fake_torch, 'qwen_asr': SimpleNamespace(
            Qwen3ASRModel=asr or Mock(), Qwen3ForcedAligner=aligner or Mock())}), \
            patch.dict(os.environ, {'SUBSYNQ_QWEN_SEQUENTIAL': '1' if sequential else '0'}):
        spec.loader.exec_module(service)
    return service


def write_wav(path, frames=16000):
    with wave.open(str(path), 'wb') as audio:
        audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        audio.writeframes(bytes(frames * 2))
    return path


class measured:
    def __init__(self, on):
        self.on = on
        self.patch = patch.dict(os.environ, {})

    def __enter__(self):
        self.patch.__enter__()
        os.environ.pop('SUBSYNQ_QWEN_PERF', None)
        os.environ.pop(parakeet_process.CHILD_PERF_ENV, None)
        if self.on:
            os.environ['SUBSYNQ_QWEN_PERF'] = '1'

    def __exit__(self, *exc):
        return self.patch.__exit__(*exc)


class QwenChildMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.service = load_service('qwen_perf544_child')
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.wav = str(write_wav(Path(self.folder.name) / 'clip.wav'))
        self.calls = []

    def fake_run(self, report=None, code=0, answer=PAYLOAD):
        def run(command, **options):
            self.calls.append((command, options))
            out_path = command[-1]
            Path(out_path).write_text(json.dumps(answer), encoding='utf-8')
            sidecar = (options.get('env') or {}).get(parakeet_process.CHILD_PERF_ENV)
            if sidecar and report is not None:
                self.sidecars.append(sidecar)
                Path(sidecar).write_text(json.dumps(report), encoding='utf-8')
            return SimpleNamespace(returncode=code)
        self.sidecars = []
        return patch.object(self.service.subprocess, 'run', side_effect=run)

    def test_without_the_flag_the_answer_and_the_child_call_are_unchanged(self):
        with measured(False), self.fake_run({'ms': {'child': 1.0}}):
            result = self.service.run_child('/transcribe', self.wav, 'English')
        self.assertEqual(result, PAYLOAD)
        (command, options), = self.calls
        self.assertEqual(options, {'timeout': self.service.CHILD_TIMEOUT_SECONDS})
        self.assertEqual(command[3:7], ['--child', '/transcribe', self.wav, 'English'])
        self.assertEqual(self.sidecars, [])

    def test_a_measured_answer_keeps_the_reading_and_adds_safe_metadata(self):
        report = {'ms': {'load': 1200.0, 'transcribe': 900.0, 'aligner': 400.0, 'child': 0.0},
                  'model': 'qwen3-asr', 'loads': {'asr': True, 'aligner': True},
                  'cpu_s': {'user': 3.5, 'system': 0.4},
                  'memory': {'rss_bytes': 10, 'peak_rss_bytes': 20, 'anon_bytes': 7, 'file_bytes': 3}}
        before = dict(parakeet_process.PERF_STATE)
        with measured(True), self.fake_run(report):
            result = self.service.run_child('/transcribe', self.wav, 'English')
        perf = result.pop('perf')
        self.assertEqual(result, PAYLOAD)
        self.assertEqual((perf['schema'], perf['service'], perf['route'], perf['mode'], perf['process_start']),
                         ('subsynq.service_perf/1', 'qwen-asr', '/transcribe', 'child', True))
        self.assertEqual((perf['audio_ms'], perf['model'], perf['loads']), (1000.0, 'qwen3-asr', {'asr': True, 'aligner': True}))
        self.assertEqual((perf['ms']['load'], perf['ms']['decode']), (1200.0, 500.0))
        for key in ('child_wall', 'service', 'startup_exit'):
            self.assertGreaterEqual(perf['ms'][key], 0)
        self.assertEqual(perf['memory']['model_process']['anon_bytes'], 7)
        self.assertIn('cgroup_before', perf['memory'])
        self.assertEqual(perf['seq'], before['seq'] + 1)
        self.assertEqual(perf['counters']['child_starts'], before['child_starts'] + 1)
        text = json.dumps(perf)
        for private in (self.folder.name, tempfile.gettempdir() + '/', 'English', 'hello'):
            self.assertNotIn(private, text)
        self.assertFalse(any(Path(path).exists() for path in self.sidecars))

    def test_a_failed_child_keeps_its_error_and_removes_the_report(self):
        failure = {'status': 'error', 'error': 'trasigt ljud'}
        with measured(True), self.fake_run({'ms': {'child': 1.0}}, code=1, answer=failure):
            with self.assertRaisesRegex(RuntimeError, '^trasigt ljud$'):
                self.service.run_child('/identify', self.wav, None)
        self.assertEqual(len(self.sidecars), 1)
        self.assertFalse(Path(self.sidecars[0]).exists())

    def test_a_service_without_the_measurement_still_answers(self):
        with measured(True), self.fake_run({'ms': {}}), patch.dict(sys.modules, {'parakeet_process': None}):
            result = self.service.run_child('/identify', self.wav, None)
        self.assertEqual(result, PAYLOAD)
        self.assertNotIn('env', self.calls[0][1])

    def test_a_missing_or_broken_report_leaves_the_parts_unknown(self):
        with measured(True), self.fake_run(None):
            perf = self.service.run_child('/languages', self.wav + '.json', None)['perf']
        self.assertNotIn('audio_ms', perf)
        self.assertNotIn('model', perf)
        self.assertNotIn('load', perf['ms'])
        self.assertIn('child_wall', perf['ms'])


class FakeASR:
    def __init__(self, fail=False):
        self.forced_aligner = None
        self.fail = fail

    def transcribe(self, audio, language, return_time_stamps):
        if self.fail:
            raise ValueError('ingen läsning')
        stamps = None
        if return_time_stamps:
            stamps = self.forced_aligner.align(audio=audio, text='hello there', language='English')
        return [SimpleNamespace(language='English', text=' hello there ', time_stamps=stamps)]


class QwenChildMainTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.wav = str(write_wav(Path(self.folder.name) / 'clip.wav'))

    def run_child_main(self, path, report, fail=False):
        asr, aligner = Mock(), Mock()
        asr.from_pretrained.return_value = FakeASR(fail)
        aligner.from_pretrained.return_value.align.return_value = [
            {'text': 'hello', 'start_time': 0.1, 'end_time': 0.4}]
        service = load_service('qwen_perf544_main', asr, aligner)
        out_path = Path(self.folder.name) / f'out-{bool(report)}.json'
        with patch.dict(os.environ, {}):
            os.environ.pop(parakeet_process.CHILD_PERF_ENV, None)
            if report:
                os.environ[parakeet_process.CHILD_PERF_ENV] = str(report)
            code = service.child_main([path, self.wav, '', str(out_path)])
        return code, json.loads(out_path.read_text()), aligner

    def test_the_child_payload_is_identical_and_its_report_splits_the_work(self):
        report = Path(self.folder.name) / 'out.json.perf'
        plain = self.run_child_main('/transcribe', None)
        timed = self.run_child_main('/transcribe', report)
        self.assertEqual(plain[:2], timed[:2])
        self.assertEqual(timed[0], 0)
        self.assertEqual(timed[1]['items'], [{'text': 'hello', 'start': 0.1, 'end': 0.4}])
        timed[2].from_pretrained.assert_called_once()
        data = json.loads(report.read_text())
        self.assertEqual((data['model'], data['loads']), ('qwen3-asr', {'asr': True, 'aligner': True}))
        self.assertTrue({'load', 'transcribe', 'aligner', 'child'} <= set(data['ms']))
        self.assertLessEqual(data['ms']['aligner'], data['ms']['transcribe'])
        self.assertTrue({'user', 'system'} <= set(data['cpu_s']))
        self.assertIn('rss_bytes', data['memory'])

    def test_identification_reports_no_aligner(self):
        report = Path(self.folder.name) / 'identify.perf'
        code, answer, aligner = self.run_child_main('/identify', report)
        self.assertEqual((code, answer['text']), (0, 'hello there'))
        data = json.loads(report.read_text())
        self.assertEqual(data['loads'], {'asr': True, 'aligner': False})
        self.assertNotIn('aligner', data['ms'])
        aligner.from_pretrained.assert_not_called()

    def test_a_failed_reading_gives_the_same_error_and_still_a_report(self):
        report = Path(self.folder.name) / 'failed.perf'
        self.assertEqual(self.run_child_main('/identify', None, fail=True)[:2],
                         self.run_child_main('/identify', report, fail=True)[:2])
        self.assertIn('child', json.loads(report.read_text())['ms'])

    def test_a_language_batch_reports_the_child_without_its_inner_parts(self):
        report = Path(self.folder.name) / 'languages.perf'

        def run(request_path, output_path, *rest):
            Path(output_path).write_text(json.dumps({'status': 'ok', 'languages': []}))
            return 0
        with patch.dict(sys.modules, {'qwen_languages': SimpleNamespace(run=run)}):
            code, answer, _ = self.run_child_main('/languages', report)
        self.assertEqual((code, answer), (0, {'status': 'ok', 'languages': []}))
        data = json.loads(report.read_text())
        self.assertIn('child', data['ms'])
        self.assertNotIn('loads', data)


CHILD = '''import json, os, pathlib, sys
device, signal = sys.argv[1:]
count = 0
for line in sys.stdin:
    audio, response = json.loads(line)
    count += 1
    ms = {"read": 5.0, **({"load": 7.0} if count == 1 else {})}
    pathlib.Path(response).write_text(json.dumps(dict(status="ok", device=device, reader="parakeet-en-v2",
        text="hi", items=[], _perf=dict(loaded=count == 1, ms=ms))))
    os.write(int(signal), b"1")
'''


class ParakeetMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.addCleanup(parakeet_process.release, 'test')
        parakeet_process.release('test')
        self.script = Path(self.folder.name) / 'parakeet-child.py'
        self.script.write_text(CHILD)
        self.wav = str(write_wav(Path(self.folder.name) / 'clip.wav', 8000))

    def meter(self):
        return parakeet_process.ServiceMeter('/specialist/parakeet-en-v2', self.wav, 'cpu')

    def test_the_resident_child_timing_reaches_only_a_measured_answer(self):
        expected = {'status': 'ok', 'device': 'cpu', 'reader': 'parakeet-en-v2', 'text': 'hi', 'items': []}
        starts = parakeet_process.PERF_STATE['parakeet_starts']
        prepare = Mock()
        with patch.object(parakeet_process, '__file__', str(self.script)):
            self.assertEqual(parakeet_process.read(self.wav, 'cpu', 5, prepare), expected)
            second = parakeet_process.read(self.wav, 'cpu', 5, prepare, perf=self.meter())
            parakeet_process.release()
            third = parakeet_process.read(self.wav, 'cpu', 5, prepare, perf=self.meter())
        perf = second.pop('perf')
        self.assertEqual(second, expected)
        self.assertEqual((perf['mode'], perf['process_start'], perf['loads'], perf['model']),
                         ('resident', False, {'parakeet': False}, 'parakeet-en-v2'))
        self.assertEqual((perf['ms']['read'], perf['audio_ms']), (5.0, 500.0))
        self.assertNotIn('load', perf['ms'])
        self.assertGreater(perf['memory']['model_process']['rss_bytes'], 0)
        self.assertTrue({'user', 'system'} <= set(perf['cpu_s']))
        perf = third['perf']
        self.assertEqual((perf['process_start'], perf['loads'], perf['ms']['load']), (True, {'parakeet': True}, 7.0))
        self.assertEqual(perf['counters']['parakeet_starts'], starts + 2)
        self.assertEqual(prepare.call_count, 2)
        self.assertNotIn(self.folder.name, json.dumps(perf))

    def test_each_release_of_a_live_child_is_counted_with_its_cause(self):
        releases = parakeet_process.PERF_STATE['parakeet_releases']
        before = dict(releases)

        def live():
            parakeet_process.reader = SimpleNamespace(close=Mock())

        def unload_when_idle():
            parakeet_process.release()

        def run_child():
            parakeet_process.release()
        for action in (unload_when_idle, run_child):
            live()
            action()
        parakeet_process.release()
        live()
        parakeet_process.reader.request = Mock(side_effect=TimeoutError())
        with self.assertRaisesRegex(RuntimeError, 'för lång tid'):
            parakeet_process.read(self.wav, 'cpu', 1, Mock())
        for cause in ('idle', 'other_reader', 'timeout'):
            self.assertEqual(releases.get(cause, 0), before.get(cause, 0) + 1, cause)
        self.assertIsNone(parakeet_process.reader)

    def test_the_child_reports_its_checkpoint_load_once(self):
        model = Mock()
        answers = []
        with patch.object(parakeet_process, 'load_parakeet', return_value=model) as load, \
                patch.object(parakeet_process, 'parakeet_reading', side_effect=lambda *_: {'status': 'ok'}), \
                patch.object(parakeet_process, 'serve_requests',
                             side_effect=lambda _, read: answers.extend((read('one'), read('two')))):
            parakeet_process.serve('cpu', 99)
        load.assert_called_once_with('cpu')
        first, second = (answer['_perf'] for answer in answers)
        self.assertEqual((first['loaded'], second['loaded']), (True, False))
        self.assertIn('load', first['ms'])
        self.assertNotIn('load', second['ms'])
        self.assertEqual(first['cuda'], {})


class HelperTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)

    def test_process_memory_and_cpu_come_from_proc(self):
        (self.root / '42').mkdir()
        (self.root / '42' / 'status').write_text('Name:\tpython\nVmHWM:\t  300 kB\nVmRSS:\t  200 kB\n'
                                                 'RssAnon:\t  150 kB\nRssFile:\t   40 kB\nRssShmem:\t 10 kB\n')
        (self.root / '42' / 'stat').write_text('42 (py thon) S 1 1 1 0 -1 0 0 0 0 0 250 50 0 0\n')
        self.assertEqual(parakeet_process.memory_status(42, root=self.root),
                         {'peak_rss_bytes': 307200, 'rss_bytes': 204800, 'anon_bytes': 153600,
                          'file_bytes': 40960, 'shmem_bytes': 10240})
        ticks = os.sysconf('SC_CLK_TCK')
        self.assertEqual(parakeet_process.cpu_seconds(42, root=self.root), {'user': 250 / ticks, 'system': 50 / ticks})
        self.assertEqual(parakeet_process.memory_status(7, root=self.root), {})
        self.assertIsNone(parakeet_process.cpu_seconds(7, root=self.root))

    def test_cgroup_counters_need_the_containers_own_cgroup(self):
        (self.root / 'memory.stat').write_text('anon 100\nfile 50\nkernel 9\n')
        self.assertEqual(parakeet_process.cgroup_memory(self.root), {})
        (self.root / 'memory.current').write_text('200\n')
        (self.root / 'memory.peak').write_text('900\n')
        (self.root / 'memory.events').write_text('low 0\nhigh 0\nmax 0\noom 1\noom_kill 1\n')
        self.assertEqual(parakeet_process.cgroup_memory(self.root),
                         {'current_bytes': 200, 'peak_bytes': 900, 'anon_bytes': 100, 'file_bytes': 50,
                          'oom': 1, 'oom_kill': 1})

    def test_audio_length_and_cuda_are_unknown_rather_than_guessed(self):
        self.assertEqual(parakeet_process.audio_ms(write_wav(self.root / 'a.wav', 24000)), 1500.0)
        (self.root / 'b.json').write_text('{}')
        self.assertIsNone(parakeet_process.audio_ms(self.root / 'b.json'))
        idle = SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False, mem_get_info=Mock()))
        with patch.dict(sys.modules, {'torch': idle}):
            self.assertEqual(parakeet_process.cuda_memory(), {})
        idle.cuda.mem_get_info.assert_not_called()
        busy = SimpleNamespace(cuda=SimpleNamespace(
            is_initialized=lambda: True, mem_get_info=lambda: (5, 24), memory_allocated=lambda: 1,
            memory_reserved=lambda: 2, max_memory_allocated=lambda: 3, max_memory_reserved=lambda: 4))
        with patch.dict(sys.modules, {'torch': busy}):
            self.assertEqual(parakeet_process.cuda_memory(),
                             {'allocated_bytes': 1, 'reserved_bytes': 2, 'peak_allocated_bytes': 3,
                              'peak_reserved_bytes': 4, 'device_free_bytes': 5, 'device_total_bytes': 24})


class CloudRuntimeTests(unittest.TestCase):

    def test_the_moved_functions_reference_only_names_they_are_given(self):
        import cloud_runtime
        runtime = cloud_runtime.package()
        files = json.loads(runtime['payload'])
        source = files['cloud_children.py']
        compile(source, 'cloud_children.py', 'exec')
        table = symtable.symtable(source, 'cloud_children.py', 'exec')
        module = {symbol.get_name() for symbol in table.get_symbols()}

        def check(scope):
            for symbol in scope.get_symbols():
                if symbol.is_global() and symbol.is_referenced():
                    self.assertTrue(symbol.get_name() in module or hasattr(builtins, symbol.get_name()),
                                    f'{scope.get_name()}: {symbol.get_name()}')
            for child in scope.get_children():
                check(child)
        for scope in table.get_children():
            check(scope)
        self.assertIn('parakeet_process.py', files)
        self.assertIn('class ServiceMeter', files['parakeet_process.py'])
        self.assertNotIn('SUBSYNQ_QWEN_PERF', runtime['qwen_source'])


if __name__ == '__main__':
    unittest.main()
