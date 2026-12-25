import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

HERE = Path(__file__).resolve().parent
AI = next(path for path in (Path('/ai'), HERE.parent / 'ai') if (path / 'qwen_asr_service.py').is_file())
APP = next((path for path in (Path('/app'), HERE.parent / 'app') if (path / 'cloud_runtime.py').is_file()), HERE.parent / 'app')
sys.path[:0] = [str(APP), str(AI)]
import parakeet_process


PAYLOAD = {'status': 'ok', 'language': 'English', 'text': 'hello there', 'items': []}
PRIVATE = ('hello', 'English', 'Qwen/', 'lemuralabs', '.wav', tempfile.gettempdir() + '/')


def load_service(name, asr, aligner, sequential=True):
    fake_torch = SimpleNamespace(float32='float32', float16='float16', bfloat16='bfloat16',
                                 cuda=SimpleNamespace(is_available=lambda: False))
    spec = importlib.util.spec_from_file_location(name, AI / 'qwen_asr_service.py')
    service = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'torch': fake_torch, 'qwen_asr': SimpleNamespace(
            Qwen3ASRModel=asr, Qwen3ForcedAligner=aligner)}), \
            patch.dict(os.environ, {'SUBSYNQ_QWEN_SEQUENTIAL': '1' if sequential else '0'}):
        spec.loader.exec_module(service)
    return service


def write_wav(path, frames=16000):
    with wave.open(str(path), 'wb') as audio:
        audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        audio.writeframes(bytes(frames * 2))
    return str(path)


class SlowASR:

    def __init__(self, fail=False):
        self.forced_aligner = None
        self.model = object()
        self.fail = fail

    def transcribe(self, audio, language, return_time_stamps):
        time.sleep(0.02)                                    # decoding
        if self.fail:
            raise ValueError('ingen läsning')
        stamps = None
        if return_time_stamps:
            stamps = self.forced_aligner.align(audio=audio, text='hello there', language='English')
        return [SimpleNamespace(language='English', text=' hello there ', time_stamps=stamps)]


def slow(value, seconds=0.02, error=None):
    def build(*args, **kwargs):
        time.sleep(seconds)
        if error:
            raise error
        return value() if callable(value) else value
    return Mock(side_effect=build)


class ChildLoadTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.wav = write_wav(Path(self.folder.name) / 'clip.wav')

    def run_child(self, route, language='', measured=True, asr_error=None, fail=False):
        aligned = Mock()
        aligned.align.side_effect = lambda **_: (time.sleep(0.02), [
            {'text': 'hello', 'start_time': 0.1, 'end_time': 0.4}])[1]
        asr = SimpleNamespace(from_pretrained=slow(lambda: SlowASR(fail), error=asr_error))
        aligner = SimpleNamespace(from_pretrained=slow(lambda: aligned))
        service = load_service('qwen_svc559_child', asr, aligner)
        out = Path(self.folder.name) / f'out-{measured}.json'
        report = Path(self.folder.name) / 'report.perf'
        report.unlink(missing_ok=True)
        with patch.dict(os.environ, {}):
            os.environ.pop(parakeet_process.CHILD_PERF_ENV, None)
            if measured:
                os.environ[parakeet_process.CHILD_PERF_ENV] = str(report)
            code = service.child_main([route, self.wav, language, str(out)])
        data = json.loads(report.read_text()) if measured else None
        return code, json.loads(out.read_text()), data, asr, aligner, service

    def test_transcription_reports_asr_and_aligner_loads_separately(self):
        plain = self.run_child('/transcribe', measured=False)
        code, answer, report, asr, aligner, service = self.run_child('/transcribe')
        self.assertEqual((code, answer), plain[:2])
        asr.from_pretrained.assert_called_once()
        aligner.from_pretrained.assert_called_once()
        self.assertEqual(asr.from_pretrained.call_args.args, (service.ASR_MODEL,))
        first, second = report['models']
        self.assertEqual((first['model'], first['event'], first['owner'], first['released']),
                         ('qwen3_asr', 'load', 'child', 'aligner_swap'))
        self.assertEqual((second['model'], second['event'], second['released']), ('qwen3_aligner', 'load', 'process_exit'))
        for entry in (first, second):
            self.assertGreaterEqual(entry['load_ms'], 15)
            self.assertGreaterEqual(entry['run_ms'], 15)
            self.assertIn('rss_bytes', entry['memory'])
            self.assertIn('cpu_ms', entry['io'])
        self.assertGreaterEqual(first['free_ms'], 0)
        self.assertIn('rss_bytes', first['memory_after_free'])
        # No double counting: ASR decoding + freeing + aligner load + alignment = the transcribe interval.
        parts = first['run_ms'] + first['free_ms'] + second['load_ms'] + second['run_ms']
        self.assertAlmostEqual(parts, report['ms']['transcribe'], delta=1.0)
        self.assertLessEqual(first['load_ms'], report['ms']['load'])
        # The old fields are unchanged.
        self.assertEqual((report['model'], report['loads']), ('qwen3-asr', {'asr': True, 'aligner': True}))
        self.assertTrue(first['t'] < second['t'])

    def test_identification_loads_only_the_asr_and_the_process_exit_frees_it(self):
        _, answer, report, _, aligner, _ = self.run_child('/identify')
        self.assertEqual(answer['text'], 'hello there')
        entry, = report['models']
        self.assertEqual((entry['model'], entry['released']), ('qwen3_asr', 'process_exit'))
        self.assertNotIn('free_ms', entry)
        self.assertGreaterEqual(entry['run_ms'], 15)
        aligner.from_pretrained.assert_not_called()

    def test_a_fine_tune_is_named_by_its_code_only(self):
        _, _, report, asr, aligner, _ = self.run_child('/transcribe', language='ta')
        entry, = report['models']
        self.assertEqual(entry['model'], 'qwen3_asr_finetune')
        aligner.from_pretrained.assert_not_called()
        self.assertNotIn('lemuralabs', json.dumps(report))

    def test_a_failed_load_is_reported_as_such_and_the_error_is_unchanged(self):
        plain = self.run_child('/identify', measured=False, asr_error=OSError('saknas'))
        code, answer, report, *_ = self.run_child('/identify', asr_error=OSError('saknas'))
        self.assertEqual((code, answer), plain[:2])
        entry, = report['models']
        self.assertEqual((entry['outcome'], entry['event']), ('error', 'load'))
        self.assertNotIn('run_ms', entry)

    def test_a_failed_reading_keeps_the_load_but_no_reading_time(self):
        code, answer, report, *_ = self.run_child('/identify', fail=True)
        self.assertEqual((code, answer['status']), (1, 'error'))
        entry, = report['models']
        self.assertNotIn('outcome', entry)
        self.assertNotIn('run_ms', entry)

    def test_an_eagerly_loaded_aligner_leaves_the_asr_reading_time_unknown(self):
        meter = parakeet_process.ChildMeter(str(Path(self.folder.name) / 'eager.perf'))
        meter.report.update(loads={'asr': True, 'aligner': True}, ms={'transcribe': 50.0})
        probe = {'t': 0.0, 'memory': {}}
        meter.loads = [{'model': 'qwen3_asr', 'start': 1.0, 'end': 2.0, 'before': probe, 'after': probe, 'error': False},
                       {'model': 'qwen3_aligner', 'start': 2.0, 'end': 3.0, 'before': probe, 'after': probe, 'error': False}]
        asr, aligner = meter.model_entries()
        self.assertEqual((asr['load_ms'], aligner['load_ms'], asr['released']), (1000.0, 1000.0, 'process_exit'))
        self.assertNotIn('run_ms', asr)
        self.assertNotIn('run_ms', aligner)

    def test_a_language_batch_reports_its_asr_load(self):
        def run(wav, out_path, language, load_model, *rest):
            load_model(with_alignment=False)
            Path(out_path).write_text(json.dumps({'status': 'ok', 'languages': []}))
            return 0
        with patch.dict(sys.modules, {'qwen_languages': SimpleNamespace(run=run)}):
            _, answer, report, *_ = self.run_child('/languages')
        self.assertEqual(answer, {'status': 'ok', 'languages': []})
        entry, = report['models']
        self.assertEqual((entry['model'], entry['event']), ('qwen3_asr', 'load'))
        self.assertNotIn('run_ms', entry)

    def test_a_broken_probe_never_changes_the_answer(self):
        with patch.object(parakeet_process, 'load_probe', side_effect=RuntimeError('trasig')):
            code, answer, report, *_ = self.run_child('/transcribe')
        self.assertEqual((code, answer['items']), (0, [{'text': 'hello', 'start': 0.1, 'end': 0.4}]))
        for entry in report['models']:                      # timed, but resources unknown
            self.assertGreaterEqual(entry['load_ms'], 15)
            self.assertFalse({'io', 'memory', 'cuda', 'memory_after_free'} & set(entry))


class ServiceMergeTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.wav = write_wav(Path(self.folder.name) / 'clip.wav')
        self.service = load_service('qwen_svc559_merge', Mock(), Mock())
        self.sidecars = []

    def fake_run(self, report, code=0, answer=PAYLOAD):
        def run(command, **options):
            Path(command[-1]).write_text(json.dumps(answer), encoding='utf-8')
            sidecar = options['env'][parakeet_process.CHILD_PERF_ENV]
            self.sidecars.append(sidecar)
            now = time.monotonic()
            models = [dict(entry, t=now if entry.pop('placed', True) else now - 3600) for entry in report]
            Path(sidecar).write_text(json.dumps({'ms': {'child': 1.0}, 'models': models}), encoding='utf-8')
            return SimpleNamespace(returncode=code)
        return patch.object(self.service.subprocess, 'run', side_effect=run)

    def measured(self):
        context = patch.dict(os.environ, {'SUBSYNQ_QWEN_PERF': '1'})
        return context

    def test_loads_are_placed_cleaned_and_counted_once(self):
        report = [{'model': 'qwen3_asr', 'event': 'load', 'owner': 'child', 'load_ms': 40.0, 'run_ms': 9.0,
                   'released': 'aligner_swap', 'free_ms': 1.0, 'path': '/models/secret', 'memory': {'rss_bytes': 5, 'name': 'x'}},
                  {'model': 'qwen3_aligner', 'event': 'load', 'owner': 'child', 'load_ms': 20.0, 'run_ms': -1,
                   'released': 'process_exit', 'placed': False},
                  {'model': 'Qwen/Qwen3-ASR-1.7B', 'event': 'load', 'owner': 'child', 'load_ms': 1.0}]
        loads = dict(parakeet_process.PERF_STATE['model_loads'])
        releases = json.loads(json.dumps(parakeet_process.PERF_STATE['model_releases']))
        with self.measured(), self.fake_run(report):
            result = self.service.run_child('/transcribe', self.wav, 'English')
        perf = result.pop('perf')
        self.assertEqual(result, PAYLOAD)
        asr, aligner = perf['models']
        self.assertEqual(asr, {'model': 'qwen3_asr', 'event': 'load', 'owner': 'child', 'load_ms': 40.0, 'run_ms': 9.0,
                               'free_ms': 1.0, 'released': 'aligner_swap', 'memory': {'rss_bytes': 5},
                               'at_ms': asr['at_ms']})
        self.assertGreaterEqual(asr['at_ms'], 0)
        self.assertNotIn('at_ms', aligner)                 # outside the service's wait: not placed
        self.assertNotIn('run_ms', aligner)
        counters = perf['counters']
        for model in ('qwen3_asr', 'qwen3_aligner'):
            self.assertEqual(counters['model_loads'][model], loads.get(model, 0) + 1)
        self.assertEqual(counters['model_releases']['qwen3_asr']['aligner_swap'],
                         releases.get('qwen3_asr', {}).get('aligner_swap', 0) + 1)
        self.assertNotIn('Qwen/', json.dumps(perf))
        for private in PRIVATE + (self.folder.name, 'secret'):
            self.assertNotIn(private, json.dumps(perf))
        self.assertFalse(any(Path(path).exists() for path in self.sidecars))

    def test_a_failed_child_still_counts_its_verified_load_once(self):
        before = parakeet_process.PERF_STATE['model_loads'].get('qwen3_asr', 0)
        report = [{'model': 'qwen3_asr', 'event': 'load', 'owner': 'child', 'load_ms': 4.0, 'released': 'process_exit'}]
        with self.measured(), self.fake_run(report, code=1, answer={'status': 'error', 'error': 'fel'}):
            with self.assertRaisesRegex(RuntimeError, '^fel$'):
                self.service.run_child('/identify', self.wav, None)
        self.assertEqual(parakeet_process.PERF_STATE['model_loads']['qwen3_asr'], before + 1)
        self.assertFalse(Path(self.sidecars[0]).exists())

    def test_without_the_flag_nothing_is_counted_or_added(self):
        before = json.dumps(parakeet_process.PERF_STATE['model_loads'])
        with patch.dict(os.environ, {}), patch.object(self.service.subprocess, 'run',
                                                       side_effect=lambda command, **options: (
                Path(command[-1]).write_text(json.dumps(PAYLOAD)), SimpleNamespace(returncode=0))[1]) as run:
            os.environ.pop('SUBSYNQ_QWEN_PERF', None)
            self.assertEqual(self.service.run_child('/identify', self.wav, None), PAYLOAD)
        self.assertEqual(run.call_args.kwargs, {'timeout': self.service.CHILD_TIMEOUT_SECONDS})
        self.assertEqual(json.dumps(parakeet_process.PERF_STATE['model_loads']), before)

    def test_clean_models_keeps_only_fixed_codes_and_four_entries(self):
        entries = [{'model': 'parakeet_en_v2', 'event': 'reuse', 'owner': 'resident', 'uses': 3, 'run_ms': 1}] * 6
        entries.insert(0, {'model': 'parakeet_en_v2', 'event': 'warm', 'owner': 'resident'})
        entries.insert(0, {'model': 'parakeet_en_v2', 'event': 'load', 'owner': 'gpu'})
        entries.insert(0, 'text')
        cleaned = parakeet_process.clean_models(entries, None, None, 0)
        self.assertEqual(len(cleaned), parakeet_process.MAX_MODEL_ENTRIES)
        self.assertEqual(cleaned[0], {'model': 'parakeet_en_v2', 'event': 'reuse', 'owner': 'resident', 'run_ms': 1,
                                      'uses': 3})
        self.assertEqual(parakeet_process.clean_models({'model': 'x'}, 0, 1, 0), [])


CHILD = '''import json, os, pathlib, sys, time
device, signal = sys.argv[1:]
count = 0
for line in sys.stdin:
    audio, response = json.loads(line)
    count += 1
    started = time.monotonic()
    entry = dict(model="parakeet_en_v2", event="load" if count == 1 else "reuse", owner="resident", t=started,
                 run_ms=5.0, uses=count, **({"load_ms": 7.0, "io": {"read_bytes": 9}} if count == 1 else {}))
    pathlib.Path(response).write_text(json.dumps(dict(status="ok", device=device, reader="parakeet-en-v2",
        text="hi", items=[], _perf=dict(loaded=count == 1, ms=dict(read=5.0), models=[entry]))))
    os.write(int(signal), b"1")
'''


class ParakeetResidentTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.addCleanup(parakeet_process.release, 'test')
        parakeet_process.release('test')
        self.script = Path(self.folder.name) / 'parakeet-child.py'
        self.script.write_text(CHILD)
        self.wav = write_wav(Path(self.folder.name) / 'clip.wav', 8000)
        self.enterContext(patch.object(parakeet_process, '__file__', str(self.script)))

    def meter(self):
        return parakeet_process.ServiceMeter('/specialist/parakeet-en-v2', self.wav, 'cpu')

    def test_load_then_reuse_and_the_reason_for_the_next_start(self):
        parakeet_process.read(self.wav, 'cpu', 5, Mock())
        parakeet_process.release('unload')
        loads = parakeet_process.PERF_STATE['model_loads'].get('parakeet_en_v2', 0)
        first = parakeet_process.read(self.wav, 'cpu', 5, Mock(), perf=self.meter())['perf']
        second = parakeet_process.read(self.wav, 'cpu', 5, Mock(), perf=self.meter())['perf']
        self.assertEqual(first['release_before'], 'unload')
        entry, = first['models']
        self.assertEqual((entry['event'], entry['load_ms'], entry['uses'], entry['io']), ('load', 7.0, 1, {'read_bytes': 9}))
        self.assertGreaterEqual(entry['at_ms'], 0)
        entry, = second['models']
        self.assertEqual((entry['event'], entry['uses'], second['process_start']), ('reuse', 2, False))
        self.assertNotIn('load_ms', entry)
        self.assertNotIn('release_before', second)
        self.assertEqual(second['counters']['model_loads']['parakeet_en_v2'], loads + 1)
        self.assertEqual(second['counters']['model_releases']['parakeet_en_v2']['unload'],
                         second['counters']['parakeet_releases']['unload'])
        parakeet_process.release('idle')
        third = parakeet_process.read(self.wav, 'cpu', 5, Mock(), perf=self.meter())['perf']
        self.assertEqual((third['release_before'], third['models'][0]['event']), ('idle', 'load'))

    def test_loads_are_counted_even_without_measurement(self):
        before = parakeet_process.PERF_STATE['model_loads'].get('parakeet_en_v2', 0)
        answer = parakeet_process.read(self.wav, 'cpu', 5, Mock())
        self.assertNotIn('perf', answer)
        self.assertNotIn('_perf', answer)
        self.assertEqual(parakeet_process.PERF_STATE['model_loads']['parakeet_en_v2'], before + 1)

    def test_another_reader_reports_the_confirmed_release_it_caused(self):
        parakeet_process.read(self.wav, 'cpu', 5, Mock())
        process = parakeet_process.reader.process
        service = load_service('qwen_svc559_release', Mock(), Mock())

        def run(command, **options):
            Path(command[-1]).write_text(json.dumps(PAYLOAD))
            return SimpleNamespace(returncode=0)
        with patch.dict(os.environ, {'SUBSYNQ_QWEN_PERF': '1'}), \
                patch.dict(sys.modules, {'parakeet_process': parakeet_process}), \
                patch.object(service.subprocess, 'run', side_effect=run):
            perf = service.run_child('/identify', self.wav, None)['perf']
            later = service.run_child('/identify', self.wav, None)['perf']
        released, = perf['released']
        self.assertEqual((released['model'], released['reason'], released['confirmed']),
                         ('parakeet_en_v2', 'other_reader', True))
        self.assertGreaterEqual(released['release_ms'], 0)
        self.assertIsNotNone(process.poll())
        self.assertNotIn('released', later)                # listed once, in the request that caused it
        self.assertGreaterEqual(perf['counters']['model_releases']['parakeet_en_v2']['other_reader'], 1)

    def test_a_specialist_route_is_named_by_its_module(self):
        before = parakeet_process.PERF_STATE['parakeet_releases'].get('ctc', 0)
        parakeet_process.reader = SimpleNamespace(close=Mock())
        code = compile('def handle(release):\n    release()\n', str(AI / 'ctc_specialists.py'), 'exec')
        space = {}
        exec(code, space)
        space['handle'](parakeet_process.release)
        self.assertEqual(parakeet_process.PERF_STATE['parakeet_releases']['ctc'], before + 1)

    def test_the_child_reports_one_load_then_reuse(self):
        answers = []
        probes = iter([{'t': 1.0, 'cpu_ms': 10.0, 'read_bytes': 100, 'memory': {}},
                       {'t': 2.0, 'cpu_ms': 40.0, 'read_bytes': 90, 'memory': {'rss_bytes': 8, 'anon_bytes': 3}}])
        with patch.object(parakeet_process, 'load_parakeet', return_value=Mock()) as load, \
                patch.object(parakeet_process, 'load_probe', side_effect=lambda: next(probes)), \
                patch.object(parakeet_process, 'parakeet_reading', side_effect=lambda *_: {'status': 'ok'}), \
                patch.object(parakeet_process, 'serve_requests',
                             side_effect=lambda _, read: answers.extend((read('one'), read('two')))):
            parakeet_process.serve('cpu', 99)
        load.assert_called_once_with('cpu')
        first, second = (answer['_perf']['models'][0] for answer in answers)
        self.assertEqual((first['event'], first['uses'], first['io'], first['memory']),
                         ('load', 1, {'cpu_ms': 30.0}, {'rss_bytes': 8, 'anon_bytes': 3}))
        self.assertNotIn('read_bytes', first['io'])         # went backwards: unknown, not negative
        self.assertEqual((second['event'], second['uses']), ('reuse', 2))
        self.assertNotIn('load_ms', second)


class CompatibilityTests(unittest.TestCase):
    def test_the_legacy_fields_keep_their_meaning(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        wav = write_wav(Path(folder.name) / 'clip.wav')
        report = {'ms': {'load': 300.0, 'transcribe': 500.0, 'aligner': 200.0, 'child': 900.0},
                  'model': 'qwen3-asr', 'loads': {'asr': True, 'aligner': True},
                  'models': [{'model': 'qwen3_asr', 'event': 'load', 'owner': 'child', 'load_ms': 250.0}]}
        service = load_service('qwen_svc559_legacy', Mock(), Mock())

        def run(command, **options):
            Path(command[-1]).write_text(json.dumps(PAYLOAD))
            Path(options['env'][parakeet_process.CHILD_PERF_ENV]).write_text(json.dumps(report))
            return SimpleNamespace(returncode=0)
        with patch.dict(os.environ, {'SUBSYNQ_QWEN_PERF': '1'}), patch.object(service.subprocess, 'run', side_effect=run):
            perf = service.run_child('/transcribe', wav, None)['perf']
        self.assertEqual((perf['schema'], perf['route'], perf['mode'], perf['model'], perf['loads']),
                         ('subsynq.service_perf/1', '/transcribe', 'child', 'qwen3-asr', {'asr': True, 'aligner': True}))
        self.assertEqual((perf['ms']['load'], perf['ms']['aligner'], perf['ms']['decode']), (300.0, 200.0, 300.0))
        self.assertTrue({'child_starts', 'parakeet_starts', 'parakeet_releases'} <= set(perf['counters']))
        self.assertEqual(perf['models'][0]['load_ms'], 250.0)

    def test_the_cloud_boot_copy_of_the_service_is_unchanged(self):
        import cloud_runtime
        runtime = cloud_runtime.package((AI / 'qwen_asr_service.py').read_text(encoding='utf-8'))
        files = json.loads(runtime['payload'])
        self.assertIn('meter.instrument(load_model, ASR_MODEL)', files['cloud_children.py'])
        self.assertIn('class TimedLoader', files['parakeet_process.py'])
        for name in ('instrument', 'TimedLoader', 'SUBSYNQ_QWEN_PERF'):
            self.assertNotIn(name, runtime['qwen_source'])


if __name__ == '__main__':
    unittest.main()
