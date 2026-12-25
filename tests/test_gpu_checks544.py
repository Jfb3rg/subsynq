import hashlib
import io
import json
import random
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit
import wave

sys.path[:0] = ['/app', '/ai']
import worker as w
import native_whisper
import weak_speech
import word_check as c
from language_readers import reader_for

GPU = c.LOCAL_GPU
QWEN = 'http://qwen-asr:8091'
TOTAL = 10.
RATE = 16000
WEAK = [('Det', 3.6, 3.9), ('här', 3.95, 4.2), ('är', 4.22, 4.3), ('inte', 4.32, 4.5), ('vår', 4.52, 4.62),
        ('kamp.', 4.64, 4.78)]
WORD = [('Blue', 1.02, 1.48), ('wall.', 1.52, 1.98)]


class Engine:

    def __init__(self, device, keep):
        self.device, self.keep, self.model_is_loaded = device, keep, True

    def unload_model(self, to_cpu=False):
        if not self.keep:
            self.model_is_loaded = False

    def load_model(self):
        self.model_is_loaded = True


class Lab:

    def __init__(self, folder, *, qwen_device='cuda', vad_device='cuda', engine_device=None, keep_loaded=False,
                 stamp=None, flip_after=None, whisper_words=WEAK, whisper_language='sv',
                 witness_words=WEAK, witness_language='Swedish', cuda_ready=True):
        self.folder = Path(folder)
        self.audio = self.folder / 'selected-track.wav'
        self.frames = random.Random(544).randbytes(int(TOTAL * RATE) * 2)
        with wave.open(str(self.audio), 'wb') as handle:
            handle.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
            handle.writeframes(self.frames)
        self.sha = hashlib.sha256(self.audio.read_bytes()).hexdigest()
        self.qwen_device, self.vad_device, self.stamp, self.flip_after = qwen_device, vad_device, stamp, flip_after
        self.engine_device, self.keep_loaded, self.cuda_ready = engine_device, keep_loaded, cuda_ready
        self.whisper_words, self.whisper_language = whisper_words, whisper_language
        self.witness_words, self.witness_language = witness_words, witness_language
        self.built, self.calls, self.engines = [], [], []

    def offset(self, payload):
        with wave.open(io.BytesIO(payload)) as handle:
            frames = handle.readframes(handle.getnframes())
            seconds = handle.getnframes() / RATE
        position = self.frames.find(frames[:256])
        assert position >= 0 and position % 2 == 0, 'clip is not cut from the selected track'
        return position / 2 / RATE, seconds

    def inside(self, words, payload):
        start, seconds = self.offset(payload)
        return start, [(t, round(a - start, 4), round(b - start, 4)) for t, a, b in words
                       if start <= a and b <= start + seconds]

    def paths(self, *names):
        return [path for method, path, _ in self.calls if path in names]

    def whisper_class(self):
        lab = self

        class FakeWhisper:
            def __init__(self, name, device='cpu', compute_type='default', **kwargs):
                lab.built.append({'name': name, 'device': device, 'compute_type': compute_type})
                self.model = Engine(lab.engine_device or device, lab.keep_loaded)
                lab.engines.append(self.model)

            def transcribe(self, audio, language=None, **kwargs):
                payload = Path(audio).read_bytes()
                _, words = lab.inside(lab.whisper_words, payload)
                lab.calls.append(('CT2', 'transcribe', {'language': language, **kwargs}))
                segments = [NS(start=words[0][1], end=words[-1][2], text=' '.join(t for t, _, _ in words),
                               words=[NS(word=' ' + t, start=a, end=b, probability=.98) for t, a, b in words],
                               no_speech_prob=.01, avg_logprob=-.1)] if words else []
                return iter(segments), NS(language=lab.whisper_language, language_probability=.95)

        return FakeWhisper

    def cuda_health(self):
        return ({'status': 'ready', 'device': 'NVIDIA CUDA', 'device_id': native_whisper.DEVICE_ID,
                 'backend': 'local-ctranslate2'} if self.cuda_ready else None)

    def urlopen(self, request, timeout=None):
        url = request if isinstance(request, str) else request.full_url
        method = 'GET' if isinstance(request, str) else request.get_method()
        parts = urlsplit(url)
        assert f'{parts.scheme}://{parts.netloc}' == QWEN, f'unexpected host {url}'
        path = parts.path
        headers = {} if isinstance(request, str) else dict(request.header_items())
        self.calls.append((method, path, headers))
        flipped = self.flip_after is not None and bool(self.paths(self.flip_after))
        device = 'cpu' if flipped else self.qwen_device
        if path == '/health':
            answer = {'status': 'ready', 'device': device, 'model_loaded': False}
        elif path == '/vad':
            answer = {'status': 'ok', 'device': self.vad_device, 'segments': []}
        elif path == '/unload':
            answer = {'status': 'ready', 'model_loaded': False}
        elif path in ('/transcribe', '/identify'):
            _, words = self.inside(self.witness_words, request.data)
            answer = {'status': 'ok', 'model': 'qwen3-asr', 'device': self.qwen_device,
                      'source_sha256': hashlib.sha256(request.data).hexdigest(), 'source_bytes': len(request.data),
                      'role':'qwen-reading' if path == '/transcribe' else 'qwen-identify',
                      'time_source':'qwen3-forced-aligner' if path == '/transcribe' else 'none',
                      'generator_exhausted':True, 'transcribe_calls':1, 'language': self.witness_language, 'text': ' '.join(t for t, _, _ in words),
                      'items': [{'text': t, 'start': a, 'end': b} for t, a, b in words] if path == '/transcribe' else []}
            if self.stamp is not None:
                answer['device'] = self.stamp
        else:
            raise AssertionError(f'unexpected Qwen route {path}')
        return io.BytesIO(json.dumps(answer).encode())

    def environment(self):
        stack = ExitStack()
        fake = self.whisper_class()

        def forbidden(name):
            def fail(*args, **kwargs):
                raise AssertionError(f'{name} must not run in a local GPU job')
            return fail
        for target, name, value in (
                (w, 'STANDARD_PIPELINE', True), (w, 'NATIVE_CUDA_ENABLED', True), (w, 'QWEN_ASR_URL', QWEN),
                (w, 'QWEN_ASR_ENABLED', True), (w, 'REREAD_ENABLED', True), (w, 'SECOND_READER_ENABLED', True),
                (w, 'SOURCE_VOTE_ENABLED', True), (w, 'TRANSLATE_URL', 'http://translate:11434/api/generate'),
                (w, 'WhisperModel', fake), (native_whisper, 'WhisperModel', fake),
                (native_whisper, 'cuda_health', self.cuda_health),
                (w, 'reread_whisper', forbidden('CPU Whisper large-v2')),
                (w, 'local_speech_timestamps', forbidden('CPU Silero')),
                (w, 'require_active_model', lambda **kwargs: None), (w, 'check_language_pack', lambda *a: None),
                (w, 'review_paused', lambda: False), (w, 'update_job', lambda *a, **k: None),
                (w, 'check_cancelled', lambda *a: None)):
            stack.enter_context(patch.object(target, name, value))
        stack.enter_context(patch.object(w.MODEL_JOB, 'device', GPU, create=True))
        stack.enter_context(patch('urllib.request.urlopen', self.urlopen))
        stack.enter_context(patch.object(c, '_paused', lambda model_id: None))
        return stack


class WeakSpeechOnLocalGpu(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = directory.name

    def run_weak(self, lab, mode='apply', models=None, **kwargs):
        rows = [{'start': 1., 'end': 2., 'source': 'Hej där.', 'source_language': 'sv'},
                {'start': 6., 'end': 7., 'source': 'Vi ses.', 'source_language': 'sv'}]
        plan = {'audio_sha256': lab.sha, 'windows': [], 'readings': [
            {'start': 0., 'end': TOTAL, 'owner_start': 0., 'owner_end': TOTAL, 'language': 'sv',
             'reader': dict(reader_for('sv')), 'status': 'timed', 'rows': list(rows)}]}
        job = {'id': 544, 'language_map': {'audio_sha256': lab.sha, 'language_observations': [
            {'start': 3.5, 'end': 4.8, 'language': 'sv', 'language_probability': .93}]}}
        routing = {'speech': [], 'strict_speech': [], 'units': [], 'audio_sha256': lab.sha}
        with lab.environment():
            models = models or w.SequentialASRModels(None)
            checks = weak_speech.recover(w, job, Path('media'), models, GPU, lab.audio, routing, rows, plan,
                                       Path(self.folder), TOTAL, mode=mode, **kwargs)
        return checks, rows, plan, job

    def test_apply_runs_reader_vad_and_witness_on_verified_cuda(self):
        lab = Lab(self.folder)
        checks, rows, plan, job = self.run_weak(lab)
        check, = checks
        self.assertEqual((check['status'], check['reason']), ('applied', 'independent_agreement'))
        self.assertEqual(rows[2]['source'], 'Det här är inte vår kamp.')
        self.assertEqual((rows[2]['start'], rows[2]['end']), (3.6, 4.78))
        self.assertTrue(rows[2]['weak_speech_recovered'])
        self.assertEqual([(b['device'], b['compute_type']) for b in lab.built], [('cuda', 'float16')])
        self.assertFalse(any(engine.model_is_loaded for engine in lab.engines))
        self.assertEqual([(r['start'], r['end'], r['vad']) for r in check['reads']], [(3.2, 5.1, True), (2.6, 5.7, True)])
        self.assertEqual(lab.paths('/vad'), ['/vad', '/vad'])
        transcribe, = [h for m, p, h in lab.calls if p == '/transcribe']
        self.assertNotIn('X-subsynq-language', transcribe)
        self.assertGreaterEqual(len(lab.paths('/health')), 3)
        self.assertEqual(lab.paths('/unload'), ['/unload'])
        self.assertEqual(plan['weak_speech']['model_reads'], 3)
        self.assertEqual(job['_extra_checks'], 1)

    def test_report_mode_leaves_rows(self):
        lab = Lab(self.folder)
        check, = self.run_weak(lab, 'report')[0]
        self.assertEqual(check['status'], 'supported_report')

    def test_reasons_without_reading_when_the_gpu_path_is_missing(self):
        cases = (({'qwen_device': 'cpu'}, {}, 'gpu_witness_unverified'),
                 ({'cuda_ready': False}, {}, 'gpu_reader_unverified'),
                 ({}, {'unavailable': 'paused'}, 'paused'))
        for lab_kwargs, run_kwargs, reason in cases:
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as folder:
                lab = Lab(folder, **lab_kwargs)
                self.folder = folder
                check, = self.run_weak(lab, **run_kwargs)[0]
                self.assertEqual((check['status'], check['reason']), ('skipped', reason))
                self.assertEqual(lab.built, [])
                self.assertEqual(lab.paths('/vad', '/transcribe', '/identify'), [])

    def test_not_enabled_is_device_unsupported_and_a_cloud_session_is_refused(self):
        lab = Lab(self.folder)
        with lab.environment(), patch.object(w, 'NATIVE_CUDA_ENABLED', False):
            self.assertEqual(c.local_gpu_block(w), 'device_unsupported')
            self.assertEqual(c.block_reason(w, GPU), 'device_unsupported')
        models = NS(remote=object())
        with lab.environment():
            self.assertEqual(weak_speech._device_block(w, models, GPU), 'device_unsupported')
        self.assertEqual(lab.built, [])

    def test_reader_that_is_not_on_cuda_stops_before_the_witness(self):
        lab = Lab(self.folder, engine_device='cpu')
        check, = self.run_weak(lab)[0]
        self.assertEqual((check['status'], check['reason']), ('unresolved', 'gpu_reader_unverified'))
        self.assertEqual(lab.paths('/transcribe'), [])

    def test_unconfirmed_release_stops_before_the_witness(self):
        lab = Lab(self.folder, keep_loaded=True)
        checks, rows, *_ = self.run_weak(lab)
        self.assertEqual(checks[0]['reason'], 'gpu_release_unconfirmed')
        self.assertEqual(lab.paths('/transcribe'), [])
        self.assertEqual(len(rows), 2)

    def test_witness_must_stay_on_cuda(self):
        for kwargs in ({'flip_after': '/transcribe'}, {'stamp': 'cpu'}):
            with self.subTest(**kwargs), tempfile.TemporaryDirectory() as folder:
                self.folder = folder
                lab = Lab(folder, **kwargs)
                checks, rows, *_ = self.run_weak(lab)
                self.assertEqual((checks[0]['status'], checks[0]['reason']), ('unresolved', 'gpu_witness_unverified'))
                self.assertEqual(len(rows), 2)

    def test_vad_from_a_cpu_service_is_refused_without_local_silero(self):
        lab = Lab(self.folder, vad_device='cpu')
        check, = self.run_weak(lab)[0]
        self.assertEqual((check['status'], check['reason']), ('unresolved', 'check_failed'))
        self.assertEqual(lab.built, [])


class WordCheckOnLocalGpu(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = directory.name

    def run_word(self, lab, mode='apply', gate_at_run=None, *, language='no', reader='nb-norwegian'):
        rows = [dict(id=1, start=1., end=2., source='Blue whale.', source_language=language,
                     source_reader=reader,
                     asr_words=[dict(text='Blue', start=1., end=1.5), dict(text='whale.', start=1.5, end=2.)])]
        job = dict(id=544, language_routing=dict(audio_sha256=lab.sha, strict_speech=[dict(start=4., end=5.)]))
        plan = dict(audio_sha256=lab.sha)
        job['language_reader_plan'] = plan
        with lab.environment(), patch.object(c, 'MODE', mode):
            c.prepare(w, job, GPU, str(lab.audio), rows, plan, self.folder, TOTAL)
            if gate_at_run:
                lab.__dict__.update(gate_at_run)
            c.run(w, job, w.SequentialASRModels(None), GPU, rows, plan, {})
        return job, plan, rows

    def lab(self, **kwargs):
        return Lab(self.folder, whisper_words=WORD, whisper_language='en', witness_words=WORD,
                   witness_language='English', **kwargs)

    def test_candidate_from_cuda_large_v2_and_cuda_qwen(self):
        lab = self.lab()
        job, plan, rows = self.run_word(lab)
        check, = plan['word_checks']
        self.assertEqual(check['status'], 'candidate')
        self.assertEqual(lab.built, [{'name': 'large-v2', 'device': 'cuda', 'compute_type': 'float16'}])
        self.assertFalse(lab.engines[0].model_is_loaded)
        self.assertEqual(lab.paths('/identify'), ['/identify'])
        self.assertEqual(lab.paths('/unload'), ['/unload'])
        self.assertEqual(plan['word_summary']['model_reads'], 2)
        self.assertEqual(check['verified_support']['rejected'], {'support': 'same_family'})
        with patch.object(c, 'MODE', 'apply'):
            self.assertEqual(c.apply(job, rows, []), [])
        self.assertEqual(rows[0]['source'], 'Blue whale.')
        self.assertEqual(check['status'], 'report_only')

    def test_three_distinct_verified_families_can_correct_on_local_cuda(self):
        job, plan, rows = self.run_word(self.lab(), language='en', reader='parakeet-en-v2')
        self.assertEqual(plan['word_checks'][0]['verified_support']['mode'], 'verified')
        with patch.object(c, 'MODE', 'apply'):
            self.assertEqual(c.apply(job, rows, []), [1])
        self.assertEqual(rows[0]['source'], 'Blue wall.')

    def test_missing_gpu_witness_is_listed_without_reading(self):
        for kwargs, reason in (({'qwen_device': 'cpu'}, 'gpu_witness_unverified'),
                               ({'cuda_ready': False}, 'gpu_reader_unverified')):
            with self.subTest(reason=reason):
                lab = self.lab(**kwargs)
                job, plan, _ = self.run_word(lab)
                check, = plan['word_checks']
                self.assertEqual((check['status'], check['reason'], check['risk']), ('skipped', reason, 'isolated'))
                self.assertEqual(plan['word_summary']['unavailable'], reason)
                self.assertEqual(lab.built, [])
                self.assertNotIn('_extra_checks', job)
                self.assertNotIn('_word_clips', job)

    def test_gpu_lost_between_prepare_and_run_is_listed(self):
        lab = self.lab()
        _, plan, _ = self.run_word(lab, gate_at_run={'qwen_device': 'cpu'})
        check, = plan['word_checks']
        self.assertEqual((check['status'], check['reason'], check['risk']),
                         ('skipped', 'gpu_witness_unverified', 'isolated'))
        self.assertEqual(lab.built, [])

    def test_unverified_steps_are_unavailable_and_never_change_the_row(self):
        for kwargs, reason, identify in (({'engine_device': 'cpu'}, 'gpu_reader_unverified', 0),
                                         ({'keep_loaded': True}, 'gpu_release_unconfirmed', 0),
                                         ({'flip_after': '/identify'}, 'gpu_witness_unverified', 1)):
            with self.subTest(reason=reason):
                lab = self.lab(**kwargs)
                job, plan, rows = self.run_word(lab)
                check, = plan['word_checks']
                self.assertEqual((check['status'], check['reason']), ('unavailable', reason))
                self.assertEqual(len(lab.paths('/identify')), identify)
                self.assertNotIn('_word_proposals', job)
                with patch.object(c, 'MODE', 'apply'):
                    self.assertEqual(c.apply(job, rows, []), [])
                    self.assertEqual(c.unresolved(job, rows), set())
                self.assertEqual(rows[0]['source'], 'Blue whale.')

    def test_skipped_checks_reach_the_quality_view(self):
        lab = self.lab(qwen_device='cpu')
        job, plan, _ = self.run_word(lab)
        shown, = w.display_checks(job)
        self.assertEqual((shown['kind'], shown['status'], shown['reason']), ('word', 'skipped', 'gpu_witness_unverified'))


class SharedGate(unittest.TestCase):
    def test_local_gpu_id_matches_the_worker(self):
        self.assertEqual(c.LOCAL_GPU, native_whisper.DEVICE_ID)
        self.assertEqual(set(c.GPU_REASONS), {'device_unsupported', 'gpu_reader_unverified',
                                              'gpu_witness_unverified', 'gpu_release_unconfirmed'})

    def test_cpu_and_cloud_gpu_keep_their_rules(self):
        with tempfile.TemporaryDirectory() as folder:
            lab = Lab(folder)
            with lab.environment():
                self.assertIsNone(c.block_reason(w, 'cpu'))
                self.assertEqual(c.block_reason(w, 'cloud-cpu-vast'), 'device_unsupported')
                self.assertEqual(c.block_reason(w, GPU), None)
                with self.assertRaises(RuntimeError):
                    c.block_reason(w, 'cloud-vast')
                with patch.object(w, 'TRANSLATE_URL', 'https://server/ollama/api/generate'), \
                        patch.object(w, 'QWEN_ASR_URL', 'https://server/qwen'):
                    self.assertIsNone(c.block_reason(w, 'cloud-vast'))
                    self.assertEqual(c.block_reason(w, GPU), 'gpu_witness_unverified')
                with patch.object(w, 'SOURCE_VOTE_ENABLED', False):
                    self.assertEqual(c.block_reason(w, GPU), 'no_independent_reader')
                with patch.object(w, 'review_paused', lambda: True):
                    self.assertEqual(c.block_reason(w, GPU), 'paused')
            self.assertEqual(lab.calls and {p for _, p, _ in lab.calls}, {'/health'})

    def test_off_is_silent(self):
        with patch.object(w, 'STANDARD_PIPELINE', False):
            self.assertEqual(c.block_reason(w, GPU), 'off')
        plan = {}
        self.assertEqual(weak_speech.recover(w, {}, None, None, GPU, None, {}, [], plan, '.', TOTAL,
                                           mode='report', unavailable='off'), [])
        self.assertEqual(plan, {})


if __name__ == '__main__':
    unittest.main()
