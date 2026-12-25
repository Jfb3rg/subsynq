import ast
import importlib.util
import json
import math
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import word_times
from word_times import TimeValueError, seconds
from source_units import spans

ROOT = Path(__file__).resolve().parent.parent
HAS_NUMPY = importlib.util.find_spec('numpy') is not None
HAS_FASTER_WHISPER = importlib.util.find_spec('faster_whisper') is not None


def fake_numpy():
    module = types.ModuleType('numpy')

    class generic:
        pass

    def scalar(name, base, kind, size):
        cls = type(name, (base, generic) if base else (generic,), {'dtype': SimpleNamespace(kind=kind, itemsize=size)})
        cls.__module__ = 'numpy'
        return cls

    module.generic = generic
    module.float64 = scalar('float64', float, 'f', 8)    # Real float64 also subclasses float.
    module.float32 = scalar('float32', None, 'f', 4)
    module.float32.__float__ = lambda self: self.value
    module.float32.__init__ = lambda self, value: setattr(self, 'value', value)
    module.int64 = scalar('int64', None, 'i', 8)
    module.int64.__int__ = lambda self: self.value
    module.int64.__init__ = lambda self, value: setattr(self, 'value', value)
    module.bool_ = scalar('bool_', None, 'b', 1)
    module.longdouble = scalar('longdouble', None, 'f', 16)
    module.longdouble.__float__ = lambda self: 1.0
    module.complex128 = scalar('complex128', None, 'c', 16)
    return module


def row(words, start=10.0, end=11.0):
    text = ' '.join(w['text'] for w in words)
    return {'source': text, 'start': start, 'end': end, 'asr_words': words}


class Simulated(unittest.TestCase):
    def setUp(self):
        self.np = fake_numpy()
        self.enterContext(patch.dict(sys.modules, {'numpy': self.np}))

    def test_float64_subclass_is_the_reproduced_failure_and_is_fixed_at_the_adapter(self):
        raw = [{'text': 'hej', 'start': self.np.float64(10.05), 'end': self.np.float64(10.4)},
               {'text': 'du', 'start': self.np.float64(10.45), 'end': self.np.float64(10.9)}]

        self.assertTrue(all(isinstance(w['start'], float) for w in raw))
        self.assertIsNone(spans(row(raw)))
        fixed = [{**w, 'start': seconds(w['start']), 'end': seconds(w['end'])} for w in raw]
        self.assertTrue(all(type(w['start']) is float and type(w['end']) is float for w in fixed))
        self.assertIsNotNone(spans(row(fixed)))
        # Same decision after JSON transport of the same measured value.
        transported = json.loads(json.dumps(fixed))
        self.assertEqual(transported, fixed)
        self.assertEqual(spans(row(transported)), spans(row(fixed)))

    def test_supported_numpy_scalars_keep_their_exact_value(self):
        self.assertEqual(seconds(self.np.float32(0.05)), 0.05)
        self.assertIs(type(seconds(self.np.float64(0.05))), float)
        self.assertEqual(seconds(self.np.int64(3)), 3.0)
        with self.assertRaises(TimeValueError):
            seconds(self.np.int64(2 ** 53 + 1))

    def test_unsupported_numpy_types_are_refused(self):
        for value in (self.np.bool_(), self.np.longdouble(), self.np.complex128()):
            with self.subTest(kind=type(value).__name__), self.assertRaises(TimeValueError):
                seconds(value)

    def test_numpy_like_object_without_numpy_loaded_is_refused(self):
        value = self.np.float32(1.0)
        with patch.dict(sys.modules, {'numpy': None}):
            with self.assertRaises(TimeValueError):
                seconds(value)
        self.assertEqual(word_times.category(self.np.float64(1.0)), 'numpy.' + str(self.np.float64.dtype))


class Plain(unittest.TestCase):
    def test_builtin_numbers_and_missing(self):
        self.assertEqual(seconds(0.05), 0.05)
        self.assertIs(type(seconds(2)), float)
        self.assertEqual(seconds(2 ** 53), float(2 ** 53))
        self.assertEqual(seconds(0), 0.0)
        self.assertIsNone(seconds(None, missing=True))
        for near in (math.nextafter(0.05, 0), 0.05, math.nextafter(0.05, 1)):
            self.assertEqual(seconds(near), near)  # Never rounded towards 50 ms.

    def test_refused_values(self):
        class Floaty:
            def __float__(self):
                return 1.0
        for value in (None, True, False, '1.0', b'1', [1.0], (1.0,), {'s': 1}, float('nan'), float('inf'),
                      -float('inf'), 2 ** 53 + 1, -(2 ** 53 + 1), 10 ** 400, Floaty(), 1j):
            with self.subTest(kind=type(value).__name__), self.assertRaises(TimeValueError):
                seconds(value)
        self.assertTrue(issubclass(TimeValueError, ValueError))

    def test_strict_interval_checks_still_decide(self):
        # Valid types do not loosen ordering, zero-length or clip-edge checks in spans.
        good = [{'text': 'a', 'start': seconds(10.0), 'end': seconds(10.5)}, {'text': 'b', 'start': 10.5, 'end': 11.0}]
        self.assertIsNotNone(spans(row(good)))
        self.assertIsNone(spans(row([{**good[0], 'start': 9.9}, good[1]])))      # before the clip
        self.assertIsNone(spans(row([good[0], {**good[1], 'end': 11.01}])))       # after the clip
        self.assertIsNone(spans(row([good[1], good[0]][::-1][::-1])))             # out of order
        self.assertIsNone(spans(row([{**good[0], 'end': 10.0}, {**good[1], 'start': 10.0, 'end': 10.0}])))  # zero time


@unittest.skipUnless(HAS_NUMPY, 'NumPy saknas lokalt (oprövad här, provas i byggd worker).')
class RealNumpy(unittest.TestCase):
    def test_real_scalars(self):
        import numpy as np
        for value in (np.float32(0.05), np.float64(0.05), np.int64(7), np.float16(0.5),
                      np.float64(np.nextafter(0.05, 0)), np.float64(np.nextafter(0.05, 1))):
            with self.subTest(dtype=str(value.dtype)):
                result = seconds(value)
                self.assertIs(type(result), float)
                self.assertEqual(result, float(value))
                self.assertEqual(json.loads(json.dumps(result)), result)
        for value in (np.bool_(True), np.array(1.0), np.array([1.0]), np.float64('nan'), np.float32('inf'),
                      np.complex128(1), np.int64(2 ** 53 + 1)):
            with self.subTest(kind=type(value).__name__), self.assertRaises(TimeValueError):
                seconds(value)
        if np.dtype(np.longdouble).itemsize > 8:
            with self.assertRaises(TimeValueError):
                seconds(np.longdouble(1))

    def test_real_float64_and_float32_reach_the_same_spans_decision(self):
        import numpy as np
        for cast in (np.float64, np.float32):
            words = [{'text': 'hej', 'start': cast(10.25), 'end': cast(10.5)}, {'text': 'du', 'start': cast(10.5), 'end': cast(10.75)}]
            self.assertIsNone(spans(row(words)))
            fixed = [{**w, 'start': seconds(w['start']), 'end': seconds(w['end'])} for w in words]
            self.assertEqual(spans(row(fixed)), spans(row(json.loads(json.dumps(fixed)))))
            self.assertIsNotNone(spans(row(fixed)))


@unittest.skipUnless(HAS_FASTER_WHISPER and HAS_NUMPY, 'faster-whisper saknas lokalt (oprövad här, provas i byggd worker).')
class RealFasterWhisper(unittest.TestCase):
    def test_generalist_normalizes_before_adding_context(self):
        import numpy as np
        import test_generalist_fallback as generalist
        w = generalist.word('Hello.',np.float32(4.2),np.float64(4.5))
        result, _, _ = generalist.ReadTests().read([generalist.segment([w])])
        self.assertIs(type(result['items'][0]['start']),float)
        self.assertEqual(result['items'][0]['start'],float(np.float32(4.2))-4.)

    def test_native_alignment_and_json_boundary(self):
        from faster_whisper import WhisperModel
        from worker import RemoteCloudWhisperModel
        result = SimpleNamespace(alignments=[(0, 3), (1, 25), (2, 50)], text_token_probs=[.9, .8])
        stub = SimpleNamespace(tokens_per_second=50, model=SimpleNamespace(align=lambda *a, **k: [result]))
        tokenizer = SimpleNamespace(sot_sequence=[], eot=3,
            split_to_word_tokens=lambda ids: ([' a',' b',''], [[1],[2],[3]]))
        words, = WhisperModel.find_alignment(stub, tokenizer, [[1,2]], None, 100)
        converted = [word_times.measured(w) for w in words]
        self.assertEqual([w['start'] for w in converted], [.06,.5])
        data = dict(segments=[dict(start=.06,end=1.,words=converted)])
        segments, _ = RemoteCloudWhisperModel.decode_response(json.loads(json.dumps(data)))
        self.assertEqual([w.end for w in segments[0].words], [.5,1.])
        for invalid in ('0.06', True, math.nan):
            converted[0]['start'] = invalid
            with self.assertRaises(TimeValueError):
                RemoteCloudWhisperModel.decode_response(data)

    def test_synthetic_indices_with_and_without_vad_restoration(self):
        import numpy as np
        from faster_whisper.transcribe import restore_speech_timestamps
        Word = __import__('faster_whisper.transcribe', fromlist=['Word']).Word
        Segment = __import__('faster_whisper.transcribe', fromlist=['Segment']).Segment
        fields = Segment._fields if hasattr(Segment, '_fields') else Segment.__dataclass_fields__

        def segment(words):
            values = dict(id=0, seek=0, start=words[0].start, end=words[-1].end, text=' a b', tokens=[], avg_logprob=0.0,
                          compression_ratio=1.0, no_speech_prob=0.0, words=words, temperature=0.0)
            return Segment(**{k: values.get(k) for k in fields})

        for cast in (np.float32, np.float64, float):
            words = [Word(start=cast(0.05), end=cast(0.5), word=' a', probability=cast(.9)),
                     Word(start=cast(0.5), end=cast(1.0), word=' b', probability=cast(.9))]
            plain = [seconds(w.start) for w in words]
            self.assertEqual(plain, [float(cast(0.05)), float(cast(0.5))])
            chunks = [{'start': 16000, 'end': 48000}]  # Synthetic sample indices, 1 s of removed silence.
            restored = list(restore_speech_timestamps([segment(words)], chunks, 16000))
            for word in restored[0].words:
                self.assertIs(type(seconds(word.start)), float)
                self.assertGreaterEqual(seconds(word.start), 1.0)


class Packaging(unittest.TestCase):
    def test_gateway_and_standalone_contract(self):
        import cloud_runtime
        import cloud_gpu
        for filename, name in [('cloud_cpu_service.py','serialize_segments'),('qwen_asr_service.py','result_payload')]:
            source = (ROOT / 'ai' / filename).read_text()
            standalone = cloud_gpu.compact_python(cloud_runtime.without_trials(source), rename_locals=True)
            self.assertNotIn('from word_times', standalone)
            self.assertNotIn('from parakeet_process import ChildMeter', standalone)
            self.assertNotIn('from parakeet_process import ServiceMeter', standalone)
            for body in (source,standalone):
                fn = next(n for n in ast.parse(body).body if getattr(n,'name',None) == name)
                env = {'item_value':getattr}
                exec(ast.unparse(fn),env)
                def send(start):
                    if name == 'serialize_segments':
                        return env[name]([SimpleNamespace(start=start,end=.4,text='x',words=[],avg_logprob=0,no_speech_prob=0)])
                    word = SimpleNamespace(text='x',start_time=start,end_time=.4)
                    return env[name](SimpleNamespace(language='en',text='x',time_stamps=[word]))
                if HAS_NUMPY:
                    import numpy as np
                    self.assertTrue(send(np.float32(.1)))
                    for invalid in [True,np.bool_(1),'0',float('nan'),np.array(.3)]:
                        with self.assertRaises(ValueError):
                            send(invalid)

    def test_word_check_does_not_round_a_boundary_into_the_clip(self):
        from word_check import measured_words
        word = SimpleNamespace(word='a',start=.01,end=1.00001,probability=.9)
        self.assertEqual(measured_words(SimpleNamespace(words=[word]),0,1,0),([], 'word_bounds'))

    def test_helper_needs_no_numpy(self):
        tree = ast.parse((ROOT / 'ai/word_times.py').read_text())
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertEqual(imported, {'math', 'sys'})

    def test_every_image_with_forced_alignment_ships_the_helper(self):
        for path in sorted(ROOT.glob('Dockerfile*')):
            text = path.read_text()
            if 'forced_alignment' in text or 'COPY ai/ /ai/' in text:
                with self.subTest(image=path.name):
                    self.assertTrue('COPY ai/ /ai/' in text or 'COPY ai/word_times.py /ai/word_times.py' in text)

    def test_generated_cloud_runtime_carries_the_helper(self):
        import cloud_runtime
        runtime = cloud_runtime.package()
        files = json.loads(runtime['payload'])
        self.assertEqual(files['word_times.py'], (ROOT / 'ai/word_times.py').read_text())
        self.assertIn('from word_times import seconds', files['forced_alignment.py'])
        compile(files['word_times.py'], 'word_times.py', 'exec')
        self.assertLess(len(runtime['payload']), 256 * 1024)  # Gateway /runtime body limit unchanged.
        # The ordinary (non-extension) cloud Qwen service stays self-contained.
        self.assertNotIn('word_times', runtime['qwen_source'])
        self.assertIn('from word_times import seconds', files['cloud_children.py'])
        self.assertIn('from parakeet_process import ChildMeter', files['cloud_children.py'])

    def test_worker_adapter_lines_convert_before_arithmetic(self):
        source = (ROOT / 'ai/worker.py').read_text()
        self.assertIn('from word_times import seconds as word_seconds', source)
        for line in ("'items': [{'text': w.word.strip(), 'start': word_seconds(w.start, missing=True), 'end': word_seconds(w.end, missing=True)}",
                     "'asr_segments':[{'start':word_seconds(s.start),'end':word_seconds(s.end),'text':s.text} for s in segments]",
                     "'start': word_seconds(w.start, missing=True), 'end': word_seconds(w.end, missing=True), 'probability': w.probability}"):
            self.assertIn(line, source)
        self.assertEqual(source.count("start + word_seconds(w.start)"), 2)
        self.assertNotIn("'start': w.start, 'end': w.end}", source)


class ForcedAlignmentSender(unittest.TestCase):
    def setUp(self):
        self.np = fake_numpy()
        stubs = {'numpy': self.np, 'torch': SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
                 'qwen_asr': SimpleNamespace(Qwen3ForcedAligner=None)}  # CPU branch only, no weights are loaded.
        self.enterContext(patch.dict(sys.modules, stubs))
        import forced_alignment
        self.module = forced_alignment

    def call(self, start, end):
        import io
        import wave
        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as out:
            out.setnchannels(1); out.setsampwidth(2); out.setframerate(16000); out.writeframes(b'\0\0' * 1600)
        item = SimpleNamespace(text='hej', start_time=start, end_time=end)
        parameter = SimpleNamespace(device=SimpleNamespace(type='cpu'))
        active = SimpleNamespace(model=SimpleNamespace(device='cpu', parameters=lambda: [parameter]),
                                 align=lambda **kw: [SimpleNamespace(items=[item])])
        import base64
        body = json.dumps({'audio': base64.b64encode(buffer.getvalue()).decode(), 'text': 'hej', 'language': 'en'}).encode()
        return self.module.align(body, 'cpu', 'float32', 'aligner', active=active)

    def test_sender_validates_before_json(self):
        answer = self.call(self.np.float64(0.05), self.np.float32(0.5))
        item = answer['items'][0]
        self.assertEqual((type(item['start']), type(item['end'])), (float, float))
        self.assertEqual(json.loads(json.dumps(answer))['items'], answer['items'])
        with self.assertRaises(TimeValueError):
            self.call(float('nan'), 0.5)


if __name__ == '__main__':
    unittest.main()
