import hashlib
import io
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
import model_response as mr
from language_unit_cache import LanguageUnitCache


def wav_bytes(frames=1600, rate=16000):
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as out:
        out.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
        out.writeframes(b'\x01\x00' * frames)
    return buffer.getvalue()


AUDIO = wav_bytes()
SHA = hashlib.sha256(AUDIO).hexdigest()


def request(**changes):
    base = dict(revision='rev-1', audio_sha256=SHA, audio_bytes=len(AUDIO), track='0:a:0', sample_rate=16000,
                start_sample=0, end_sample=1600, language='en', time_source='qwen3-forced-aligner')
    base.update(changes)
    return mr.request('qwen3-asr', 'reader', 'cuda', **base)


def answer(**changes):
    base = {'role':'reader', 'status': 'ok', 'model': 'Qwen/Qwen3-ASR-1.7B', 'revision': 'rev-1', 'device': 'cuda',
            'source_sha256': SHA, 'source_bytes': len(AUDIO), 'track': '0:a:0', 'sample_rate': 16000,
            'start_sample': 0, 'end_sample': 1600, 'samples': 1600, 'transcribe_calls': 1, 'generator_exhausted': True,
            'language': 'English', 'time_source': 'qwen3-forced-aligner', 'text': 'Hello there.',
            'items': [{'text': 'Hello', 'start': 0., 'end': .04}]}
    base.update(changes)
    return base


class ContractTests(unittest.TestCase):
    def test_a_matching_answer_is_valid_and_its_family_comes_from_the_catalogue(self):
        verdict = mr.validate(request(), answer(family='whisper'))      # a claimed family is ignored
        self.assertEqual(verdict['status'], mr.VALID, verdict)
        self.assertEqual(verdict['family'], 'qwen3-asr')
        self.assertTrue(mr.may_vote(verdict) and mr.may_support_correction(verdict))

    def test_changing_one_field_at_a_time_is_never_valid(self):
        changes = {'model': 'large-v3', 'revision': 'rev-2', 'device': 'cpu', 'source_sha256': '0' * 64,
                   'source_bytes': 1, 'track': '0:a:1', 'sample_rate': 8000, 'start_sample': 1, 'end_sample': 1599,
                   'samples': 1599, 'transcribe_calls': 2, 'generator_exhausted': False,
                   'time_source': 'ctc:ctc-spanish-mx@x', 'role': 'witness', 'language_probability': 1.5,
                   'status': 'error'}
        for field, value in changes.items():
            with self.subTest(field=field):
                verdict = mr.validate(request(), answer(**{field: value}))
                self.assertIn(verdict['status'], (mr.REJECTED, mr.ERROR), verdict)
                self.assertFalse(mr.may_store(verdict) or mr.may_vote(verdict) or mr.may_support_correction(verdict))

    def test_a_missing_identity_field_is_unknown_never_a_match(self):
        for field in ('model', 'revision', 'device', 'source_sha256', 'time_source', 'role', 'source_bytes', 'generator_exhausted', 'transcribe_calls'):
            with self.subTest(field=field):
                body = answer()
                body.pop(field)
                verdict = mr.validate(request(), body)
                self.assertEqual(verdict['status'], mr.UNKNOWN, verdict)
                self.assertFalse(mr.may_vote(verdict))

    def test_empty_answer_conflict_unsupported_and_error_are_kept_apart(self):
        empty = mr.validate(request(), answer(text='', items=[]))
        self.assertEqual(empty['status'], mr.EMPTY)
        self.assertFalse(mr.may_vote(empty))
        self.assertFalse(mr.may_support_correction(empty))
        conflict = mr.validate(request(), answer(language='French'))
        self.assertEqual((conflict['status'], conflict['language']), (mr.CONFLICT, 'fr'))  # the observed language is kept
        self.assertTrue(mr.may_store(conflict))
        self.assertFalse(mr.may_vote(conflict))
        self.assertEqual(mr.validate(request(), answer(status='unsupported'))['status'], mr.UNSUPPORTED)
        self.assertEqual(mr.validate(mr.request('unknown-model', 'reader', 'cpu'), answer())['status'], mr.REJECTED)
        self.assertEqual(mr.validate(request(), 'not json')['status'], mr.ERROR)
        self.assertEqual(mr.validate(request(), answer(error='boom'))['status'], mr.ERROR)

    def test_a_cpu_answer_to_a_gpu_request_is_refused_for_tamil_and_english(self):
        for model, language in (('qwen3-tamil', 'ta'), ('qwen3-asr', 'en')):
            with self.subTest(language=language):
                req = mr.request(model, 'reader', 'cuda:0', audio_sha256=SHA, language=language)
                verdict = mr.validate(req, {'status': 'ok', 'model': model, 'device': 'cpu', 'source_sha256': SHA,
                                            'language': language, 'text': 'x'})
                self.assertEqual(verdict['status'], mr.REJECTED)
                self.assertIn('device_mismatch', verdict['reasons'])

    def test_an_invalid_answer_can_neither_be_saved_vote_nor_support(self):
        bad = dict(answer(device='cpu'), validation=mr.validate(request(), answer(device='cpu')))
        with tempfile.TemporaryDirectory() as folder:
            cache = LanguageUnitCache(folder, 'abc', 'cuda')
            item = {'context_start': 0., 'context_end': .1}
            cache.put(item, 'qwen', bad)
            cache.save()
            self.assertIsNone(LanguageUnitCache(folder, 'abc', 'cuda').get(item, 'qwen'))
        self.assertFalse(mr.may_vote(bad['validation']) or mr.may_support_correction(bad['validation']))
        with self.assertRaises(RuntimeError):
            mr.require(request(), answer(device='cpu'))

    def test_new_answers_stay_readable_for_a_client_that_only_reads_the_old_fields(self):
        old_fields = {'status', 'language', 'text', 'items'}
        new = answer()
        self.assertTrue(old_fields <= set(new))
        self.assertEqual(json.loads(json.dumps(new))['text'], 'Hello there.')


class CloudRuntimeTests(unittest.TestCase):

    def run_transcribe(self, result, **kwargs):
        import cloud_runtime
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'clip.wav'
            path.write_bytes(AUDIO)

            full = {'device': 'cuda', 'source_bytes': len(AUDIO), 'source_sha256': SHA, 'transcribe_calls': 1,
                    'generator_exhausted': True, 'segments': [{'text': 'x'}], 'response_schema': mr.SCHEMA,
                    'role': 'clip' if kwargs else 'full', 'time_source': 'whisper', 'samples': 1600, 'sample_rate': 16000,
                    'revision': 'a' * 40, **result}
            with patch.object(cloud_runtime, 'request', return_value=full), \
                    patch.object(cloud_runtime, 'full_track', return_value=full), \
                    patch.object(cloud_runtime.model_revisions, 'expected', return_value=('a' * 40, 'installed')):
                return cloud_runtime.transcribe('https://cloud', path, {}, **kwargs)

    def test_a_whisper_answer_from_the_wrong_model_is_refused_even_with_right_audio_and_cuda(self):
        with self.assertRaises(RuntimeError):
            self.run_transcribe({'model': 'large-v2'}, native_model='large-v3')
        with self.assertRaises(RuntimeError):
            self.run_transcribe({'model': 'large-v2'})          # the whole-track read must come from large-v3
        self.assertEqual(self.run_transcribe({'model': 'large-v3'})['validation']['status'], 'valid')

    def test_the_requested_model_is_valid_and_an_old_server_is_unknown_identity(self):
        ok = self.run_transcribe({'model': 'large-v2'}, native_model='large-v2')
        self.assertEqual(ok['validation']['status'], 'valid')
        old = self.run_transcribe({}, native_model='large-v2')
        self.assertEqual(old['validation']['status'], 'unknown_identity')
        self.assertFalse(mr.may_vote(old['validation']))


class ServiceIdentityTests(unittest.TestCase):
    def test_the_qwen_service_names_model_device_and_audio_without_removing_old_fields(self):
        from test_qwen_lazy_alignment import load_service
        service = load_service(None, None, False)
        with patch.object(service, 'DEVICE', 'cuda'):
            answer_ta = service.answer_identity({'status': 'ok', 'language': None, 'text': 'x', 'items': []}, 'ta', AUDIO, '/transcribe')
            answer_en = service.answer_identity({'status': 'ok', 'language': 'English', 'text': 'x', 'items': []}, None, AUDIO, '/identify')
        self.assertEqual((answer_ta['model_key'], answer_ta['device'], answer_ta['source_sha256']), ('qwen3-tamil', 'cuda', SHA))
        self.assertEqual(answer_en['model_key'], 'qwen3-asr')
        self.assertEqual(service.answer_identity({'status': 'error'}, None, AUDIO, '/identify'), {'status': 'error'})


class WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import worker
        except Exception as error:
            raise unittest.SkipTest(f'worker not importable here: {error}')
        cls.worker = worker

    def qwen(self, operation, reply, language=None, device=None):
        worker = self.worker
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'clip.wav'
            path.write_bytes(AUDIO)
            with patch.object(worker, 'require_active_model'), patch.object(worker, 'QWEN_ASR_URL', 'http://qwen'), \
                    patch.object(worker, 'qwen_request_json', return_value=dict(reply)):
                return getattr(worker, operation)(path, language, device=device)

    def reply(self, **changes):
        model = 'lemuralabs/tamil-asr-qwen3' if changes.get('model_key') == 'qwen3-tamil' else 'Qwen/Qwen3-ASR-1.7B'
        return {'status': 'ok', 'language': 'English', 'text': 'Hello', 'items': [], 'model': model,
                'model_key': 'qwen3-asr', 'device': 'cuda', 'role': 'qwen-identify', 'time_source': 'none',
                'generator_exhausted':True, 'transcribe_calls':1, 'source_sha256': SHA, 'source_bytes': len(AUDIO), **changes}

    def test_a_cpu_answer_on_a_gpu_request_is_refused_for_tamil_and_english(self):
        for operation in ('qwen_transcribe', 'qwen_identify'):
            for language, key in (('ta', 'qwen3-tamil'), ('en', 'qwen3-asr')):
                with self.subTest(operation=operation, language=language), self.assertRaises(RuntimeError):
                    self.qwen(operation, self.reply(device='cpu', model_key=key), language, 'cuda')

    def test_a_matching_gpu_answer_is_kept_with_its_verdict(self):
        for language, key in (('ta', 'qwen3-tamil'), ('en', 'qwen3-asr')):
            with self.subTest(language=language):
                result = self.qwen('qwen_identify', self.reply(model_key=key, language='Tamil' if language == 'ta' else 'English'),
                                   language, 'cuda')
                self.assertEqual(result['validation']['status'], 'valid')

    def test_wrong_model_or_audio_is_refused_even_without_a_stated_device(self):
        for change in ({'model_key': 'qwen3-tamil'}, {'model':'lemuralabs/tamil-asr-qwen3'}, {'source_sha256': '0' * 64}):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                self.qwen('qwen_identify', self.reply(**change), 'en')

    def test_language_conflict_is_retained_and_never_used_as_word_evidence(self):
        from reader_language_evidence import witness_text
        reply = self.qwen('qwen_identify', self.reply(language='Spanish'), 'de', 'cuda')
        self.assertEqual(reply['validation']['status'], mr.CONFLICT)
        self.assertEqual(reply['validation']['language'], 'es')
        with self.assertRaises(ValueError):
            witness_text(reply)

    def test_old_service_new_client(self):
        old = {'status': 'ok', 'language': 'English', 'text': 'Hello', 'items': []}
        kept = self.qwen('qwen_identify', old, 'en')
        self.assertEqual(kept['text'], 'Hello')
        self.assertEqual(kept['validation']['status'], 'unknown_identity')
        self.assertFalse(mr.may_vote(kept['validation']))
        with self.assertRaises(RuntimeError):
            self.qwen('qwen_identify', old, 'en', 'cuda')

    def test_spanish_ctc_times_carry_their_real_source(self):
        worker = self.worker
        from ctc_specialists import specs
        spec = specs()['ctc-spanish-mx']
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / 'clip.wav'
            clip.write_bytes(AUDIO)
            text = 'hola'
            reply = {'text': text, 'device': 'cpu', 'model_key': 'ctc-spanish-mx', 'model': spec['repo'],
                     'revision': spec['revision'], 'language': 'es', 'source_sha256': SHA,
                     'text_sha256': hashlib.sha256(text.encode()).hexdigest()}
            with patch.object(worker, 'require_active_model'), patch.object(worker, 'QWEN_ASR_URL', 'http://qwen'), \
                    patch.object(worker, 'qwen_request_json', return_value=reply):
                result = worker.ctc_read_mexican(clip, 'cpu')
        self.assertEqual(result['time_source'], f"ctc:ctc-spanish-mx@{spec['revision']}")
        self.assertNotEqual(result['time_source'], 'qwen3-forced-aligner')


if __name__ == '__main__':
    unittest.main()
