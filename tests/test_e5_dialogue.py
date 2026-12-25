from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

from chinese_reader import observed_switches
from language_readers import reader_for, GENERALIST, timed_rows
from short_gaps import recover_short_gaps
from spanish_reader import complete_uncovered, attach_alternatives
from language_evidence import decide_evidence
import worker


def decision(lang, text, *, strict=True, vad=True, witness=None, probability=0.01, **extra):
    unit = dict(
        start=2.0,
        end=3.0,
        strict_vad_speech=strict,
        vad_speech=vad,
        status='unresolved',
        whisper=dict(language=lang, probability=0.9),
        **extra,
    )
    heard = dict(
        qwen=text if witness is None else witness, v2=text, v2_no_speech_prob=probability, v2_language=lang
    )
    return decide_evidence(unit, {lang: dict(specialist=text)}, heard)


class Dialogue(unittest.TestCase):
    def test_short_and_credit_like_dialogue_with_speech_support(self):
        for lang, text in [
            ('sv', 'Ja!'),
            ('es', 'Sí!'),
            ('zh', '快走！'),
            ('en', 'Thanks for watching my dog.'),
            ('de', 'Untertitel einschalten, bitte.'),
            ('zh', '请打开字幕。'),
        ]:
            for strict in (True, False):
                with self.subTest(lang=lang, text=text, strict=strict):
                    self.assertEqual(decision(lang, text, strict=strict)['status'], 'candidate')

    def test_no_insertion_on_noise_silence_singing_and_disagreement(self):
        for kw in [
            dict(strict=False, vad=False),
            dict(probability=0.95),
            dict(singing_only=True),
            dict(witness='No!'),
            dict(music_evidence={'music': 0.98}),
            dict(probability=None),
        ]:
            self.assertNotEqual(decision('sv', 'Ja!', **kw)['status'], 'candidate')
        for s in ('Subtitles by Example', 'Thanks for watching!', 'Untertitel', '字幕', 'Textning av Test'):
            self.assertNotEqual(decision('en', s)['status'], 'candidate')

    def test_music_with_dialogue_is_not_music_only(self):
        self.assertEqual(decision('es', 'Sí!', background_music=True)['language'], 'es')

    def test_empty_partial_full_and_repeated_spanish(self):
        def read(reader):
            items = [
                dict(text=t, start=a, end=a + 0.25)
                for t, a in [('Buenos', 0.2), ('días.', 0.5), ('No', 3.0), ('vayas.', 3.3)]
            ]
            return timed_rows(
                dict(text='Buenos días. No vayas.', items=items),
                dict(start=0.0, end=6.0, reader=dict(id=reader), language='es'),
            )

        alternatives = read('ctc-spanish-mx')
        for size in range(3):
            rows = read('whisper-spanish')[:size]
            record = dict(language='es', owner_start=0.0, owner_end=6.0, status='timed', rows=list(rows))
            for _ in range(2):
                complete_uncovered([record], rows, alternatives, {})
            self.assertEqual([r['source'] for r in rows], ['Buenos días.', 'No vayas.'])
            self.assertEqual(sum(r['source_reader'] == 'ctc-spanish-mx' for r in rows), 2 - size)
        bad = dict(alternatives[0], asr_words=[dict(text='Buenos días.', start=0.2, end=0.2)])
        rows = []
        complete_uncovered([record], rows, [bad], {})
        self.assertEqual(rows, [])

    def test_native_ctc_keeps_real_time_source(self):
        alt = dict(
            source_alignment='ctc:ctc-spanish-mx@fixture', asr_words=[dict(text='otro', start=1.0, end=1.5)]
        )
        row = dict(start=1.0, end=1.5, source_reader='whisper-spanish', source='uno')
        (result,) = attach_alternatives([row], dict(spanish_alternative_rows=[alt]))
        self.assertEqual(result['_spanish_candidate']['source_alignment'], alt['source_alignment'])

    def test_verified_foreign_speech_in_chinese_audio(self):
        for lang, label, text in [
            ('en', 'English', 'Hello!'),
            ('ja', 'Japanese', '行こう！'),
            ('ko', 'Korean', '안녕!'),
        ]:
            for device in ('cpu', 'nvidia-cuda', 'cloud-gpu'):
                with self.subTest(lang=lang, device=device), tempfile.TemporaryDirectory() as d:
                    record = dict(
                        start=1.0,
                        end=5.0,
                        owner_start=1.0,
                        owner_end=5.0,
                        language='zh',
                        reader=dict(id='sensevoice-chinese'),
                        reading=dict(
                            language_observations=[
                                dict(start=0.0, end=1.0, language='zh'),
                                dict(start=2.0, end=3.0, language=lang),
                            ]
                        ),
                    )
                    observations = list(observed_switches([record, record]))
                    self.assertEqual(len(observations), 1)
                    self.assertEqual(observations[0]['start'], 3.0)
                    routing = dict(observed_switches=observations, strict_speech=[dict(start=3.0, end=4.0)])
                    rows = [dict(start=1.0, end=2.0, source='你好', source_language='zh')]
                    audio = Path(d) / 'pcm.wav'
                    with wave.open(str(audio), 'wb') as wav:
                        wav.setparams((1, 2, 16000, 0, 'NONE', ''))
                        wav.writeframes(bytes(5 * 32000))
                    models = Mock()
                    models.qwen.return_value = dict(language=label, text=text)
                    decoded = dict(text=text, items=[dict(text=text, start=0.1, end=0.8)])
                    with (
                        patch('short_gaps.read_window', return_value=decoded) as read,
                        patch.object(worker, 'check_cancelled'),
                        patch.object(worker, 'update_job'),
                        patch.object(worker, 'release_cloud_gpu_memory'),
                    ):
                        for _ in range(2):
                            recover_short_gaps(
                                worker, {'id': 1}, None, models, device, audio, routing, rows, {}, d
                            )
                    self.assertEqual(read.call_count, 1)
                    self.assertEqual(read.call_args.args[4], device)
                    self.assertEqual(read.call_args.args[6]['reader'], reader_for(lang) or GENERALIST)
                    self.assertEqual([r['source'] for r in rows], ['你好', text])
                    self.assertEqual(rows[1]['start'], 3.1)

    def test_real_evidence_route_rereads_before_accepting_a_stock_phrase(self):
        from test_language_evidence import RouteTests
        from types import SimpleNamespace

        text = 'Thanks for watching my dog.'
        for device in ('cpu', 'cloud-vast', 'nvidia-cuda'):
            native = Mock()
            native.model.device = 'cuda'
            native.model.model_is_loaded = False
            native.transcribe.return_value = (
                [SimpleNamespace(text=text, no_speech_prob=0.02)],
                SimpleNamespace(language='en', language_probability=0.9),
            )
            with (
                self.subTest(device=device),
                tempfile.TemporaryDirectory() as d,
                patch.object(worker, 'NATIVE_CUDA_ENABLED', True),
                patch.object(worker, 'gpu_health', return_value=dict(status='ready', device_id='nvidia-cuda')),
                patch.object(worker, 'QWEN_ASR_URL', 'http://test.invalid'),
                patch.object(worker, 'qwen_health', return_value=dict(status='ready', device='cuda')),
                patch.object(worker, 'require_active_model'),
                patch.object(worker.native_whisper, 'load_model', return_value=native),
            ):
                regions, job, calls = RouteTests().run_route(
                    folder=d,
                    device=device,
                    spec={'en': text},
                    qwen_unhinted=text,
                    v2_unhinted=text,
                    v2_nsp=0.02,
                    v2_language='en',
                )
                self.assertEqual([r['language'] for r in regions], ['en'])
                self.assertEqual(job['language_routing']['units'][0]['basis'], 'word_evidence')
                self.assertIn(None, calls['qwen'])
                if device == 'nvidia-cuda':
                    native.transcribe.assert_called_once()
                    native.model.unload_model.assert_called_once()
                else:
                    self.assertIn(None, calls['v2'])
