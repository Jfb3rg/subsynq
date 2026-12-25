from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import wave, hashlib, unittest
import worker, specialist_reread, cloud_runtime
from e0_harness import ROUTES


def trial(route, language, text, alternate, calls=1):
    device = ROUTES[route]
    backend = "cpu" if device == "cpu" else "cuda"
    with TemporaryDirectory() as d:
        folder = Path(d)
        audio = specialist_reread.clip_path(dict(id=77), dict(id=1, start=0., end=len(text.split()), source=text), folder)
        with wave.open(str(audio), "w") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            stream.writeframes(bytes(32000))
        payload = audio.read_bytes()
        common = dict(
            source_sha256=hashlib.sha256(payload).hexdigest(),
            source_bytes=len(payload),
            status="ok",
            response_schema="model-response-v1",
            device=backend,
            generator_exhausted=True,
            transcribe_calls=1,
        )
        qwen = dict(
            common, model="qwen3-asr", role="qwen-identify", language="English", text=alternate, time_source="none"
        )
        cloud = dict(
            common,
            model="large-v2", revision="a"*40,
            role="clip",
            language=language,
            time_source="whisper",
            samples=16000,
            sample_rate=16000,
            segments=[dict(text=alternate, words=[])],
            language_probability=0.9,
            duration=1.0,
        )
        cloud["transcribe_calls"] = calls
        if route == "cloud_gpu":
            model = worker.RemoteCloudWhisperModel("http://stub.invalid", "test", "large-v2")
            model.runtime_state["installed"] = True
        else:
            model = SimpleNamespace(
                model=SimpleNamespace(device=backend),
                transcribe=lambda *a, **kw: (
                    [SimpleNamespace(text=alternate, words=[])],
                    SimpleNamespace(language=language),
                ),
            )
        job = dict(id=77)
        row = dict(
            id=1,
            source=text, start=0., end=len(text.split()),
            source_reader="parakeet-en-v2",
            source_language="en",
            asr_words=[dict(text=w, start=i, end=i + 0.8) for i, w in enumerate(text.split())],
        )
        with (
            patch("model_revisions.expected", return_value=("a"*40, "installed")),
            patch("model_pause.choices", return_value={"whisper-large-v2": False}),
            patch.multiple(
                worker,
                STANDARD_PIPELINE=True,
                LANGUAGE_READERS=True,
                MODEL_JOB=SimpleNamespace(device=device),
                QWEN_ASR_URL="http://stub.invalid",
                qwen_request_json=lambda *a, **k: qwen,
                qwen_health=lambda: True,
                check_cancelled=lambda *a: None,
                require_active_model=lambda *a, **k: None,
            ),
            patch.object(cloud_runtime, "request", return_value=cloud),
            patch("word_check.local_gpu_block", return_value=None),
            patch("word_check.qwen_on_gpu", return_value=True),
        ):
            record = dict(
                id=row['id'], start=row['start'], end=row['end'], current=text, reader=row['source_reader'], native_rows=[dict(row)],
                second_reader=specialist_reread.second_reading(worker, job, row, device, folder, {"model": model}),
                qwen_reader=specialist_reread.qwen_reading(worker, job, row, device, folder),
            )
            changed = specialist_reread.apply_vote(worker, job, [row], row, record)
            return changed, row["source"], record


class SourceProtection(unittest.TestCase):
    def test_vote_on_all_devices(self):
        for route in ROUTES:
            for requested, proposed, observed, allowed in (
                ("car", "card", "en", True),
                ("car", "card", "es", False),
                ("car", "card", None, False),
                ("fifteen dollars", "fifty dollars", "en", False),
                ("15 dollars", "15 euros", "en", False),
                ("15", "50", "en", False),
            ):
                with self.subTest(route=route, observed=observed, proposed=proposed):
                    original = f"I need the {requested} today."
                    alternative = f"I need the {proposed} today."
                    changed, after, record = trial(route, observed, original, alternative)
                    self.assertEqual(changed, allowed, record)
                    self.assertEqual(after, alternative if allowed else original)

    def test_written_numbers_preserve_script_and_language(self):
        from meaning_guard import meaning_change
        self.assertIn("number", meaning_change("tres kroner", "3 kroner", "da"))
        self.assertEqual(meaning_change("tres kroner", "60 kroner", "da"), [])
        self.assertEqual(meaning_change("tres euros", "3 euros", "es"), [])
        self.assertIn("number", meaning_change("十五元", "五十元", "zh"))
        self.assertIn("number", meaning_change("十五円", "五十円", "ja"))
        self.assertIn("number", meaning_change("½ kg", "¼ kg", "en"))

    def test_distinct_currency_codes_and_ordinary_words(self):
        from meaning_guard import meaning_change
        for first, second in (('sek', 'nok'), ('nok', 'dkk'), ('cad', 'aud'), ('öre', 'cents')):
            self.assertIn('number', meaning_change('15 ' + first, '15 ' + second))
        self.assertEqual(meaning_change('I trie to go', 'I try to go'), [])

    def test_bool_is_not_a_valid_call_count(self):
        changed, after, record = trial("cloud_gpu", "en", "I need the car today.", "I need the card today.", True)
        self.assertFalse(changed)
        self.assertIn("CUDA", record["second_reader"]["error"])
