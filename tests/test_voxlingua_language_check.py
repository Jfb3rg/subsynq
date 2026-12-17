import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import wave

sys.path[:0] = ['/app', '/ai']
import qwen_languages


def wav_bytes(seconds=1.):
    out = io.BytesIO()
    with wave.open(out, 'wb') as wav:
        wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        wav.writeframes(bytes(int(32000*seconds)))
    return out.getvalue()


def clip(raw=None):
    raw = raw or wav_bytes()
    return {'audio': base64.b64encode(raw).decode(), 'sha256': hashlib.sha256(raw).hexdigest()}


def fake_files(folder, content=b'abc'):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    table = {}
    for name in ('classifier.ckpt', 'hyperparams.yaml'):
        (folder/name).write_bytes(content + name.encode())
        data = content + name.encode()
        table[name] = (len(data), hashlib.sha256(data).hexdigest())
    return table


class PinnedFilesTests(TestCase):
    def test_the_real_pins_name_one_revision_and_five_files_with_sha256(self):
        self.assertEqual(len(qwen_languages.VOXLINGUA_REVISION), 40)
        self.assertEqual(set(qwen_languages.VOXLINGUA_FILES),
                         {'classifier.ckpt', 'embedding_model.ckpt', 'hyperparams.yaml', 'label_encoder.txt', 'normalizer.ckpt'})
        self.assertTrue(all(len(digest) == 64 for _, digest in qwen_languages.VOXLINGUA_FILES.values()))
        self.assertTrue(all('torch' not in package for package in qwen_languages.VOXLINGUA_PACKAGES))

    def test_files_are_valid_only_with_exact_size_and_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            table = fake_files(folder)
            with patch.object(qwen_languages, 'VOXLINGUA_FILES', table):
                self.assertTrue(qwen_languages.voxlingua_files_valid(folder))
                (Path(folder)/'classifier.ckpt').write_bytes(b'tampered!')
                self.assertFalse(qwen_languages.voxlingua_files_valid(folder))
                (Path(folder)/'classifier.ckpt').unlink()
                self.assertFalse(qwen_languages.voxlingua_files_valid(folder))


class FolderTests(TestCase):
    def test_locally_the_model_manager_owns_the_files_and_nothing_is_ever_fetched(self):
        with tempfile.TemporaryDirectory() as root:
            local = Path(root)/'hf-files'/'speechbrain--lang-id-voxlingua107-ecapa'
            table = fake_files(local)
            provision = Mock()
            with patch.object(qwen_languages, 'VOXLINGUA_FILES', table):
                self.assertEqual(qwen_languages.voxlingua_folder(local, Path(root)/'hf-files', Path(root)/'rented', provision), local)
                (local/'classifier.ckpt').write_bytes(b'broken')
                with self.assertRaisesRegex(RuntimeError, 'modellhanteraren'):
                    qwen_languages.voxlingua_folder(local, Path(root)/'hf-files', Path(root)/'rented', provision)
            provision.assert_not_called()

    def test_a_rented_server_without_the_local_folder_fetches_the_pinned_files_once(self):
        with tempfile.TemporaryDirectory() as root:
            table = fake_files(Path(root)/'source')
            rented = Path(root)/'rented'

            def provision(target):
                import shutil
                shutil.copytree(Path(root)/'source', target)
                return target
            fetch = Mock(side_effect=provision)
            with patch.object(qwen_languages, 'VOXLINGUA_FILES', table):
                first = qwen_languages.voxlingua_folder(Path(root)/'none', Path(root)/'no-hf-files', rented, fetch)
                second = qwen_languages.voxlingua_folder(Path(root)/'none', Path(root)/'no-hf-files', rented, fetch)
            self.assertEqual(first, second)
            self.assertEqual(fetch.call_count, 1)
            self.assertTrue(str(first).endswith(qwen_languages.VOXLINGUA_REVISION))

    def test_provisioning_checks_every_downloaded_file_against_its_pin(self):
        with tempfile.TemporaryDirectory() as root:
            table = {'a.bin': (3, hashlib.sha256(b'abc').hexdigest())}
            served = {'value': b'abc'}

            def opener(url, timeout):
                self.assertIn(qwen_languages.VOXLINGUA_REVISION, url)
                return io.BytesIO(served['value'])
            with patch.object(qwen_languages, 'VOXLINGUA_FILES', table):
                target = qwen_languages.voxlingua_provision(Path(root)/'x'/'folder', opener)
                self.assertEqual((target/'a.bin').read_bytes(), b'abc')
                served['value'] = b'abd'
                with self.assertRaisesRegex(RuntimeError, 'SHA256'):
                    qwen_languages.voxlingua_provision(Path(root)/'x'/'other', opener)
                self.assertFalse((Path(root)/'x'/'other').exists())


class BatchTests(TestCase):
    def classifier(self, answers):
        calls = iter(answers)
        return lambda folder, device: (lambda samples: next(calls))

    def test_the_batch_returns_labels_and_probabilities_bound_to_the_audio_hash_and_never_text(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/'result.json'
            raw = wav_bytes()
            ready = Mock()
            code = qwen_languages.run_voxlingua(
                [clip(raw), clip(raw)], out, 'cpu',
                make_classifier=self.classifier([('en: English', .46, 'cy: Welsh', .33), ('sv: Swedish', .9, 'no: Norwegian', .05)]),
                folder_for=lambda: Path(folder), ready=ready)
            self.assertEqual(code, 0)
            ready.assert_called_once_with()
            result = json.loads(out.read_text())
            self.assertEqual((result['status'], result['device'], result['model']), ('ok', 'cpu', 'speechbrain/lang-id-voxlingua107-ecapa'))
            self.assertEqual([r['language'] for r in result['languages']], ['en', 'sv'])
            self.assertEqual(result['languages'][0]['second'], 'cy')
            self.assertEqual(result['languages'][0]['source_sha256'], hashlib.sha256(raw).hexdigest())
            self.assertEqual(result['languages'][0]['samples'], 16000)
            self.assertFalse(any(key in result for key in ('text', 'items', 'words')))

    def test_a_wrong_hash_or_a_bad_window_stops_before_any_model_work(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/'result.json'
            ready = Mock()
            with self.assertRaises(ValueError):
                qwen_languages.run_voxlingua([{**clip(), 'sha256': 'wrong'}], out, 'cpu', ready=ready)
            with self.assertRaises(ValueError):
                qwen_languages.run_voxlingua([clip(wav_bytes(31))], out, 'cpu', ready=ready)
            ready.assert_not_called()
            self.assertFalse(out.exists())

    def test_a_missing_runtime_or_model_stops_the_check_instead_of_guessing(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/'result.json'
            with self.assertRaisesRegex(RuntimeError, 'saknas'):
                qwen_languages.run_voxlingua([clip()], out, 'cpu', ready=Mock(side_effect=RuntimeError('SpeechBrain saknas')))
            with self.assertRaisesRegex(RuntimeError, 'modellhanteraren'):
                qwen_languages.run_voxlingua([clip()], out, 'cpu', ready=Mock(),
                                             folder_for=Mock(side_effect=RuntimeError('modellhanteraren hämtar den')))
            self.assertFalse(out.exists())

    def test_the_request_mode_runs_the_third_model_without_ever_loading_qwen(self):
        with tempfile.TemporaryDirectory() as folder:
            request = Path(folder)/'request.json'
            out = Path(folder)/'result.json'
            request.write_text(json.dumps({'mode': 'voxlingua', 'clips': [clip()]}))
            load_model = Mock()
            with patch.object(qwen_languages, 'run_voxlingua', return_value=0) as third:
                self.assertEqual(qwen_languages.run(str(request), str(out), '', load_model, 'cpu', 'Qwen/Qwen3-ASR-1.7B'), 0)
            third.assert_called_once()
            load_model.assert_not_called()

    def test_a_language_hint_is_still_refused_in_both_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            request = Path(folder)/'request.json'
            request.write_text(json.dumps({'mode': 'voxlingua', 'clips': [clip()]}))
            with self.assertRaises(ValueError):
                qwen_languages.run(str(request), str(Path(folder)/'o.json'), 'sv', Mock(), 'cpu', 'x')


@patch.object(qwen_languages, 'NEEDS_YAML_CLIB', False)
class RuntimeTests(TestCase):
    def test_locally_a_missing_speechbrain_is_an_error_and_nothing_is_installed(self):
        run = Mock()
        with tempfile.TemporaryDirectory() as root, self.assertRaisesRegex(RuntimeError, 'avbild'):
            qwen_languages.voxlingua_ready(Path(root), run)
        run.assert_not_called()

    def test_a_rented_server_installs_the_pinned_packages_and_a_matching_torchaudio(self):
        run = Mock()
        fake_torch = SimpleNamespace(__version__='2.9.1+cu126', version=SimpleNamespace(cuda='12.6'))
        with patch.dict(sys.modules, {'torch': fake_torch, 'torchaudio': None}), self.assertRaises(ImportError):
            qwen_languages.voxlingua_ready(Path('/definitely/not/here'), run)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(len(commands), 2)
        self.assertEqual(commands[0][-3:], list(qwen_languages.VOXLINGUA_PACKAGES))
        self.assertIn('--no-deps', commands[0])
        self.assertIn('torchaudio==2.9.1', commands[1])
        self.assertIn('https://download.pytorch.org/whl/cu126', commands[1])
