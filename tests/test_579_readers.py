from contextlib import nullcontext
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'app'), str(ROOT / 'ai')]
import cloud_cpu_service as gateway
import cloud_full_track
import cloud_runtime
import full_track_whisper
import language_packs
import model_availability as availability
import model_files
import model_response as mr
import model_revisions
import model_status

COMMIT, OTHER = 'a1' * 20, 'b2' * 20
KB, NB = 'KBLab/kb-whisper-large', 'NbAiLab/nb-whisper-large'
CLOUD = 'cloud-vast'


def wav(path, frames=16000):
    with wave.open(str(path), 'wb') as out:
        out.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        out.writeframes(bytes(2 * frames))
    return path


def snapshot(root, name, commit=COMMIT):
    repo = Path(root) / ('models--' + model_revisions.REPOSITORIES[name].replace('/', '--'))
    folder = repo / 'snapshots' / commit
    folder.mkdir(parents=True)
    for file in ('model.bin', 'config.json', 'tokenizer.json'):
        (folder / file).write_bytes(b'x')
    (repo / 'refs').mkdir(exist_ok=True)
    (repo / 'refs' / 'main').write_text(commit)
    return repo


class Folder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class ReaderFiles(Folder):
    def setUp(self):
        super().setUp()
        self.store = self.root / 'hf-files' / 'german'
        self.store.mkdir(parents=True)
        self.data = {'config.json': b'{}', 'model.bin': b'german weights', 'tokenizer.json': b'[]'}
        self.record = {'revision': COMMIT, 'local_path': str(self.store), 'files': {
            name: {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()} for name, data in self.data.items()}}
        self.enterContext(patch.object(model_files, 'manifest', return_value={'whisper-german': self.record}))
        self.enterContext(patch.object(cloud_runtime, 'reader_records', return_value={'whisper-german': self.record}))

    def write(self, *names):
        for name in names:
            (self.store / name).write_bytes(self.data[name])

    def row(self, **changes):
        return {'id': 'whisper-german', 'name': 'german', 'optional': True, 'enabled': True, 'language': 'de',
                'state': 'present', **changes}

    def state(self, row, device, **status):
        row, = model_files.reconcile([row])
        return availability.capability(row, {'models': [row], **status}, device)

    def test_a_download_without_config_is_not_ready_anywhere(self):
        self.write('model.bin', 'tokenizer.json')
        for device in ('cpu', 'nvidia-cuda', CLOUD):
            got = self.state(self.row(), device)
            self.assertEqual((got['state'], got['preparable'], got['runnable']), ('installing', False, False), device)
        self.assertEqual(got['problems'], {'config.json': 'missing'})
        for state in ('downloading', 'pending', 'error'):
            self.assertEqual(self.state(self.row(state=state), CLOUD)['state'], 'installing')

    def test_a_complete_set_can_be_prepared_and_a_verified_copy_can_run(self):
        self.write(*self.data)
        got = self.state(self.row(), CLOUD)
        self.assertEqual((got['state'], got['source'], got['preparable'], got['runnable']), ('ready', 'local_upload', True, False))
        self.assertTrue(self.state(self.row(), 'cpu')['runnable'])
        # No local files are needed once the server has verified its own copy.
        got = self.state(self.row(state='pending'), CLOUD, cloud_readers=['whisper-german'])
        self.assertEqual((got['state'], got['source'], got['runnable']), ('ready', 'server_copy', True))
        self.assertEqual(self.state(self.row(state='pending'), 'cpu', cloud_readers=['whisper-german'])['state'], 'installing')

    def test_a_pause_or_switch_still_wins_over_a_verified_copy(self):
        for change, wanted in ((dict(paused=True), 'paused'), (dict(enabled=False), 'disabled')):
            self.assertEqual(self.state(self.row(**change), CLOUD, cloud_readers=['whisper-german'])['state'], wanted)

    def test_another_version_or_a_missing_side_file_only_blocks_the_upload(self):
        self.write('config.json', 'model.bin')
        self.assertEqual(self.state(self.row(), 'cpu')['state'], 'ready')
        self.assertEqual(self.state(self.row(), CLOUD)['state'], 'installing')
        self.write('tokenizer.json')
        (self.store / 'model.bin').write_bytes(b'newer german weights')
        self.assertEqual(self.state(self.row(), 'cpu')['state'], 'ready')
        self.assertEqual(self.state(self.row(), CLOUD)['problems'], {'model.bin': 'size'})

    def test_a_process_without_the_model_store_leaves_the_status_alone(self):
        self.record['local_path'] = str(self.root / 'absent' / 'hf-files' / 'german')
        self.assertEqual(model_files.reconcile([self.row()]), [self.row()])

    def test_the_status_snapshot_and_language_pack_use_the_same_decision(self):
        self.write('model.bin')
        catalogue = {'models': [{'id': 'whisper-german', 'name': 'german', 'optional': True, 'language': 'de'},
                                {'id': 'whisper-kb-swedish', 'name': KB, 'optional': True, 'language': 'sv'}]}
        rows = [self.row(), {'id': 'whisper-kb-swedish', 'name': KB, 'optional': True, 'language': 'sv', 'enabled': True, 'state': 'pending'}]
        (self.root / 'models.json').write_text(json.dumps(catalogue))
        (self.root / 'models-status.json').write_text(json.dumps({'models': rows}))
        (self.root / 'language-packs.json').write_text(json.dumps({'enabled': ['whisper-german', 'whisper-kb-swedish'], 'known': []}))
        loaded = model_status.load(self.root)
        self.assertEqual(language_packs.state('de', loaded, CLOUD), 'installing')
        self.assertEqual(language_packs.state('sv', loaded, CLOUD), 'ready')        # one missing specialist blocks only itself
        self.assertEqual(language_packs.state('de', availability.with_cloud_copies(loaded, {'whisper-german'}), CLOUD), 'ready')

    def test_nothing_is_sent_from_an_incomplete_or_altered_set(self):
        for name, broken in (('config.json', None), ('model.bin', b'german weightZ')):
            with self.subTest(name=name):
                self.write(*self.data)
                (self.store / name).unlink() if broken is None else (self.store / name).write_bytes(broken)
                with patch.object(cloud_runtime, 'request', return_value={'status': 'ok', 'readers': {'whisper-german': False}}) as sent:
                    with self.assertRaisesRegex(RuntimeError, name):
                        cloud_runtime.prepare_reader('https://cloud', 'whisper-german')
                sent.assert_called_once()

    def test_a_verified_copy_needs_no_local_file_and_a_complete_set_is_sent_once(self):
        with patch.object(cloud_runtime, 'request', return_value={'status': 'ok', 'readers': {'whisper-german': True}}) as sent:
            cloud_runtime.prepare_reader('https://cloud', 'whisper-german')
        sent.assert_called_once()
        self.write(*self.data)
        def answer(base, path, data=None, headers=None):
            if path == '/full/models':
                return {'status': 'ok', 'readers': {'whisper-german': False}}
            return {'status': 'ok', 'sha256': hashlib.sha256(data.read()).hexdigest()}
        with patch.object(cloud_runtime, 'request', side_effect=answer) as sent:
            cloud_runtime.prepare_reader('https://cloud', 'whisper-german')
        self.assertEqual([c.args[1].rsplit('/', 1)[-1] for c in sent.call_args_list], ['models', *self.data])


class EverySource(unittest.TestCase):
    def test_every_catalogue_model_has_exactly_one_cloud_source(self):
        for row in json.loads((ROOT / 'app/models.json').read_text())['models']:
            model = dict(row, enabled=True, paused=False, state='pending')
            uploaded = row['id'] in model_files.manifest()
            with self.subTest(model=row['id']):
                got = availability.capability(model, {'models': [model]}, CLOUD)
                self.assertEqual(got['source'], 'local_upload' if uploaded else 'server_download')
                self.assertEqual(got['state'], 'installing' if uploaded else 'ready')
                self.assertFalse(got['runnable'])
                model['state'] = 'present'
                self.assertEqual(availability.decide(model, {'models': [model]}, CLOUD), 'ready')


class Revisions(Folder):
    def test_only_a_finished_download_supplies_a_commit(self):
        repo = snapshot(self.root, KB)
        self.assertEqual(model_revisions.expected(KB, self.root), (COMMIT, 'installed'))
        self.assertEqual(model_revisions.expected(NB, self.root), (None, None))
        (repo / 'blobs').mkdir()
        (repo / 'blobs' / 'x.incomplete').write_bytes(b'')
        self.assertIsNone(model_revisions.installed(KB, self.root))
        (repo / 'blobs' / 'x.incomplete').unlink()
        (repo / 'snapshots' / COMMIT / 'config.json').unlink()
        self.assertIsNone(model_revisions.installed(KB, self.root))
        (repo / 'refs' / 'main').write_text('main')
        self.assertIsNone(model_revisions.installed(KB, self.root))

    def test_pins_are_full_commits_and_cover_only_known_readers(self):
        self.assertTrue(all(map(model_revisions.is_commit, model_revisions.PINNED.values())))
        self.assertEqual(set(model_revisions.REPOSITORIES), set(cloud_full_track.CLIP_MODELS))


class RealClipPath(Folder):
    def setUp(self):
        super().setUp()
        self.audio = wav(self.root / 'clip.wav')
        self.loaded, self.downloads, self.language, self.served = [], [], 'sv', None
        test = self

        class Model:
            def __init__(self, path, **kwargs):
                test.loaded.append(Path(path).name)
                self.model = Mock(device='cuda')

            def transcribe(self, path, **options):
                row = SimpleNamespace(start=0., end=.5, text='Hej.', words=[], no_speech_prob=.01, avg_logprob=-.1)
                return iter([row]), SimpleNamespace(duration=1., language=options.get('language') or test.language, language_probability=.9)

        def download_model(name, revision=None):
            self.downloads.append((name, revision))
            folder = self.root / 'server' / 'snapshots' / (self.served or revision)
            folder.mkdir(parents=True, exist_ok=True)
            return str(folder)

        for item in (patch.object(model_revisions, 'MODELS', self.root), patch('faster_whisper.WhisperModel', Model),
                     patch('faster_whisper.utils.download_model', download_model),
                     patch('ctranslate2.get_cuda_device_count', return_value=1), patch.dict('os.environ', {}),
                     patch.object(gateway, 'whisper_revision', None, create=True), patch.multiple(gateway, DEVICE='cuda', whisper=None, whisper_loaded=None),
                     patch.object(cloud_runtime, 'request', side_effect=self.serve),
                     patch.object(cloud_full_track, 'run_clip', side_effect=lambda audio, options, name, gw, revision=None:
                                  cloud_full_track.infer_clip(audio, options, name, gw['DEVICE'], revision))):
            self.enterContext(item)

    def serve(self, base, path, data, headers):
        handler = Mock(headers=headers, rfile=io.BytesIO(data.read()))
        cloud_full_track.handle(handler, path, {**vars(gateway), 'whisper_lock': threading.Lock(), 'track': lambda name: nullcontext()})
        code, body = handler.respond.call_args.args
        if code != 200:
            raise cloud_runtime.CloudRequestError(body['error'])
        return json.loads(json.dumps(body))

    def read(self, name, language):
        return cloud_runtime.transcribe('https://cloud', self.audio, {'language': language}, native_model=name)

    def test_swedish_and_norwegian_answers_prove_the_requested_snapshot(self):
        for name, languages in ((KB, ['sv']), (NB, ['no', 'nn'])):
            snapshot(self.root, name)
            for language in languages:
                with self.subTest(language=language):
                    got = self.read(name, language)
                    self.assertEqual(got['revision'], COMMIT)
                    self.assertEqual((got['validation']['status'], got['validation']['reasons']), ('valid', []))
                    self.assertTrue(mr.may_support_correction(got['validation']))
        self.assertEqual(self.downloads, [(KB, COMMIT), (NB, COMMIT)])      # nn reuses the Norwegian weights
        self.assertEqual(self.loaded, [COMMIT, COMMIT])

    def test_verified_catalogue_can_fill_missing_local_snapshot(self):
        for name, language in ((KB, 'sv'), (NB, 'no'), ('large-v2', 'en')):
            got = self.read(name, language)
            self.assertEqual(got['revision'], model_revisions.CLOUD_BASELINE[name])
            self.assertEqual(got['validation']['status'], 'valid')

    @patch.dict(model_revisions.CLOUD_BASELINE, {}, clear=True)
    def test_without_a_known_commit_the_answer_is_readable_but_never_evidence(self):
        for name, language in ((KB, 'sv'), (NB, 'no'), ('large-v2', 'en')):
            got = self.read(name, language)
            self.assertEqual(got['validation']['status'], 'unknown_identity')
            self.assertIn('revision_unpinned', got['validation']['reasons'])
            self.assertFalse(mr.may_support_correction(got['validation']))

    def test_a_server_that_reads_another_snapshot_never_loads_or_answers(self):
        snapshot(self.root, KB)
        self.served = OTHER
        with self.assertRaisesRegex(RuntimeError, 'version'):
            self.read(KB, 'sv')
        self.assertEqual(self.loaded, [])

    def test_the_language_boundary_holds_for_kb_and_nb(self):
        for name, language in ((KB, 'no'), (KB, 'en'), (NB, 'sv'), (NB, 'da')):
            snapshot(self.root / language, name)
            with self.subTest(name=name, language=language), patch.object(model_revisions, 'MODELS', self.root / language), \
                    self.assertRaisesRegex(RuntimeError, 'language_outside_model'):
                self.read(name, language)

    def test_a_new_commit_replaces_the_weights_and_the_same_one_is_reused(self):
        state = vars(gateway)
        first = cloud_full_track.activate_native(KB, state, COMMIT)
        self.assertIs(cloud_full_track.activate_native(KB, state, COMMIT), first)
        self.assertIsNot(cloud_full_track.activate_native(KB, state, OTHER), first)
        self.assertEqual(self.loaded, [COMMIT, OTHER])

    def test_the_primary_clip_reader_uses_the_pin(self):
        got = self.read('large-v3', 'en')
        self.assertEqual((got['revision'], got['validation']['status']), (model_revisions.PINNED['large-v3'], 'valid'))

    def test_a_malformed_or_foreign_revision_is_refused_before_inference(self):
        for name, revision in ((KB, 'main'), (KB, '../' + 'a' * 37), ('whisper-german', OTHER)):
            with self.subTest(name=name, revision=revision), self.assertRaises(ValueError), \
                    patch.object(cloud_full_track, 'manifest', return_value={'whisper-german': {'revision': COMMIT}}):
                cloud_full_track.requested_revision(SimpleNamespace(headers={'X-SubSynq-Model-Revision': revision}), name)


class ChildProcess(unittest.TestCase):
    def test_the_resident_child_is_replaced_when_the_commit_changes(self):
        started = []
        class Child(cloud_full_track.WhisperClipProcess):
            def __init__(self, name, device, revision=None):
                self.name, self.revision = name, revision
                started.append((name, revision))
            def read(self, audio, options): return {'status': 'ok'}
            def close(self): started.append('closed')
        state = {'whisper': None, 'whisper_loaded': None, 'DEVICE': 'cuda'}
        with patch.object(cloud_full_track, 'WhisperClipProcess', Child):
            for revision in (COMMIT, COMMIT, OTHER):
                cloud_full_track.run_clip('a', {}, KB, state, revision)
        self.assertEqual(started, [(KB, COMMIT), 'closed', (KB, OTHER)])


class CompleteAnswers(Folder):
    CASES = ((dict(native_model=KB), KB, 'clip', 'sv', COMMIT), (dict(native_model=NB), NB, 'clip', 'no', COMMIT),
             (dict(native_model=NB), NB, 'clip', 'nn', COMMIT), (dict(native_model='large-v2'), 'large-v2', 'clip', 'en', COMMIT),
             (dict(reader='whisper-german'), 'whisper-german', 'clip', 'de', None), ({}, 'large-v3', 'full', None, None))

    def answer(self, model, role, language, /, revision, **changes):
        data = self.audio.read_bytes()
        body = {'status': 'ok', 'response_schema': mr.SCHEMA, 'model': model, 'revision': revision, 'role': role, 'device': 'cuda',
                'time_source': 'whisper', 'source_bytes': len(data), 'source_sha256': hashlib.sha256(data).hexdigest(),
                'samples': 16000, 'sample_rate': 16000, 'transcribe_calls': 1, 'generator_exhausted': True,
                'language': language or 'sv', 'language_probability': .9, 'segments': [{'text': 'Hej.'}], **changes}
        return {key: value for key, value in body.items() if value is not None}

    def setUp(self):
        super().setUp()
        self.audio = wav(self.root / 'clip.wav')
        for name in (KB, NB, 'large-v2'):
            snapshot(self.root, name)
        self.enterContext(patch.object(model_revisions, 'MODELS', self.root))
        self.enterContext(patch.object(cloud_runtime, 'prepare_reader'))

    def outcome(self, case, **changes):
        kwargs, model, role, language, revision = case
        revision = revision or (model_files.manifest()[model]['revision'] if kwargs else model_revisions.PINNED[model])
        reply = self.answer(model, role, language, **{'revision': revision, **changes})
        with patch.object(cloud_runtime, 'request', return_value=reply), patch.object(cloud_runtime, 'full_track', return_value=reply):
            try:
                return cloud_runtime.transcribe('https://cloud', self.audio, {'language': language}, **kwargs)['validation']
            except RuntimeError:
                return None

    def test_only_a_complete_answer_supports_a_correction(self):
        fields = {'response_schema': 'v0', 'role': 'witness', 'device': 'cpu', 'time_source': 'ctc', 'source_sha256': '0' * 64,
                  'source_bytes': 1, 'samples': 15999, 'sample_rate': 8000, 'revision': OTHER, 'model': 'qwen3-asr',
                  'transcribe_calls': 2, 'generator_exhausted': False}
        for case in self.CASES:
            self.assertEqual(self.outcome(case)['status'], 'valid', case)
            for field, wrong in fields.items():
                for value in (None, wrong):
                    with self.subTest(case=case[1], language=case[3], field=field, value=value):
                        verdict = self.outcome(case, **{field: value})
                        self.assertFalse(mr.may_support_correction(verdict))
                        if verdict is not None:
                            self.assertEqual(verdict['status'], 'unknown_identity')
                        if value is not None and field != 'response_schema':
                            self.assertIsNone(verdict)      # a contradiction is refused, not merely unknown

    def test_empty_and_conflicting_answers_keep_their_own_status(self):
        for case in self.CASES[:5]:
            self.assertEqual(self.outcome(case, segments=[])['status'], 'valid_empty')
            verdict = self.outcome(case, language='fr')
            self.assertEqual((verdict['status'], verdict['language']), ('language_conflict', 'fr'))
            self.assertFalse(mr.may_vote(verdict))

    def test_a_language_map_is_valid_without_a_transcript_and_refused_with_one(self):
        def read(**changes):
            reply = self.answer('large-v3', 'inventory', None, revision=model_revisions.PINNED['large-v3'],
                                **{'segments': [], 'language_observations': [], **changes})
            with patch.object(cloud_runtime, 'full_track', return_value=reply):
                return cloud_runtime.transcribe('https://cloud', self.audio, {}, inventory_only=True)
        self.assertEqual(read()['validation']['status'], 'valid')
        for bad in ({'segments': [{'text': 'x'}]}, {'text': 'x'}, {'language_observations': None}):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                read(**bad)

    def test_old_reports_stay_readable_without_a_new_vote(self):
        self.assertIsNone(mr.verdict_of({'text': 'gammal'}))
        self.assertFalse(mr.may_support_correction(mr.verdict_of({'text': 'gammal'})))
        old = {'status': 'unknown_identity', 'reasons': ['model_missing']}
        self.assertEqual(mr.verdict_of({'validation': old}), old)

    def test_families_of_the_specialists_are_never_independent_of_whisper(self):
        from language_readers import READERS
        for reader in READERS.values():
            if reader['kind'] == 'whisper':
                self.assertEqual(mr.family(reader['name']), 'whisper', reader['name'])


class FullTrackProof(Folder):
    def test_the_whole_track_answer_names_its_snapshot_and_samples(self):
        audio = wav(self.root / 'whole.wav', 24000)
        model = Mock()
        model.model.device = 'cuda'
        model.transcribe.return_value = iter([]), SimpleNamespace(duration=1.5, language='sv', language_probability=.9, transcription_options=None)
        operation = SimpleNamespace(model_lock=lambda lock: lock, windows=lambda *a: nullcontext(), segments=lambda rows: rows)
        state = dict(vars(gateway), DEVICE='cuda', whisper=None, whisper_loaded=None, whisper_lock=threading.Lock(),
                     activate_whisper=lambda name: model, track=lambda name: nullcontext())
        with patch.object(full_track_whisper, 'capture_segment_languages', return_value=nullcontext()), \
                patch('faster_whisper.utils.download_model', return_value=f'/cache/snapshots/{COMMIT}') as cache:
            got = cloud_full_track.read_full_track(audio, audio.stat().st_size, 'sha', {}, False, state, operation)
        self.assertEqual((got['revision'], got['samples'], got['sample_rate']), (COMMIT, 24000, 16000))
        cache.assert_called_once_with('large-v3', local_files_only=True)       # proof never downloads
        with patch('faster_whisper.utils.download_model', side_effect=OSError):
            self.assertIsNone(cloud_full_track.cached_revision('large-v3'))


if __name__ == '__main__':
    unittest.main()
