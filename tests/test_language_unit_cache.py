import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import language_unit_cache as cache_module
from language_unit_cache import LanguageUnitCache

ITEM = {'context_start': 45.18, 'context_end': 48.348}
WHISPER = {'language': 'en', 'probability': .78}


class CacheTests(TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def make(self, sha='abc123', device='cpu'):
        return LanguageUnitCache(self.folder.name, sha, device)

    def test_answers_survive_a_new_object_and_are_found_by_clip_bounds(self):
        first = self.make()
        first.put(ITEM, 'qwen', {'language': 'en'})
        first.put(ITEM, 'whisper', WHISPER)
        first.save()
        second = self.make()
        self.assertEqual(second.get(ITEM, 'qwen'), {'language': 'en'})
        self.assertEqual(second.get(ITEM, 'whisper'), WHISPER)
        self.assertIsNone(second.get(ITEM, 'third'))
        self.assertIsNone(second.get({'context_start': 45.18, 'context_end': 48.0}, 'qwen'))

    def test_a_different_audio_or_device_never_shares_answers(self):
        first = self.make()
        first.put(ITEM, 'qwen', {'language': 'en'})
        first.save()
        self.assertIsNone(self.make(sha='other').get(ITEM, 'qwen'))
        self.assertIsNone(self.make(device='cuda').get(ITEM, 'qwen'))
        self.assertEqual(self.make().get(ITEM, 'qwen'), {'language': 'en'})

    def test_devices_keep_their_answers_side_by_side_in_one_file(self):
        cpu, cuda = self.make(), self.make(device='cuda')
        cpu.put(ITEM, 'qwen', {'language': 'en'})
        cpu.save()
        cuda.put(ITEM, 'qwen', {'language': 'fr'})
        cuda.save()
        self.assertEqual(self.make().get(ITEM, 'qwen'), {'language': 'en'})
        self.assertEqual(self.make(device='cuda').get(ITEM, 'qwen'), {'language': 'fr'})

    def test_another_version_a_corrupt_file_or_a_bad_entry_is_ignored_not_trusted(self):
        first = self.make()
        first.put(ITEM, 'whisper', WHISPER)
        first.save()
        path = Path(self.folder.name)/'abc123.v2.json'   # A07: separate versioned file
        data = json.loads(path.read_text())
        data['version'] = 'old'
        path.write_text(json.dumps(data))
        self.assertIsNone(self.make().get(ITEM, 'whisper'))
        path.write_text('{not json')
        self.assertIsNone(self.make().get(ITEM, 'whisper'))
        bad = self.make()
        bad.put(ITEM, 'whisper', {'language': 'en', 'probability': 7})
        bad.put(ITEM, 'whisper', {'language': None, 'probability': .5})
        self.assertIsNone(bad.get(ITEM, 'whisper'))

    def test_an_unusable_folder_or_name_disables_the_cache_without_an_error(self):
        blocked = Path(self.folder.name)/'file'
        blocked.write_text('x')
        for directory, sha in ((blocked/'sub', 'abc'), (None, 'abc'), (self.folder.name, '../escape')):
            cache = LanguageUnitCache(directory, sha, 'cpu')
            cache.put(ITEM, 'qwen', {'language': 'en'})
            cache.save()
            self.assertIsNone(LanguageUnitCache(directory, sha, 'cpu').get(ITEM, 'qwen'))
        self.assertEqual(sorted(p.name for p in Path(self.folder.name).iterdir()), ['file'])


FINGERPRINT = {'media_path': '/extra/a.mp4', 'size_bytes': 10, 'mtime_ns': 99, 'audio_track': 0, 'duration_seconds': 93.9}
CONDITIONS = dict(method='whole-track-language-inventory-v2', device='cpu', decoder_profile='profile-1', timeline_profile='timeline-1')


def saved_map(**changes):
    data = {'status': 'complete', 'method': CONDITIONS['method'], 'source': FINGERPRINT, 'execution_device': 'cpu',
            'decoder_profile': 'profile-1', 'audio_timeline': {'profile': 'timeline-1'}, 'languages': ['en'], 'audio_sha256': 'abc'}
    data.update(changes)
    return data


class SavedInventoryTests(TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def write(self, name, data, age=0):
        path = Path(self.folder.name)/name
        path.write_text(json.dumps(data))
        os.utime(path, (path.stat().st_atime-age, path.stat().st_mtime-age))

    def test_the_newest_complete_map_for_the_same_file_and_settings_is_reused(self):
        self.write('job-1.json', saved_map(languages=['old']), age=1000)
        self.write('job-2.json', saved_map(languages=['new']))
        found = cache_module.find_saved_inventory(self.folder.name, FINGERPRINT, **CONDITIONS)
        self.assertEqual(found['languages'], ['new'])

    def test_any_difference_in_file_device_method_or_profiles_means_no_reuse(self):
        for change in ({'status': 'running'}, {'source': {**FINGERPRINT, 'mtime_ns': 100}}, {'source': {**FINGERPRINT, 'audio_track': 1}},
                       {'execution_device': 'cuda'}, {'method': 'other'}, {'decoder_profile': 'profile-2'},
                       {'audio_timeline': {'profile': 'timeline-2'}}, {'audio_timeline': None}, {'audio_sha256': None}):
            with self.subTest(change=change):
                for old in Path(self.folder.name).glob('*.json'):
                    old.unlink()
                self.write('job-1.json', saved_map(**change))
                self.assertIsNone(cache_module.find_saved_inventory(self.folder.name, FINGERPRINT, **CONDITIONS))

    def test_a_missing_folder_or_a_broken_file_is_ignored(self):
        self.assertIsNone(cache_module.find_saved_inventory(Path(self.folder.name)/'none', FINGERPRINT, **CONDITIONS))
        (Path(self.folder.name)/'job-9.json').write_text('{broken')
        self.write('job-3.json', saved_map())
        self.assertEqual(cache_module.find_saved_inventory(self.folder.name, FINGERPRINT, **CONDITIONS)['languages'], ['en'])
        self.assertIsNone(cache_module.find_saved_inventory(None, FINGERPRINT, **CONDITIONS))


class SeedTests(TestCase):
    def test_answers_from_an_old_trace_are_seeded_so_the_file_can_run_again_without_models(self):
        found = [c for c in (Path('/tools/seed_language_unit_cache.py'), Path(__file__).resolve().parents[1]/'tools'/'seed_language_unit_cache.py') if c.is_file()]
        if not found:
            self.skipTest('tools/ is not mounted in this test environment')
        import importlib.util
        spec = importlib.util.spec_from_file_location('seed_tool', found[0])
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        unit = {'context_start': 1.5, 'context_end': 4.0, 'qwen': {'language': 'en', 'device': 'cpu'},
                'whisper': {'language': 'en', 'probability': .78},
                'previous_evidence': {'context_start': 1.0, 'context_end': 4.5, 'qwen': {'language': None}, 'whisper': {'language': 'en', 'probability': .3}}}
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder)
            (config/'source-transcripts').mkdir()
            (config/'source-transcripts'/'job-7.asr-trace.json').write_text(json.dumps(
                {'device': 'cpu', 'language_routing': {'audio_sha256': 'abc123', 'units': [unit]}}))
            (config/'source-transcripts'/'job-8.asr-trace.json').write_text('{broken')
            report = tool.seed(config, found[0].parents[1]/'ai' if (found[0].parents[1]/'ai').is_dir() else '/ai')
            self.assertEqual(report, [('job-7.asr-trace.json', 4)])
            cache = LanguageUnitCache(config/'language-units', 'abc123', 'cpu')
            self.assertEqual(cache.get(unit, 'whisper'), {'language': 'en', 'probability': .78})
            self.assertEqual(cache.get(unit['previous_evidence'], 'qwen'), {'language': None})
            self.assertEqual(tool.seed(config, '/ai')[0][1], 0)
