import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import language_unit_cache as cache
from full_track_whisper import DECODER_PROFILE
from language_inventory import METHOD
from selected_audio import TIMELINE_PROFILE
import worker

REV = 'a' * 40
SHA = hashlib.sha256(b'pcm').hexdigest()


def fingerprint(media, total=38.):
    return {'media_path': str(media), 'size_bytes': media.stat().st_size, 'mtime_ns': media.stat().st_mtime_ns,
            'audio_track': 1, 'generation': cache.generation(media, '0:a:0'), 'duration_seconds': total, 'pause_map_profile': 'whole-track-then-silero-v1',
            'audio_clock': 'container-presentation-v1'}


def saved(source, device='cpu', revision=REV):
    data = {'status': 'complete', 'method': METHOD, 'source': source, 'execution_device': device,
            'decoder_profile': DECODER_PROFILE, 'audio_timeline': {'profile': TIMELINE_PROFILE, 'samples': 608000},
            'audio_sha256': SHA, 'languages': ['en'], 'language_observations': [],
            'pause_map': {'audio_sha256': SHA, 'strict_speech': [{'start': 1., 'end': 2.}],
                          'no_speech_detected': [{'start': 0., 'end': 1.}, {'start': 2., 'end': 38.}]},
            'generator_exhausted': True, 'duration_seconds': 38., 'transcribe_calls': 1,
            'input_scope': 'entire_selected_audio_track', 'primary_revision': revision}
    data['inventory_digest'] = cache.inventory_digest(data)
    return data


def kwargs(**extra):
    return {'method': METHOD, 'device': 'cpu', 'decoder_profile': DECODER_PROFILE,
            'timeline_profile': TIMELINE_PROFILE, 'revision': REV, 'deferred': True, **extra}


class VerifiedInventoryTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.media = Path(self.folder.name) / 'm.mkv'
        self.media.write_bytes(b'x')
        self.source = fingerprint(self.media)

    def tearDown(self):
        self.folder.cleanup()

    def test_complete_proven_map_passes(self):
        self.assertTrue(cache.verified_inventory(saved(self.source), self.source, **kwargs()))
        self.assertTrue(cache.verified_inventory(saved(self.source), self.source, **kwargs(audio_sha256=SHA)))

    def test_every_required_element_is_checked(self):
        def tamper(fn):
            data = saved(self.source)
            fn(data)
            return data
        cases = {
            'running': lambda d: d.update(status='running'),
            'track': lambda d: d['source'].update(audio_track=2),
            'method': lambda d: d.update(method='whole-track-native-v1'),
            'device': lambda d: d.update(execution_device='nvidia-cuda'),
            'decoder': lambda d: d.update(decoder_profile='other'),
            'timeline': lambda d: d['audio_timeline'].update(profile='old'),
            'revision': lambda d: d.update(primary_revision='b' * 40),
            'checksum': lambda d: d['languages'].append('fr'),
            'no-pauses': lambda d: d.pop('pause_map'),
            'pause-audio': lambda d: d['pause_map'].update(audio_sha256='c' * 64),
            'not-exhausted': lambda d: d.update(generator_exhausted=False),
            'scope': lambda d: d.update(input_scope='window'),
            'no-audio': lambda d: d.update(audio_sha256=''),
        }
        for name, fn in cases.items():
            with self.subTest(name):
                self.assertFalse(cache.verified_inventory(tamper(fn), self.source, **kwargs()))

    def test_re_digested_tampering_still_needs_matching_pause_audio(self):
        data = saved(self.source)
        data['pause_map']['audio_sha256'] = 'd' * 64
        data['inventory_digest'] = cache.inventory_digest(data)
        self.assertFalse(cache.verified_inventory(data, self.source, **kwargs()))

    def test_internal_checksum_alone_does_not_prove_changed_pcm(self):
        self.assertFalse(cache.verified_inventory(saved(self.source), self.source, **kwargs(audio_sha256='e' * 64)))

    def test_old_map_without_proof_only_on_ordinary_path(self):
        data = saved(self.source)
        del data['primary_revision'], data['inventory_digest']
        self.assertFalse(cache.verified_inventory(data, self.source, **kwargs()))
        self.assertTrue(cache.verified_inventory(data, self.source, **kwargs(deferred=False, revision=None)))
        self.assertFalse(cache.verified_inventory(saved(self.source), self.source, **kwargs(revision=None)))

    def test_garbage_never_raises(self):
        for value in (None, [], 'x', {'status': 'complete'}, {**saved(self.source), 'audio_timeline': 3}):
            self.assertFalse(cache.verified_inventory(value, self.source, **kwargs()))

    def test_disk_search_skips_newer_bad_map_and_uses_same_check(self):
        folder = Path(self.folder.name) / 'maps'
        folder.mkdir()
        good, bad = saved(self.source), saved(self.source)
        bad['languages'].append('de')
        (folder / 'job-1.json').write_text(json.dumps(good))
        (folder / 'job-2.json').write_text(json.dumps(bad))
        os.utime(folder / 'job-2.json', (2e9, 2e9))
        found = cache.find_saved_inventory(folder, self.source, **kwargs())
        self.assertEqual(found, good)
        self.assertIsNone(cache.find_saved_inventory(folder, self.source, **kwargs(audio_sha256='f' * 64)))

    def test_remote_proof_only_from_server_reader(self):
        ok = {'language_reader': {'model': 'large-v3', 'primary_revision': REV, 'loaded_from': 'snapshot'}}
        self.assertEqual(cache.remote_reader_revision(ok), REV)
        for bad in (None, {}, {'primary_revision': REV},
                    {'language_reader': {**ok['language_reader'], 'model': 'large-v2'}},
                    {'language_reader': {**ok['language_reader'], 'primary_revision': 'main'}},
                    {'language_reader': {**ok['language_reader'], 'loaded_from': 'local-guess'}}):
            self.assertIsNone(cache.remote_reader_revision(bad))


class WorkerDeferredScanTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.media = Path(self.folder.name) / 'm.mkv'
        self.media.write_bytes(b'x')
        self.source = fingerprint(self.media)
        self.maps = Path(self.folder.name) / 'maps'
        self.maps.mkdir()

    def tearDown(self):
        self.folder.cleanup()

    def scan(self, job, *, env='1', models=None):
        models = models or Mock(remote=None)
        with patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'LANGUAGE_READERS', True), \
                patch.dict(os.environ, {'SUBSYNQ_DEFER_PRIMARY': env}), \
                patch.object(cache, 'primary_revision', return_value=REV), \
                patch.object(worker, 'LANGUAGE_MAP_DIR', str(self.maps)), \
                patch.object(worker, 'require_active_model'), patch.object(worker, 'require_standard_device'), \
                patch.object(worker, 'check_cancelled'), patch.object(worker, 'update_job'), \
                patch.object(worker.subprocess, 'run', side_effect=RuntimeError('extract')) as ffmpeg, \
                patch.object(worker, 'Path', wraps=Path) as paths:
            paths.side_effect = lambda p: self.maps if p == '/config/language-maps' else Path(p)
            try:
                return worker.scan_full_language_map(job, self.media, models, 'cpu', 38., self.folder.name), models, ffmpeg
            except RuntimeError as error:
                return error, models, ffmpeg

    def test_memory_and_disk_hits_make_zero_loads(self):
        data = saved(self.source)
        result, models, ffmpeg = self.scan({'id': 7, 'audio_choice': {'index': 1}, 'language_map': copy.deepcopy(data)})
        self.assertEqual(result, data)
        models.create_whisper.assert_not_called(); ffmpeg.assert_not_called()
        (self.maps / 'job-6.json').write_text(json.dumps(data))
        result, models, ffmpeg = self.scan({'id': 7, 'audio_choice': {'index': 1}})
        self.assertEqual(result, data)
        models.create_whisper.assert_not_called(); ffmpeg.assert_not_called()

    def test_memory_map_is_as_strict_as_disk(self):
        data = saved(self.source)
        data['pause_map']['audio_sha256'] = 'd' * 64
        data['inventory_digest'] = cache.inventory_digest(data)
        result, models, ffmpeg = self.scan({'id': 7, 'audio_choice': {'index': 1}, 'language_map': data})
        self.assertIsInstance(result, RuntimeError)
        ffmpeg.assert_called_once()   # the miss goes to the single ordinary whole-track read
        models.create_whisper.assert_not_called()   # no reader is constructed before the audio exists

    def test_old_map_without_proof_is_rebuilt_when_deferred(self):
        data = saved(self.source)
        del data['primary_revision'], data['inventory_digest']
        (self.maps / 'job-6.json').write_text(json.dumps(data))
        result, _, ffmpeg = self.scan({'id': 7, 'audio_choice': {'index': 1}})
        self.assertIsInstance(result, RuntimeError)
        ffmpeg.assert_called_once()
        result, _, ffmpeg = self.scan({'id': 7, 'audio_choice': {'index': 1}}, env='0')
        self.assertEqual(result, data)
        ffmpeg.assert_not_called()

    def test_defer_switch_and_device_gate(self):
        with patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'LANGUAGE_READERS', True):
            with patch.dict(os.environ, {'SUBSYNQ_DEFER_PRIMARY': '0'}):
                self.assertFalse(worker.defer_primary_model(False))
            with patch.dict(os.environ, {'SUBSYNQ_DEFER_PRIMARY': '1'}):
                self.assertTrue(worker.defer_primary_model(False))
                with patch.object(worker, 'NATIVE_CUDA_ENABLED', False):
                    self.assertFalse(worker.defer_primary_model(True))


if __name__ == '__main__':
    unittest.main()
