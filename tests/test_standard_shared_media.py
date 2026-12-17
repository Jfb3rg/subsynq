import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
import worker
import library
import jobs
import subtitle_paths
import subtitle_cleanup


class SharedMediaTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.movies, self.tv = self.root/'movies', self.root/'tv'
        self.outputs = self.root/'subtitles'
        for directory in (self.movies, self.tv, self.outputs):
            directory.mkdir()
        self.media = self.movies/'Film.mkv'
        self.media.write_bytes(b'unchanged media fixture')
        self.original = self.media.with_suffix('.ai.sv.srt')
        self.original.write_text('original SubSynq subtitle')
        self.database = self.root/'state.db'
        with sqlite3.connect(self.database) as db:
            db.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)')
        jobs.initialize_jobs(self.database)
        env = patch.dict(os.environ, {'SUBSYNQ_OUTPUT_MODE': 'preview', 'SUBSYNQ_OUTPUT_ROOT': str(self.outputs)})
        roots = patch.object(subtitle_paths, 'MEDIA_ROOTS', (self.movies, self.tv))
        for change in (env, roots):
            change.start()
            self.addCleanup(change.stop)

    def write(self, language='sv'):
        with patch.object(worker, 'DATABASE', self.database), patch.object(worker, 'update_job'):
            return worker.write_srt({'id': 77}, self.media,
                                    [{'id': 0, 'start': 0, 'end': 1, language: 'Hej.'}],
                                    target_key=language)

    def test_writer_keeps_original_media_and_sidecars_unchanged(self):
        output = self.write()
        self.assertEqual(output, self.media.with_name('Film.mkv.preview.ai.sv.srt'))
        self.assertIn('Hej.', output.read_text())
        self.assertEqual(self.original.read_text(), 'original SubSynq subtitle')
        self.assertEqual(self.media.read_bytes(), b'unchanged media fixture')
        with self.assertRaises(FileExistsError):
            self.write()
        self.assertEqual(self.write('en').name, 'Film.mkv.preview.ai.en.srt')

    def test_scan_ignores_other_devs_ai_and_refreshes_own_output_on_cache_hit(self):
        probe = lambda path: {'status': 'ok', 'tracks': []}
        initial = library.scan_library([self.movies], probe=probe)
        self.assertFalse(initial[0]['ai_sv_exists'])
        self.write()
        stamp = self.movies.stat().st_mtime_ns
        state = {'mtime_ns': stamp, 'files': [str(self.media)], 'subdirs': []}
        rescanned = library.scan_library([self.movies], probe=probe, previous=initial,
                                         directories={str(self.movies): state})
        self.assertTrue(rescanned[0]['ai_sv_exists'])
        self.assertEqual(Path(rescanned[0]['ai_sv_path']), self.media.with_name('Film.mkv.preview.ai.sv.srt'))
        self.assertEqual(self.original.read_text(), 'original SubSynq subtitle')

    def test_delete_can_only_remove_the_experiments_output(self):
        output = self.write()
        with self.assertRaises(ValueError):
            jobs.delete_subtitle_now(self.database, str(self.media), self.media.name,
                                     str(self.original), roots=(self.movies, self.tv))
        with patch.object(worker, 'DATABASE', self.database), self.assertRaises(ValueError):
            worker.remove_existing_subtitle({'output_path': str(self.original)}, self.media)
        jobs.delete_subtitle_now(self.database, str(self.media), self.media.name,
                                 str(output), roots=(self.movies, self.tv))
        self.assertFalse(output.exists())
        self.assertEqual(self.original.read_text(), 'original SubSynq subtitle')

    def test_identical_names_and_different_video_formats_have_distinct_outputs(self):
        inputs = [self.movies/'Film.mkv', self.movies/'Film.mp4', self.tv/'Film.mkv']
        targets = [subtitle_paths.subtitle_candidates(p)[0] for p in inputs]
        self.assertEqual(len(set(targets)), 3)

    def test_symlink_and_path_traversal_cannot_escape_outputs(self):
        self.media.with_name('Film.mkv.preview.ai.sv.srt').symlink_to(self.original)
        for path in [self.media, self.movies/'..'/'outside.mkv', self.root/'outside.mkv']:
            with self.subTest(path=path), self.assertRaises(ValueError):
                subtitle_paths.subtitle_candidates(path)

    def test_normal_pipeline_still_writes_beside_video(self):
        with patch.dict(os.environ, {'SUBSYNQ_OUTPUT_MODE': ''}):
            self.assertEqual(subtitle_paths.subtitle_candidates(self.media)[0], self.original)

    def test_cleanup_scan_trash_and_restore_only_touch_standard_sidecars(self):
        own = self.write()
        scan = subtitle_cleanup.scan_srt([self.movies])
        self.assertEqual([item['path'] for item in scan], [str(own)])
        self.assertFalse(scan[0]['orphan'])
        trash = self.root/'trash'
        batch, moved, failed = subtitle_cleanup.trash_files([self.original, own], [self.movies], trash)
        self.assertEqual(moved, 1)
        self.assertEqual(len(failed), 1)
        restored, skipped = subtitle_cleanup.restore_batch(batch, [self.movies], trash)
        self.assertEqual(restored, 1)
        self.assertFalse(skipped)
        self.assertTrue(own.exists())
        self.assertEqual(self.original.read_text(), 'original SubSynq subtitle')

    def test_imported_trash_manifest_cannot_restore_over_a_normal_subtitle(self):
        import hashlib
        batch = self.root/'trash'/'20261117-010203'
        batch.mkdir(parents=True)
        backup = batch/'backup.srt'
        backup.write_text('must not overwrite original')
        (batch/'manifest.json').write_text(json.dumps({'files': [{
            'original': str(self.original), 'trashed': str(backup), 'rewrapped': True,
            'written_sha': hashlib.sha256(self.original.read_text().encode()).hexdigest()}]}))
        restored, skipped = subtitle_cleanup.restore_batch(batch.name, [self.movies], batch.parent)
        self.assertEqual(restored, 0)
        self.assertEqual(len(skipped), 1)
        self.assertEqual(self.original.read_text(), 'original SubSynq subtitle')


if __name__ == '__main__':
    unittest.main()
