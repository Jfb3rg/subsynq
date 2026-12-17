"""Library history, saved review and bounded local preview tests with disposable data."""
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import extra_details as details
import extra_library as extra
import extra_preview as preview
import jobs
import server


class ExtraViewTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)/'extra'
        self.root.mkdir()
        self.file = self.root/'A & B.mp4'
        self.file.write_bytes(b'fake')
        self.db = self.root.parent/'test.db'
        jobs.initialize_jobs(self.db)
        self.item = dict(kind='media', name=self.file.name, path=str(self.file), ai_sv_exists=True,
                         ai_sv_path=str(self.file.with_suffix('.ai.sv.srt')), size_bytes=4,
                         mtime_ns=self.file.stat().st_mtime_ns)
        self.key = extra.media_key(self.item['path'])
        self.job = dict(id=14, status='completed', media_size_bytes=4,
                        media_mtime_ns=self.item['mtime_ns'], output_path=self.item['ai_sv_path'])
        with sqlite3.connect(self.db) as db:
            db.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT)')
            db.execute("INSERT INTO metadata VALUES('library_scan',?)", (json.dumps({'items':[self.item]}),))
            db.execute("INSERT INTO metadata VALUES('instance_id','here')")
        preview._cache.clear()
        self.addCleanup(preview._cache.clear)

    def test_kind_override_never_bypasses_physical_mount_or_other_view(self):
        item = dict(self.item, kind='movie')
        with sqlite3.connect(self.db) as db:
            db.execute("UPDATE metadata SET value=? WHERE key='library_scan'", (json.dumps({'items':[item]}),))
            for kind in ('episode','media','invalid'):
                self.assertFalse(details.lookup(db, {self.key}, self.root, kind))
            self.assertFalse(details.lookup(db, {self.key}, self.root/'outside', 'movie'))
            record = details.lookup(db, {self.key}, (self.root/'movies',self.root), 'movie')[self.key]
            self.assertEqual(record['mount'], self.root)

    def test_explicit_groups_only(self):
        for name, group in (('Movie.Trailer.1.1080p.mp4', 'trailers'), ('Movie - Behind the Scenes.mp4', 'bonus'),
                            ('Extended Family.mp4', 'other'), ('Trailers/Test.mp4', 'trailers'),
                            ('Name - Director’s Cut.mp4', 'versions'), ('Trailer Park.mp4', 'other')):
            self.assertEqual(extra.category(dict(path=name)), group, name)

    def test_lookup_rechecks_scan_and_rejects_non_extra_ids(self):
        with sqlite3.connect(self.db) as db:
            for keys in ({'../outside'}, {self.item['path']}, {f'{i:024x}' for i in range(25)}):
                with self.assertRaises(ValueError):
                    details.lookup(db, keys, self.root)
            self.assertIn(self.key, details.lookup(db, {self.key}, self.root))
            other = dict(self.item, path='/movies/film.mp4')
            db.execute("UPDATE metadata SET value=? WHERE key='library_scan'",
                       (json.dumps({'items':[dict(self.item, kind='movie'), other]}),))
            self.assertFalse(details.lookup(db, {self.key, extra.media_key(other['path'])}, self.root))

    def test_review_is_bound_to_matching_report_and_current_export(self):
        path = details.doubtful_report.report_path(self.root, 14)
        path.parent.mkdir()
        def state(**job):
            return details.review(self.root, self.item, dict(self.job, **job))
        self.assertEqual(state(), 'unrated')
        self.assertEqual(state(status='cancelled'), '')
        self.assertEqual(state(status='quality_failed'), 'rejected')
        path.write_text('broken')
        self.assertEqual(state(), 'unrated')
        for change, expected in (({},'approved'), (dict(job_id=13),'unrated'), (dict(rows=[{}]),'uncertain'),
                                 (dict(media_name='other'),'unrated'), (dict(rows=None),'unrated'),
                                 (dict(quality_checks=[dict(status='unresolved')]),'uncertain'),
                                 (dict(no_speech_clips=[dict(kind='no_speech')]),'approved')):
            data = dict(job_id=14, media_name=self.item['name'], rows=[])
            path.write_text(json.dumps({**data, **change}))
            self.assertEqual(state(), expected)
        self.assertEqual(state(media_size_bytes=5), 'unrated')
        self.assertEqual(state(output_path='old'), 'unrated')

    def test_language_switch_warnings_cannot_receive_approval(self):
        path = details.doubtful_report.report_path(self.root, 14)
        path.parent.mkdir()
        for state, checks, expected in (
                ('unavailable', [], 'uncertain'),
                ('complete', [dict(status='unclear')], 'uncertain'),
                ('complete', [dict(status='proposed', word_check_result='unclear')], 'uncertain'),
                ('complete', [dict(status='proposed', word_check_result='timed', used_for_routing=True)], 'approved')):
            report = dict(job_id=14, media_name=self.item['name'], rows=[], switch_report=dict(status=state, checks=checks))
            path.write_text(json.dumps(report))
            self.assertEqual(details.review(self.root, self.item, self.job), expected)

    def test_history_pages_do_not_mix_titles_or_guess_elapsed_time(self):
        with sqlite3.connect(self.db) as db:
            db.row_factory = sqlite3.Row
            for i in range(12):
                db.execute("INSERT INTO subtitle_jobs(id,media_path,media_name,status,model,created_at,updated_at) "
                           "VALUES(?,?,?,'completed','A','old','new')",
                           (i+1, self.item['path'] if i else 'other', self.item['name']))
            def page(before):
                return details.history(db, self.root, self.item, before, str)
            info = dict(attempts=[dict(elapsed_ms=3245, outcome='completed', events=[dict(model='B')])])
            with patch.object(details.job_performance, 'load', return_value=info):
                first = page(100)
            self.assertEqual(first['jobs'][0]['elapsed'], 3245)
            self.assertEqual(first['jobs'][0]['models'], ['A','B'])
            second = page(first['before'])
            self.assertIsNone(second['before'])
            self.assertIsNone(second['jobs'][0]['elapsed'])
            self.assertEqual([j['id'] for j in first['jobs']+second['jobs']], list(range(12,1,-1)))

    def test_thumbnail_cache_hits_still_verify_file_and_do_not_decode_when_busy(self):
        with patch.object(preview, 'frame', return_value=b'jpeg') as frame:
            with self.assertRaises(preview.Busy):
                preview.thumbnail(self.item, self.root, lambda: True)
            self.assertEqual(preview.thumbnail(self.item, self.root, lambda: False), b'jpeg')
            self.assertEqual(preview.thumbnail(self.item, self.root, lambda: True), b'jpeg')
            self.file.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                preview.thumbnail(self.item, self.root, lambda: False)
            frame.assert_called_once()

    def test_no_symlinks_or_parent_traversal(self):
        link = self.root/'link'
        link.symlink_to(self.root, target_is_directory=True)
        alias = self.root/'alias.mp4'
        alias.symlink_to(self.file)
        for file in (alias, link/self.file.name, self.root/'..'/'extra'/self.file.name, self.root.parent/'outside.mp4'):
            with self.assertRaises((ValueError, OSError)):
                preview.thumbnail(dict(self.item, path=str(file)), self.root, lambda: False)

    def test_queued_work_defers_new_previews(self):
        jobs.enqueue_job(self.db, self.item['path'], self.item['name'])
        with patch.object(server, 'DATABASE', self.db), patch.dict(server.scan_state.LIBRARY_ROOTS, media=str(self.root)):
            with self.assertRaises(preview.Busy):
                server.extra_resource('thumb', {'ids':[self.key]})

    def test_decoder_timeout_releases_gate_and_cache_is_bounded(self):
        with patch.object(preview, 'frame', side_effect=subprocess.TimeoutExpired('ffmpeg', 5)):
            self.assertEqual(preview.thumbnail(self.item, self.root, lambda: False), b'')
        with self.assertRaises(preview.Busy):
            preview.thumbnail(self.item, self.root, lambda: True)
        with patch.object(preview, 'frame', return_value=b'jpeg'):
            self.assertEqual(preview.thumbnail(self.item, self.root, lambda: False), b'jpeg')
            for i in range(78):
                f = self.root/f'{i}.mp4'
                f.write_bytes(b'fake')
                preview.thumbnail(dict(self.item, path=str(f), mtime_ns=f.stat().st_mtime_ns), self.root, lambda: False)
        self.assertEqual(len(preview._cache), 72)

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg required')
    def test_real_synthetic_video_returns_small_jpeg_and_preserves_input(self):
        subprocess.run(['ffmpeg','-nostdin','-v','error','-f','lavfi','-i','testsrc2=s=480x270:d=2',
                        '-threads','1','-c:v','mpeg4','-y',str(self.file)], check=True)
        info = self.file.stat()
        item = dict(self.item, size_bytes=info.st_size, mtime_ns=info.st_mtime_ns, probe={'duration_seconds':2})
        data = preview.thumbnail(item, self.root, lambda: False)
        self.assertTrue(data.startswith(b'\xff\xd8') and data.endswith(b'\xff\xd9'))
        self.assertLessEqual(len(data), preview.MAX_JPEG)
        self.assertEqual(self.file.stat().st_mtime_ns, info.st_mtime_ns)
        self.assertEqual(os.listdir(self.root), [self.file.name])
