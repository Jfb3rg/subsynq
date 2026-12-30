import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import music_check
import jobs
import language_packs
import model_pause
import subtitle_publication as pub
import worker
from subtitle_paths import subtitle_candidates


OLD = '1\n00:00:00,000 --> 00:00:01,000\nGammal.\n'
NEW = '1\n00:00:00,000 --> 00:00:01,000\nNy.\n'


class Publication(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.media = self.root / 'clip.mkv'
        self.media.write_bytes(b'video')
        self.db = self.root / 'test.db'
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        for ctx in (patch.dict(os.environ, SUBSYNQ_OUTPUT_MODE='preview'),
                    patch('subtitle_paths.MEDIA_ROOTS', (self.root,)),
                    patch.multiple(worker, DATABASE=self.db, CONFIG=self.root, STANDARD_PIPELINE=True)):
            self.stack.enter_context(ctx)
        self.target, self.legacy = subtitle_candidates(self.media)
        self.en = subtitle_candidates(self.media, 'en')[0]
        self.target.write_text(OLD)
        jobs.initialize_jobs(self.db)
        with pub.connection(self.db) as db:
            db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)")
            db.execute("INSERT INTO metadata VALUES ('library_scan',?)",
                       (json.dumps({'items': [{'path': str(self.media)}]}),))

    def start(self, replace=True):
        if replace:
            job_id = jobs.enqueue_restart(self.db, str(self.media), 'clip', str(self.target))
        else:
            job_id = jobs.enqueue_job(self.db, str(self.media), 'clip')
        self.job = {'id': job_id, 'media_path': str(self.media), 'audio_choice': {'index': 3}}
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_jobs SET status='writing' WHERE id=?", (job_id,))
        pub.preflight(self.db, self.job, self.media)

    def publish(self, lang='sv', text=NEW):
        return pub.publish(self.db, self.job, self.media, lang, text, 1, worker.JobCancelled)

    def latest(self):
        return jobs.latest_jobs(self.db)[str(self.media)]

    def test_repeat_migration_and_review_evidence(self):
        self.start()
        for _ in range(2):
            jobs.initialize_jobs(self.db)
        zero = pub.review_summary([{'id': i} for i in range(5)], 'once', [{'ids': [1], 'status': 'reviewer_error'}])
        self.assertEqual(zero, dict(mode='once', reviewed=0, planned=5))
        self.job['review_counts'] = {'sv': zero}
        self.publish()
        with pub.connection(self.db) as db:
            row = db.execute("SELECT * FROM subtitle_outputs").fetchone()
            self.assertEqual((row['language'], row['track'], row['reviewed'], row['planned']), ('sv', 3, 0, 5))
            self.assertEqual(row['state'], 'published')
            self.assertIsNone(row['temporary'])
        self.assertEqual(self.target.read_text(), NEW)
        self.assertFalse(list(self.root.glob('*.part')))

    def test_old_english_belongs_to_old_video(self):
        self.start()
        self.publish()
        self.publish('en')
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_jobs SET status='completed'")
        self.media.write_bytes(b'new video')
        self.start()
        self.publish()
        states = []
        for text in (None, NEW.replace('.', '!')):
            if text:
                self.publish('en', text)
            with pub.connection(self.db) as db:
                item = json.loads(db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()[0])['items'][0]
            states.append((item['ai_sv_state'], item['ai_en_state'], self.en.read_text() == NEW))
        self.assertEqual(states, [('current', 'stale', True), ('current', 'current', False)])

    def test_controlled_restart_does_not_remove_before_gpu_failure(self):
        self.start()
        with patch.object(worker, 'NATIVE_CUDA_ENABLED', True), patch.object(worker, 'gpu_health', return_value=None):
            with self.assertRaises(RuntimeError):
                worker.select_job_hardware(self.job, worker.native_whisper.DEVICE_ID)
        self.assertEqual(self.target.read_text(), OLD)

    def test_external_change_during_exchange_retains_displaced_copy(self):
        self.start()
        original = pub._swap
        def race(temp, target, replace):
            target.write_bytes(b'external')
            original(temp, target, replace)
        with patch.object(pub, '_swap', race), self.assertRaises(ValueError):
            self.publish()
        self.assertEqual(next(self.root.glob('*.part')).read_bytes(), b'external')
        worker.recover_interrupted_jobs()
        self.assertEqual(self.latest()['status'], 'failed')

    def test_legacy_and_current_are_one_logical_target(self):
        self.target.rename(self.legacy)
        self.target = self.legacy
        self.start()
        self.publish()
        self.assertEqual(self.legacy.read_text(), NEW)
        self.assertFalse(subtitle_candidates(self.media)[0].exists())

    def test_dual_names_symlink_and_incomplete_old_output_are_protected(self):
        self.legacy.write_text(OLD)
        with self.assertRaises(FileExistsError):
            self.start()
        self.legacy.unlink()
        self.target.write_bytes(b'partial')
        with self.assertRaises(FileExistsError):
            self.publish()
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_jobs SET status='failed'")
        with self.assertRaises(ValueError):
            self.start()
        self.target.unlink()
        self.target.symlink_to(self.media)
        with self.assertRaises(ValueError):
            self.start()
        self.assertEqual(self.media.read_bytes(), b'video')

    def test_new_target_is_exclusive_even_after_last_check(self):
        self.target.unlink()
        self.start(False)
        original = pub._swap
        def race(temp, target, replace):
            target.write_bytes(b'external')
            original(temp, target, replace)
        with patch.object(pub, '_swap', race), self.assertRaises(FileExistsError):
            self.publish()
        self.assertEqual(self.target.read_bytes(), b'external')

    def test_video_changed_under_an_active_job(self):
        self.start()
        self.media.write_bytes(b'replaced video')
        with self.assertRaises(ValueError):
            self.publish()
        self.assertEqual(self.target.read_text(), OLD)

    def test_prepare_io_failures_never_truncate_final_name(self):
        self.start()
        def partial(temp, *args):
            temp.touch(exist_ok=False)
            args[-1](temp.stat().st_ino)
            temp.write_bytes(NEW.encode()[:10])
            raise OSError(28, 'no space')
        for method, effect in [('_stage', partial), ('_swap', PermissionError()), ('_swap', OSError(95, 'unsupported'))]:
            with self.subTest(method=method), patch.object(pub, method, side_effect=effect), self.assertRaises(OSError):
                self.publish()
            self.assertEqual(self.target.read_text(), OLD)
            self.assertFalse(list(self.root.glob('*.part')))
        for text in ('broken', NEW.replace('01,000', '00,000'), NEW + '\n' + NEW):
            with self.assertRaises(ValueError):
                self.publish(text=text)
        self.publish()

    def test_cancel_between_languages_and_recover_twice(self):
        self.start()
        self.publish()
        jobs.request_cancel(self.db, self.job['id'], str(self.media))
        with self.assertRaises(worker.JobCancelled):
            self.publish('en')
        for _ in range(2):
            worker.recover_interrupted_jobs()
            self.assertEqual(self.latest()['status'], 'cancelled')
            self.assertIn('Svenska klar · Engelska avbruten', self.latest()['message'])
            self.assertEqual(self.target.read_text(), NEW)
            self.assertFalse(self.en.exists())

    def test_identical_contents_and_english_pending_survive_two_restarts(self):
        self.target.chmod(0o640)
        self.start()
        self.job['_english_requested'] = True
        with patch.object(pub, '_finish', side_effect=RuntimeError('stop')), self.assertRaises(RuntimeError):
            self.publish(text=OLD)
        for _ in range(2):
            worker.recover_interrupted_jobs()
            self.assertIn('Svenska klar · Engelska avbruten', self.latest()['message'])
            self.assertEqual(self.latest()['status'], 'completed')
            self.assertEqual(self.target.stat().st_mode & 0o777, 0o640)
            self.assertEqual(self.target.read_text(), OLD)
            self.assertFalse(list(self.root.glob('*.part')))

    def test_stale_scan_cannot_hide_or_resurrect_a_published_file(self):
        self.start()
        self.publish()
        item = {'path':str(self.media), 'ai_sv_exists':False}
        with pub.connection(self.db) as db:
            pub.annotate(db, [item])
            self.assertTrue(item['ai_sv_exists'])
            self.assertEqual(item['ai_sv_state'], 'current')
            self.target.unlink()
            pub.annotate(db, [item])
            self.assertFalse(item['ai_sv_exists'])
            self.assertIsNone(item['ai_sv_path'])

    def test_no_exchange_support_never_overwrites_an_existing_target(self):
        self.start()
        with patch.object(pub.ctypes, 'CDLL', return_value=object()), self.assertRaises(OSError):
            self.publish()
        self.assertEqual(self.target.read_text(), OLD)
        with patch.object(pub.ctypes, 'CDLL', return_value=object()):
            self.publish('en')
        self.assertEqual(self.en.read_text(), NEW)
        self.assertFalse(list(self.root.glob('*.part')))

    def test_link_exchange_crashes_preserve_old_or_install_new_once(self):
        for point in ('probe', 'moved', 'linked', 'unlinked', 'returned'):
            with self.subTest(point=point):
                self.target.write_text(OLD)
                self.start()
                child = subprocess.run([sys.executable, '-B', '-c', CRASH, str(self.db), str(self.media),
                                        str(self.job['id']), point, NEW], timeout=15)
                self.assertEqual(child.returncode, 77)
                for _ in range(2):
                    worker.recover_interrupted_jobs()
                    installed = point not in ('probe', 'moved')
                    self.assertEqual(self.target.read_text(), NEW if installed else OLD)
                    self.assertEqual(self.latest()['status'], 'completed' if installed else 'queued')
                    self.assertFalse(list(self.root.glob('.subsynq-*')))
                with pub.connection(self.db) as db:
                    db.execute("UPDATE subtitle_jobs SET status='failed' WHERE status='queued'")

    def test_link_exchange_never_clobbers_a_late_writer(self):
        self.start()
        link = os.link

        def race(source, dest, **kwargs):
            if dest == self.target:
                self.target.write_text('external')
            link(source, dest, **kwargs)

        with patch.object(pub, '_swap', side_effect=lambda a, b, replace: pub._link_swap(a, b)), \
                patch.object(os, 'link', race), self.assertRaises(ValueError):
            self.publish()
        for _ in range(2):
            worker.recover_interrupted_jobs()
            self.assertEqual(self.target.read_text(), 'external')
            self.assertEqual(next(self.root.glob('*.swap/previous')).read_text(), OLD)
            self.assertEqual(next(self.root.glob('*.part')).read_text(), NEW)
            self.assertEqual(self.latest()['status'], 'failed')

    def test_no_hard_links_leaves_approved_target_in_place(self):
        self.start()
        with patch.object(pub, '_swap', side_effect=lambda a, b, replace: pub._link_swap(a, b)), \
                patch.object(os, 'link', side_effect=PermissionError), self.assertRaises(PermissionError):
            self.publish()
        self.assertEqual(self.target.read_text(), OLD)
        self.assertFalse(list(self.root.glob('.subsynq-*')))

    def test_verified_files_can_be_reconciled_after_device_changes_on_remount(self):
        self.start()
        child = subprocess.run([sys.executable, '-B', '-c', CRASH, str(self.db), str(self.media),
                                str(self.job['id']), 'swapped', NEW], timeout=15)
        self.assertEqual(child.returncode, 77)
        old_id = json.loads(pub.video_id(self.media))
        old_id[:2] = [-1, -1]
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_outputs SET video=?", (json.dumps(old_id),))
        worker.recover_interrupted_jobs()
        self.assertEqual(self.latest()['status'], 'completed')
        self.assertEqual(self.target.read_text(), NEW)
        self.assertFalse(list(self.root.glob('*.part')))

    def test_open_journal_prevents_early_model_work_and_deletion(self):
        self.start()
        child = subprocess.run([sys.executable, '-B', '-c', CRASH, str(self.db), str(self.media),
                                str(self.job['id']), 'prepared', NEW], timeout=15)
        self.assertEqual(child.returncode, 77)
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_jobs SET status='failed'")
        with self.assertRaisesRegex(ValueError, 'stämmas av'):
            pub.preflight(self.db, self.job, self.media)
        with self.assertRaisesRegex(ValueError, 'stämmas av'):
            jobs.enqueue_job(self.db, str(self.media), self.media.name)
        with self.assertRaisesRegex(ValueError, 'stämmas av'):
            jobs.delete_subtitle_now(self.db, str(self.media), self.media.name, str(self.target), [self.root])
        self.assertEqual(self.target.read_text(), OLD)

    def test_temporary_storage_error_preserves_journal_until_next_recovery(self):
        for point in ('prepared', 'swapped', 'registered'):
            with self.subTest(point=point):
                self.target.write_text(OLD)
                self.start()
                child = subprocess.run([sys.executable, '-B', '-c', CRASH, str(self.db), str(self.media),
                                        str(self.job['id']), point, NEW], timeout=15)
                self.assertEqual(child.returncode, 77)
                with patch.object(pub, 'locked', side_effect=OSError(5, 'temporary')):
                    self.assertEqual(worker.recover_interrupted_jobs(), {self.job['id']})
                self.assertEqual(self.latest()['status'], 'writing')
                self.assertEqual({self.target.read_text(), *(p.read_text() for p in self.root.glob('*.part'))},
                                 {OLD, NEW})
                for _ in range(2):
                    self.assertFalse(worker.recover_interrupted_jobs())
                    self.assertEqual(self.latest()['status'], 'queued' if point == 'prepared' else 'completed')
                    self.assertEqual(self.target.read_text(), OLD if point == 'prepared' else NEW)
                    self.assertFalse(list(self.root.glob('*.part')))
                with pub.connection(self.db) as db:
                    db.execute("UPDATE subtitle_jobs SET status='failed' WHERE status='queued'")
        self.start()
        self.publish(text=OLD)
        self.assertEqual(self.target.read_text(), OLD)

    def test_crash_boundaries(self):
        for replace in (True, False):
            for point in ('stage', 'partial', 'prepared', 'swapped', 'registered', 'cleaned'):
                with self.subTest(replace=replace, point=point):
                    self.target.unlink(missing_ok=True)
                    if replace:
                        self.target.write_text(OLD)
                    self.start(replace)
                    child = subprocess.run([sys.executable, '-B', '-c', CRASH, str(self.db), str(self.media),
                                            str(self.job['id']), point, NEW], timeout=15)
                    self.assertEqual(child.returncode, 77)
                    for _ in range(2):
                        worker.recover_interrupted_jobs()
                        if point in ('swapped', 'registered', 'cleaned'):
                            self.assertEqual(self.target.read_text(), NEW)
                            self.assertEqual(self.latest()['status'], 'completed')
                        elif replace:
                            self.assertEqual(self.target.read_text(), OLD)
                        else:
                            self.assertFalse(self.target.exists())
                        self.assertFalse(list(self.root.glob('*.part')))
                    with pub.connection(self.db) as db:
                        db.execute("UPDATE subtitle_jobs SET status='failed' WHERE status='queued'")

    def test_disabled_pack_bad_status_and_music_pause(self):
        (self.root / 'models-status.json').write_text('{')
        status = language_packs.load(self.root)
        for device in ('cpu', 'nvidia-cuda', 'cloud-vast'):
            self.assertFalse(language_packs.reader_ready(dict(name='example'), status, device))
        candidate = dict(start=1., end=5., status='unresolved', vad_speech=False, strict_vad_speech=False,
                         word_evidence={'witness': {'qwen': 'unclear reading', 'v2': 'other words'}})
        with patch.object(model_pause, 'require', side_effect=model_pause.ModelPaused('paused')), \
                patch.object(worker.MODEL_JOB, 'model_pause_error', None, create=True):
            for remote in (None, 'endpoint'):
                _, result = music_check.check(worker, {'id': 12}, self.media, [candidate], path=self.media, remote=remote)
                self.assertTrue(result['paused'])
                worker.check_cancelled(12)


CRASH = """
import os, sys
from pathlib import Path
import subtitle_publication as pub, subtitle_paths
database, media, job, point, text = sys.argv[1:]
media = Path(media)
subtitle_paths.MEDIA_ROOTS = (media.parent,)
stage, swap, cleanup = pub._stage, pub._swap, pub._cleanup
def staged(path, *args):
    if point == 'stage': os._exit(77)
    if point == 'partial':
        path.touch(exist_ok=False)
        args[-1](path.stat().st_ino)      # the real order: create, journal the inode, then write
        path.write_bytes(b'partial')
        os._exit(77)
    return stage(path, *args)
def swapped(*args):
    if point == 'prepared': os._exit(77)
    if point in ('probe','moved','linked','unlinked','returned'):
        temp, target, _ = args
        link = os.link
        def interrupted(src, dest, **options):
            if (point == 'moved' and dest == target) or (point == 'unlinked' and dest == temp):
                os._exit(77)
            link(src, dest, **options)
            if ((point == 'linked' and dest == target) or (point == 'returned' and dest == temp)
                    or (point == 'probe' and dest.name == 'probe')):
                os._exit(77)
        os.link = interrupted
        pub._link_swap(temp, target)
    else:
        swap(*args)
    if point == 'swapped': os._exit(77)
def cleaned(*args):
    if point == 'registered': os._exit(77)
    cleanup(*args)
    if point == 'cleaned': os._exit(77)
pub._stage, pub._swap, pub._cleanup = staged, swapped, cleaned
pub.publish(database, {'id':int(job)}, media, 'sv', text, 1, RuntimeError)
"""
