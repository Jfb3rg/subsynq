"""The same outcome for a published subtitle with and without a restart. Real files and SQLite locks, synthetic text.

Lock times are scaled down together with SQLite's own time limit. SUBSYNQ_REAL_LOCKS=1 uses 1, 11 and 60 seconds."""
import contextlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import cpu_performance as performance
import cpu_recovery
import job_performance
import jobs
import subtitle_publication as pub
import worker
from subtitle_paths import subtitle_candidates

SCALE = 1 if os.environ.get('SUBSYNQ_REAL_LOCKS') == '1' else 0.02
TEXT = '1\n00:00:00,000 --> 00:00:01,000\nNy text.\n'
OTHER = '1\n00:00:00,000 --> 00:00:01,000\nNågon annans text.\n'
KLAR = 'Klar · 1 replik · 1 replik kan vara fel (se rapporten)'
connect = sqlite3.connect


def scaled(database, timeout=5, **options):
    return connect(database, timeout=timeout * SCALE, **options)


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix='subsynq-586-')
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.db = self.root / 'test.db'
        self.media = self.video('clip')
        for ctx in (patch.dict(os.environ, SUBSYNQ_OUTPUT_MODE='preview', SUBSYNQ_PIPELINE='standard',
                               SUBSYNQ_JOB_PERFORMANCE='1', SUBSYNQ_MODEL_AUTODOWNLOAD='0'),
                    patch('subtitle_paths.MEDIA_ROOTS', (self.root,)),
                    patch.dict(worker._CLAIMS, clear=True), patch.dict(worker._UNSAVED_ENDS, clear=True),
                    patch.dict(performance._unsettled, clear=True),
                    patch.multiple(worker, DATABASE=self.db, CONFIG=self.root, HARDWARE=self.root / 'hardware.json',
                                   ALLOWED_ROOTS=(self.root,), STANDARD_PIPELINE=True, _CONTROL=None)):
            self.enterContext(ctx)
        self.addCleanup(lambda: performance.finish(self.db))
        jobs.initialize_jobs(self.db)
        with self.sql() as db:
            db.execute('CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT)')
            db.execute("INSERT INTO metadata VALUES ('instance_id','test')")
        self.target, self.legacy = subtitle_candidates(self.media)
        self.en = subtitle_candidates(self.media, 'en')[0]

    def video(self, name):
        folder = self.root / name
        folder.mkdir()
        path = folder / f'{name}.mkv'
        path.write_bytes(b'video ' + name.encode())
        return path

    @contextlib.contextmanager
    def sql(self):
        with contextlib.closing(connect(self.db, timeout=30)) as db, db:
            yield db

    def row(self, job_id=None):
        with self.sql() as db:
            db.row_factory = sqlite3.Row
            return dict(db.execute('SELECT * FROM subtitle_jobs WHERE id=?', (job_id or self.job['id'],)).fetchone())

    def states(self):
        with self.sql() as db:
            return [tuple(row) for row in db.execute('SELECT language,state FROM subtitle_outputs ORDER BY language,attempt')]

    def status(self, value):
        with self.sql() as db:
            db.execute('UPDATE subtitle_jobs SET status=? WHERE id=?', (value, self.job['id']))

    def claim(self, media=None):
        jobs.enqueue_job(self.db, str(media or self.media), 'clip')
        self.job = worker.claim_job()
        pub.preflight(self.db, self.job, media or self.media)
        performance.begin(self.root, self.db, self.job, cpu_recovery.start(self.db, self.job['id']), '0.8.586')
        return self.job

    def publish(self, language='sv', text=TEXT, report=True):
        self.status('writing')
        target = pub.publish(self.db, self.job, Path(self.job['media_path']), language, text, 1, worker.JobCancelled)
        if report:
            pub.report_result(self.db, self.job['id'], language)
        return target

    def end(self, status, message):
        worker.end_job(self.job['id'], status, message)
        performance.finish(self.db)

    def complete(self, message=KLAR):
        try:
            worker.complete_job(self.job['id'], message, output_path=str(self.target))
        except worker.JobCancelled as error:      # as in the worker loop
            worker.end_job(self.job['id'], 'cancelled', str(error))
        performance.finish(self.db)

    def die(self):
        """What a stopped process leaves behind: files and database, no memory."""
        worker._UNSAVED_ENDS.clear()
        worker._CLAIMS.clear()
        performance._unsettled.clear()
        if performance._active:
            performance._active.stop.set()
            performance._active = None

    def outcome(self, job_id=None):
        report = json.loads((self.root / f"job-performance/job-{job_id or self.job['id']}.json").read_text())
        job_performance.validate(report)
        return report['attempts'][-1]['outcome']

    @contextlib.contextmanager
    def lock(self, seconds=None, mode='IMMEDIATE'):
        """A real write lock from another connection, released after `seconds` or at the end of the block."""
        ready, stop = threading.Event(), threading.Event()

        def hold():
            with contextlib.closing(connect(self.db, timeout=30)) as db:
                db.execute('BEGIN ' + mode)
                ready.set()
                stop.wait(None if seconds is None else seconds * SCALE)
                db.rollback()
        thread = threading.Thread(target=hold)
        thread.start()
        self.assertTrue(ready.wait(10))
        try:
            with patch('sqlite3.connect', scaled):
                yield
        finally:
            stop.set()
            thread.join()

    def assert_file(self, text=TEXT):
        self.assertEqual(self.target.read_text(), text)
        self.assertEqual([p.name for p in self.target.parent.glob('.subsynq-*')], [])


class Locked(Base):
    def test_lock_without_restart_keeps_the_receipt_and_its_warnings(self):
        for seconds in (1, 11, 60):
            for mode in ('IMMEDIATE', 'EXCLUSIVE'):
                with self.subTest(seconds=seconds, mode=mode):
                    media = self.video(f'film-{seconds}-{mode}')
                    self.target = subtitle_candidates(media)[0]
                    self.claim(media)
                    self.publish()
                    before = pub.digest(self.target)
                    with self.lock(seconds, mode):
                        self.complete()
                        self.assertEqual(bool(worker._UNSAVED_ENDS), seconds > 10)
                        limit = time.monotonic() + 90
                        while worker._UNSAVED_ENDS and time.monotonic() < limit:
                            worker.save_pending_ends()
                    row = self.row()
                    self.assertEqual((row['status'], row['progress'], row['message'], row['output_path']),
                                     ('completed', 100, KLAR, str(self.target)))
                    self.assertEqual(self.outcome(), 'completed')
                    self.assertEqual(pub.digest(self.target), before)
                    worker.recover_interrupted_jobs()       # a restart afterwards changes nothing
                    self.assertEqual(self.row(), row)

    def test_lock_followed_by_process_death_gives_the_same_outcome(self):
        self.claim()
        self.publish()
        with self.lock():
            self.complete()
            self.assertFalse(worker.save_pending_ends())
        self.assertEqual(self.outcome(), 'interrupted')
        self.die()
        for _ in range(2):
            self.assertFalse(worker.recover_interrupted_jobs())
            row = self.row()
            self.assertEqual((row['status'], row['output_path']), ('completed', str(self.target)))
            self.assertIn('Svenska klar · Avstämd efter omstart', row['message'])
            self.assertEqual(self.outcome(), 'completed')
        self.assertIsNone(worker.claim_job())
        self.assertEqual(self.states(), [('sv', 'published')])
        self.assert_file()

    def test_real_process_death_during_the_lock(self):
        self.claim()
        self.status('writing')
        with contextlib.closing(connect(self.db)) as db:
            child = subprocess.Popen([sys.executable, '-B', '-c', CHILD, str(self.db), str(self.root), str(self.media),
                                      json.dumps(self.job), TEXT], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            self.addCleanup(child.stdin.close)
            self.addCleanup(child.stdout.close)
            self.assertEqual(child.stdout.readline().strip(), 'published')
            db.execute('BEGIN IMMEDIATE')
            child.stdin.write('go\n')
            child.stdin.flush()
            self.assertEqual(child.wait(30), 77)
            db.rollback()
        self.die()
        worker.recover_interrupted_jobs()
        self.assertEqual(self.row()['status'], 'completed')
        self.assert_file()

    def test_a_locked_error_after_publication_never_fails_the_text(self):
        """The reproduced fault: 'failed' with 'Svenska klar · database is locked'."""
        self.claim()
        self.publish()
        with self.lock():
            self.end('failed', 'database is locked')
            self.assertFalse(worker.save_pending_ends())
        self.assertTrue(worker.save_pending_ends())
        self.assertEqual(self.row()['status'], 'completed')
        self.assertTrue(self.row()['message'].startswith('Svenska klar · '))
        self.assertEqual(self.outcome(), 'completed')

    def test_a_later_cleaning_error_keeps_the_waiting_receipt(self):
        self.claim()
        self.publish()
        with self.lock():
            self.complete()
            self.end('failed', 'städfel')
        worker.save_pending_ends()
        self.assertEqual((self.row()['status'], self.row()['message']), ('completed', KLAR))

    def test_lock_between_exchange_and_journal(self):
        """The file is exchanged but the journal could not say so. The run settles it as a restart would."""
        for restart in (False, True):
            with self.subTest(restart=restart):
                media = self.video(f'exchange-{restart}')
                self.target = subtitle_candidates(media)[0]
                self.claim(media)
                with patch.object(pub, '_finish', side_effect=sqlite3.OperationalError('database is locked')), \
                        self.assertRaises(sqlite3.OperationalError):
                    self.publish()
                if restart:
                    self.die()
                    worker.recover_interrupted_jobs()
                else:
                    self.end('failed', 'database is locked')
                self.assertEqual((self.row()['status'], self.row()['output_path']), ('completed', str(self.target)))
                self.assertEqual(self.outcome(), 'completed')
                self.assert_file()

    def test_locked_cleaning_after_publication_is_not_an_error_of_the_file(self):
        self.claim()
        with patch.object(pub, '_settle_cleanup', side_effect=sqlite3.OperationalError('database is locked')):
            self.assertEqual(self.publish(), self.target)
        self.complete()
        self.assertEqual(self.row()['status'], 'completed')
        self.assert_file()

    def test_unpublished_failure_stays_a_failure(self):
        for status in ('failed', 'quality_failed', 'cancelled'):
            media = self.video(status)
            self.claim(media)
            with self.lock():
                self.end(status, 'orsaken')
            self.assertTrue(worker.save_pending_ends())
            self.assertEqual((self.row()['status'], self.row()['message']), (status, 'orsaken'))
            self.assertEqual(self.outcome(), status)

    def test_whole_loop_publishes_once_and_never_reads_again(self):
        jobs.enqueue_job(self.db, str(self.media), 'clip')
        published, lock, stopped = Mock(wraps=pub.publish), self.lock(), []

        def work(job, *args):
            self.job = job
            pub.preflight(self.db, job, self.media)
            self.status('writing')
            with patch.object(pub, 'publish', published):
                pub.publish(self.db, job, self.media, 'sv', TEXT, 1, worker.JobCancelled)
            pub.report_result(self.db, job['id'], 'sv')
            lock.__enter__()
            worker.complete_job(job['id'], KLAR, output_path=str(self.target))

        def pause(seconds):
            if lock and not stopped and worker._UNSAVED_ENDS:
                self.assertEqual(self.row()['status'], 'writing')
                stopped.append(True)
                lock.__exit__(None, None, None)
            elif not worker._UNSAVED_ENDS:
                raise KeyboardInterrupt
        names = ('wait_for_database', 'gpu_health', 'set_hardware', 'cleanup_orphaned_cloud_instances',
                 'retry_pending_cloud_destroys', 'reset_cloud_session_after_restart', 'run_cloud_session',
                 'expire_kept_cloud_server', 'preflight_job', 'prepare_asr_job', 'finish_model_job',
                 'require_active_model', 'emergency_subtitle', 'mark_source_retry', 'resource_refresh_loop',
                 'opensubtitles_request_loop')
        # finish_model_job is mocked, so isolate the thread's current job as well.
        with patch.multiple(worker, MODEL_JOB=threading.local(), **{name: Mock() for name in names}, work=Mock(side_effect=work),
                            hardware_preference=Mock(return_value='cpu'), defer_primary_model=Mock(return_value=True),
                            select_job_hardware=Mock(return_value=(None, False))), \
                patch.object(worker.local_engine_guard, 'waiting', return_value=False), \
                patch.object(worker.translation_session, 'maintain'), patch('signal.signal'), \
                patch.object(worker.time, 'sleep', pause), self.assertRaises(KeyboardInterrupt):
            worker.main()
            self.fail('loop ended')
        self.assertTrue(stopped)
        self.assertEqual((self.row()['status'], self.row()['message']), ('completed', KLAR))
        self.assertEqual(published.call_count, 1)
        self.assertEqual(self.outcome(), 'completed')
        self.assert_file()


class Evidence(Base):
    def both(self, change, status='completed', message=KLAR, english=False):
        """The stored outcome without and with a restart after the same change."""
        found = []
        for restart in (False, True):
            media = self.video(f'case-{len(list(self.root.iterdir()))}')
            self.target, self.legacy = subtitle_candidates(media)
            self.en = subtitle_candidates(media, 'en')[0]
            self.claim(media)
            self.publish()
            if english:
                self.publish('en')
            change(media)
            if restart:
                self.die()
                worker.recover_interrupted_jobs()
            elif status == 'completed':
                self.complete(message)
            else:
                self.end(status, message)
            found.append(self.row())
        self.assertEqual(found[0]['status'], found[1]['status'])
        return found

    def test_changed_file_is_a_conflict_and_is_left_alone(self):
        for row in self.both(lambda media: self.target.write_text(OTHER)):
            self.assertEqual(row['status'], 'failed')
            self.assertIn('Filkonflikt', row['message'])
            self.assertNotIn('Klar', row['message'])
        self.assertEqual(self.target.read_text(), OTHER)
        self.assertEqual([state for _, state in self.states()], ['conflict', 'conflict'])
        media = Path(self.job['media_path'])
        with self.assertRaisesRegex(ValueError, 'stämmas av'):
            jobs.enqueue_job(self.db, str(media), 'clip')
        pub.keep_current_file(self.db, media, 'sv')      # the user's ordinary way out still works
        self.assertEqual(self.target.read_text(), OTHER)

    def test_link_and_folder_under_the_name_are_conflicts(self):
        def link(media):
            self.target.rename(media.parent / 'elsewhere.srt')
            self.target.symlink_to(media.parent / 'elsewhere.srt')

        def folder(media):
            self.target.unlink()
            self.target.mkdir()
        for change in (link, folder):
            for row in self.both(change):
                self.assertEqual(row['status'], 'failed')
                self.assertIn('Filkonflikt', row['message'])

    def test_missing_file_is_never_reported_as_done(self):
        for row in self.both(lambda media: self.target.unlink()):
            self.assertEqual(row['status'], 'failed')
            self.assertIn(pub.MISSING, row['message'])

    def test_replaced_or_removed_video_is_a_conflict(self):
        def same_size(media):
            info = media.stat()
            media.write_bytes(media.read_bytes()[::-1])
            os.utime(media, ns=(info.st_atime_ns, info.st_mtime_ns))
        for change in (lambda media: media.write_bytes(b'another film'), same_size, lambda media: media.unlink()):
            for row in self.both(change):
                self.assertEqual(row['status'], 'failed')
                self.assertIn('Filkonflikt', row['message'])
            self.assertEqual(self.target.read_text(), TEXT)

    def test_other_known_spelling_of_the_same_text(self):
        for row in self.both(lambda media: self.target.rename(self.legacy)):
            self.assertEqual(row['status'], 'completed')
            self.assertTrue(Path(row['output_path']).is_file())

    def test_english_and_report_are_shown_on_their_own(self):
        for change, text in ((lambda media: self.en.unlink(), 'Engelska filen saknas'),
                             (lambda media: self.en.write_text(OTHER), 'Engelska har en filkonflikt'),
                             (lambda media: pub.report_result(self.db, self.job['id'], 'sv', 'OSError'),
                              'Rapporten blev inte klar')):
            for row in self.both(change, english=True):
                self.assertEqual(row['status'], 'completed')
                self.assertIn(text, row['message'])
            self.assert_file()

    def test_report_note_survives_a_long_message(self):
        self.claim()
        self.publish(report=False)
        self.complete('Klar · ' + 'x' * 600)
        self.assertEqual(len(self.row()['message']), 500)
        self.assertTrue(self.row()['message'].endswith('Rapporten hann inte sparas'))

    def test_cancellation_wins_with_and_without_restart(self):
        for status, message in (('completed', KLAR), ('failed', 'tekniskt')):
            for row in self.both(lambda media: self.status('cancel_requested'), status, message):
                self.assertEqual(row['status'], 'cancelled')
                self.assertIn('Svenska klar', row['message'])
                self.assertIn('Avbruten av användaren', row['message'])
            self.assertEqual(self.outcome(), 'cancelled')
            self.assert_file()

    def test_cancellation_while_the_receipt_waits(self):
        self.claim()
        self.publish()
        with self.lock():
            self.complete()
        self.status('cancel_requested')
        self.assertTrue(worker.save_pending_ends())
        self.assertEqual(self.row()['status'], 'cancelled')
        self.assertNotIn('tekniskt fel', self.row()['message'])
        self.assertEqual(self.outcome(), 'cancelled')

    def test_later_owner_and_final_outcomes_are_never_touched(self):
        self.claim()
        self.publish()
        with self.lock():
            self.complete()
        with self.sql() as db:
            db.execute("UPDATE subtitle_attempts SET owner='later' WHERE job_id=?", (self.job['id'],))
            db.execute("UPDATE subtitle_jobs SET status='transcribing',message='nytt försök' WHERE id=?", (self.job['id'],))
        self.target.write_text(OTHER)
        self.assertTrue(worker.save_pending_ends())
        self.assertEqual((self.row()['status'], self.row()['message']), ('transcribing', 'nytt försök'))
        self.assertEqual(self.states(), [('sv', 'published')])       # an old owner judges no files either
        with self.sql() as db:
            db.execute('UPDATE subtitle_attempts SET owner=? WHERE job_id=?', (self.job['_owner'], self.job['id']))
        self.status('deleted')
        worker.end_job(self.job['id'], 'failed', 'sent')
        self.assertEqual(self.row()['status'], 'deleted')


class Storage(Base):
    def setUp(self):
        super().setUp()


        self.enterContext(patch('subtitle_paths.MEDIA_ROOTS', tuple(
            self.root / name for name in ('clip', 'other', 'offline-False', 'offline-True',
                                          'transcribing', 'deleting', 'restarting', 'cancel_requested'))))

    def test_unreachable_storage_waits_while_other_jobs_run(self):
        first = self.claim()
        self.publish()
        away = self.root / 'away'
        self.media.parent.rename(away)
        self.complete()
        self.assertTrue(worker.save_pending_ends())      # the database is fine, so the queue may go on
        self.assertEqual(self.row()['status'], 'writing')
        self.assertIn('Väntar på lagring', self.row()['message'])

        other = self.video('other')
        self.target = subtitle_candidates(other)[0]
        self.claim(other)
        self.assertNotEqual(self.job['id'], first['id'])
        self.publish()
        self.complete()
        self.assertEqual(self.row()['status'], 'completed')
        worker.recover_interrupted_jobs()                # the broad recovery leaves the ended job alone
        self.assertEqual(self.row(first['id'])['status'], 'writing')
        self.assertIsNone(worker.claim_job())

        away.rename(self.media.parent)
        self.assertTrue(worker.save_pending_ends())
        self.assertFalse(worker._UNSAVED_ENDS)
        self.assertEqual((self.row(first['id'])['status'], self.row(first['id'])['message']), ('completed', KLAR))
        self.assertEqual(self.outcome(first['id']), 'completed')

    def test_restart_waits_for_a_published_file_too(self):
        self.claim()
        self.publish()
        self.die()
        for name in ('digest', 'video_id', 'content_proof'):
            effect = {'return_value': None} if name == 'content_proof' else {'side_effect': OSError(5, 'io')}
            with patch.object(pub, name, **effect):
                self.assertEqual(worker.recover_interrupted_jobs(), {self.job['id']})
            self.assertEqual(self.row()['status'], 'writing')
            self.assertEqual(self.states(), [('sv', 'published')])
        self.assertFalse(worker.recover_interrupted_jobs())
        self.assertEqual(self.row()['status'], 'completed')

    def test_cancel_during_unavailable_storage_after_publication(self):
        for restart in (False, True):
            media = self.video(f'offline-{restart}')
            self.target = subtitle_candidates(media)[0]
            self.claim(media)
            self.publish()
            away = self.root / f'away-{restart}'
            media.parent.rename(away)
            self.complete()
            self.status('cancel_requested')
            if restart:
                self.die()
                self.assertFalse(worker.recover_interrupted_jobs())
            else:
                self.assertTrue(worker.save_pending_ends())
            self.assertEqual(self.row()['status'], 'cancelled')
            self.assertIn('inte kontrolleras', self.row()['message'])
            self.assertNotIn('Svenska klar', self.row()['message'])
            self.assertEqual(self.outcome(), 'cancelled')
            away.rename(media.parent)
            worker.recover_interrupted_jobs()
            self.assertEqual(self.row()['status'], 'cancelled')
            self.assert_file()

    def test_empty_mount_point_is_not_a_removed_video(self):
        self.claim()
        self.publish()
        away = self.root / 'away'
        self.media.parent.rename(away)
        self.media.parent.mkdir()
        self.die()
        self.assertEqual(worker.recover_interrupted_jobs(), {self.job['id']})
        self.media.parent.rmdir()
        away.rename(self.media.parent)
        self.assertFalse(worker.recover_interrupted_jobs())
        self.assertEqual(self.row()['status'], 'completed')

    def test_recovery_never_requeues_an_ended_job(self):
        for state in ('transcribing', 'deleting', 'restarting', 'cancel_requested'):
            self.claim(self.video(state))
            self.status(state)
            with self.lock():
                self.end('failed', 'orsaken')
            worker.recover_interrupted_jobs()
            self.assertEqual(self.row()['status'], state)
            worker.save_pending_ends()
            self.assertEqual(self.row()['status'], 'cancelled' if state == 'cancel_requested' else 'failed')


class Report(Base):
    def test_only_the_same_attempt_is_settled(self):
        self.claim()
        self.publish()
        with self.lock():
            self.complete()
        path = self.root / f"job-performance/job-{self.job['id']}.json"
        data = json.loads(path.read_text())
        data['attempts'][-1]['started_at'] = '2020-01-01T00:00:00+00:00'
        path.write_text(json.dumps(data))
        worker.save_pending_ends()
        self.assertEqual(self.row()['status'], 'completed')
        self.assertEqual(self.outcome(), 'interrupted')

    def test_cancelled_before_the_second_attempt_started_measuring(self):
        self.claim()
        self.die()
        worker.recover_interrupted_jobs()
        self.assertEqual((self.row()['status'], self.outcome()), ('queued', 'interrupted'))
        worker.claim_job()
        self.status('cancel_requested')
        self.die()
        worker.recover_interrupted_jobs()
        self.assertEqual((self.row()['status'], self.outcome()), ('cancelled', 'interrupted'))

    def test_death_between_status_and_report(self):
        self.claim()
        self.publish()
        worker.complete_job(self.job['id'], KLAR)
        self.die()
        self.assertEqual(self.outcome(), 'running')
        worker.recover_interrupted_jobs()
        self.assertEqual(self.outcome(), 'completed')

    def test_report_errors_never_stop_the_outcome(self):
        self.claim()
        self.publish()
        with self.lock():
            self.complete()
        with patch.object(performance, 'write', side_effect=OSError(28, 'full')):
            self.assertTrue(worker.save_pending_ends())
        self.assertEqual(self.row()['status'], 'completed')


CHILD = """
import json, os, sqlite3, sys
from pathlib import Path
import subtitle_paths, subtitle_publication as pub, worker
database, root, media, job, text = sys.argv[1:]
job, root = json.loads(job), Path(root)
subtitle_paths.MEDIA_ROOTS = (root,)
worker.DATABASE, worker.CONFIG, worker.HARDWARE = Path(database), root, root / 'hardware.json'
worker._CLAIMS[worker.claim_key(job['id'])] = job['_owner']
target = pub.publish(worker.DATABASE, job, Path(media), 'sv', text, 1, RuntimeError)
print('published', flush=True)
sys.stdin.readline()
connect = sqlite3.connect
sqlite3.connect = lambda database, timeout=5, **options: connect(database, timeout=.05, **options)
worker.complete_job(job['id'], 'Klar', output_path=str(target))
os._exit(77 if worker._UNSAVED_ENDS and not worker.save_pending_ends() else 1)
"""


if __name__ == '__main__':
    unittest.main()
