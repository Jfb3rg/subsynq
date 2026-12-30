import contextlib
import sqlite3
import threading
import time
import unittest
from unittest.mock import Mock, patch

import cloud_lease as ledger
import cloud_operation
import test_579_lease as rentals
import test_586_publication as published
import worker as w

LOST = 'Molnservern kan inte längre verifieras.'
STOP = 'Avbruten av användaren'
connect = sqlite3.connect


@contextlib.contextmanager
def locked(path):
    with contextlib.closing(connect(path, timeout=5)) as holder:
        holder.execute('BEGIN EXCLUSIVE')
        try:
            with patch('sqlite3.connect', side_effect=lambda name, **options: connect(name, **{**options, 'timeout': .01})):
                yield
        finally:
            holder.rollback()


class Rented(unittest.TestCase):
    def setUp(self):
        c = self.c = rentals.LeaseTests()
        self.addCleanup(c.doCleanups)
        c.setUp()
        server = c.ready()
        server.update(expires=time.time()+7200, base_url='https://remote.invalid/x', tls_context=None, cloud_models=[])
        self.enterContext(patch.multiple(w, DATABASE=c.path, CONFIG=c.root, HARDWARE=c.root/'hardware.json', _CONTROL=c.control,
                                         _KEPT_CLOUD=server, STANDARD_PIPELINE=True, LANGUAGE_READERS=True, _CLAIMS={},
                                         _UNSAVED_ENDS={}, MODEL_JOB=threading.local()))
        self.unload = self.enterContext(patch.object(w, 'unload_cloud_models', return_value=True))
        self.enterContext(patch.object(w, 'cloud_server_is_ready', return_value=True))
        with ledger.write(c.path) as db:
            db.executemany("""INSERT INTO subtitle_jobs(id,media_path,media_name,status,created_at,updated_at,execution_mode)
                              VALUES(?,?,'test','queued','now','now',?)""",
                           [(7, '/synthetic/first', 'cloud-gpu'), (8, '/synthetic/next', 'cloud-gpu'), (9, '/synthetic/local', 'cpu')])

    def lease(self):
        with ledger.write(self.c.path) as db:
            return ledger.current(db)

    def row(self, job_id=7):
        with contextlib.closing(connect(self.c.path)) as db:
            return db.execute('SELECT status,message FROM subtitle_jobs WHERE id=?', (job_id,)).fetchone()

    def request_stop(self, job_id=7):
        with contextlib.closing(connect(self.c.path)) as db, db:
            db.execute("UPDATE subtitle_jobs SET status='cancel_requested' WHERE id=?", (job_id,))

    def claimed(self):
        job = w.claim_job()
        self.assertEqual(job['id'], 7)
        w.MODEL_JOB.device = 'cloud-vast'
        return job


class Order(Rented):
    def test_a_stop_goes_before_a_lost_server_and_both_are_told(self):
        self.claimed()
        self.c.control.unsafe.set()
        with self.assertRaisesRegex(RuntimeError, LOST) as caught:
            w.check_cancelled(7)
        self.assertNotIsInstance(caught.exception, w.JobCancelled)
        self.request_stop()
        with self.assertRaises(w.JobCancelled) as caught:
            w.check_cancelled(7)
        self.assertTrue(str(caught.exception).startswith(STOP))
        self.assertIn(LOST, str(caught.exception))
        w.MODEL_JOB.device = 'cpu'
        with self.assertRaises(w.JobCancelled) as caught:
            w.check_cancelled(7)
        self.assertEqual(str(caught.exception), STOP)

    def test_a_locked_database_does_not_hide_the_lost_server(self):
        self.claimed()
        with locked(self.c.path):
            with self.assertRaises(sqlite3.OperationalError):
                w.check_cancelled(7)
            self.c.control.unsafe.set()
            with self.assertRaisesRegex(RuntimeError, LOST):
                w.check_cancelled(7)

    def test_the_end_is_stored_once_whatever_else_has_failed(self):
        for status in ('failed', 'quality_failed', 'cancelled'):
            with self.subTest(status):
                self.doCleanups()
                self.setUp()
                self.claimed()
                self.c.control.unsafe.set()
                self.request_stop()
                w.end_job(7, status, 'anslutningen bröts')
                state, message = self.row()
                self.assertEqual((state, message.count('anslutningen bröts')), ('cancelled', 1))
                self.assertEqual(STOP in message, status != 'cancelled')
                w.end_job(7, 'failed', 'ett senare städfel')
                self.assertEqual(self.row(), (state, message))

    def test_a_job_row_that_is_gone_does_not_stop_the_worker(self):
        self.claimed()
        self.c.control.unsafe.set()
        with contextlib.closing(connect(self.c.path)) as db, db:
            db.execute('DELETE FROM subtitle_jobs WHERE id=7')
        w.end_job(7, 'failed', 'fel')

    def test_an_unknown_error_at_the_end_is_kept_and_does_not_block_other_jobs(self):
        self.claimed()
        with patch.object(w.publication, 'settle_end', side_effect=ValueError('oväntat')):
            w.end_job(7, 'failed', 'fel')
            self.assertTrue(w.save_pending_ends())
            self.assertIn(w.claim_key(7), w._UNSAVED_ENDS)
        w.save_pending_ends()
        self.assertEqual((self.row(), w._UNSAVED_ENDS), (('failed', 'fel'), {}))

    def test_a_warning_that_cannot_be_stored_never_ends_the_reading(self):
        job = self.claimed()
        with w.watch_track(job) as watching, locked(self.c.path):
            watching.on_warning('Molnets läsning står stilla.')

    def test_the_unconfirmed_stop_blocks_reuse_and_says_nothing_about_the_rental(self):
        job = self.claimed()
        job['_cloud_started'] = True
        answers = iter([{'state': 'running'}])

        def server(base, path, data=None, headers=None, **options):
            import json
            if path.endswith(('register', 'status')):
                state = next(answers, None)
                if state:
                    self.request_stop()
                    return dict(state, operation=json.loads(data)['operation'], generation='g')
            raise cloud_operation.CloudRequestError('Ingen kontakt.')
        clock = iter(range(10**6))
        audio = self.c.root/'a.wav'
        audio.write_bytes(b'x')
        with patch.object(cloud_operation, '_clock', side_effect=lambda: next(clock)), patch.object(cloud_operation, '_sleep'), \
                self.assertRaises(w.JobCancelled) as caught, w.watch_track(job):
            cloud_operation.run(server, 'b', 'r', audio, size=1, digest='0'*64, options={}, role='full')
        self.assertTrue(self.c.control.unsafe.is_set())
        w.finish_cloud_chain(job, 'vast', 'cuda', 81, 'unused', None, True)
        self.unload.assert_not_called()
        self.assertEqual(self.lease()['phase'], 'closing')
        message = w.end_message(job, caught.exception)
        self.assertTrue(message.startswith(STOP))
        self.assertIn('spärrad', message)
        self.assertNotIn('stängd', message)


class Loop(Rented):
    def run_main(self, work, pause):
        names = ('wait_for_database', 'gpu_health', 'set_hardware', 'preflight_job', 'prepare_asr_job', 'finish_model_job',
                 'require_active_model', 'emergency_subtitle', 'mark_source_retry', 'resource_refresh_loop', 'start_measurement',
                 'opensubtitles_request_loop', 'run_cloud_session', 'refresh_resource_usage')
        self.unhandled = None
        with patch.multiple(w, **{name: Mock() for name in names}, work=Mock(side_effect=work),
                            cloud_chain_endpoints=Mock(return_value=contextlib.nullcontext()),
                            vram_recorder=Mock(return_value=contextlib.nullcontext()),
                            defer_primary_model=Mock(return_value=True),
                            select_job_hardware=Mock(return_value=(None, False))), \
                patch.object(w, 'job_hardware_preference', side_effect=lambda default, job=None: (
                    'cpu' if job and job['execution_mode'] == 'cpu' else 'cloud-vast')), \
                patch.object(w, 'hardware_preference', return_value='cpu'), \
                patch.object(w.local_engine_guard, 'waiting', return_value=False), \
                patch.object(w.translation_session, 'maintain'), patch('signal.signal'), \
                patch.dict('os.environ', SUBSYNQ_MODEL_AUTODOWNLOAD='0'), \
                patch.object(w.time, 'sleep', pause), self.assertRaises(KeyboardInterrupt):
            w.main()

    def test_stop_lost_server_and_locked_database_give_one_outcome_and_the_next_local_job_runs(self):
        for cancelled in (True, False):
            with self.subTest(cancelled=cancelled):
                self.doCleanups()
                self.setUp()
                done, ends, lock = [], [], None
                real = w.update_job

                def work(job, *args):
                    nonlocal lock
                    done.append(job['id'])
                    if job['id'] != 7:
                        w.end_job(job['id'], 'completed', 'klar')
                        return
                    if cancelled:
                        self.request_stop()
                    self.c.control.unsafe.set()
                    lock = locked(self.c.path)
                    lock.__enter__()
                    w.check_cancelled(job['id'])

                def pause(seconds):
                    nonlocal lock
                    if lock:
                        self.assertEqual(done, [7])
                        lock.__exit__(None, None, None)
                        lock = None
                    elif not w._UNSAVED_ENDS:
                        raise KeyboardInterrupt

                def update(job_id, status, *args, **values):
                    result = real(job_id, status, *args, **values)
                    if job_id == 7 and status in w.publication.ENDED:
                        ends.append(status)
                    return result
                with patch.object(w, 'update_job', update):
                    self.run_main(work, pause)
                status, message = self.row()
                self.assertEqual(status, 'cancelled' if cancelled else 'failed')
                self.assertEqual((STOP in message, message.count(LOST)), (cancelled, 1))
                self.assertEqual((len(ends), done), (1, [7, 9]))
                self.assertEqual((self.row(9)[0], self.row(8)[0]), ('completed', 'queued'))
                self.assertEqual(self.lease()['phase'], 'closing')
                self.unload.assert_not_called()

    def test_a_return_that_fails_does_not_leave_the_loop(self):
        def work(job, *args):
            if job['id'] == 7:
                raise w.JobCancelled(STOP)
            w.end_job(job['id'], 'completed', 'klar')

        def pause(seconds):
            raise KeyboardInterrupt
        with patch.object(w, 'release_lease', side_effect=ValueError('oväntat')):
            self.run_main(work, pause)
        self.assertEqual((self.row()[0], self.row(9)[0]), ('cancelled', 'completed'))


class Kept(published.Base):
    def test_a_published_text_survives_a_lost_server_and_a_locked_database(self):
        self.claim()
        self.publish()
        w.MODEL_JOB.device = 'cloud-vast'
        self.addCleanup(setattr, w.MODEL_JOB, 'device', None)
        control = Mock()
        control.unsafe.is_set.return_value = True
        with patch.object(w, '_CONTROL', control):
            with self.lock():
                self.end('failed', LOST)
                self.assertFalse(w.save_pending_ends())
            self.assertTrue(w.save_pending_ends())
        self.assertEqual(self.row()['status'], 'completed')
        self.assert_file()


if __name__ == '__main__':
    unittest.main()
