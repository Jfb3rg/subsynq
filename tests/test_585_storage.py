"""585: private, durable drafts. Real files, locks and killed processes; synthetic text, no model, no network."""
import contextlib
import fcntl
import hashlib
import os
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'app'), str(ROOT / 'ai')]
import job_attempts
import jobs
import translation_resume as tr

FILM = '/extra/provfilm.mkv'


def h(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


MEDIA, SCOPE = h('media'), h('scope')


class Base(unittest.TestCase):
    def setUp(self):
        self.config = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.config, ignore_errors=True)
        self.database = self.config / 'subsynq.db'
        jobs.initialize_jobs(self.database)
        self.store = tr.Store(self.config, self.database, 'prov')

    @contextlib.contextmanager
    def queue(self):
        with contextlib.closing(sqlite3.connect(self.database)) as db, db:
            yield db

    def job(self, status='translating', film=FILM):
        with self.queue() as db:
            stamp = datetime.now(timezone.utc).isoformat()
            return db.execute('INSERT INTO subtitle_jobs(media_path,media_name,status,created_at,updated_at) '
                              'VALUES (?,?,?,?,?)', (film, 'prov', status, stamp, stamp)).lastrowid

    def claim(self, job):
        with self.queue() as db:
            db.execute("UPDATE subtitle_jobs SET status='translating' WHERE id=?", (job,))
            return job_attempts.claim(db, job)

    def status(self, job, status, age=0):
        with self.queue() as db:
            stamp = (datetime.now(timezone.utc) - timedelta(seconds=age)).isoformat()
            db.execute('UPDATE subtitle_jobs SET status=?,updated_at=? WHERE id=?', (status, stamp, job))

    def output(self, job, language, state, attempt=1):
        with self.queue() as db:
            db.execute("INSERT OR REPLACE INTO subtitle_outputs(job_id,language,attempt,media,target,new_sha,state) "
                       "VALUES (?,?,?,?,'x','x',?)", (job, language, attempt, FILM, state))

    def begin(self, job, owner=None, target='sv', scope=SCOPE, media=MEDIA):
        return self.store.begin(job, owner or self.claim(job), media, target, scope)

    def stopped(self, text='Hej'):
        """A run that saved one answer and then stopped for a technical reason."""
        job = self.job()
        self.assertTrue(self.begin(job).put(h(1), text))
        self.status(job, 'failed')
        return job

    def next(self, **options):
        job = self.job()
        return self.begin(job, **options)

    def rows(self, table='drafts'):
        with contextlib.closing(sqlite3.connect(self.store.path)) as db:
            return db.execute(f'SELECT count(*) FROM {table}').fetchone()[0]

    def raw(self, sql, *values):
        with contextlib.closing(sqlite3.connect(self.store.path)) as db, db:
            db.execute(sql, values)


class Reuse(Base):
    def test_229_of_630_survive_into_a_new_job(self):
        first = self.begin(self.job())
        for i in range(229):
            self.assertTrue(first.put(h(i), f'Svar {i} åäö'))
        self.status(first.job_id, 'failed')
        self.store = tr.Store(self.config, self.database, 'prov')
        second = self.next()
        found = [second.get(h(i)) for i in range(630)]
        self.assertEqual(found[:229], [f'Svar {i} åäö' for i in range(229)])
        self.assertEqual(found.count(None), 401)

    def test_same_job_with_a_new_owner_keeps_its_work(self):
        job = self.job()
        old = self.begin(job)
        old.put(h(1), 'Hej')
        new = self.begin(job)
        self.assertEqual(new.get(h(1)), 'Hej')
        self.assertIsNone(old.get(h(1)))
        self.assertFalse(old.put(h(2), 'Sent'))
        self.assertIsNone(new.get(h(2)))

    def test_targets_and_media_are_apart(self):
        job = self.job()
        owner = self.claim(job)
        sv, en = self.begin(job, owner), self.begin(job, owner, 'en')
        sv.put(h(1), 'Hej')
        self.assertIsNone(en.get(h(1)))
        en.put(h(1), 'Hi')
        self.assertEqual((sv.get(h(1)), en.get(h(1))), ('Hej', 'Hi'))
        sv.discard()
        self.assertEqual((sv.get(h(1)), en.get(h(1))), (None, 'Hi'))

    def test_another_scope_starts_empty_and_removes_the_old_text(self):
        self.stopped()
        self.assertIsNone(self.next(scope=h('annan')).get(h(1)))
        self.assertEqual(self.rows(), 0)

    def test_another_installation_reads_nothing(self):
        self.stopped()
        self.store = tr.Store(self.config, self.database, 'annan')
        self.assertIsNone(self.next().get(h(1)))


class Barriers(Base):
    def test_late_answer_after_discard_is_refused_for_the_same_owner(self):
        job = self.job()
        owner = self.claim(job)
        old = self.begin(job, owner)
        old.put(h(1), 'Hej')
        for remove in (lambda h: h.discard(), lambda h: self.store.discard(MEDIA), lambda h: self.store.discard_all()):
            handle = self.begin(job, owner)
            handle.put(h(1), 'Hej')
            old.discard()
            self.assertEqual(handle.get(h(1)), 'Hej')
            remove(handle)
            self.assertFalse(handle.put(h(2), 'Sent'))
            again = self.begin(job, owner)
            self.assertFalse(handle.put(h(2), 'Sent'))
            self.assertIsNone(again.get(h(1)))
            self.assertIsNone(again.get(h(2)))
            self.assertTrue(again.put(h(3), 'Nytt'))

    def test_a_lost_owner_can_neither_begin_read_nor_write(self):
        job = self.job()
        owner = self.claim(job)
        handle = self.begin(job, owner)
        handle.put(h(1), 'Hej')
        self.claim(job)
        self.assertIsNone(handle.get(h(1)))
        self.assertFalse(handle.put(h(2), 'Sent'))
        with self.assertRaises(ValueError):
            self.begin(job, owner)
        self.assertEqual(self.rows(), 1)

    def test_cancelling_blocks_at_once(self):
        handle = self.begin(self.job())
        handle.put(h(1), 'Hej')
        self.status(handle.job_id, 'cancel_requested')
        self.assertIsNone(handle.get(h(1)))
        self.assertFalse(handle.put(h(2), 'Sent'))

    def test_ended_outcomes_never_return_even_without_a_prune(self):
        for status in ('cancelled', 'quality_failed', 'deleted', 'completed'):
            with self.subTest(status):
                self.status(self.stopped(), status)
                handle = self.next()
                self.assertIsNone(handle.get(h(1)))
                self.status(handle.job_id, 'failed')

    def test_a_later_refusal_without_storage_ends_older_drafts(self):
        self.stopped()
        self.job('quality_failed')
        self.assertIsNone(self.next().get(h(1)))

    def test_a_removed_job_ends_its_drafts(self):
        job = self.stopped()
        with self.queue() as db:
            db.execute('DELETE FROM subtitle_jobs WHERE id=?', (job,))
        self.assertIsNone(self.next().get(h(1)))

    def test_unsettled_file_change_blocks_and_keeps(self):
        job = self.stopped()
        for state in ('staging', 'prepared', 'conflict'):
            self.output(job, 'sv', state)
            new = self.job()
            with self.assertRaises(ValueError):
                self.begin(new)
            self.status(new, 'failed')
            self.assertEqual(self.store.prune()['kept'], 1)
        self.output(job, 'sv', 'aborted')
        self.assertEqual(self.next().get(h(1)), 'Hej')

    def test_two_jobs_never_write_the_same_work(self):
        self.begin(self.job())
        with self.assertRaises(ValueError):
            self.begin(self.job(film='/extra/annan.mkv'))

    def test_an_unreadable_queue_stops_everything_but_removes_nothing(self):
        handle = self.begin(self.job())
        handle.put(h(1), 'Hej')
        self.database.rename(self.config / 'borta')
        for call in (lambda: handle.get(h(1)), lambda: handle.put(h(2), 'x'), self.store.prune):
            with self.assertRaises(sqlite3.Error):
                call()
        (self.config / 'borta').rename(self.database)
        self.assertIsNone(handle.get(h(2)))
        self.assertEqual(handle.get(h(1)), 'Hej')

    def test_the_queue_is_never_written_or_held(self):
        handle = self.begin(self.job())
        with self.queue() as db:
            db.execute('BEGIN IMMEDIATE')
            self.assertTrue(handle.put(h(1), 'Hej'))
            self.assertEqual(handle.get(h(1)), 'Hej')


class Pruning(Base):
    def test_nothing_is_created_when_nothing_was_saved(self):
        self.assertEqual(self.store.prune(), dict(removed=0, kept=0, bytes=0))
        self.store.discard(MEDIA)
        self.store.discard_all()
        self.assertFalse(self.store.folder.exists())

    def test_published_target_goes_and_the_other_stays(self):
        job = self.job()
        owner = self.claim(job)
        sv, en = self.begin(job, owner), self.begin(job, owner, 'en')
        sv.put(h(1), 'Hej')
        en.put(h(1), 'Hi')
        self.output(job, 'sv', 'published')
        result = self.store.prune()
        self.assertEqual((result['removed'], result['kept']), (1, 1))
        self.assertFalse(sv.put(h(2), 'Sent'))
        self.assertEqual(en.get(h(1)), 'Hi')

    def test_seven_days_count_from_the_stop(self):
        job = self.stopped()
        self.raw('UPDATE works SET touched=?', time.time() - 30 * 86400)
        self.status(job, 'failed', 6 * 86400)
        self.assertEqual(self.store.prune()['kept'], 1)
        self.status(job, 'queued', 8 * 86400)
        self.assertEqual(self.store.prune()['kept'], 1)
        self.status(job, 'failed', 8 * 86400)
        self.assertEqual(self.store.prune()['removed'], 1)
        self.assertEqual(self.rows(), 0)

    def test_expired_work_is_not_reused_before_a_prune(self):
        job = self.stopped()
        self.raw('UPDATE works SET touched=?', time.time() - 8 * 86400)
        self.status(job, 'failed', 8 * 86400)
        self.assertIsNone(self.next().get(h(1)))

    def test_an_interrupted_sweep_is_finished_and_never_readable(self):
        job = self.job()
        owner = self.claim(job)
        handle = self.begin(job, owner)
        for i in range(300):
            handle.put(h(i), 'Hemlig ' * 100)
        before = self.store.path.stat().st_size
        with patch.object(self.store, '_sweep', side_effect=OSError), self.assertRaises(OSError):
            self.store.discard(MEDIA)
        self.assertEqual(self.rows(), 300)
        self.assertFalse(handle.put(h(1), 'Sent'))
        self.store.prune()
        self.assertEqual(self.rows(), 0)
        self.assertLess(self.store.path.stat().st_size, before / 4)
        self.assertNotIn(b'Hemlig', self.store.path.read_bytes())

    def test_a_predecessor_file_goes_after_seven_days(self):
        self.stopped()
        other = tr.Store(self.config, self.database, 'ny')
        other.prune()
        self.assertTrue(self.store.path.exists())
        os.utime(self.store.path, (1, 1))
        other.prune()
        self.assertFalse(self.store.path.exists())


class Records(Base):
    def test_limits_and_formats(self):
        handle = self.begin(self.job())
        self.assertTrue(handle.put(h(1), 'å' * 4096))
        self.assertFalse(handle.put(h(2), 'å' * 4096 + 'a'))
        self.assertFalse(handle.put(h(3), ' \n'))
        for text in (None, b'x', '\ud800'):
            with self.assertRaises(ValueError):
                handle.put(h(4), text)
        for key in ('x', h(1).upper(), None, h(1) + '\n'):
            with self.assertRaises(ValueError):
                handle.get(key)
        for wrong in (dict(media='x'), dict(target='de'), dict(scope='')):
            with self.assertRaises(ValueError):
                self.begin(handle.job_id, **wrong)

    def test_altered_moved_or_oversized_records_are_refused_one_by_one(self):
        handle = self.begin(self.job())
        for i in range(5):
            handle.put(h(i), f'Svar {i}')
        self.raw('UPDATE drafts SET text=? WHERE key=?', b'Annat', h(0))
        self.raw('UPDATE drafts SET key=? WHERE key=?', h('flyttad'), h(1))
        self.raw('UPDATE drafts SET text=? WHERE key=?', b'x' * 9000, h(2))
        self.raw('UPDATE drafts SET text=? WHERE key=?', 'Svar 3', h(3))
        self.assertEqual([handle.get(k) for k in (h(0), h('flyttad'), h(2), h(3))], [None] * 4)
        self.assertEqual(handle.get(h(4)), 'Svar 4')
        self.assertEqual(self.rows(), 1)

    def test_nothing_identifying_is_stored(self):
        self.stopped()
        raw = self.store.path.read_bytes()
        for word in (b'provfilm', b'/extra', b'"prov"'):
            self.assertNotIn(word, raw)


class Files(Base):
    def mode(self, path):
        return stat.S_IMODE(os.lstat(path).st_mode)

    def test_modes_including_a_live_journal(self):
        previous = os.umask(0)
        self.addCleanup(os.umask, previous)
        handle = self.begin(self.job())
        seen = []
        allowed = handle._allowed

        def look():
            seen.extend(self.mode(p) for p in self.store.folder.iterdir() if p.name.endswith('-journal'))
            return allowed()
        with patch.object(handle, '_allowed', look):
            handle.put(h(1), 'Hej')
        self.assertEqual(seen, [0o600])
        self.assertEqual(self.mode(self.store.folder), 0o700)
        self.assertEqual({self.mode(p) for p in self.store.folder.iterdir()}, {0o600})
        os.chmod(self.store.folder, 0o755)
        os.chmod(self.store.path, 0o644)
        self.assertEqual(handle.get(h(1)), 'Hej')
        self.assertEqual((self.mode(self.store.folder), self.mode(self.store.path)), (0o700, 0o600))

    def test_links_and_wrong_types_are_refused(self):
        job = self.job()
        outside = self.config / 'annan'
        outside.mkdir()
        self.store.folder.symlink_to(outside)
        with self.assertRaises(OSError):
            self.begin(job)
        self.assertEqual(list(outside.iterdir()), [])
        self.store.folder.unlink()
        handle = self.begin(job)
        target = self.config / 'mal'
        target.write_bytes(b'')
        for name in (self.store.path.name + '-journal', self.store.path.name + '-wal', 'lock', self.store.path.name):
            path = self.store.folder / name
            for make in (lambda: path.symlink_to(target), lambda: os.link(target, path), lambda: os.mkfifo(path)):
                with contextlib.suppress(FileNotFoundError):
                    path.unlink()
                make()
                with self.subTest(name), self.assertRaises(OSError):
                    handle.put(h(1), 'Hej')
            path.unlink()
        self.assertEqual(target.read_bytes(), b'')

    def test_read_only_or_missing_volume_is_an_error_not_a_crash(self):
        lost = tr.Store(self.config / 'saknas', self.database, 'prov')
        job = self.job()
        with self.assertRaises(OSError):
            lost.begin(job, self.claim(job), MEDIA, 'sv', SCOPE)
        if os.geteuid():
            os.chmod(self.config, 0o500)
            self.addCleanup(os.chmod, self.config, 0o700)
            with self.assertRaises(OSError):
                self.begin(job, 'x')

    def test_a_held_lock_times_out(self):
        handle = self.begin(self.job())
        other = os.open(self.store.folder / 'lock', os.O_RDWR)
        self.addCleanup(os.close, other)
        fcntl.flock(other, fcntl.LOCK_EX)
        with patch.object(tr, 'LOCK_SECONDS', .1), self.assertRaises(OSError):
            handle.put(h(1), 'Hej')
        fcntl.flock(other, fcntl.LOCK_UN)
        self.assertTrue(handle.put(h(1), 'Hej'))

    def test_a_damaged_file_ends_every_generation(self):
        for damage in (lambda p: p.write_bytes(b'skrap' * 4000), lambda p: os.truncate(p, 5000),
                       lambda p: self.raw('PRAGMA user_version=9')):
            handle = self.begin(self.job())
            handle.put(h(1), 'Hej')
            damage(self.store.path)
            with self.assertRaises(sqlite3.Error):
                handle.get(h(1))
            self.assertFalse(self.store.path.exists())
            self.assertFalse(handle.put(h(2), 'Sent'))
            new = self.begin(handle.job_id)
            self.assertFalse(handle.put(h(2), 'Sent'))
            self.assertTrue(new.put(h(2), 'Nytt'))
            self.status(handle.job_id, 'failed')

    def test_damage_is_found_and_removed_by_prune_begin_and_discard(self):
        for call in (self.store.prune, self.store.discard_all, lambda: self.store.discard(MEDIA)):
            self.stopped()
            self.store.path.write_bytes(b'skrap' * 4000)
            call()
            self.assertFalse(self.store.path.exists())
        self.stopped()
        self.store.path.write_bytes(b'skrap' * 4000)
        self.assertTrue(self.next().put(h(1), 'Hej'))


class Space(Base):
    def setUp(self):
        super().setUp()
        for name, value in (('LIMIT', 400 * 1024), ('JOURNAL', 100 * 1024)):
            limit = patch.object(tr, name, value)
            limit.start()
            self.addCleanup(limit.stop)

    def fill(self, handle):
        saved = 0
        while handle.put(h(('fyll', saved)), 'x' * 8000):
            saved += 1
            self.assertLess(saved, 100)
        return saved

    def test_the_hard_limit_stops_saving_but_keeps_the_active_work(self):
        handle = self.begin(self.job())
        saved = self.fill(handle)
        self.assertGreater(saved, 20)
        self.assertLessEqual(self.store._used(), 300 * 1024)
        self.assertEqual(handle.get(h(('fyll', 0))), 'x' * 8000)
        self.assertEqual(self.rows(), saved)

    def test_the_oldest_stopped_work_gives_way_first(self):
        works = []
        for i in range(3):
            job = self.job(film=f'/extra/{i}.mkv')
            handle = self.begin(job, media=h(('film', i)))
            for n in range(8):
                self.assertTrue(handle.put(h(n), 'y' * 8000))
            self.status(job, 'failed')
            works.append(h(('film', i)))
        active = self.begin(self.job())
        for n in range(15):
            self.assertTrue(active.put(h(n), 'x' * 8000))
        with contextlib.closing(sqlite3.connect(self.store.path)) as db:
            left = [row[0] for row in db.execute('SELECT media FROM works')]
        self.assertNotIn(works[0], left)
        self.assertIn(works[2], left)
        self.assertIn(MEDIA, left)

    def test_a_removal_keeps_file_and_journal_inside_the_limit(self):
        with patch.object(tr, 'LIMIT', 24 << 20), patch.object(tr, 'JOURNAL', 8 << 20):
            handle = self.begin(self.job())
            with contextlib.closing(sqlite3.connect(self.store.path)) as db, db:
                work = db.execute('SELECT id FROM works').fetchone()[0]
                db.executemany('INSERT INTO drafts VALUES (?,?,?,?)',
                               ((work, h(i), b'x' * 8192, 'x') for i in range(1200)))
            before = self.store._used()
            peak, stop = [0], threading.Event()

            def watch():
                while not stop.is_set():
                    peak[0] = max(peak[0], self.store._used())
            thread = threading.Thread(target=watch)
            thread.start()
            try:
                handle.discard()
            finally:
                stop.set()
                thread.join()
            self.assertGreater(before, 9 << 20)
            self.assertGreater(peak[0], 0)
            self.assertLess(peak[0] - before, tr.JOURNAL)
            self.assertLess(self.store._used(), 100 * 1024)


class Processes(Base):
    CHILD = """
import os, signal, sys
sys.path[:0] = {path!r}
import translation_resume as tr
store = tr.Store({config!r}, {database!r}, 'prov')
handle = store.begin({job}, {owner!r}, {media!r}, 'sv', {scope!r})
from test_585_storage import h
for i in range(5):
    assert handle.put(h(i), 'Svar %d' % i)
if {before}:
    handle._allowed = lambda: os.kill(os.getpid(), signal.SIGKILL)
    handle.put(h(5), 'Svar 5')
os.kill(os.getpid(), signal.SIGKILL)
"""

    def kill(self, before):
        job = self.job()
        code = self.CHILD.format(path=[str(ROOT / x) for x in ('app', 'ai', 'tests')], config=str(self.config),
                                 database=str(self.database), job=job, owner=self.claim(job), media=MEDIA,
                                 scope=SCOPE, before=before)
        done = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, timeout=60)
        self.assertEqual(done.returncode, -signal.SIGKILL, done.stderr.decode())
        return job

    def test_death_before_and_after_the_commit(self):
        for before in (0, 1):
            with self.subTest(before=before):
                job = self.kill(before)
                self.assertEqual(self.store.prune()['kept'], 1)
                handle = self.begin(job)
                self.assertEqual([handle.get(h(i)) for i in range(6)], [f'Svar {i}' for i in range(5)] + [None])
                handle.discard()
                self.status(job, 'failed')

    def test_threads_share_one_handle_and_only_one_takeover_wins(self):
        job = self.job()
        owner = self.claim(job)
        errors, handles = [], []

        def run(call):
            try:
                call()
            except Exception as error:
                errors.append(error)

        def many(calls):
            threads = [threading.Thread(target=run, args=(call,)) for call in calls]
            [t.start() for t in threads]
            [t.join() for t in threads]
            self.assertEqual(errors, [])
        with patch.object(tr, 'LOCK_SECONDS', 30):
            many([lambda: handles.append(self.begin(job, owner)) for _ in range(6)])
            valid = [x for x in handles if x.put(h('vinnare'), 'x')]
            self.assertEqual(len(valid), 1)
            many([lambda i=i: valid[0].put(h(i), f'{i}') for i in range(24)])
        self.assertEqual([valid[0].get(h(i)) for i in range(24)], [str(i) for i in range(24)])


if __name__ == '__main__':
    unittest.main()
