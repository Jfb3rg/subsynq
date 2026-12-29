"""0.8.588: K3, K4 and D10. A late writer never takes a report over, a lost outcome is visible and settled from the
database, and an outcome that cannot be tied to the attempt stays open.

Synthetic jobs in private folders. No servers, models or network."""
import contextlib
import copy
import fcntl
import io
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
from unittest.mock import patch

import cpu_performance as p
import job_attempts
import job_performance
import performance_writer as pw
import test_586_publication as publication_tests

STARTED = '2026-01-01T00:00:00+00:00'


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix='subsynq-588-')
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.db = self.root / 'test.db'
        with self.sql() as db:
            db.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT)')
            db.execute("INSERT INTO metadata VALUES ('instance_id','test')")
            db.execute('CREATE TABLE subtitle_jobs(id INTEGER PRIMARY KEY, status TEXT, updated_at TEXT)')
            job_attempts.initialize(db)
        self.gate = threading.Event()
        self.gate.set()
        self.log = io.StringIO()
        for context in (patch.dict(os.environ, SUBSYNQ_PIPELINE='standard', SUBSYNQ_JOB_PERFORMANCE='1',
                                   SUBSYNQ_PRESSURE_MODE='off'),
                        patch.dict(p._unsettled, clear=True), patch.dict(p._restarts, clear=True),
                        patch.multiple(pw, PHASE_WAIT=0.05, FINAL_WAIT=0.1, LOCK_WAIT=0.2, RETRY=(0.02,) * 6),
                        contextlib.redirect_stdout(self.log)):
            self.enterContext(context)
        patcher = patch.multiple(p, _writer=pw.Writer(), _positions=pw.Positions(), _active=None)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.quiet)

    def quiet(self):
        self.gate.set()
        if p._active:
            p._active.stop.set()
        self.drain()

    @contextlib.contextmanager
    def sql(self):
        with contextlib.closing(sqlite3.connect(self.db, timeout=5)) as db, db:
            yield db

    @contextlib.contextmanager
    def locked(self):
        """What an exclusive writer does to every reader."""
        with contextlib.closing(sqlite3.connect(self.db, isolation_level=None)) as db:
            db.execute('BEGIN EXCLUSIVE')
            try:
                yield
            finally:
                db.execute('ROLLBACK')

    def status(self, value, job_id=1):
        with self.sql() as db:
            db.execute('UPDATE subtitle_jobs SET status=? WHERE id=?', (value, job_id))

    def claim(self, job_id=1):
        with self.sql() as db:
            db.execute("INSERT INTO subtitle_jobs VALUES (?,'transcribing','2026') ON CONFLICT(id) DO UPDATE "
                       "SET status='transcribing'", (job_id,))
            return dict(id=job_id, _owner=job_attempts.claim(db, job_id))

    def interrupt(self, status='queued', job_id=1):
        """What recover_interrupted_jobs stores for a job the last process left running."""
        with self.sql() as db:
            job_attempts.stop_repeated(db, '2026')
            db.execute('UPDATE subtitle_jobs SET status=? WHERE id=?', (status, job_id))

    def begin(self, job=None, number=1):
        p.begin(self.root, self.db, job or self.claim(), number, '0.8.588')
        return p._active

    def die(self):
        """A stopped process leaves files and database, no memory. The next one has a writer of its own."""
        if p._active:
            p._active.stop.set()
        with p._writer.wake:
            p._writer.waiting.clear()
            p._writer.due = None
        p._unsettled.clear()
        p._restarts.clear()
        p._active, p._writer, p._positions = None, pw.Writer(), pw.Positions()

    def drain(self):
        self.assertTrue(p._writer.submit(('drain', object()), lambda: True, keep=True).done.wait(10))

    def until(self, check):
        limit = time.monotonic() + 5
        while not check() and time.monotonic() < limit:
            time.sleep(0.01)
        self.assertTrue(check())

    def block(self):
        """Storage that hangs: the writer thread is busy until the gate opens."""
        self.gate.clear()
        entered = threading.Event()
        p._writer.submit('blocker', lambda: entered.set() or self.gate.wait(30), keep=True)
        self.assertTrue(entered.wait(5))

    def path(self, job_id=1):
        return self.root / f'job-performance/job-{job_id}.json'

    def report(self, job_id=1):
        data = json.loads(self.path(job_id).read_text())
        job_performance.validate(data)
        return data

    def last(self, job_id=1):
        return self.report(job_id)['attempts'][-1]

    def events(self):
        return [json.loads(line)['status'] for line in self.log.getvalue().splitlines() if 'performance_report' in line]


class LateWriter(Base):
    """K3: the first write of a process compares like every other one."""

    def test_first_write_of_an_earlier_claim_never_replaces_a_finished_report(self):
        early = self.begin()
        late = p.snapshot(early.data)
        self.die()
        self.path().unlink()                                    # it never reached the disk
        self.interrupt()
        new = self.begin(self.claim(), 2)
        self.status('completed')
        p.finish(self.db)
        before = self.path().read_bytes()
        self.assertEqual(self.last()['outcome'], 'completed')
        for outcome in ('running', 'interrupted', 'completed'):
            with self.subTest(outcome=outcome):
                p._positions = pw.Positions()                   # that process knows nothing of what is stored
                late['attempts'][-1]['outcome'] = outcome
                self.assertFalse(p.store(self.path(), late, 1, 1, self.db, early.claim))
                self.assertEqual(self.path().read_bytes(), before)
        self.assertEqual(self.last()['started_at'], new.a['started_at'])

    def test_a_real_earlier_process_that_wakes_up_late(self):
        """The earlier process measures attempt 1 but its storage hangs until attempt 2 is finished."""
        job = self.claim()
        script = '''
import sys, json, contextlib
import cpu_performance as p
real, first = p.store, []
def store(*args, **values):
    if not first:
        first.append(1)
        print('ready', flush=True)
        sys.stdin.readline()
    return real(*args, **values)
p.store = store
p.begin(sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), 1, '0.8.588')
p._active.stop.set()
task = p._writer.submit('last', lambda: True, keep=True)
assert task.done.wait(20)
print('done', flush=True)
'''
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(p.__file__).parent), *filter(None, sys.path)]))
        with subprocess.Popen([sys.executable, '-B', '-c', script, str(self.root), str(self.db), json.dumps(job)], text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as child:
            try:
                self.assertEqual(child.stdout.readline(), 'ready\n')
                self.interrupt()
                self.begin(self.claim(), 2)
                self.status('completed')
                p.finish(self.db)
                self.drain()
                before = self.path().read_bytes()
                child.stdin.write('go\n')
                child.stdin.flush()
                self.assertEqual(child.stdout.readline(), 'done\n')
            finally:
                child.kill()
        self.assertEqual(self.path().read_bytes(), before)
        self.assertEqual((self.last()['number'], self.last()['outcome']), (2, 'completed'))

    def test_the_owner_decides_when_the_clock_has_moved_back(self):
        self.begin()
        self.die()
        data = self.report()
        data['attempts'][-1].update(started_at='2090-01-01T00:00:00+00:00', updated_at='2090-01-01T00:00:00+00:00')
        self.path().write_text(json.dumps(data))
        new = self.begin(self.claim())
        self.assertEqual(self.last()['started_at'], new.a['started_at'])

    def test_unknown_owner_waits_instead_of_guessing(self):
        self.begin()
        self.die()
        before, job = self.path().read_bytes(), self.claim()
        meter = p.Meter(self.path(), 'test', job, 1, '0.8.588', database=self.db)
        self.drain()
        self.assertNotEqual(self.path().read_bytes(), before)   # the owner is known: the new claim takes over
        self.die()
        before, late = self.path().read_bytes(), p.snapshot(meter.data)
        late['attempts'][-1]['started_at'] = p.utc().isoformat()
        late['attempts'][-1]['updated_at'] = late['attempts'][-1]['started_at']
        with self.locked(), self.assertRaises(pw.Busy):
            p.store(self.path(), late, 99, 1, self.db, meter.claim)
        self.assertEqual(self.path().read_bytes(), before)
        self.assertTrue(p.store(self.path(), late, 99, 2, self.db, meter.claim))

    def test_missed_snapshots_are_counted_in_the_report(self):
        job = self.claim()
        with self.locked():
            meter = self.begin_locked(job)
            self.drain()
            self.assertFalse(self.path().exists())
        p.change('load')
        self.drain()
        self.assertEqual(self.last()['metrics']['report_missed'], meter.missed)
        self.assertEqual(meter.missed, 1)

    def begin_locked(self, job):
        p.folder(self.root)
        p._active = p.Meter(self.path(), 'test', job, 1, '0.8.588', database=self.db)
        return p._active

    def test_without_a_claim_a_later_or_unreadable_report_stays(self):
        self.begin(dict(self.claim(), _owner=None))
        self.die()
        mine = p.snapshot(self.report())
        mine['attempts'][-1].update(started_at=STARTED, updated_at=STARTED)
        for content in (self.path().read_text(), 'not json', ''):
            with self.subTest(content=content[:8]):
                self.path().write_text(content)
                self.assertFalse(p.store(self.path(), mine, 1, 1, self.db))
                self.assertEqual(self.path().read_text(), content)

    def test_check_and_replacement_wait_for_another_process(self):
        meter = self.begin()
        self.drain()
        before = self.path().read_bytes()
        fd = os.open(self.path().parent, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            started = time.monotonic()
            p.change('load')
            self.assertLess(time.monotonic() - started, 0.15)   # the job does not wait for the lock
            self.drain()
            self.assertEqual(self.path().read_bytes(), before)
        finally:
            os.close(fd)
        p.change('decode')
        self.drain()
        self.assertEqual((self.last()['phase'], self.last()['metrics']['report_missed']), ('decode', 1))
        self.assertEqual(meter.missed, 1)

    def test_second_attempt_keeps_a_stored_outcome_of_the_first(self):
        self.begin()
        self.die()
        data = self.report()
        data['attempts'][-1]['outcome'] = 'failed'
        self.path().write_text(json.dumps(data))
        self.begin(self.claim(), 2)
        self.assertEqual([a['outcome'] for a in self.report()['attempts']], ['failed', 'running'])


class FullQueue(Base):
    """K4: the queue stays bounded, and what it loses is visible and can be settled."""

    def overflow(self, extra=1):
        """More distinct outcomes than the queue has room for, while the storage hangs."""
        jobs = range(1, pw.LIMIT + extra + 1)
        meters = {}
        for number in jobs:
            meters[number] = self.begin(self.claim(number))
            meters[number].stop.set()
        self.drain()
        self.block()
        for number in jobs:
            self.status('failed' if number % 2 else 'completed', number)
            p._active = meters[number]
            p.finish(self.db)
            self.assertLessEqual(len(p._writer.waiting), pw.LIMIT)
        return jobs

    def test_33_outcomes_settle_when_the_storage_answers(self):
        jobs = self.overflow()
        self.assertEqual((p._writer.lost, len(p._unsettled)), (1, 1))
        self.assertEqual(self.events(), ['outcome_lost'])
        self.assertEqual(self.last(1)['outcome'], 'running')
        self.gate.set()
        self.until(lambda: not p._unsettled)
        self.drain()
        for number in jobs:
            self.assertEqual(self.last(number)['outcome'], 'failed' if number % 2 else 'completed')
        self.assertEqual([n for n in jobs if self.last(n)['metrics'].get('report_final_lost')], [1])
        self.assertEqual(self.events(), ['outcome_lost', 'outcome_settled'])
        self.assertIn('Förlorade slutmätningar: 1', job_performance.render(self.report(1)))
        self.assertIn('Lost final measurements: 1', job_performance.render(self.report(1), lang='en'))
        self.assertNotIn('draft_claim', job_performance.render(self.report(1)))

    def test_33_outcomes_settle_after_a_restart(self):
        self.overflow(3)
        self.assertEqual(p._writer.lost, 3)
        self.die()                                              # nothing in the queue or in memory survives
        self.assertEqual(self.last(1)['outcome'], 'running')
        p.reconcile(self.root, self.db, (), {})
        self.drain()
        for number in (1, 2, 3, pw.LIMIT + 3):
            self.assertEqual(self.last(number)['outcome'], 'failed' if number % 2 else 'completed')
            self.assertEqual(self.last(number)['metrics']['report_final_lost'], 1)
        self.gate.set()

    def test_a_lost_task_says_so(self):
        writer, gate, entered, told = pw.Writer(limit=2), threading.Event(), threading.Event(), []
        writer.submit('blocker', lambda: entered.set() or gate.wait(10))
        self.assertTrue(entered.wait(5))
        first = writer.submit('a', lambda: True, keep=True, lost=told.append)
        writer.submit('facts', lambda: True, keep=True)
        third = writer.submit('c', lambda: True, keep=True, lost=told.append)
        self.assertTrue(first.done.is_set())
        self.assertEqual((first.ok, first.loss, told, writer.lost), (False, 'full', ['full'], 1))
        self.assertIn('facts', writer.waiting)                  # nobody could have repeated it
        gate.set()
        self.assertTrue(third.done.wait(5))
        self.assertEqual((third.ok, third.loss), (True, ''))
        error = writer.submit('d', lambda: 1 / 0, keep=True, lost=told.append)
        self.assertTrue(error.done.wait(5))
        self.assertEqual((error.loss, told, writer.lost), ('ZeroDivisionError', ['full', 'ZeroDivisionError'], 2))
        refused = writer.submit('e', lambda: False, keep=True, lost=told.append)
        self.assertTrue(refused.done.wait(5))
        self.assertEqual((refused.ok, refused.loss, writer.lost), (False, '', 2))

    def test_no_thread_is_a_loss(self):
        writer, told = pw.Writer(), []
        with patch.object(threading.Thread, 'start', side_effect=RuntimeError):
            task = writer.submit('a', lambda: True, keep=True, lost=told.append)
        self.assertEqual((task.done.is_set(), task.loss, told), (True, 'thread', ['thread']))

    def test_looking_again_is_limited(self):
        writer, looks = pw.Writer(), []
        writer.later(lambda: looks.append(1) or True)
        writer.submit('start', lambda: True)
        self.until(lambda: len(looks) == len(pw.RETRY))
        time.sleep(0.1)
        self.assertEqual(len(looks), len(pw.RETRY))
        self.assertIsNone(writer.due)

    def test_full_disk_at_the_end(self):
        self.begin()
        self.status('completed')
        with patch.object(p, 'write', side_effect=OSError(28, 'full')):
            p.finish(self.db)
            self.drain()
            self.assertEqual(self.last()['outcome'], 'running')
            self.assertTrue(p._unsettled)
        self.until(lambda: not p._unsettled)
        self.assertEqual((self.last()['outcome'], self.last()['metrics']['report_final_lost']), ('completed', 1))

    def test_the_list_of_unsettled_outcomes_is_bounded(self):
        with patch.object(p, 'UNSETTLED', 3), patch.object(p._writer, 'later'):
            for number in range(5):
                p.remember(self.db, number, self.path(number), STARTED, None)
        self.assertEqual([key[1] for key in p._unsettled], [2, 3, 4])
        self.assertEqual(self.events(), ['outcome_unsettled'] * 2)

    def test_a_late_loss_never_forgets_a_later_attempt(self):
        with patch.object(p._writer, 'later'):
            p.remember(self.db, 1, self.path(), '2026-01-02T00:00:00+00:00', 5)
            p.remember(self.db, 1, self.path(), STARTED, 4)
        self.assertEqual(p._unsettled[str(self.db), 1][2], 5)


class Unknown(Base):
    """D10: the job is completed in the database, but the report could not read that."""

    def finish_unread(self, status='completed'):
        self.begin()
        self.status(status)
        connect = sqlite3.connect

        def short(*args, **values):
            return connect(*args, **dict(values, timeout=0.05))
        with self.locked(), patch.object(p.sqlite3, 'connect', short):
            p.finish(self.db)
            self.drain()
            self.assertEqual(self.last()['outcome'], 'unknown')
            unread = self.path().read_bytes()
        return unread

    def test_the_same_process_settles_it_when_the_lock_ends(self):
        self.finish_unread()
        self.until(lambda: not p._unsettled)
        self.assertEqual(self.last()['outcome'], 'completed')
        self.assertNotIn('report_final_lost', self.last()['metrics'])      # the measurements were stored

    def restart(self, unread, interrupted=(), numbers=None):
        self.drain()
        self.die()
        self.path().write_bytes(unread)
        p.reconcile(self.root, self.db, interrupted, numbers or {})
        self.drain()
        return self.last()['outcome']

    def test_a_restart_settles_it(self):
        for status in p.TERMINAL:
            with self.subTest(status=status):
                self.assertEqual(self.restart(self.finish_unread(status)), status)

    def test_a_restart_leaves_what_cannot_be_tied_to_the_attempt(self):
        unread = self.finish_unread()
        for name, statement in (
                ('later claim', "UPDATE subtitle_attempts SET owner='someone else',attempt=attempt+1"),
                ('interrupted, then cancelled in the queue', 'UPDATE subtitle_attempts SET owner=NULL'),
                ('no trace of the claim', 'DELETE FROM subtitle_attempts'),
                ('no claims at all', 'DROP TABLE subtitle_attempts'),
                ('another installation', "UPDATE metadata SET value='other'"),
                ('job removed', 'DELETE FROM subtitle_jobs')):
            with self.subTest(name), self.sql() as db:
                saved = db.execute('SELECT owner FROM subtitle_attempts WHERE job_id=1').fetchone()[0]
                db.execute(statement)
                db.commit()
                self.assertEqual(self.restart(unread), 'unknown')
                job_attempts.initialize(db)
                db.execute('INSERT OR REPLACE INTO subtitle_attempts VALUES (1,1,?,0)', (saved,))
                db.execute("UPDATE metadata SET value='test'")
                db.execute("INSERT OR REPLACE INTO subtitle_jobs VALUES (1,'completed','2026')")
        self.assertEqual(self.restart(unread), 'completed')

    def test_a_report_from_an_older_version_stays_unknown(self):
        data = json.loads(self.finish_unread())
        del data['attempts'][-1]['metrics']['draft_claim']
        self.assertEqual(self.restart(json.dumps(data).encode()), 'unknown')

    def test_an_unmeasured_second_run_with_the_same_number(self):
        """The status belongs to the later run. The first one was interrupted, whatever that run achieved."""
        self.begin()
        self.die()
        self.interrupt()
        self.claim()                                            # measuring was off, or never reached the disk
        self.status('completed')
        p.reconcile(self.root, self.db, (), {})
        self.drain()
        self.assertEqual(self.last()['outcome'], 'interrupted')

    def test_running_report_of_an_interrupted_job(self):
        for status, expected in (('completed', 'completed'), ('cancelled', 'cancelled'), ('queued', 'interrupted')):
            with self.subTest(status=status):
                self.begin()
                self.die()
                if status == 'queued':
                    self.interrupt()
                else:
                    self.status(status)                         # settled from the files before the claim was ended
                p.reconcile(self.root, self.db, {1}, {1: 1})
                self.drain()
                self.assertEqual(self.last()['outcome'], expected)

    def test_older_report_with_an_uncertain_attempt(self):
        for number, expected in ((1, 'completed'), (2, 'interrupted'), (None, 'unknown')):
            with self.subTest(number=number):
                self.begin(dict(self.claim(), _owner=None))
                self.die()
                self.status('completed')
                p.reconcile(self.root, self.db, {1}, {1: number})
                self.drain()
                self.assertEqual(self.last()['outcome'], expected)

    def test_finish_does_not_borrow_the_outcome_of_a_later_claim(self):
        self.begin()
        self.claim()
        self.status('completed')
        p.finish(self.db)
        self.drain()
        self.assertEqual(self.last()['outcome'], 'interrupted')
        self.assertFalse(p._unsettled)

    def test_finish_with_another_installation_in_the_database(self):
        meter = self.begin()
        with self.sql() as db:
            db.execute("UPDATE metadata SET value='other'")
            db.execute("UPDATE subtitle_jobs SET status='completed'")
        p.finish(self.db)
        self.assertEqual(meter.a['outcome'], 'unknown')

    def test_settling_never_touches_a_later_attempt(self):
        old = self.begin()
        self.die()
        new = self.begin(self.claim())
        self.status('completed')
        p.remember(self.db, 1, self.path(), old.a['started_at'], old.claim)
        self.until(lambda: not p._unsettled)
        self.assertEqual((self.last()['started_at'], self.last()['outcome']), (new.a['started_at'], 'running'))


class Restart(Base):
    def test_facts_survive_a_locked_database_and_spare_the_next_attempt(self):
        self.begin()
        self.die()
        self.interrupt()
        connect = sqlite3.connect
        with self.locked(), patch.object(p.sqlite3, 'connect', lambda *a, **k: connect(*a, **dict(k, timeout=0.01))):
            p.reconcile(self.root, self.db, {1}, {1: 1})
            self.drain()
            self.assertTrue(p._restarts)
            self.assertIn('restart_lost', self.events())
        self.until(lambda: not p._restarts)
        self.assertEqual(self.last()['outcome'], 'interrupted')
        run = p.partial(p._reconcile, self.root, self.db, {1}, {1: 1}, p.utc())
        for owner in (True, False):
            with self.subTest(owner=owner):                     # repeated after the next attempt has begun
                job = self.claim()
                self.begin(job if owner else dict(job, _owner=None))
                self.assertTrue(run())
                self.assertEqual(self.last()['outcome'], 'running')
                self.die()


class Pruning(Base):
    def fill(self):
        self.begin()
        self.status('completed')
        p.finish(self.db)
        self.drain()
        report = self.report()
        with self.sql() as db:
            for number in range(2, 103):
                db.execute("INSERT INTO subtitle_jobs VALUES (?,'completed','2027')", (number,))
                self.path(number).write_text(json.dumps(dict(copy.deepcopy(report), job_id=number)))

    def test_a_report_written_during_the_check_is_never_removed(self):
        """Pruning must hold the same lock as the writers from its check to the removal."""
        self.fill()
        held, real = [], Path.unlink

        def unlink(path, *args, **values):
            if path.name.startswith('job-'):
                fd = os.open(path.parent, os.O_RDONLY)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    held.append(False)
                except BlockingIOError:
                    held.append(True)
                finally:
                    os.close(fd)
            return real(path, *args, **values)
        with patch.object(Path, 'unlink', unlink):
            p.reconcile(self.root, self.db)
            self.drain()
        self.assertEqual(held, [True, True])
        self.assertFalse(self.path().exists())

    def test_pruning_waits_for_another_process_and_tries_again(self):
        self.fill()
        fd = os.open(self.path().parent, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            p.reconcile(self.root, self.db)
            self.drain()
            self.assertEqual(len(list(self.path().parent.glob('job-*.json'))), 102)
        finally:
            os.close(fd)
        p.reconcile(self.root, self.db)
        self.drain()
        self.assertEqual(len(list(self.path().parent.glob('job-*.json'))), 100)

    def test_a_pruned_report_is_not_brought_back_by_a_restarted_writer(self):
        meter = self.begin()
        late = p.snapshot(meter.data)
        self.die()
        self.path().unlink()
        self.interrupt()
        self.assertFalse(p.store(self.path(), late, 1, 1, self.db, meter.claim))
        self.assertFalse(self.path().exists())


class Worker(publication_tests.Base):
    """The same questions through the worker's own claim, ending and recovery."""
    def setUp(self):
        super().setUp()
        self.enterContext(patch.dict(p._restarts, clear=True))
        self.enterContext(patch.multiple(p, _writer=pw.Writer(), _positions=pw.Positions()))

    def test_unread_outcome_after_a_restart(self):
        self.claim()
        self.publish()
        publication_tests.worker.complete_job(self.job['id'], publication_tests.KLAR, output_path=str(self.target))
        with contextlib.closing(sqlite3.connect(self.db, isolation_level=None)) as db:
            db.execute('BEGIN EXCLUSIVE')
            p.finish(self.db)
            self.assertEqual(self.outcome(), 'unknown')
            self.die()
            p._writer = pw.Writer()
            db.execute('ROLLBACK')
        publication_tests.worker.recover_interrupted_jobs()
        self.assertEqual(self.row()['status'], 'completed')
        self.assertEqual(self.outcome(), 'completed')

    def test_interrupted_job_cancelled_while_it_waits_again(self):
        self.claim()
        self.die()
        publication_tests.worker.recover_interrupted_jobs()
        self.assertEqual(self.row()['status'], 'queued')
        publication_tests.jobs.request_cancel(self.db, self.job['id'], str(self.media))
        publication_tests.worker.recover_interrupted_jobs()
        self.assertEqual((self.row()['status'], self.outcome()), ('cancelled', 'interrupted'))


if __name__ == '__main__':
    unittest.main()
