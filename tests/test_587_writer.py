"""0.8.587: slow report storage never holds the measurement lock, and a late report never replaces a newer one.

Synthetic jobs in private folders. SUBSYNQ_REAL_LOCKS=1 holds the storage for 1, 11 and 60 seconds."""
import contextlib
import copy
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import cpu_performance as p
import job_performance
import performance_writer as pw

HOLDS = (1, 11, 60) if os.environ.get('SUBSYNQ_REAL_LOCKS') == '1' else (0.3,)


class WriterBase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix='subsynq-587-')
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.db = self.root / 'test.db'
        with self.sql() as db:
            db.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT)')
            db.execute("INSERT INTO metadata VALUES ('instance_id','test')")
            db.execute('CREATE TABLE subtitle_jobs(id INTEGER PRIMARY KEY, status TEXT, updated_at TEXT)')
            db.execute("INSERT INTO subtitle_jobs VALUES (1,'transcribing','2026')")
        self.path = self.root / 'job-performance/job-1.json'
        self.writer = pw.Writer()
        for context in (patch.dict(os.environ, SUBSYNQ_PIPELINE='standard', SUBSYNQ_JOB_PERFORMANCE='1'),
                        patch.multiple(p, _writer=self.writer, _positions=pw.Positions(), _active=None),
                        patch.dict(p._unsettled, clear=True),
                        patch.multiple(pw, PHASE_WAIT=0.1, FINAL_WAIT=0.2)):
            self.enterContext(context)
        self.gate = threading.Event()
        self.gate.set()
        self.entered = threading.Event()
        self.writes = []
        real = p.write

        def write(path, data):
            self.entered.set()
            self.gate.wait(90)
            self.writes.append(copy.deepcopy(data))
            return real(path, data)
        self.enterContext(patch.object(p, 'write', write))
        self.addCleanup(self.stop)

    def stop(self):
        self.gate.set()
        if p._active:
            p._active.stop.set()
        self.drain()

    @contextlib.contextmanager
    def sql(self):
        with contextlib.closing(sqlite3.connect(self.db)) as db, db:
            yield db

    def status(self, value):
        with self.sql() as db:
            db.execute('UPDATE subtitle_jobs SET status=? WHERE id=1', (value,))

    def begin(self, number=1):
        p.begin(self.root, self.db, dict(id=1), number, '0.8.587')
        return p._active

    def drain(self):
        self.assertTrue(self.writer.submit(('drain', object()), lambda: True, keep=True).done.wait(10))

    def hold(self):
        """The next write hangs until the gate opens."""
        self.drain()
        self.entered.clear()
        self.gate.clear()

    def report(self):
        data = json.loads(self.path.read_text())
        job_performance.validate(data)
        return data

    def attempt(self):
        return self.report()['attempts'][-1]


class Isolation(WriterBase):
    def test_slow_storage_never_holds_the_measurement_lock(self):
        for seconds in HOLDS:
            with self.subTest(seconds=seconds):
                meter = self.begin()
                self.hold()
                started = time.monotonic()
                p.change('load')
                self.assertTrue(self.entered.wait(5))
                until, count, slowest = started + seconds, 0, 0
                while time.monotonic() < until:
                    before = time.monotonic()
                    self.assertTrue(meter.lock.acquire(timeout=0.05))
                    meter.lock.release()
                    p.add('http')
                    p.change('decode' if count % 2 else 'load')
                    slowest = max(slowest, time.monotonic() - before)
                    count += 1
                    time.sleep(0.01)
                self.assertGreater(count, 5)
                self.assertLess(slowest, 0.1)
                self.assertLessEqual(len(self.writer.waiting), 1)       # only the latest snapshot waits
                self.gate.set()
                self.drain()
                self.assertEqual(self.attempt()['metrics']['http'], count)
                p._active.stop.set()

    def test_the_job_waits_once_per_slow_period(self):
        self.begin()
        self.hold()
        times = []
        for phase in ('load', 'decode', 'gaps', 'timing'):
            started = time.monotonic()
            p.change(phase)
            times.append(time.monotonic() - started)
        self.assertGreaterEqual(times[0], 0.09)
        self.assertLess(sum(times[1:]), 0.09)

    def test_a_written_snapshot_is_consistent(self):
        meter = self.begin()
        self.hold()
        p.change('load')
        self.assertTrue(self.entered.wait(5))
        for _ in range(100):
            p.add('http')
            meter.event('late')
        self.gate.set()
        self.drain()
        first = self.writes[-1]['attempts'][-1]
        self.assertNotIn('http', first['metrics'])
        self.assertFalse(first['events'])

    def test_encoding_runs_outside_the_lock_in_one_thread(self):
        meter, seen = self.begin(), []

        def write(path, data):
            free = meter.lock.acquire(timeout=1)
            seen.append((free, threading.current_thread()))
            if free:
                meter.lock.release()
            return True
        with patch.object(p, 'write', write):
            for phase in ('load', 'decode'):
                p.change(phase)
            self.drain()
        self.assertEqual([free for free, _ in seen], [True, True])
        self.assertEqual({thread for _, thread in seen}, {self.writer.thread})

    def test_a_failed_write_does_not_stop_measuring(self):
        with patch.object(p, 'write', side_effect=OSError(28, 'full')):
            meter = self.begin()
            p.change('load')
            self.drain()
        self.assertIs(p._active, meter)
        self.assertFalse(self.path.exists())
        p.change('decode')
        self.assertEqual(self.attempt()['phase'], 'decode')


class Final(WriterBase):
    def test_late_outcome_is_stored_and_finish_is_bounded(self):
        meter = self.begin()
        self.hold()
        p.change('load')
        self.status('completed')
        started = time.monotonic()
        p.finish(self.db)
        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual(json.loads(self.path.read_text())['attempts'][-1]['outcome'], 'running')
        meter.submit(p.snapshot(dict(meter.data, attempts=[dict(meter.a, outcome='running')])), meter.sequence + 5)
        self.gate.set()
        self.drain()
        self.assertEqual(self.attempt()['outcome'], 'completed')
        self.assertEqual(self.writes[-1]['attempts'][-1]['outcome'], 'completed')

    def test_periodic_snapshot_after_the_outcome_is_refused(self):
        meter = self.begin()
        running = p.snapshot(meter.data)
        self.status('failed')
        p.finish(self.db)
        meter.submit(running, meter.sequence + 1)
        self.drain()
        self.assertEqual(self.attempt()['outcome'], 'failed')

    def test_older_sequence_is_refused(self):
        meter = self.begin()
        old = p.snapshot(meter.data)
        p.change('load')
        meter.submit(old, 1)
        self.drain()
        self.assertEqual(self.attempt()['phase'], 'load')

    def test_locked_database_does_not_hold_the_measurement_lock(self):
        meter, free = self.begin(), []
        connect = sqlite3.connect

        def other():
            free.append(meter.lock.acquire(timeout=1))
            if free[-1]:
                meter.lock.release()

        def slow(*args, **options):
            if threading.get_ident() == meter.owner:
                thread = threading.Thread(target=other)
                thread.start()
                thread.join()
            return connect(*args, **options)
        with patch.object(p.sqlite3, 'connect', slow):
            p.finish(self.db)
        self.assertEqual(free[:1], [True])


class Generation(WriterBase):
    def test_older_attempt_never_replaces_a_newer_one(self):
        old = self.begin()
        late = p.snapshot(old.data)
        old.stop.set()
        new = self.begin()
        self.assertGreater(new.generation, old.generation)
        old.submit(late, 99)
        late['attempts'][-1]['outcome'] = 'completed'
        old.submit(late, 100)
        self.drain()
        self.assertEqual(self.attempt()['started_at'], new.a['started_at'])
        self.assertEqual(self.attempt()['outcome'], 'running')

    def test_report_taken_over_or_removed_by_someone_else(self):
        for change in ('removed', 'newer', 'settled', 'installation'):
            with self.subTest(change=change):
                self.begin()
                if change == 'removed':
                    self.path.unlink()
                else:
                    data = self.report()
                    if change == 'newer':
                        data['attempts'][-1]['started_at'] = '2030-01-01T00:00:00+00:00'
                    elif change == 'settled':
                        data['attempts'][-1]['outcome'] = 'cancelled'
                    else:
                        data['instance'] = 'other'
                    self.path.write_text(json.dumps(data))
                before = self.path.read_bytes() if self.path.exists() else None
                p.change('load')
                self.drain()
                self.assertEqual(self.path.read_bytes() if self.path.exists() else None, before)
                p._active.stop.set()

    def test_removed_job_and_changed_installation_in_the_database(self):
        for statement in ('DELETE FROM subtitle_jobs', "UPDATE metadata SET value='other'"):
            with self.subTest(statement=statement):
                self.begin()
                before = self.path.read_bytes()
                with self.sql() as db:
                    db.execute(statement)
                p.change('load')
                self.drain()
                self.assertEqual(self.path.read_bytes(), before)
                p._active.stop.set()
                with self.sql() as db:
                    db.execute("INSERT OR IGNORE INTO subtitle_jobs VALUES (1,'transcribing','2026')")
                    db.execute("UPDATE metadata SET value='test'")

    def test_second_attempt_keeps_the_late_end_of_the_first(self):
        first = self.begin()
        self.hold()
        p.change('load')
        self.assertTrue(self.entered.wait(5))
        p.add('http', 7)
        p.finish(self.db)                       # the queue has no outcome: interrupted, still waiting for storage
        second = self.begin(2)
        self.assertNotIn('http', second.data['attempts'][0]['metrics'])
        self.gate.set()
        self.drain()
        items = self.report()['attempts']
        self.assertEqual([item['number'] for item in items], [1, 2])
        self.assertEqual((items[0]['outcome'], items[0]['metrics']['http']), ('interrupted', 7))
        self.assertEqual(items[0]['started_at'], first.a['started_at'])
        p.change('decode')
        self.assertEqual(self.report()['attempts'][0]['metrics']['http'], 7)


class Settle(WriterBase):
    def test_settle_follows_a_late_outcome(self):
        self.begin()
        self.hold()
        p.change('load')
        p.finish(self.db)
        self.status('completed')
        started = time.monotonic()
        p.settle(self.db, 1)
        self.assertLess(time.monotonic() - started, 0.5)
        self.assertTrue(p._unsettled)
        self.gate.set()
        self.drain()
        self.assertEqual(self.attempt()['outcome'], 'completed')
        self.assertFalse(p._unsettled)

    def test_late_settle_never_touches_a_new_attempt(self):
        self.begin()
        p.finish(self.db)
        self.status('completed')
        self.hold()
        blocker = self.writer.submit('blocker', lambda: self.gate.wait(10))
        p.settle(self.db, 1)
        self.status('transcribing')
        self.begin()
        self.gate.set()
        self.drain()
        self.assertTrue(blocker.done.is_set())
        self.assertEqual(self.attempt()['outcome'], 'running')

    def test_failed_settle_keeps_the_question(self):
        self.begin()
        p.finish(self.db)
        self.status('completed')
        with patch.object(p, 'write', side_effect=OSError(28, 'full')):
            p.settle(self.db, 1)
            self.drain()
        self.assertTrue(p._unsettled)
        p.settle(self.db, 1)
        self.assertEqual(self.attempt()['outcome'], 'completed')


class Reconcile(WriterBase):
    def test_restart_facts_run_before_the_next_attempt(self):
        self.begin().stop.set()
        p._active = None
        self.gate.clear()
        self.entered.clear()
        self.writer.submit('blocker', lambda: self.entered.set() or self.gate.wait(10))
        self.assertTrue(self.entered.wait(5))
        p.reconcile(self.root, self.db, {1}, {1: 1})
        p.reconcile(self.root, self.db)                         # plain pruning never replaces the restart
        self.assertEqual(len(self.writer.waiting), 2)
        new = self.begin()
        self.gate.set()
        self.drain()
        self.assertEqual(self.writes[-2]['attempts'][-1]['outcome'], 'interrupted')
        self.assertEqual((self.attempt()['started_at'], self.attempt()['outcome']), (new.a['started_at'], 'running'))

    def test_late_snapshot_does_not_bring_a_pruned_report_back(self):
        meter = self.begin()
        late = p.snapshot(meter.data)
        self.status('completed')
        p.finish(self.db)
        report = self.report()
        with self.sql() as db:
            for number in range(2, 103):
                db.execute("INSERT INTO subtitle_jobs VALUES (?,'completed','2027')", (number,))
                item = dict(copy.deepcopy(report), job_id=number)
                (self.path.parent / f'job-{number}.json').write_text(json.dumps(item))
        p.reconcile(self.root, self.db)
        self.drain()
        self.assertFalse(self.path.exists())
        late['attempts'][-1]['outcome'] = 'completed'
        meter.submit(late, 99)
        self.drain()
        self.assertFalse(self.path.exists())


class Queue(unittest.TestCase):
    def test_bounded_and_outcomes_survive_periodic_snapshots(self):
        writer, gate, ran = pw.Writer(limit=3), threading.Event(), []
        entered = threading.Event()
        writer.submit('blocker', lambda: entered.set() or gate.wait(10))
        self.assertTrue(entered.wait(5))
        dropped = writer.submit('periodic', lambda: ran.append('periodic'))
        for name in 'abc':
            writer.submit(name, lambda name=name: ran.append(name), keep=True)
        self.assertTrue(dropped.done.is_set())
        refused = writer.submit('later', lambda: ran.append('later'))
        self.assertTrue(refused.done.is_set())
        writer.submit('a', lambda: ran.append('older a'), sequence=9)       # periodic never replaces an outcome
        self.assertEqual((len(writer.waiting), writer.dropped), (3, 2))
        last = writer.waiting['c']
        gate.set()
        self.assertTrue(last.done.wait(5))
        self.assertEqual(ran, ['a', 'b', 'c'])

    def test_one_thread_for_many_callers(self):
        writer, names = pw.Writer(), set()

        def call(number):
            for index in range(20):
                task = writer.submit((number, index), lambda: names.add(threading.get_ident()), keep=True)
                task.done.wait(5)
        callers = [threading.Thread(target=call, args=(n,)) for n in range(8)]
        for thread in callers:
            thread.start()
        for thread in callers:
            thread.join()
        self.assertEqual(names, {writer.thread.ident})

    def test_no_thread_available(self):
        writer = pw.Writer()
        with patch.object(threading.Thread, 'start', side_effect=RuntimeError):
            self.assertTrue(writer.submit('a', lambda: True).done.is_set())
        self.assertTrue(writer.wait(writer.submit('a', lambda: True), 5))

    def test_an_error_does_not_end_the_thread(self):
        writer = pw.Writer()
        self.assertTrue(writer.wait(writer.submit('a', lambda: 1 / 0), 5))
        task = writer.submit('b', lambda: True)
        self.assertTrue(writer.wait(task, 5, always=True) and task.ok)


if __name__ == '__main__':
    unittest.main()
