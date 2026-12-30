import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import jobs
import subtitle_publication as pub
import test_586_publication as base
import worker
from subtitle_paths import subtitle_candidates

GONE = 'har flyttats eller tagits bort'
OLD, NEW = base.OTHER, base.TEXT


class Library(base.Base):
    def setUp(self):
        super().setUp()
        self.enterContext(patch('subtitle_paths.MEDIA_ROOTS', (self.library,)))
        self.enterContext(patch.dict(pub._waits, clear=True))
        self.away = self.root / 'away'

    def video(self, name, group='serie'):
        self.library = self.root / 'library'
        folder = self.library / group / name
        folder.mkdir(parents=True)
        path = folder / f'{name}.mkv'
        path.write_bytes(b'video ' + name.encode())
        return path

    def restart(self, media=None):
        media = media or self.media
        self.target = subtitle_candidates(media)[0]
        self.target.write_text(OLD)
        jobs.enqueue_restart(self.db, str(media), media.name, str(self.target))
        self.job = worker.claim_job()
        self.status('restarting')
        pub.preflight(self.db, self.job, media)
        base.performance.begin(self.root, self.db, self.job, base.cpu_recovery.start(self.db, self.job['id']), '0.8.590')
        return self.job

    def texts(self, folder):
        return sorted(path.read_text() for path in folder.iterdir() if path.suffix != '.mkv')

    def other_film_runs(self, name='other'):
        kept, target = self.job, self.target
        media = self.video(name, 'annan')
        self.target = subtitle_candidates(media)[0]
        self.claim(media)
        self.publish()
        self.complete()
        self.assertEqual(self.row()['status'], 'completed')
        self.job, self.target = kept, target

    def interrupted(self, lost, before):
        self.restart()
        swap = pub._swap

        def exchange(temp, target, replace):
            if before:
                lost.rename(self.away)
            swap(temp, target, replace)
            lost.rename(self.away)
        with patch.object(pub, '_swap', exchange), self.assertRaises((OSError, ValueError)):
            self.publish(report=False)
        self.die()


class MovedFolder(Library):
    def test_moved_during_the_exchange_ends_the_job_and_keeps_every_file(self):
        for index, (up, before) in enumerate(((0, True), (0, False), (1, False))):
            with self.subTest(up=up, before=before):
                self.media = self.video(f'film-{index}')
                (self.library / 'annan').mkdir(exist_ok=True)
                lost = self.media.parents[up]
                self.interrupted(lost, before)
                folder = self.away / self.media.parent.relative_to(lost)
                kept = self.texts(folder)
                self.assertEqual(kept, sorted([OLD, NEW]) if not before else kept)
                self.assertIn(OLD, kept)
                self.assertFalse(worker.recover_interrupted_jobs())
                row = self.row()
                self.assertEqual(row['status'], 'failed')
                self.assertIn(GONE, row['message'])
                self.assertEqual(self.texts(folder), kept)
                self.assertFalse(lost.exists())
                with self.sql() as db:
                    self.assertEqual(db.execute('SELECT state,temporary IS NOT NULL FROM subtitle_outputs WHERE job_id=?',
                                                (self.job['id'],)).fetchone(), ('conflict', 1))
                self.other_film_runs(f'other-{index}')
                self.away.rename(lost)
                self.assertFalse(worker.recover_interrupted_jobs())
                with self.sql() as db:
                    state = db.execute('SELECT state FROM subtitle_outputs WHERE job_id=?', (self.job['id'],)).fetchone()[0]
                self.assertEqual((state, self.texts(self.media.parent)), ('aborted', [OLD]) if before else ('published', [NEW]))
                self.assertEqual(self.row()['status'], 'failed')
                pub.language_settled(self.db, self.media, 'sv')

    def test_moved_after_publication_and_back(self):
        self.claim()
        self.publish()
        self.media.parent.rename(self.away)
        self.complete()
        self.assertFalse(worker._UNSAVED_ENDS)
        self.assertEqual(self.row()['status'], 'failed')
        self.assertIn(GONE, self.row()['message'])
        self.assertEqual(self.states(), [('sv', 'conflict')])
        self.other_film_runs()
        self.assertEqual(pub.settle_returned(self.db), 0)
        self.away.rename(self.media.parent)
        self.assertEqual((pub.settle_returned(self.db), pub.settle_returned(self.db)), (1, 0))
        with self.sql() as db:
            self.assertEqual(db.execute('SELECT state FROM subtitle_outputs WHERE job_id=?', (self.job['id'],)).fetchone()[0],
                             'published')
            self.assertFalse(db.execute('SELECT * FROM subtitle_conflicts').fetchall())
        self.assertEqual(self.target.read_text(), NEW)

    def test_a_changed_film_or_text_that_returns_is_never_restored(self):
        for name in ('video', 'text'):
            with self.subTest(name=name):
                self.media = self.video(name)
                self.target = subtitle_candidates(self.media)[0]
                self.claim(self.media)
                self.publish()
                self.media.parent.rename(self.away)
                self.complete()
                (self.away / (self.media if name == 'video' else self.target).name).write_bytes(b'something else')
                self.away.rename(self.media.parent)
                pub.settle_returned(self.db)
                with self.sql() as db:
                    self.assertEqual(db.execute('SELECT state FROM subtitle_outputs WHERE job_id=?', (self.job['id'],)).fetchone()[0],
                                     'archived' if name == 'video' else 'conflict')
                self.assertEqual(self.target.read_text(), NEW if name == 'video' else 'something else')

    def test_another_folder_under_the_same_name_is_a_moved_folder(self):
        self.claim()
        self.publish()
        self.media.parent.rename(self.away)
        self.media.parent.mkdir()
        self.complete()
        self.assertEqual(self.row()['status'], 'failed')
        self.assertIn(GONE, self.row()['message'])

    def test_a_folder_gone_during_a_removal_becomes_a_conflict_and_settles_when_it_returns(self):
        self.target.write_text(OLD)
        with patch.object(jobs, '_remove_confirmed', side_effect=base.worker.JobCancelled('stop')) as stopped:
            with patch.object(pub, '_settle_removal', side_effect=OSError(5, 'io')), self.assertRaises(worker.JobCancelled):
                jobs.delete_subtitle_now(self.db, str(self.media), 'clip', str(self.target), [self.library])
        self.assertTrue(stopped.called)
        self.media.parent.rename(self.away)
        self.assertEqual(pub.settle_removals(self.db), 0)
        with self.sql() as db:
            self.assertEqual(db.execute('SELECT state,scope FROM subtitle_removals').fetchone(), ('conflict', 'video'))
        self.away.rename(self.media.parent)
        self.assertEqual(pub.settle_removals(self.db), 0)
        with self.sql() as db:
            self.assertEqual(db.execute('SELECT state FROM subtitle_removals').fetchone()[0], 'aborted')
            self.assertFalse(db.execute("SELECT 1 FROM subtitle_jobs WHERE status='deleted'").fetchall())
        self.assertEqual(self.target.read_text(), OLD)


class LostLibrary(Library):
    def lose(self, empty):
        self.library.rename(self.away)
        if empty:
            self.library.mkdir()

    def back(self, empty):
        if empty:
            shutil.rmtree(self.library)
        self.away.rename(self.library)

    def test_an_exchange_waits_for_the_library_and_settles_when_it_is_back(self):
        for empty in (False, True):
            with self.subTest(empty=empty):
                name = f'film-{empty}'
                self.media = self.video(name)
                self.interrupted(self.library, False)
                if empty:
                    self.library.mkdir()
                for _ in range(2):
                    self.assertEqual(worker.recover_interrupted_jobs(), {self.job['id']})
                    self.assertEqual(self.row()['status'], 'writing')
                    self.assertIn('Väntar på lagring', self.row()['message'])
                self.back(empty)
                self.assertFalse(worker.recover_interrupted_jobs())
                self.assertEqual(self.row()['status'], 'completed')
                self.assertEqual(self.texts(self.media.parent), [NEW])

    def test_the_wait_is_visible_bounded_and_never_stops_other_films_or_a_cancellation(self):
        self.claim()
        self.publish()
        self.lose(True)
        clock = [1000.0]
        with patch.object(pub.time, 'monotonic', lambda: clock[0]), \
                patch.object(pub, '_settle_end', side_effect=pub._settle_end) as looked:
            self.complete()
            for _ in range(3600):
                self.assertTrue(worker.save_pending_ends())
                clock[0] += 1
            self.assertLess(looked.call_count, 130)
            self.assertGreater(looked.call_count, 100)
            self.assertEqual(self.row()['status'], 'writing')
            self.assertIn('Väntar på lagring', self.row()['message'])
            self.assertIsNone(worker.claim_job())
            waiting = self.job
            with patch('subtitle_paths.MEDIA_ROOTS', (self.root / 'second',)):
                other = self.root / 'second' / 'other.mkv'
                other.parent.mkdir()
                other.write_bytes(b'other')
                self.target = subtitle_candidates(other)[0]
                self.claim(other)
                self.publish()
                self.complete()
                self.assertEqual(self.row()['status'], 'completed')
            self.job = waiting
            looks = looked.call_count
            self.assertTrue(worker.save_pending_ends())
            self.assertEqual(looked.call_count, looks)
            self.status('cancel_requested')
            self.assertTrue(worker.save_pending_ends())
            self.assertEqual(self.row()['status'], 'cancelled')
        self.assertFalse(pub._waits)
        self.back(True)
        self.assertEqual(subtitle_candidates(self.media)[0].read_text(), NEW)

    def test_the_library_returns_during_the_pause(self):
        self.claim()
        self.publish()
        self.lose(False)
        clock = [1000.0]
        with patch.object(pub.time, 'monotonic', lambda: clock[0]):
            self.complete()
            for _ in range(20):
                worker.save_pending_ends()
            self.back(False)
            clock[0] += 31
            self.assertTrue(worker.save_pending_ends())
        self.assertEqual((self.row()['status'], self.row()['message']), ('completed', base.KLAR))

    def test_a_journal_from_before_590_is_judged_as_before(self):
        self.claim()
        self.publish()
        with self.sql() as db:
            db.execute('DELETE FROM subtitle_places')
        self.media.parent.rename(self.away)
        self.die()
        self.assertEqual(worker.recover_interrupted_jobs(), {self.job['id']})
        self.away.rename(self.media.parent)
        self.assertFalse(worker.recover_interrupted_jobs())
        self.assertEqual(self.row()['status'], 'completed')

    def test_a_new_mount_needs_another_known_film_as_witness(self):
        witness = self.video('witness')
        place = pub.place_of(self.media)
        self.media.parent.rename(self.away)
        self.assertTrue(self.gone(place))
        spot, identity = pub._spot, pub.video_id

        def moved_spot(path):
            device, *rest = spot(path)
            return [device + 1, *rest]

        def moved_id(path):
            device, *rest = json.loads(identity(path))
            return json.dumps([device + 1, *rest])
        with patch.object(pub, '_spot', moved_spot), patch.object(pub, 'video_id', moved_id):
            self.assertFalse(self.gone(place))
            for proof, answer in (('wrong', False), (pub.content_proof(witness), True)):
                library = {'items': [{'path': str(witness), 'video_id': identity(witness), 'content_proof': proof}]}
                with self.sql() as db:
                    db.execute("INSERT OR REPLACE INTO metadata VALUES ('library_scan',?)", (json.dumps(library),))
                self.assertEqual(self.gone(place), answer, proof)

    def gone(self, place):
        with pub.connection(self.db) as db:
            return pub.proven_gone(db, self.media, place)

    def test_every_doubt_is_a_wait(self):
        place = pub.place_of(self.media)
        self.assertFalse(self.gone(place))
        self.media.parent.rename(self.away)
        for wrong in (None, '', '{}', '[]', json.dumps([str(self.library), []]), json.dumps(['/elsewhere', [[1, 2]]])):
            self.assertFalse(self.gone(wrong), wrong)
        with patch.object(pub, '_spot', side_effect=PermissionError(13, 'no')):
            self.assertFalse(self.gone(place))
        spot = pub._spot
        with patch.object(pub, '_spot', lambda path: [*spot(path)[:2], 12345]):
            self.assertFalse(self.gone(place))
        (self.library / 'serie').rename(self.root / 'serie')
        self.assertFalse(self.gone(place))
        (self.root / 'serie').rename(self.library / 'serie')
        spots = [pub._spot(self.library), OSError(5, 'io')]
        with patch.object(pub, '_spot', side_effect=spots):
            self.assertFalse(self.gone(place))
        self.assertTrue(self.gone(place))
        self.assertIsNone(pub.place_of(self.root / 'outside.mkv'))


REAL = textwrap.dedent("""
    import json, os, shutil, subprocess, sys
    from pathlib import Path
    from unittest.mock import patch
    import jobs, subtitle_paths, subtitle_publication as pub
    root = Path(sys.argv[1]); library = root / 'library'; share = library / 'share'; db = root / 'state.db'
    share.mkdir(parents=True); subtitle_paths.MEDIA_ROOTS = (library,)
    mount = lambda: subprocess.run(['mount', '-t', 'tmpfs', 'tmpfs', str(share)], check=True)
    umount = lambda: subprocess.run(['umount', str(share)], check=True)
    media, known = share / 'serie/film/film.mkv', share / 'serie/known/known.mkv'
    def fill():
        for path in (media, known):
            path.parent.mkdir(parents=True); path.write_bytes(path.name.encode() * 50)
    mount(); fill()
    jobs.initialize_jobs(db)
    with pub.connection(db) as c:
        c.execute('CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT)')
        c.execute("INSERT INTO metadata VALUES ('library_scan',?)", (json.dumps({'items': [
            {'path': str(known), 'video_id': pub.video_id(known), 'content_proof': pub.content_proof(known)}]}),))
    job = {'id': jobs.enqueue_job(db, str(media), 'film')}
    with pub.connection(db) as c: c.execute("UPDATE subtitle_jobs SET status='writing'")
    target = pub.publish(db, job, media, 'sv', sys.argv[2], 1, RuntimeError)
    pub.report_result(db, job['id'], 'sv')
    def end():
        pub._waits.clear()
        try: return pub.settle_end(db, job['id'], 'completed', 'Klar')[0]
        except pub.StorageWait: return 'waits'
    seen = [end()]
    umount(); seen.append(end())
    mount(); seen.append(end())                      # a new, empty disk
    fill(); target.write_text(sys.argv[2]); seen.append(end())      # the same films on the new mount
    shutil.rmtree(media.parent); seen.append(end())  # really gone there, and `known` proves the library
    print(json.dumps(seen))
""")


class RealMount(unittest.TestCase):
    def test_a_real_unmount_waits_and_a_real_missing_folder_does_not(self):
        with tempfile.TemporaryDirectory() as folder:
            if not shutil.which('unshare') or subprocess.run(
                    ['unshare', '-rm', 'mount', '-t', 'tmpfs', 'tmpfs', folder], capture_output=True, timeout=20).returncode:
                self.skipTest('unprivileged mounts are not available here')
            environment = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path), SUBSYNQ_OUTPUT_MODE='')
            result = subprocess.run(['unshare', '-rm', sys.executable, '-c', REAL, folder, NEW], env=environment,
                                    capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), ['completed', 'waits', 'waits', 'completed', 'failed'])


if __name__ == '__main__':
    unittest.main()
