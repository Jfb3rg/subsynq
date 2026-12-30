import contextlib
import os
import sqlite3
import threading
from unittest.mock import patch

import jobs
import server
import subtitle_paths
import subtitle_publication as pub
import test_589_queue_views as views
from test_580_files import Base, NEW, OLD, every_stop


class Removal(Base):
    form, post, saved, prepare = (vars(views.QueueViews)[name] for name in ('form', 'post', 'saved', 'prepare'))

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(subtitle_paths, 'MEDIA_ROOTS', (self.root,)))
        self.enterContext(patch.object(server, 'probe_media', return_value={'status': 'ok'}))
        self.enterContext(patch.object(server, 'delete_subtitle_now',
                                       lambda *args, **kw: jobs.delete_subtitle_now(*args, roots=[self.root], **kw)))
        self.active, _ = self.video(text=None)
        jobs.enqueue_job(self.db, str(self.active), self.active.name)
        self.sql("UPDATE subtitle_jobs SET status='transcribing'")

    def sql(self, *query):
        with contextlib.closing(sqlite3.connect(self.db, timeout=10)) as db, db:
            return db.execute(*query).fetchall()

    def deleted(self):
        return self.sql("SELECT COUNT(*) FROM subtitle_jobs WHERE status='deleted'")[0][0]

    def states(self):
        return [row[0] for row in self.sql('SELECT state FROM subtitle_removals ORDER BY id')]

    def bulk(self, form):
        return self.post('bulk', dict(form, action='delete', return_kind='movie'))


class Buttons(Removal):
    def test_a_confirmed_removal_is_recorded_once_and_a_second_click_says_it_was_gone(self):
        for bulk in (False, True):
            with self.subTest(bulk=bulk):
                self.prepare()
                form, before = self.form('delete'), self.deleted()
                press = self.bulk if bulk else lambda form: self.post('delete', form)
                self.assertRegex(press(form), 'done=1&skipped=0$' if bulk else '=deleted$')
                self.assertFalse(self.target.exists())
                row = self.sql('SELECT state,moved,job_id FROM subtitle_removals ORDER BY id DESC LIMIT 1')[0]
                self.assertEqual(row[:2], ('done', '1'))
                self.assertEqual(self.sql('SELECT status FROM subtitle_jobs WHERE id=?', (row[2],)), [('deleted',)])
                self.assertRegex(press(form), 'done=0&skipped=1$' if bulk else '=gone$')
                self.assertEqual(self.deleted(), before + 1)

    def test_a_text_that_was_already_gone_is_reported_and_never_recorded(self):
        for bulk in (False, True):
            with self.subTest(bulk=bulk):
                self.prepare()
                form = self.form('delete')
                self.target.unlink()
                self.assertRegex(self.bulk(form) if bulk else self.post('delete', form), 'done=0&skipped=1&gone=1$' if bulk else '=gone$')
                self.assertEqual((self.deleted(), self.states()), (0, []))
                self.assertFalse(self.item(self.media, self.saved())['ai_sv_exists'])

    def test_missing_video_empty_folder_metadata_only_and_lost_storage_approve_nothing(self):
        for name in ('video', 'empty', 'metadata', 'folder'):
            for bulk in (False, True):
                with self.subTest(name=name, bulk=bulk):
                    self.prepare()
                    form = self.form('delete')
                    self.media.unlink()
                    if name in ('empty', 'folder'):
                        self.target.unlink()
                    if name == 'metadata':
                        self.target.unlink()
                        self.media.with_suffix('.nfo').write_text('<movie/>')
                    away = self.base / 'away'
                    if name == 'folder':
                        self.root.rename(away)
                    with patch.object(server, 'refresh_changed_view', return_value=False):
                        answer = self.bulk(form) if bulk else self.post('delete', form)
                    self.assertRegex(answer, 'done=0&skipped=1&review=1$' if bulk else '=unverified$')
                    if name == 'folder':
                        away.rename(self.root)
                    self.assertEqual((self.deleted(), self.states(), self.target.exists()), (0, [], name == 'video'))

    def test_a_stale_page_never_removes_or_hides_a_newer_text(self):
        for step in ('new text', 'new video', 'no form version', 'gone and new video'):
            with self.subTest(step=step):
                self.prepare()
                form = self.form('delete')
                if step == 'new text':
                    self.target.write_text(NEW)
                elif step == 'no form version':
                    self.target.unlink()
                    form['delete_version'] = ''
                else:
                    self.media.write_bytes(b'another film')
                    if step.startswith('gone'):
                        self.target.unlink()
                kept = self.target.read_text() if self.target.exists() else None
                self.assertRegex(self.post('delete', form), '=review$')
                self.assertEqual((self.deleted(), self.states()), (0, []))
                self.assertEqual(self.target.read_text() if self.target.exists() else None, kept)

    def test_a_text_written_after_the_removal_survives_the_second_click(self):
        self.prepare()
        form = self.form('delete')
        self.post('delete', form)
        self.target.write_text(NEW)
        self.post('delete', form)
        self.scan()
        self.assertEqual(self.post('delete', form), '/queue?job=review')
        self.assertEqual((self.deleted(), self.target.read_text()), (1, NEW))

    def test_the_notice_is_shown_in_both_languages(self):
        for lang, text in (('sv', 'saknades redan'), ('en', 'already missing')):
            self.assertIn(text, server.ALREADY_GONE[lang])
            self.assertIn(text, server.BULK_GONE[lang].format(n=2))


class Races(Removal):
    def direct(self, form):
        return jobs.delete_subtitle_now(self.db, str(self.media), self.media.name, str(self.target), [self.root],
                                        confirmed={form['delete_version']})

    def test_two_clicks_at_the_same_moment_give_one_removal(self):
        for _ in range(8):
            self.prepare()
            form, before, answers = self.form('delete'), self.deleted(), []
            gate = threading.Barrier(2)

            def press():
                gate.wait()
                try:
                    answers.append(self.direct(form))
                except (ValueError, OSError, sqlite3.Error) as error:
                    answers.append(error)
            threads = [threading.Thread(target=press) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(30)
            self.assertEqual(sum(isinstance(answer, int) for answer in answers), 1, answers)
            self.assertEqual((self.deleted(), self.target.exists()), (before + 1, False))

    def test_a_job_queued_while_the_text_is_being_removed_is_refused(self):
        real = jobs._remove_confirmed
        for enqueue in (lambda: jobs.enqueue_job(self.db, str(self.media), 'film'),
                        lambda: jobs.enqueue_restart(self.db, str(self.media), 'film', str(self.target)),
                        lambda: jobs.enqueue_delete(self.db, str(self.media), 'film', str(self.target))):
            for late in (False, True):
                with self.subTest(late=late):
                    self.prepare()
                    form, refused = self.form('delete'), []

                    def queue():

                        try:
                            enqueue()
                        except (ValueError, sqlite3.OperationalError) as error:
                            refused.append(error)

                    def during(*args, moved, **values):
                        def after():
                            moved()
                            db.commit()
                            queue()
                            db.execute('BEGIN IMMEDIATE')
                        if not late:
                            db.commit()
                            queue()
                            db.execute('BEGIN IMMEDIATE')
                        return real(*args, moved=after if late else moved, **values)
                    connection = pub.connection

                    @contextlib.contextmanager
                    def shared(database):
                        nonlocal db
                        with connection(database) as opened:
                            db = opened
                            yield opened
                    db = None
                    with patch.object(jobs, '_remove_confirmed', during), patch.object(pub, 'connection', shared):
                        self.assertIsInstance(self.direct(form), int)
                    self.assertEqual(len(refused), 1)
                    self.assertFalse(self.target.exists())
                    self.assertEqual(jobs.latest_jobs(self.db)[str(self.media)]['status'], 'deleted')

    def test_a_queued_job_stops_the_button_and_keeps_the_text(self):
        self.prepare()
        form = self.form('delete')
        jobs.enqueue_restart(self.db, str(self.media), 'film', str(self.target))
        with self.assertRaisesRegex(ValueError, 'Ett jobb för videon pågår'):
            self.direct(form)
        self.assertEqual((self.deleted(), self.target.read_text()), (0, OLD))

    def test_a_text_that_vanishes_or_changes_right_before_the_move(self):
        for change in ('gone', 'new'):
            with self.subTest(change=change):
                self.prepare()
                form, plan = self.form('delete'), pub.plan_removal

                def planned(*args, **values):
                    removal = plan(*args, **values)
                    if change == 'gone':
                        self.target.unlink()
                    else:
                        self.target.write_text(NEW)
                    return removal
                with patch.object(pub, 'plan_removal', planned):
                    if change == 'gone':
                        self.assertIsNone(self.direct(form))
                        self.assertEqual(self.states()[-1], 'absent')
                    else:
                        with self.assertRaises(ValueError):
                            self.direct(form)
                        self.assertEqual(self.target.read_text(), NEW)
                self.assertEqual(self.deleted(), 0)

    def test_a_stop_at_every_step_records_only_a_real_removal(self):
        def prepare():
            self.prepare()
            return self.form('delete')

        def verify(_, stopped):
            pub.settle_removals(self.db)
            rows = self.sql('SELECT r.state,r.moved,j.status FROM subtitle_removals r LEFT JOIN subtitle_jobs j ON j.id=r.job_id '
                            'WHERE r.media=?', (str(self.media),))
            recorded = self.sql("SELECT COUNT(*) FROM subtitle_jobs WHERE status='deleted' AND media_path=?", (str(self.media),))[0][0]
            self.assertEqual(recorded, 0 if self.target.exists() else 1)
            if self.target.exists():
                self.assertEqual(self.target.read_text(), OLD)
                self.assertNotIn('done', [row[0] for row in rows])
            else:
                self.assertEqual(rows, [('done', '1', 'deleted')])
            self.assertFalse([name for name in os.listdir(self.root) if name.startswith('.subsynq')])
        every_stop(self, prepare, self.direct, verify)

    def test_a_text_that_vanished_during_a_stop_was_not_removed_by_us(self):
        self.prepare()
        form = self.form('delete')
        with patch.object(jobs, '_remove_confirmed', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.direct(form)
        self.assertEqual(self.states(), ['planned'])
        self.target.unlink()
        server.settle_interrupted_files()
        self.assertEqual((self.states(), self.deleted()), (['absent'], 0))
        self.assertFalse(self.item(self.media, self.saved())['ai_sv_exists'])
