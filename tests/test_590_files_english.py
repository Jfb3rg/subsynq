import contextlib
import inspect
import json
import sqlite3
from unittest.mock import patch

import jobs
import server
import subtitle_paths
import subtitle_publication as pub
import test_589_queue_views as views
from subtitle_paths import subtitle_candidates
from test_580_file_fixes import rewrite_in_place
from test_580_files import Base, NEW, OLD

SV, EN = NEW.replace('Ny', 'Svenska'), NEW.replace('Ny', 'English')
SV2, EN2 = SV.replace('.', '!'), EN.replace('.', '!')
FILM, OTHER_FILM = b'first film ' * 9000, b'other film ' * 9000


class English(Base):
    form, post, saved = views.QueueViews.form, views.QueueViews.post, views.QueueViews.saved

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(subtitle_paths, 'MEDIA_ROOTS', (self.root,)))
        self.enterContext(patch.object(server, 'probe_media', return_value={'status': 'ok'}))
        self.active, _ = self.video(text=None)
        jobs.enqueue_job(self.db, str(self.active), self.active.name)
        self.sql("UPDATE subtitle_jobs SET status='transcribing'")
        self.film()

    def sql(self, *query):
        with contextlib.closing(sqlite3.connect(self.db)) as db, db:
            return db.execute(*query).fetchall()

    def film(self, english=EN):
        self.media, _ = self.video(text=None, content=FILM)
        self.sv, self.en = (subtitle_candidates(self.media, language)[0] for language in ('sv', 'en'))
        self.start(jobs.enqueue_job(self.db, str(self.media), self.media.name))
        self.write('sv', SV)
        if english:
            self.write('en', english)
        self.end()

    def start(self, job_id):
        self.job = {'id': job_id, 'media_path': str(self.media), '_english_requested': True}
        self.sql("UPDATE subtitle_jobs SET status='writing' WHERE id=?", (job_id,))
        pub.preflight(self.db, self.job, self.media)

    def write(self, language, text):
        if language == 'en':
            pub.language_ready(self.db, self.job, self.media, 'en')
        path = pub.publish(self.db, self.job, self.media, language, text, 1, RuntimeError)
        pub.report_result(self.db, self.job['id'], language)
        return path

    def end(self):
        status, message, _ = pub.settle_end(self.db, self.job['id'], 'completed', 'Klar')
        self.sql('UPDATE subtitle_jobs SET status=?,message=? WHERE id=?', (status, message, self.job['id']))
        return status

    def rerun(self):
        self.scan()
        self.assertEqual(self.post('retry', self.form('retry')), '/queue?job=queued')
        job = jobs.latest_jobs(self.db)[str(self.media)]
        self.assertEqual(job['status'], 'restart_queued')
        self.start(job['id'])

    def approval(self):
        rows = self.sql('SELECT sha,made_by,reason FROM subtitle_approvals WHERE job_id=?', (self.job['id'],))
        return rows[0] if rows else None

    def kept(self, reason, content):
        self.write('sv', SV2)
        with self.assertRaisesRegex(pub.LanguageKept, reason):
            self.write('en', EN2)
        with self.assertRaises(FileExistsError):
            pub.publish(self.db, self.job, self.media, 'en', EN2, 1, RuntimeError)
        self.assertEqual(self.end(), 'completed')
        self.assertEqual((self.sv.read_text(), self.en.read_text()), (SV2, content))
        self.assertFalse(list(self.root.glob('*.part')))
        with pub.connection(self.db) as db:
            note = pub.status_note(db, self.job['id'])
        self.assertIn('Svenska klar', note)
        self.assertRegex(note, reason)

    def test_an_own_unchanged_file_is_replaced_for_the_same_and_for_another_film(self):
        for content in (FILM, OTHER_FILM):
            with self.subTest(content=content[:5]):
                self.film()
                first = self.job['id']
                self.media.write_bytes(content)
                self.rerun()
                sha, made_by, reason = self.approval()
                self.assertEqual((sha, made_by, reason), (pub.digest(self.en), first, None))
                self.write('sv', SV2)
                self.write('en', EN2)
                self.assertEqual(self.end(), 'completed')
                self.assertEqual((self.sv.read_text(), self.en.read_text()), (SV2, EN2))
                self.assertFalse(list(self.root.glob('*.part')))
                item = self.item(self.media, self.saved())
                self.assertEqual((item['ai_sv_state'], item['ai_en_state']), ('current', 'current'))
                video = pub.video_id(self.media)
                self.assertEqual(self.sql("SELECT language,video FROM subtitle_outputs WHERE job_id=? AND state='published' "
                                          'ORDER BY language', (self.job['id'],)), [('en', video), ('sv', video)])

    def test_an_edited_an_external_and_a_second_english_file_stay(self):
        for name, reason in (('edited', 'har ändrats sedan'), ('external', 'saknar publiceringsbevis'), ('two', 'flera AI-filer')):
            with self.subTest(name=name):
                self.film(english=None if name == 'external' else EN)
                self.media.write_bytes(OTHER_FILM)
                content = EN
                if name != 'two':
                    content = OLD
                    self.en.write_text(OLD)
                else:
                    subtitle_candidates(self.media, 'en')[1].write_text(OLD)
                self.rerun()
                self.assertIsNone(self.approval()[0])
                self.kept(reason, content)

    def test_a_file_that_changes_or_appears_during_the_job_stays(self):
        for before in (EN, None):
            with self.subTest(before=bool(before)):
                self.film(english=before)
                self.rerun()
                self.assertEqual(bool(self.approval()), bool(before))
                self.write('sv', SV2)
                self.en.write_text(OLD)
                with self.assertRaises(FileExistsError):
                    self.write('en', EN2)
                self.assertEqual(self.end(), 'completed')
                self.assertEqual((self.sv.read_text(), self.en.read_text()), (SV2, OLD))
        self.film()
        self.rerun()
        self.write('sv', SV2)
        swap = pub._stage

        def edited(*args):
            self.en.write_text(OLD)
            return swap(*args)
        with patch.object(pub, '_stage', edited), self.assertRaises(pub.LanguageKept):
            self.write('en', EN2)
        self.assertEqual((self.end(), self.en.read_text(), self.sv.read_text()), ('completed', OLD, SV2))
        self.assertFalse(list(self.root.glob('*.part')))

    def test_a_removed_english_file_is_not_replaced_by_an_old_confirmation(self):
        self.rerun()
        self.write('sv', SV2)
        self.en.unlink()
        with self.assertRaises(pub.LanguageKept):
            self.write('en', EN2)
        self.assertFalse(self.en.exists())
        self.assertEqual(self.end(), 'completed')

    def test_an_unsettled_english_exchange_gives_no_approval(self):
        self.sql("UPDATE subtitle_outputs SET state='conflict' WHERE job_id=? AND language='en'", (self.job['id'],))
        self.sql("INSERT INTO subtitle_conflicts VALUES (?,'en',1,'target','prepared',NULL,'test')", (self.job['id'],))
        self.start(jobs.enqueue_restart(self.db, str(self.media), 'film', str(self.sv)))
        self.assertEqual(self.approval()[2], 'ett tidigare filbyte är inte avstämt')
        self.write('sv', SV2)
        with self.assertRaises(ValueError):
            self.write('en', EN2)
        self.assertEqual((self.sv.read_text(), self.en.read_text()), (SV2, EN))

    def test_the_video_changes_after_the_confirmation(self):
        for step in ('before', 'between'):
            with self.subTest(step=step):
                self.film()
                self.rerun()
                if step == 'between':
                    self.write('sv', SV2)
                rewrite_in_place(self.media, OTHER_FILM)
                for language in ('sv', 'en') if step == 'before' else ('en',):
                    with self.assertRaises(ValueError):
                        pub.publish(self.db, self.job, self.media, language, EN2, 1, RuntimeError)
                self.assertEqual((self.sv.read_text(), self.en.read_text()), (SV if step == 'before' else SV2, EN))

    def test_a_page_that_showed_another_english_file_approves_nothing(self):
        self.scan()
        form = self.form('retry')
        before = jobs.latest_jobs(self.db)[str(self.media)]['id']
        self.en.write_text(OLD)
        self.assertEqual(self.post('retry', form), '/queue?job=review')
        self.assertEqual(jobs.latest_jobs(self.db)[str(self.media)]['id'], before)

    def test_the_approval_and_the_intent_are_one_transaction(self):
        self.scan()
        count = self.sql('SELECT COUNT(*) FROM subtitle_intents')
        with patch.object(pub, '_approve_own', side_effect=sqlite3.OperationalError('stop')), \
                self.assertRaises(sqlite3.OperationalError):
            jobs.enqueue_restart(self.db, str(self.media), 'film', str(self.sv))
        self.assertEqual(self.sql('SELECT COUNT(*) FROM subtitle_intents'), count)
        self.assertEqual(jobs.latest_jobs(self.db)[str(self.media)]['status'], 'completed')
        self.assertFalse(self.sql('SELECT * FROM subtitle_approvals'))

    def test_an_ordinary_job_never_replaces_english(self):
        self.sv.unlink()
        self.start(jobs.enqueue_job(self.db, str(self.media), 'film'))
        self.assertIsNone(self.approval())
        self.write('sv', SV2)
        with self.assertRaises(FileExistsError):
            self.write('en', EN2)
        self.assertEqual(self.en.read_text(), EN)

    def test_a_grade_from_an_earlier_film_does_not_protect_its_text_from_the_new_one(self):
        for content, replaced in ((OTHER_FILM, True), (FILM, False)):
            with self.subTest(replaced=replaced):
                self.film()
                self.sql('UPDATE subtitle_results SET quality=? WHERE job_id=?',
                         (json.dumps({'decision': {'grade': 'approved'}}), self.job['id']))
                if replaced:
                    self.media.write_bytes(content)
                self.rerun()
                self.job['target_outcomes'] = {language: {'grade': 'uncertain', 'reasons': []} for language in ('sv', 'en')}
                for language, text in (('sv', SV2), ('en', EN2)):
                    with contextlib.nullcontext() if replaced else self.assertRaisesRegex(ValueError, 'verifierad undertext'):
                        self.write(language, text)
                self.assertEqual((self.sv.read_text(), self.en.read_text()), (SV2, EN2) if replaced else (SV, EN))

    def test_the_question_names_the_english_file_and_only_when_there_is_one(self):
        self.scan()
        item = self.item(self.media, self.saved())
        for shown in (item, None):
            self.assertIn('engelska AI-filen', server.confirm_rerun('confirm_restart', shown, 'sv'))
            self.assertIn('English AI file', server.confirm_rerun('confirm_restart', shown, 'en'))
        self.assertNotIn('engelska AI-filen', server.confirm_rerun('confirm_restart', dict(item, ai_en_exists=False), 'sv'))
        row = server.render_queue_job_row(jobs.latest_jobs(self.db)[str(self.media)], {str(self.media): item},
                                          server.SCAN_TOKEN, cancellable=False)
        self.assertIn('engelska AI-filen', row)

    def test_the_worker_asks_before_the_english_model_and_shows_the_reason(self):
        import worker
        source = inspect.getsource(worker._work)
        asked = source.index("publication.language_ready(DATABASE, job, media, 'en')")
        self.assertLess(source.index('output, doubtful = write_primary(job, media, translated)'), asked)
        self.assertIn('output = write_srt(job, media, translated)', inspect.getsource(worker.write_primary))
        self.assertLess(asked, source.index("MODEL_JOB.phase = 'english_translation'"))
        self.assertIn('isinstance(error, publication.LanguageKept)', source[asked:])
