import contextlib
import json
import os
import sqlite3
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest.mock import patch

import file_generation
import jobs
import library
import scan_state
import server
import subtitle_cleanup as cleanup
import subtitle_publication as pub
import subtitle_trash
from subtitle_paths import existing_targets

OLD = '1\n00:00:00,000 --> 00:00:02,000\nGammal.\n'
NEW = '1\n00:00:00,000 --> 00:00:02,000\nNy.\n'
LONG = '1\n00:00:00,000 --> 00:00:09,000\n' + 'Ett långt ord följer här och sedan ett till ' * 2 + '\n'


class Stop(BaseException):
    pass


@contextlib.contextmanager
def dies_at(step, before):
    state = {'count': 0, 'dead': False}

    def wrap(call):
        def run(*args, **values):
            if state['dead']:
                raise Stop()
            state['count'] += 1
            if state['count'] > step:
                state['dead'] = True
                if not before:
                    call(*args, **values)
                raise Stop()
            return call(*args, **values)
        return run
    with contextlib.ExitStack() as stack:
        for name in ('rename', 'unlink', 'link', 'replace', 'mkdir', 'rmdir'):
            stack.enter_context(patch.object(os, name, wrap(getattr(os, name))))
        stack.enter_context(patch.object(pub, '_swap', wrap(pub._swap)))
        yield state


def every_stop(test, prepare, operate, verify):
    for before in (True, False):
        step = 0
        while True:
            test.assertLess(step, 128, "the crash sweep must terminate")
            with test.subTest(step=step, before=before):
                context = prepare()
                stopped = False
                try:
                    with dies_at(step, before):
                        operate(context)
                except Stop:
                    stopped = True
                verify(context, stopped)
            if not stopped:
                break
            step += 1
        test.assertGreater(step, 2, 'the operation has steps to stop at')


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.root = self.base / 'movies'
        self.root.mkdir()
        self.db = self.base / 'state.db'
        self.trash = self.base / 'trash'
        self.enterContext(patch.dict(os.environ, SUBSYNQ_OUTPUT_MODE=''))
        self.enterContext(patch.multiple(server, CONFIG=self.base, DATABASE=self.db))
        self.enterContext(patch.dict(scan_state.LIBRARY_ROOTS, movie=str(self.root)))
        server.initialize()
        self.count = 0

    def video(self, name=None, text=OLD, content=b'video'):
        self.count += 1
        media = self.root / (name or f'Film-{self.count}.mkv')
        media.write_bytes(content)
        target = media.with_suffix('.ai.sv.srt')
        if text:
            target.write_text(text)
        return media, target

    def scan(self, previous=None, **values):
        items = library.scan_library([self.root], probe=lambda _: {'status': 'ok', 'audio': [], 'video': [], 'subtitle': []},
                                     previous=previous, **values)
        with pub.connection(self.db) as db:
            pub.annotate(db, items)
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('library_scan',?)", (json.dumps({'items': items}),))
        return items

    def item(self, media, items=None):
        return next(item for item in (items or self.scan()) if item['path'] == str(media))

    def conflict(self, media, target, language='sv', video=None, scope='target'):
        job_id = jobs.enqueue_job(self.db, str(media), media.name) if language == 'sv' else None
        if job_id is None:
            with pub.connection(self.db) as db:
                job_id = db.execute("INSERT INTO subtitle_jobs(media_path,media_name,status,created_at,updated_at) "
                                    "VALUES (?,?,'writing','','')", (str(media), media.name)).lastrowid
                pub.remember(db, job_id, media, 'manual')
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_jobs SET status='writing' WHERE id=?", (job_id,))
        job = {'id': job_id}
        swap = pub._swap

        def late(temp, public, replace):
            swap(temp, public, replace)
            public.write_text('främmande')
        with patch.object(pub, '_swap', late), self.assertRaises(ValueError):
            pub.publish(self.db, job, media, language, NEW, 1, RuntimeError)
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_jobs SET status='failed' WHERE id=?", (job_id,))
        return job


class A1ShownVersion(Base):
    def test_a_change_before_queueing_is_refused_for_both_languages_and_absence(self):
        def change_sv(media, target): target.write_text(NEW)
        def add_en(media, target): media.with_suffix('.ai.en.srt').write_text(NEW)
        def add_legacy(media, target): media.with_suffix('.sv.ai.srt').write_text(NEW)
        def replace_video(media, target): media.write_bytes(b'annan')
        def restore_times(media, target):
            before = target.stat()
            target.write_text(NEW.replace('Ny.', 'Nyast.'))
            os.truncate(target, before.st_size)
            os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
        for change in (change_sv, add_en, add_legacy, replace_video, restore_times):
            with self.subTest(change.__name__):
                media, target = self.video()
                shown = {pub.item_view(self.item(media))}
                self.assertNotEqual(shown, {''})
                change(media, target)
                content = target.read_bytes()
                with self.assertRaises(pub.ViewChanged):
                    jobs.enqueue_restart(self.db, str(media), media.name, str(target), shown=shown)
                self.assertNotIn(str(media), jobs.latest_jobs(self.db))
                self.assertEqual(target.read_bytes(), content)
                media.unlink()

    def test_the_shown_version_is_accepted_and_a_missing_one_is_not(self):
        media, target = self.video()
        item = self.item(media)
        for shown in (set(), {''}, {'fel'}):
            with self.assertRaises(pub.ViewChanged):
                jobs.enqueue_restart(self.db, str(media), media.name, str(target), shown=shown)
        jobs.enqueue_restart(self.db, str(media), media.name, str(target), shown={pub.item_view(item)})

    def test_absence_is_part_of_what_a_start_form_showed(self):
        media, target = self.video(text=None)
        shown = {pub.item_view(self.item(media))}
        target.write_text(NEW)
        with self.assertRaises(pub.ViewChanged):
            jobs.enqueue_job(self.db, str(media), media.name, shown=shown)
        target.unlink()
        jobs.enqueue_job(self.db, str(media), media.name, shown=shown)

    def test_a_change_after_queueing_stops_before_the_model_and_before_the_exchange(self):
        for after_preflight in (False, True):
            media, target = self.video()
            job = {'id': jobs.enqueue_restart(self.db, str(media), media.name, str(target))}
            with pub.connection(self.db) as db:
                db.execute("UPDATE subtitle_jobs SET status='writing' WHERE id=?", (job['id'],))
            if after_preflight:
                pub.preflight(self.db, job, media)
            target.write_text(NEW.replace('Ny.', 'Handrättad.'))
            with self.assertRaises(FileExistsError):
                if after_preflight:
                    pub.publish(self.db, job, media, 'sv', NEW, 1, RuntimeError)
                else:
                    pub.preflight(self.db, job, media)
            self.assertIn('Handrättad', target.read_text())

    def test_every_form_carries_the_version_and_a_refusal_refreshes_the_row(self):
        media, target = self.video()
        item = self.item(media)
        version = pub.item_view(item)
        html = server.render_media_row(item, token='t')
        self.assertIn(f"name='view_version' value='{version}'", html)
        self.assertIn(f"data-view-version='{version}'", html)
        target.write_text(NEW)
        self.assertTrue(server.refresh_changed_view(str(media)))
        with contextlib.closing(sqlite3.connect(self.db)) as db:
            saved = json.loads(db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()[0])
        self.assertNotEqual(pub.item_view(saved['items'][0]), version)
        self.assertEqual(pub.item_view(saved['items'][0]), pub.disk_view(media))


class A2Recoverable(Base):
    def test_deletion_stopped_at_every_step(self):
        def prepare():
            return self.video()

        def operate(context):
            media, target = context
            jobs.delete_subtitle_now(self.db, str(media), media.name, str(target), [self.root])

        def verify(context, stopped):
            media, target = context
            seen = []
            for _ in range(2):
                self.assertEqual(pub.settle_removals(self.db), 0)
                row = jobs.latest_jobs(self.db).get(str(media))
                seen.append((target.exists(), row and (row['id'], row['status'])))
                self.assertFalse(list(self.root.glob('.subsynq-*')))
            self.assertEqual(seen[0], seen[1])
            exists, row = seen[0]
            # Either the text is back and nothing claims it was removed, or it is gone and the removal is on record.
            self.assertEqual(exists, row is None)
            if exists:
                self.assertEqual(target.read_text(), OLD)
            if not stopped:
                self.assertFalse(exists)
            jobs_open = pub.connection(self.db)
            with jobs_open as db:
                pub.ensure_settled(db, media)
        every_stop(self, prepare, operate, verify)

    def test_a_new_file_after_a_stopped_deletion_never_replaces_the_held_text(self):
        media, target = self.video()
        with contextlib.suppress(Stop), dies_at(1, False):
            jobs.delete_subtitle_now(self.db, str(media), media.name, str(target), [self.root])
        self.assertFalse(target.exists())
        with pub.connection(self.db) as db, self.assertRaisesRegex(ValueError, 'borttagning'):
            pub.ensure_settled(db, media)
        target.write_text(NEW)
        for _ in range(2):
            pub.settle_removals(self.db)
            self.assertEqual(target.read_text(), NEW)
            self.assertEqual([p.read_text() for p in self.root.glob('.subsynq-delete-*/subtitle')], [OLD])

    def test_trash_stopped_at_every_step(self):
        def prepare():
            for path in self.root.iterdir():
                path.unlink()
            for batch in cleanup.list_trash(self.trash):
                cleanup.empty_trash(self.trash)
            return [self.video()[1] for _ in range(2)]

        def operate(targets):
            _, moved, failed = cleanup.trash_files([str(p) for p in targets], [self.root], self.trash)
            self.assertEqual((moved, failed), (2, []))

        def verify(targets, stopped):
            states = []
            for _ in range(2):
                self.assertEqual(cleanup.settle_trash(self.trash), [])
                listed = {entry['original'] for batch in cleanup.list_trash(self.trash)
                          for entry in cleanup._manifest_files(self.trash / batch['id'])}
                states.append((listed, {str(p) for p in targets if p.exists()}))
            self.assertEqual(states[0], states[1])
            listed, present = states[0]
            self.assertEqual(listed | present, {str(p) for p in targets})
            self.assertFalse(listed & present)
            self.assertFalse(list(self.root.glob('.subsynq-*')))
            for batch in cleanup.list_trash(self.trash):
                self.assertEqual(cleanup.restore_batch(batch['id'], [self.root], self.trash)[1], [])
            self.assertEqual([p.read_text() for p in targets], [OLD, OLD])
        every_stop(self, prepare, operate, verify)

    def test_restore_stopped_at_every_step(self):
        for reshaped in (False, True):
            def prepare():
                media, target = self.video(text=LONG if reshaped else OLD)
                if reshaped:
                    batch, changed, _, failed = cleanup.rewrap_files([str(target)], [self.root], self.trash)
                    self.assertEqual((changed, failed), (1, []))
                else:
                    batch = cleanup.trash_files([str(target)], [self.root], self.trash)[0]
                return batch, target

            def operate(context):
                self.assertEqual(cleanup.restore_batch(context[0], [self.root], self.trash), (1, []))

            def verify(context, stopped):
                batch, target = context
                if stopped and reshaped and (self.trash / batch).exists():
                    for entry in cleanup._manifest_files(self.trash / batch):
                        swap = entry.get('exchange')
                        temporary = subtitle_trash.restore_name(entry)
                        if swap and 'working_inode' not in swap and temporary.exists():
                            # Stop between exclusive creation and committing the inode.
                            # Only the test can identify the empty fixture in this window.
                            for _ in range(2):
                                self.assertTrue(cleanup.settle_trash(self.trash))
                                self.assertEqual(temporary.read_bytes(), b'')
                                self.assertEqual(pub.digest(target), swap['old'])
                                self.assertTrue(subtitle_trash.identified(entry))
                            temporary.unlink()
                cleanup.settle_trash(self.trash)
                if (self.trash / batch).exists():
                    self.assertEqual(cleanup.restore_batch(batch, [self.root], self.trash)[1], [])
                self.assertEqual(target.read_text(), LONG if reshaped else OLD)
                self.assertFalse((self.trash / batch).exists())
                self.assertFalse(list(self.root.glob('.subsynq-*')))
            with self.subTest(reshaped=reshaped):
                every_stop(self, prepare, operate, verify)

    def test_reshaping_stopped_at_every_step_keeps_the_original(self):
        def verify(target, stopped):
            cleanup.settle_trash(self.trash)
            stored = [Path(entry['trashed']).read_text() for batch in cleanup.list_trash(self.trash) if not batch.get('protected')
                      for entry in cleanup._manifest_files(self.trash / batch['id']) if entry['original'] == str(target)]
            self.assertIn(LONG, [target.read_text(), *stored])
        every_stop(self, lambda: self.video(text=LONG)[1],
                   lambda target: cleanup.rewrap_files([str(target)], [self.root], self.trash), verify)

    def test_emptying_stopped_at_every_step(self):
        def prepare():
            targets = [self.video()[1] for _ in range(2)]
            return cleanup.trash_files([str(p) for p in targets], [self.root], self.trash)[0]

        def verify(batch, stopped):
            for _ in range(2):
                cleanup.settle_trash(self.trash)
                if stopped and (self.trash / batch).exists():
                    self.assertIsNotNone(subtitle_trash.read_manifest(self.trash / batch))
                    cleanup.empty_trash(self.trash)
            leftovers = [p for p in (self.trash / batch).rglob('*') if p.is_file()] if (self.trash / batch).exists() else []
            self.assertEqual(leftovers, [])
        every_stop(self, prepare, lambda batch: cleanup.empty_trash(self.trash), verify)

    def test_batches_and_files_without_a_valid_entry_are_protected(self):
        target = self.video()[1]
        batch = self.trash / cleanup.trash_files([str(target)], [self.root], self.trash)[0]
        extra = batch / 'movies' / 'okänd.srt'
        extra.write_text('okänd')
        lost = self.trash / '20200101-000000'
        lost.mkdir()
        (lost / 'enda.srt').write_text('text')
        broken = self.trash / '20200101-000001'
        broken.mkdir()
        (broken / 'manifest.json').write_text('{')
        self.assertEqual(cleanup.empty_trash(self.trash), 1)
        self.assertEqual(cleanup.purge_old(self.trash, 1), 0)
        self.assertEqual((extra.read_text(), (lost / 'enda.srt').read_text()), ('okänd', 'text'))
        self.assertTrue(any(entry.get('protected') for entry in cleanup.list_trash(self.trash)))

    def test_an_older_batch_is_upgraded_only_when_identified(self):
        for size, removed in ((len(OLD.encode()), 1), (3, 0)):
            batch = self.trash / f'2020010{removed + 1}-000000'
            stored = batch / 'movies' / 'Film.ai.sv.srt'
            stored.parent.mkdir(parents=True)
            stored.write_text(OLD)
            (batch / 'manifest.json').write_text(json.dumps({'files': [
                {'original': str(self.root / 'Film.ai.sv.srt'), 'trashed': str(stored), 'size': size}]}))
            self.assertEqual(cleanup.empty_trash(self.trash), removed)
            self.assertEqual(stored.exists(), not removed)

    def test_a_copy_that_is_not_identical_never_costs_the_original(self):
        target = self.video()[1]
        with patch.object(subtitle_trash.shutil, 'copy2', lambda source, part, **_: Path(part).write_text('kapad')):
            batch, moved, failed = cleanup.trash_files([str(target)], [self.root], self.trash)
        self.assertEqual((moved, len(failed)), (0, 1))
        self.assertEqual(target.read_text(), OLD)
        self.assertEqual(cleanup.list_trash(self.trash), [])


class A3Generations(Base):
    def test_remount_is_the_same_film_and_equal_size_and_time_is_not(self):
        media, target = self.video(content=b'a' * 300_000)
        media.with_suffix('.sv.srt').write_text(OLD)
        first = self.item(media)
        moved = json.loads(first['video_id'])
        moved[:2] = [-1, -2]
        sidecars = {name: dict(entry, video=json.dumps(moved)) for name, entry in first['sidecar_versions'].items()}
        remounted = dict(first, video_id=json.dumps(moved), sidecar_versions=sidecars)
        again = self.item(media, self.scan([remounted]))
        self.assertEqual(library.subtitle_sources(again), ['ai', 'external'])
        # Another film with the same size and time: everything known about the earlier one must be examined again.
        times = media.stat()
        other = self.root / 'ny'
        other.write_bytes(b'b' * 300_000)
        os.utime(other, ns=(times.st_atime_ns, times.st_mtime_ns))
        other.replace(media)
        replaced = self.item(media, self.scan([remounted]))
        self.assertEqual(library.subtitle_sources(replaced), [])
        self.assertEqual(replaced['ai_sv_state'], 'stale')

    def test_size_and_time_alone_are_doubt_not_proof(self):
        old, new = json.dumps([1, 2, 3, 4]), json.dumps([5, 6, 3, 4])
        self.assertIsNone(file_generation.same_generation(old, new))
        self.assertIsNone(file_generation.same_generation(old, new, 'x', None))
        self.assertIs(file_generation.same_generation(old, new, 'x', 'x'), True)
        self.assertIs(file_generation.same_generation(old, new, 'x', 'y'), False)
        self.assertIs(file_generation.same_generation(old, json.dumps([1, 2, 3, 5]), 'x', 'x'), False)

    def test_an_unchanged_video_is_not_opened_again(self):
        self.video()
        items = self.scan()
        with patch.object(library, 'content_proof', side_effect=AssertionError('opened')):
            self.scan(items)

    def test_an_earlier_attempt_does_not_block_a_proven_new_film_but_doubt_does(self):
        media, _ = self.video(text=None, content=b'a' * 100)
        with pub.connection(self.db) as db:
            db.execute("UPDATE metadata SET value='1' WHERE key='auto_start_jobs'")
        job = jobs.enqueue_job(self.db, str(media), media.name, origin='scan', scanned_item=self.item(media))
        jobs.request_cancel(self.db, job, str(media))
        times = media.stat()
        other = self.root / 'ny'
        other.write_bytes(b'b' * 100)
        os.utime(other, ns=(times.st_atime_ns, times.st_mtime_ns))
        other.replace(media)
        with pub.connection(self.db) as db:
            proof = pub.proof_of(db, job)
            db.execute('UPDATE subtitle_proofs SET proof=NULL')
        server.auto_start_missing_jobs(self.scan())
        self.assertEqual(jobs.latest_jobs(self.db)[str(media)]['id'], job)
        with pub.connection(self.db) as db:
            db.execute('UPDATE subtitle_proofs SET proof=?', (proof,))
        server.auto_start_missing_jobs(self.scan())
        self.assertNotEqual(jobs.latest_jobs(self.db)[str(media)]['id'], job)


class A4SameRules(Base):
    def test_unicode_and_case_forms_are_one_name_and_the_real_name_is_opened(self):
        name = 'Åsa & Örjan é'
        for video_form, text_form in (('NFC', 'NFD'), ('NFD', 'NFC')):
            for suffix, source in (('.ai.sv.srt', 'ai'), ('.sv.ai.srt', 'ai'), ('.SV.srt', 'external'), ('.sv-SE.sdh.ass', 'external')):
                with self.subTest(form=text_form, suffix=suffix):
                    media = self.root / (unicodedata.normalize(video_form, name) + '.mkv')
                    media.write_bytes(b'video')
                    text = self.root / (unicodedata.normalize(text_form, name) + suffix)
                    text.write_text(OLD)
                    item = self.item(media)
                    self.assertEqual(library.subtitle_sources(item), [source])
                    if source == 'ai':
                        self.assertEqual(item['ai_sv_path'], str(text))
                        self.assertEqual(existing_targets(media), [text])
                    with pub.connection(self.db) as db:
                        db.execute("UPDATE metadata SET value='1' WHERE key='auto_start_jobs'")
                    with self.assertRaises(ValueError):
                        jobs.enqueue_job(self.db, str(media), media.name, origin='scan', scanned_item=item)
                    text.unlink()
                    media.unlink()

    def test_a_target_in_another_form_is_replaced_in_place(self):
        media = self.root / unicodedata.normalize('NFC', 'Räv.mkv')
        media.write_bytes(b'video')
        target = self.root / unicodedata.normalize('NFD', 'Räv.ai.sv.srt')
        target.write_text(OLD)
        job = {'id': jobs.enqueue_restart(self.db, str(media), media.name, str(target), shown={pub.item_view(self.item(media))})}
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_jobs SET status='writing'")
        self.assertEqual(pub.publish(self.db, job, media, 'sv', NEW, 1, RuntimeError), target)
        self.assertEqual([p.read_text() for p in self.root.glob('*.srt')], [NEW])

    def test_several_hits_are_not_the_same_as_none(self):
        media, target = self.video()
        legacy = media.with_suffix('.sv.ai.srt')
        legacy.write_text(NEW)
        item = self.item(media)
        self.assertEqual(item['ai_multiple'], ['sv'])
        with self.assertRaisesRegex(ValueError, 'Flera'):
            jobs.enqueue_restart(self.db, str(media), media.name, str(target), shown={pub.item_view(item)})
        self.assertEqual((target.read_text(), legacy.read_text()), (OLD, NEW))

    def test_the_rule_is_kept_when_text_arrives_in_the_queue(self):
        for ignore in ('0', '1'):
            media, _ = self.video(text=None)
            with pub.connection(self.db) as db:
                db.execute("UPDATE metadata SET value='1' WHERE key='auto_start_jobs'")
                db.execute("UPDATE metadata SET value=? WHERE key='ignore_existing_subtitle'", (ignore,))
            item = self.item(media)
            job = jobs.enqueue_job(self.db, str(media), media.name, origin='scan', scanned_item=item, ignore_existing=ignore == '1')
            (self.root / unicodedata.normalize('NFD', media.stem + '.sv.srt')).write_text(OLD)
            if ignore == '1':
                pub.preflight(self.db, {'id': job}, media)
            else:
                with self.assertRaisesRegex(ValueError, 'tillkom'):
                    pub.preflight(self.db, {'id': job}, media)

    def test_a_changed_video_time_makes_older_sidecars_belong_to_the_earlier_version(self):
        media, _ = self.video(text=None)
        media.with_suffix('.sv.srt').write_text(OLD)
        items = self.scan()
        os.utime(media, ns=(1, 1))
        self.assertEqual(library.subtitle_sources(self.scan(items)[0]), [])


class A5UnreadFolders(Base):
    def folders(self):
        for name in ('A', 'B', 'B/C'):
            (self.root / name).mkdir()
            (self.root / name / f'{name[-1]}.mkv').write_bytes(b'video')

    @contextlib.contextmanager
    def unreadable(self, folder):
        listing = os.scandir

        def scandir(path='.'):
            if Path(path) == folder:
                raise PermissionError(13, 'nekad')
            return listing(path)
        with patch.object(os, 'scandir', scandir):
            yield

    def test_an_unread_branch_is_kept_while_the_rest_is_updated(self):
        self.folders()
        state = {}
        items = self.scan(state=state)
        (self.root / 'A' / 'A.mkv').unlink()
        (self.root / 'A' / 'Ny.mkv').write_bytes(b'video')
        (self.root / 'B' / 'Tillkommen.mkv').write_bytes(b'video')
        with self.unreadable(self.root / 'B'):
            after = self.scan(items, directories=state['directories'], state=state)
        self.assertEqual({item['name']: bool(item.get('unavailable')) for item in after},
                         {'Ny.mkv': False, 'B.mkv': True, 'C.mkv': True})
        self.assertEqual(state['unread'], [str(self.root / 'B')])
        with pub.connection(self.db) as db:
            db.execute("UPDATE metadata SET value='1' WHERE key='auto_start_jobs'")
        server.auto_start_missing_jobs(after)
        self.assertEqual(set(jobs.latest_jobs(self.db)), {str(self.root / 'A' / 'Ny.mkv')})
        self.assertEqual(pub.item_view(self.item(self.root / 'B' / 'B.mkv', after)), '')
        # Readable again: the earlier folder record must not hide what happened meanwhile.
        final = self.scan(after, directories=state['directories'], state=state)
        self.assertEqual({item['name'] for item in final}, {'Ny.mkv', 'B.mkv', 'C.mkv', 'Tillkommen.mkv'})
        self.assertFalse(any(item.get('unavailable') for item in final))

    def test_a_removed_folder_is_confirmed_but_an_empty_mount_is_not(self):
        self.folders()
        items = self.scan()
        import shutil
        shutil.rmtree(self.root / 'B')
        self.assertEqual([item['name'] for item in self.scan(items)], ['A.mkv'])
        shutil.rmtree(self.root / 'A')
        state = {}
        self.assertTrue(all(item['unavailable'] for item in self.scan(items, state=state)))
        self.assertEqual(state['unread'], [str(self.root)])

    def test_a_file_that_disappears_while_the_folder_is_read(self):
        self.folders()
        lstat = Path.lstat

        def vanish(path):
            if path.name == 'B.mkv':
                raise FileNotFoundError(2, 'borta')
            return lstat(path)
        state = {}
        with patch.object(Path, 'lstat', vanish):
            self.assertEqual([item['name'] for item in self.scan(state=state)], ['A.mkv', 'C.mkv'])
        self.assertEqual(state['directories'][str(self.root / 'B')]['mtime_ns'], -1)

    def test_one_missing_library_does_not_stop_or_empty_the_others(self):
        self.folders()
        items = self.scan()
        gone = self.base / 'tv'
        kept = {'path': str(gone / 'Avsnitt.mkv'), 'name': 'Avsnitt.mkv'}
        state = {}
        found = library.scan_library([self.root, gone], previous=[*items, kept], state=state)
        self.assertEqual(len(found), 4)
        self.assertTrue(found[-1]['unavailable'])
        merged = scan_state.merge_scan({'scanned': {str(gone): 'förr'}, 'items': []}, [str(self.root), str(gone)], found, 'nu', True, state['unread'])
        self.assertEqual(merged['scanned'], {str(self.root): 'nu', str(gone): 'förr'})
        self.assertEqual(merged['unread'], [str(gone)])


class A6H2Conflicts(Base):
    def test_two_unknown_files_are_kept_until_the_choice_is_certain(self):
        media, target = self.video()
        job = {'id': jobs.enqueue_restart(self.db, str(media), media.name, str(target))}
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_jobs SET status='writing'")
        legacy = media.with_suffix('.sv.ai.srt')
        swap = pub._swap

        def die(temp, public, replace):
            swap(temp, public, replace)
            raise Stop()
        with patch.object(pub, '_swap', die), patch.object(pub, 'digest', wraps=pub.digest), contextlib.suppress(Stop):
            with patch.object(pub, '_present', side_effect=Stop):
                pub.publish(self.db, job, media, 'sv', NEW, 1, RuntimeError)
        legacy.write_text('konkurrent')
        texts = lambda: sorted(p.read_text() for p in self.root.iterdir() if p != media)
        for _ in range(2):
            pub.reconcile(self.db)
            self.assertEqual(texts(), sorted([OLD, NEW, 'konkurrent']))
            with pub.connection(self.db) as db:
                self.assertEqual(db.execute('SELECT state FROM subtitle_outputs').fetchone()[0], 'conflict')
        self.assertEqual(self.item(media)['conflicts'], ['sv'])
        # The competing file goes away: the evidence changed, so the exchange can now be completed.
        legacy.unlink()
        pub.reconcile(self.db)
        self.assertEqual(texts(), [NEW])
        with pub.connection(self.db) as db:
            self.assertEqual(db.execute('SELECT state FROM subtitle_outputs').fetchone()[0], 'published')

    def test_an_english_conflict_leaves_swedish_free(self):
        media, target = self.video()
        self.conflict(media, target, 'en')
        with pub.connection(self.db) as db:
            pub.ensure_settled(db, media, 'sv')
            with self.assertRaises(ValueError):
                pub.ensure_settled(db, media, 'en')
        jobs.enqueue_restart(self.db, str(media), media.name, str(target))

    def test_an_uncertain_video_protects_both_languages(self):
        media, target = self.video()
        self.conflict(media, target, 'en')
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_conflicts SET scope='video'")
            with self.assertRaises(ValueError):
                pub.ensure_settled(db, media, 'sv')

    def test_a_new_film_archives_the_conflict_without_touching_a_file(self):
        media, target = self.video(text=None)
        self.conflict(media, target)
        target.write_text(OLD)
        before = {p.name: p.read_text() for p in self.root.iterdir() if p != media}
        media.write_bytes(b'en helt annan film')
        jobs.enqueue_restart(self.db, str(media), media.name, str(target))
        with pub.connection(self.db) as db:
            self.assertEqual(db.execute('SELECT state FROM subtitle_outputs').fetchone()[0], 'archived')
        self.assertEqual({p.name: p.read_text() for p in self.root.iterdir() if p != media}, before)

    def test_the_user_can_settle_one_language_and_every_version_remains(self):
        media, target = self.video()
        job = {'id': jobs.enqueue_restart(self.db, str(media), media.name, str(target))}
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_jobs SET status='writing'")
        swap = pub._swap

        def late(temp, public, replace):
            public.write_text('främmande')
            swap(temp, public, replace)
        with patch.object(pub, '_swap', late), self.assertRaises(ValueError):
            pub.publish(self.db, job, media, 'sv', NEW, 1, RuntimeError)
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_jobs SET status='failed'")
        self.assertIn("action='/jobs/conflict'", server.render_media_row(self.item(media), token='t'))
        with self.assertRaises(ValueError):
            pub.keep_current_file(self.db, media, 'en')
        kept = pub.keep_current_file(self.db, media, 'sv')
        self.assertEqual([(self.root / name).read_text() for name in kept], ['främmande'])
        self.assertEqual(target.read_text(), NEW)
        with pub.connection(self.db) as db:
            pub.ensure_settled(db, media)

    def test_each_file_shows_the_film_it_was_made_for(self):
        media, target = self.video(text=None)
        job = {'id': jobs.enqueue_job(self.db, str(media), media.name)}
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_jobs SET status='writing'")
        for language in ('sv', 'en'):
            pub.publish(self.db, job, media, language, NEW, 1, RuntimeError)
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_jobs SET status='completed'")
        items = self.scan()
        media.write_bytes(b'en annan film')
        again = {'id': jobs.enqueue_restart(self.db, str(media), media.name, str(target))}
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_jobs SET status='writing' WHERE id=?", (again['id'],))
        pub.publish(self.db, again, media, 'sv', OLD, 1, RuntimeError)
        item = self.scan(items)[0]
        self.assertEqual((item['ai_sv_state'], item['ai_en_state']), ('current', 'stale'))


if __name__ == '__main__':
    unittest.main()
