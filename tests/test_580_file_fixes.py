import contextlib
import errno
import json
import os
import sqlite3
import unittest
from pathlib import Path
from unittest.mock import patch

import file_generation
import jobs
import library
import server
import subtitle_cleanup as cleanup
import subtitle_paths
import subtitle_publication as pub
import subtitle_trash
import track_choice
from test_580_files import LONG, NEW, OLD, Base, Stop, dies_at, every_stop


class NoExchange:
    @staticmethod
    def renameat2(*_):
        return -1


@contextlib.contextmanager
def no_exchange():
    with patch.object(pub.ctypes, 'CDLL', lambda *a, **k: NoExchange), \
            patch.object(pub.ctypes, 'get_errno', lambda: errno.EINVAL):
        yield


def rewrite_in_place(media, content):
    before = media.stat()
    assert len(content) == before.st_size
    with media.open('r+b') as stream:
        stream.write(content)
    os.utime(media, ns=(before.st_atime_ns, before.st_mtime_ns))


class Fixes(Base):
    def same_tick(self, media, items):
        for item in items:
            if item['path'] == str(media):
                item['video_ctime_ns'] = media.lstat().st_ctime_ns
        with pub.connection(self.db) as db:
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('library_scan',?)", (json.dumps({'items': items}),))
        return self.item(media, items)

    def stored(self):
        with contextlib.closing(sqlite3.connect(self.db)) as db:
            return json.loads(db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()[0])['items']

    def set_jobs(self, status):
        with pub.connection(self.db) as db:
            db.execute('UPDATE subtitle_jobs SET status=?', (status,))


class A1Proof(Fixes):
    def test_equal_inode_size_and_every_time_is_refused_and_the_row_is_read_again(self):
        for text in (OLD, None):
            with self.subTest(text=bool(text)):
                media, target = self.video(text=text, content=b'a' * 200_000)
                items = self.scan()
                rewrite_in_place(media, b'b' * 200_000)
                item = self.same_tick(media, items)
                self.assertEqual(item['video_id'], pub.video_id(media))
                shown = {pub.item_view(item)}
                self.assertNotEqual(shown, {''})
                start = (lambda s: jobs.enqueue_restart(self.db, str(media), media.name, str(target), shown=s)) if text else \
                    (lambda s: jobs.enqueue_job(self.db, str(media), media.name, shown=s))
                with self.assertRaises(pub.ViewChanged):
                    start(shown)
                self.assertNotIn(str(media), jobs.latest_jobs(self.db))
                # Reading the row again must open the video, or the refusal would last forever.
                self.assertTrue(server.refresh_changed_view(str(media)))
                fresh = self.item(media, self.stored())
                self.assertEqual(pub.item_view(fresh), pub.disk_view(media))
                self.assertEqual(fresh.get('ai_sv_state'), 'stale' if text else None)
                start({pub.item_view(fresh)})

    def test_same_clock_replacement_also_invalidates_removal(self):
        media, target = self.video(content=b'a' * 100)
        items = self.scan()
        rewrite_in_place(media, b'b' * 100)
        old = self.same_tick(media, items)
        confirmation = server.removal_version(old)
        self.assertTrue(confirmation)
        with self.assertRaises(ValueError):
            jobs.delete_subtitle_now(self.db, str(media), media.name, str(target), [self.root], confirmed={confirmation})
        self.assertEqual(target.read_text(), OLD)

    def test_a_view_without_a_fingerprint_can_never_approve(self):
        media, target = self.video()
        item = self.item(media)
        self.assertEqual(pub.item_view(dict(item, content_proof=None)), '')
        with patch.object(pub, 'content_proof', return_value=None), self.assertRaises(pub.ViewChanged):
            jobs.enqueue_restart(self.db, str(media), media.name, str(target), shown={pub.item_view(item)})

    def test_a_film_replaced_in_the_queue_stops_before_the_model(self):
        media, _ = self.video(text=None, content=b'a' * 100)
        job = {'id': jobs.enqueue_job(self.db, str(media), media.name)}
        pub.preflight(self.db, job, media)
        rewrite_in_place(media, b'b' * 100)
        with self.assertRaisesRegex(ValueError, 'byttes'):
            pub.preflight(self.db, job, media)

    def test_an_old_track_does_not_become_the_new_films_own_at_a_later_scan(self):
        media, _ = self.video(content=b'a' * 100)
        media.with_suffix('.sv.srt').write_text(OLD)
        items = self.scan()
        self.assertEqual(library.subtitle_sources(self.item(media, items)), ['ai', 'external'])
        rewrite_in_place(media, b'b' * 100)
        # Exercise the changed-ctime path even on a coarse tmpfs clock.
        self.item(media, items)['video_ctime_ns'] = media.stat().st_ctime_ns - 1
        for _ in range(3):
            items = self.scan(items)
            self.assertEqual(library.subtitle_sources(self.item(media, items)), [])
        media.with_suffix('.sv.srt').write_text(NEW + '\n')      # a new file belongs to the film it arrived beside
        self.assertEqual(library.subtitle_sources(self.item(media, self.scan(items))), ['external'])

    def test_known_fingerprints_outweigh_an_equal_identity(self):
        same = json.dumps([1, 2, 3, 4])
        self.assertIs(file_generation.same_generation(same, same, 'x', 'y'), False)
        self.assertIs(file_generation.same_generation(same, same, 'x', 'x'), True)
        self.assertIs(file_generation.same_generation(same, same, None, 'y'), True)
        self.assertIs(file_generation.same_generation(same, same, 'x', lambda: self.fail('opened')), True)


class B1Tracks(Fixes):
    COMMENTARY = {'index': 2, 'language': 'eng', 'title': 'Commentary', 'commentary': True}
    DIALOGUE = {'index': 1, 'language': 'eng', 'title': '', 'channels': 6}

    def first(self, media, index=2, wanted=None):
        job = jobs.enqueue_job(self.db, str(media), media.name, index)
        with pub.connection(self.db) as db:
            track_choice.request(db, job, wanted)
        jobs.request_cancel(self.db, job, str(media))
        return job

    def again(self, media):
        job = jobs.enqueue_job(self.db, str(media), media.name, 2, origin='retry')
        with pub.connection(self.db) as db:
            index = db.execute('SELECT audio_track FROM subtitle_jobs WHERE id=?', (job,)).fetchone()[0]
        jobs.request_cancel(self.db, job, str(media))
        return index, track_choice.requested(self.db, job)

    def test_the_same_film_keeps_the_index_also_after_a_remount(self):
        media, _ = self.video(text=None, content=b'a' * 100)
        job = self.first(media)
        self.assertEqual(self.again(media), (2, None))
        with pub.connection(self.db) as db:
            moved = json.loads(pub.video_id(media))
            moved[:2] = [-1, -2]
            db.execute('UPDATE subtitle_intents SET video=?', (json.dumps(moved),))
        self.assertEqual(self.again(media)[0], 2)
        self.assertTrue(job)

    def test_a_replaced_film_gets_language_and_role_but_never_the_index(self):
        wanted = track_choice.identity(self.DIALOGUE)
        for replace in ('in place', 'new inode'):
            with self.subTest(replace):
                media, _ = self.video(text=None, content=b'a' * 100)
                self.first(media, 1, wanted)
                if replace == 'in place':
                    rewrite_in_place(media, b'b' * 100)
                else:
                    times, other = media.stat(), self.root / 'ny'
                    other.write_bytes(b'b' * 100)
                    os.utime(other, ns=(times.st_atime_ns, times.st_mtime_ns))
                    other.replace(media)
                index, carried = self.again(media)
                self.assertEqual((index, carried), (None, wanted))
                # In the new film the old index 1 is a commentary track. It is never chosen.
                tracks = [dict(self.COMMENTARY, index=1), dict(self.DIALOGUE, index=3)]
                self.assertEqual(track_choice.identify(tracks, carried)['index'], 3)
                self.assertIsNone(track_choice.identify(tracks[:1], carried))

    def test_missing_proof_on_either_side_gives_no_index(self):
        media, _ = self.video(text=None)
        self.first(media)
        with patch.object(track_choice, 'content_proof', return_value=None):
            self.assertEqual(self.again(media)[0], None)
        media, _ = self.video(text=None)
        self.first(media)
        with pub.connection(self.db) as db:
            db.execute('UPDATE subtitle_proofs SET proof=NULL')
        self.assertEqual(self.again(media)[0], None)

    def test_the_form_preselects_the_earlier_track_only_for_the_proven_film(self):
        item = {'video_id': 'v', 'content_proof': 'p', 'probe': {'status': 'ok', 'audio': [self.DIALOGUE, self.COMMENTARY]}}
        job = {'audio_track': 2, 'queued_video': 'v', 'queued_proof': 'p'}
        self.assertIn("value='2' selected", server.sync_track_choice(item, job, 'sv'))
        for change in ({'queued_proof': 'q'}, {'queued_proof': None}, {'queued_video': 'w'}):
            self.assertNotIn('selected', server.sync_track_choice(item, dict(job, **change), 'sv'))


class A2Removal(Fixes):
    def stopped(self, step=1, before=False, **values):
        media, target = self.video(**values)
        with contextlib.suppress(Stop), dies_at(step, before):
            jobs.delete_subtitle_now(self.db, str(media), media.name, str(target), [self.root])
        return media, target

    def states(self):
        with pub.connection(self.db) as db:
            return [row[0] for row in db.execute('SELECT state FROM subtitle_removals ORDER BY id')]

    def held(self):
        return [path.read_text() for path in self.root.glob('.subsynq-delete-*/subtitle')]

    def test_a_symlink_back_to_the_hidden_text_never_authorizes_unlink(self):
        media, target = self.stopped()
        target.symlink_to(next(self.root.glob('.subsynq-delete-*/subtitle')))
        for _ in range(2):
            pub.settle_removals(self.db)
            self.assertEqual((self.held(), self.states()), ([OLD], ['conflict']))

    def test_confirmed_video_text_and_free_name_give_the_text_back(self):
        media, target = self.stopped()
        self.assertFalse(target.exists())
        for _ in range(2):
            self.assertEqual(pub.settle_removals(self.db), 0)
            self.assertEqual((target.read_text(), self.held(), self.states()), (OLD, [], ['aborted']))

    def test_every_doubt_keeps_all_files_and_shows_one_conflict(self):
        def other_name(media, target): media.with_suffix('.sv.ai.srt').write_text(NEW)
        def same_name(media, target): target.write_text(NEW)
        def film_in_place(media, target): rewrite_in_place(media, b'b' * 100)
        def new_film(media, target): media.write_bytes(b'en annan film')
        def film_gone(media, target): media.rename(self.base / f'{media.name}.borta')
        def altered_text(media, target): next(self.root.glob('.subsynq-delete-*/subtitle')).write_text('ändrad')
        for change in (other_name, same_name, film_in_place, new_film, film_gone, altered_text):
            with self.subTest(change.__name__):
                media, target = self.stopped(content=b'a' * 100)
                self.scan()
                change(media, target)
                before = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
                for _ in range(2):
                    self.assertEqual(pub.settle_removals(self.db), 0)
                    self.assertEqual(self.states()[-1], 'conflict')
                    self.assertEqual({p.relative_to(self.root): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}, before)
                if media.exists():
                    self.assertEqual(self.item(media, self.stored())['conflicts'], ['sv'])
                    self.assertIn("action='/jobs/conflict'", server.render_media_row(self.item(media), token='t'))
                if change in (other_name, same_name, altered_text):
                    with pub.connection(self.db) as db:
                        with self.assertRaisesRegex(ValueError, 'borttagning'):
                            pub.ensure_settled(db, media, 'sv')
                        pub.ensure_settled(db, media, 'en')
                kept = pub.keep_current_file(self.db, media, 'sv')
                self.assertEqual(len(kept), 1)
                self.assertTrue((self.root / kept[0]).is_file())
                pub.settle_removals(self.db)
                self.assertEqual(self.states()[-1], 'kept')
                with pub.connection(self.db) as db:
                    pub.ensure_settled(db, media, 'sv')
                for path in self.root.rglob('*'):
                    if path.is_file():
                        path.unlink()

    def test_a_film_with_the_same_size_and_time_never_gets_the_old_text(self):
        media, target = self.stopped(content=b'a' * 100)
        times, other = media.stat(), self.root / 'ny'
        other.write_bytes(b'b' * 100)
        os.utime(other, ns=(times.st_atime_ns, times.st_mtime_ns))
        other.replace(media)
        pub.settle_removals(self.db)
        self.assertEqual((self.states(), target.exists(), self.held()), (['conflict'], False, [OLD]))
        # An explicit new start for the proven new film leaves the old conflict, and the text, behind.
        jobs.enqueue_job(self.db, str(media), media.name)
        self.assertEqual((self.states(), self.held()), (['kept'], [OLD]))

    def test_a_conflict_ends_by_itself_when_the_doubt_is_gone(self):
        media, target = self.stopped()
        legacy = media.with_suffix('.sv.ai.srt')
        legacy.write_text(NEW)
        self.scan()
        pub.settle_removals(self.db)
        legacy.unlink()
        pub.settle_removals(self.db)
        self.assertEqual((self.states(), target.read_text(), self.held()), (['aborted'], OLD, []))
        self.assertNotIn('conflicts', self.item(media, self.stored()))

    def test_an_unmounted_folder_decides_nothing(self):
        media, target = self.stopped()
        away = self.base / 'away'
        self.root.rename(away)
        self.root.mkdir()
        self.assertEqual(pub.settle_removals(self.db), 1)
        self.assertEqual((self.states(), jobs.latest_jobs(self.db)), (['planned'], {}))
        self.root.rmdir()
        away.rename(self.root)
        self.assertEqual(pub.settle_removals(self.db), 0)
        self.assertEqual(target.read_text(), OLD)

    def test_a_text_renamed_by_someone_else_is_not_recorded_as_removed(self):
        media, target = self.stopped(step=0, before=True)
        target.rename(media.with_suffix('.sv.ai.srt'))
        pub.settle_removals(self.db)
        self.assertEqual((self.states(), jobs.latest_jobs(self.db)), (['aborted'], {}))

    def test_giving_back_without_noreplace_survives_a_stop_between_the_two_names(self):
        media, target = self.stopped()
        with no_exchange(), patch.object(Path, 'unlink', side_effect=Stop), contextlib.suppress(Stop):
            pub.settle_removals(self.db)
        self.assertTrue(target.exists() and self.held())
        for _ in range(2):
            pub.settle_removals(self.db)
            self.assertEqual((self.states(), target.read_text(), self.held()), (['aborted'], OLD, []))


class ExchangeFallback(Fixes):
    def reshaped(self):
        target = self.video(text=LONG)[1]
        batch, changed, _, failed = cleanup.rewrap_files([str(target)], [self.root], self.trash)
        self.assertEqual((changed, failed), (1, []))
        return batch, target

    def hidden(self):
        return [p.name for p in self.root.glob('.subsynq-*')]

    def entries(self):
        return [entry for batch in self.trash.glob('2*') for entry in cleanup._manifest_files(batch)]

    def verify_uncommitted_creation(self, target):
        # A stop after O_EXCL but before the inode is durable is indistinguishable
        # from a foreign file. Verify the conflict twice, then remove only our fixture.
        for entry in self.entries():
            if entry['original'] != str(target) or 'exchange' not in entry:
                continue
            temporary = subtitle_trash.restore_name(entry)
            if 'working_inode' not in entry['exchange'] and temporary.exists():
                for _ in range(2):
                    self.assertTrue(cleanup.settle_trash(self.trash))
                    self.assertEqual(temporary.read_bytes(), b'')
                    self.assertEqual(pub.digest(target), entry['exchange']['old'])
                    self.assertTrue(subtitle_trash.identified(entry))
                temporary.unlink()

    def test_reshaping_stopped_at_every_step_without_atomic_exchange(self):
        def verify(target, stopped):
            self.verify_uncommitted_creation(target)
            seen = []
            for _ in range(2):
                self.assertEqual(cleanup.settle_trash(self.trash), [])
                self.assertEqual(self.hidden(), [])
                self.assertFalse(any('exchange' in entry for entry in self.entries()))
                seen.append(target.read_text())      # the public name always holds a whole text
            self.assertEqual(seen[0], seen[1])
            stored = [Path(e['trashed']).read_text() for e in self.entries() if e['original'] == str(target)]
            self.assertIn(LONG, [seen[0], *stored])
            self.assertIn(seen[0], (LONG, cleanup.relayout_srt(LONG)))
        with no_exchange():
            every_stop(self, lambda: self.video(text=LONG)[1],
                       lambda target: cleanup.rewrap_files([str(target)], [self.root], self.trash), verify)

    def test_restore_stopped_at_every_step_without_atomic_exchange(self):
        def operate(context):
            self.assertEqual(cleanup.restore_batch(context[0], [self.root], self.trash), (1, []))

        def verify(context, stopped):
            batch, target = context
            self.verify_uncommitted_creation(target)
            for _ in range(2):
                self.assertEqual(cleanup.settle_trash(self.trash), [])
                self.assertIn(target.read_text(), (LONG, cleanup.relayout_srt(LONG)))
            if (self.trash / batch).exists():
                self.assertEqual(cleanup.restore_batch(batch, [self.root], self.trash)[1], [])
            self.assertEqual(target.read_text(), LONG)
            self.assertEqual(self.hidden(), [])
        with no_exchange():
            every_stop(self, self.reshaped, operate, verify)

    def interrupted(self):
        target = self.video(text=LONG)[1]
        rename = os.rename

        def die(source, destination, *a, **k):
            rename(source, destination, *a, **k)
            if Path(destination).name == 'previous':
                raise Stop()
        with no_exchange(), patch.object(os, 'rename', die), patch.object(pub, '_finish_link_swap', side_effect=Stop), \
                self.assertRaises(Stop):
            cleanup.rewrap_files([str(target)], [self.root], self.trash)
        self.assertFalse(target.exists())
        return target

    def test_a_stop_right_after_the_move_is_protected_from_emptying_and_settled_twice(self):
        target = self.interrupted()
        with patch.object(subtitle_trash, 'settle_exchange', side_effect=OSError('lagring')):
            self.assertEqual(len(cleanup.settle_trash(self.trash)), 1)
            self.assertEqual((cleanup.empty_trash(self.trash), cleanup.purge_old(self.trash, 1, now=9e10)), (0, 0))
            batch = self.entries() and next(self.trash.glob('2*')).name
            self.assertEqual(cleanup.restore_batch(batch, [self.root], self.trash)[0], 0)
        self.assertEqual([Path(e['trashed']).read_text() for e in self.entries()], [LONG])
        for _ in range(2):
            self.assertEqual(cleanup.settle_trash(self.trash), [])
            self.assertEqual((target.read_text(), self.hidden()), (LONG, []))
        self.assertEqual(cleanup.empty_trash(self.trash), 1)
        self.assertEqual(target.read_text(), LONG)

    def test_a_stop_from_before_the_journal_is_found_too(self):
        target = self.interrupted()
        batch = next(self.trash.glob('2*'))
        subtitle_trash.write_manifest(batch, [{k: v for k, v in e.items() if k != 'exchange'} for e in self.entries()])
        with patch.object(subtitle_trash, 'settle_exchange', side_effect=ValueError('oklart')):
            self.assertEqual(cleanup.empty_trash(self.trash), 0)
        self.assertTrue(all('exchange' in entry for entry in self.entries()))
        cleanup.settle_trash(self.trash)
        self.assertEqual((target.read_text(), self.hidden()), (LONG, []))

    def test_another_writers_file_in_the_gap_keeps_every_version_and_the_batch(self):
        target = self.interrupted()
        target.write_text('främmande')
        for _ in range(2):
            self.assertEqual(len(cleanup.settle_trash(self.trash)), 1)
            self.assertEqual(cleanup.empty_trash(self.trash), 0)
            self.assertEqual(target.read_text(), 'främmande')
            self.assertEqual(next(self.root.glob('.subsynq-*.swap/previous')).read_text(), LONG)
        self.assertEqual([Path(e['trashed']).read_text() for e in self.entries()], [LONG])

    def test_a_stop_while_the_working_file_is_written(self):
        for partial, settled in ((LONG[:20], True), ('', True), ('någon annans text', False)):
            with self.subTest(partial):
                target = self.video(text=LONG)[1]

                def die(public, content, sha, temporary, created, entry):
                    temporary.touch(exist_ok=False)
                    created(temporary.stat().st_ino)
                    temporary.write_text(partial)
                    raise Stop()
                with patch.object(cleanup, '_exchange', die), self.assertRaises(Stop):
                    cleanup.rewrap_files([str(target)], [self.root], self.trash)
                self.assertEqual(cleanup.settle_trash(self.trash) == [], settled)
                self.assertEqual((target.read_text(), self.hidden() == []), (LONG, settled))

    def test_a_foreign_file_with_the_working_name_is_never_replaced(self):
        batch, target = self.reshaped()
        temporary = subtitle_trash.restore_name(self.entries()[0])
        temporary.write_text('främmande')
        shown = target.read_text()
        self.assertEqual(cleanup.restore_batch(batch, [self.root], self.trash)[0], 0)
        with self.assertRaises(FileExistsError):
            cleanup._exchange(target, b'x', pub.digest(target), temporary)
        self.assertEqual((temporary.read_text(), target.read_text()), ('främmande', shown))
        temporary.unlink()
        self.assertEqual(cleanup.restore_batch(batch, [self.root], self.trash), (1, []))
        self.assertEqual(target.read_text(), LONG)

    def test_a_competing_creator_owns_even_an_empty_or_identical_text(self):
        for content in ('', LONG[:20], LONG, cleanup.relayout_srt(LONG)):
            target = self.video(text=LONG)[1]
            original = cleanup._exchange
            def race(public, data, expected, temporary, created, entry):
                temporary.write_text(content)
                return original(public, data, expected, temporary, created, entry)
            with patch.object(cleanup, '_exchange', race):
                _, changed, _, failed = cleanup.rewrap_files([str(target)], [self.root], self.trash)
            self.assertTrue(failed)
            self.assertEqual(changed,0)
            cleanup.settle_trash(self.trash)
            temporary = next(self.root.glob('.subsynq-*'))
            self.assertEqual((target.read_text(),temporary.read_text()),(LONG,content))
            temporary.unlink()

    def test_displaced_original_survives_a_lost_or_damaged_backup(self):
        for damaged in (True,False):
            batch, target = self.reshaped()
            entry = next(e for e in self.entries() if e['original']==str(target))
            temporary = subtitle_trash.restore_name(entry)
            temporary.write_text(LONG)
            entry['exchange'] = dict(old=entry['sha256'],new=entry['written_sha'],
                                     working_inode=target.stat().st_ino, prior_inode=temporary.stat().st_ino)
            backup = Path(entry['trashed'])
            if damaged:
                backup.write_bytes(b'broken')
            else:
                backup.unlink()
            for _ in range(2):
                with self.assertRaises(ValueError):
                    subtitle_trash.settle_exchange(entry)
                self.assertEqual(temporary.read_text(),LONG)
                self.assertEqual(target.read_text(),cleanup.relayout_srt(LONG))

    def test_an_invalid_exchange_note_protects_the_batch(self):
        self.reshaped()
        batch = next(self.trash.glob('2*'))
        subtitle_trash.write_manifest(batch, [dict(self.entries()[0], exchange='fel')])
        self.assertEqual(cleanup.empty_trash(self.trash), 0)
        self.assertTrue(cleanup.list_trash(self.trash)[0]['protected'])


class ForeignWorkingFile(Fixes):
    def job(self):
        media, target = self.video()
        job = {'id': jobs.enqueue_restart(self.db, str(media), media.name, str(target))}
        self.set_jobs('writing')
        return media, target, job

    def state(self):
        with pub.connection(self.db) as db:
            return db.execute('SELECT state FROM subtitle_outputs ORDER BY rowid DESC').fetchone()[0]

    def part(self):
        return next(self.root.glob('.subsynq-*.part'), None)

    def publish(self, media, job):
        return pub.publish(self.db, job, media, 'sv', NEW, 1, RuntimeError)

    def test_a_name_already_taken_is_left_alone(self):
        for error, raised in ((None, FileExistsError), (OSError(errno.EIO, 'fel'), OSError)):
            media, target, job = self.job()
            stage = pub._stage

            def taken(path, *values):
                path.write_text('främmande')
                if error:
                    raise error
                stage(path, *values)
            with patch.object(pub, '_stage', taken), self.assertRaises(raised):
                self.publish(media, job)
            pub.reconcile(self.db)
            self.assertEqual((self.part().read_text(), target.read_text(), self.state()), ('främmande', OLD, 'aborted'))
            self.part().unlink()

    def test_after_a_stop_only_the_journaled_inode_is_removed(self):
        for own in (True, False):
            with self.subTest(own=own):
                media, target, job = self.job()
                stage = pub._stage

                def die(path, content, count, previous, created):
                    if not own:
                        path.write_text('främmande')
                        raise Stop()
                    with patch.object(os, 'fchmod', side_effect=Stop):
                        stage(path, content, count, previous, created)
                with patch.object(pub, '_stage', die), patch.object(pub, '_own_text', side_effect=Stop), self.assertRaises(Stop):
                    self.publish(media, job)
                if own:
                    os.truncate(self.part(), 10)      # an unfinished write
                self.assertEqual(self.state(), 'staging')
                for _ in range(2):
                    pub.reconcile(self.db)
                    self.assertEqual((self.part() is None, self.state()), (own, 'aborted' if own else 'conflict'))
                    self.assertEqual(target.read_text(), OLD)
                if not own:
                    self.assertEqual(self.part().read_text(), 'främmande')

    def test_a_foreign_empty_file_or_matching_contents_are_not_owned(self):
        for foreign in ('', NEW):
            media, target, job = self.job()
            def die(path, *_):
                path.write_text(foreign)
                raise Stop()
            with patch.object(pub, '_stage', die), patch.object(pub, '_own_text', side_effect=Stop), self.assertRaises(Stop):
                self.publish(media, job)
            pub.reconcile(self.db)
            self.assertEqual((self.state(), self.part().read_text(), target.read_text()), ('conflict', foreign, OLD))
            self.part().unlink()

    def test_a_link_under_the_working_name_is_a_conflict_not_a_wait(self):
        media, target, job = self.job()

        def die(path, *_):
            path.symlink_to(media)
            raise Stop()
        with patch.object(pub, '_stage', die), patch.object(pub, '_own_text', side_effect=Stop), self.assertRaises(Stop):
            self.publish(media, job)
        self.assertEqual(pub.reconcile(self.db), set())
        self.assertEqual((self.state(), media.read_bytes(), self.part().is_symlink()), ('conflict', b'video', True))


class NameIndexes(Fixes):
    def test_the_index_gives_exactly_the_same_answer_as_reading_every_name(self):
        names = ['Film.mkv', 'Film.ai.sv.srt', 'FILM.SV.AI.srt', 'Film.Extended.mkv', 'Film.Extended.sv.srt', 'Film.en.forced.ass',
                 'Å.mkv', 'A\u030a.ai.en.srt', 'Film.mkv.preview.ai.sv.srt', 'Film.txt', 'Film', '.srt', 'Film..sv.srt', 'ﬁlm.sv.srt']
        for mode in ('', 'preview'):
            with patch.dict(os.environ, SUBSYNQ_OUTPUT_MODE=mode), patch.object(subtitle_paths, 'MEDIA_ROOTS', (self.root,)):
                index = library._index(names)
                for name in names:
                    media = self.root / name
                    prefix = subtitle_paths.name_key(media.stem) + '.'
                    self.assertEqual(index.beside(media), [n for n in names if subtitle_paths.name_key(n).startswith(prefix)
                                                           and Path(subtitle_paths.name_key(n)).suffix in library.SIDECAR_EXTENSIONS])
                    for lang in ('sv', 'en'):
                        self.assertEqual(index.targets(media, lang),
                                         [n for n in names if subtitle_paths.is_target(media.with_name(n), media, lang)])

    def work(self, count, mode, quick):
        folder = self.root / f'{mode or "standard"}-{quick}-{count}'
        folder.mkdir()
        for number in range(count):
            (folder / f'Film {number}.mkv').write_bytes(b'video')
            (folder / f'Film {number}{".mkv.preview" if mode else ""}.ai.sv.srt').write_text(OLD)
        os.utime(folder, ns=(1, 1))
        calls = [0]
        real, listing = subtitle_paths.name_key, os.scandir

        def key(name):
            calls[0] += 1
            return real(name)

        def scandir(path='.'):
            calls[0] += count      # a listing costs one step per name
            return listing(path)
        with patch.dict(os.environ, SUBSYNQ_OUTPUT_MODE=mode), patch.object(subtitle_paths, 'MEDIA_ROOTS', (self.root,)):
            state = {}
            items = library.scan_library([folder], state=state) if quick else None
            with patch.object(subtitle_paths, 'name_key', key), patch.object(library, 'name_key', key), \
                    patch.object(os, 'scandir', scandir):
                found = library.scan_library([folder], previous=items, directories=state['directories'] if quick else None, state=state)
        self.assertEqual((len(found), all(item['ai_sv_exists'] for item in found)), (count, True))
        self.assertEqual(state['skipped'], int(quick))
        return calls[0]

    def test_the_work_grows_with_the_number_of_files_not_its_square(self):
        for mode in ('', 'preview'):
            for quick in (False, True):
                with self.subTest(mode=mode, quick=quick):
                    small, large = self.work(20, mode, quick), self.work(200, mode, quick)
                    self.assertLessEqual(large, small * 10 + 50)

    def test_an_unreadable_folder_in_a_quick_preview_scan_keeps_what_was_known(self):
        with patch.dict(os.environ, SUBSYNQ_OUTPUT_MODE='preview'), patch.object(subtitle_paths, 'MEDIA_ROOTS', (self.root,)):
            self.video(text=None)
            os.utime(self.root, ns=(1, 1))
            state = {}
            items = library.scan_library([self.root], state=state)
            with patch.object(os, 'scandir', side_effect=PermissionError(13, 'nekad')):
                kept = library.scan_library([self.root], previous=items, directories=state['directories'], state=state)
        self.assertEqual([item['unavailable'] for item in kept], [True])


if __name__ == '__main__':
    unittest.main()
