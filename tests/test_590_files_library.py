import contextlib
import io
import json
import os
import sqlite3
import threading
from unittest.mock import patch

import opensubtitles
import server
import subtitle_paths
import subtitle_publication as pub
import test_589_queue_views as views
from test_580_files import Base, NEW, OLD
from test_opensubtitles import SRT


class Library(Base):
    post_form = vars(views.QueueViews)['post']

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(subtitle_paths, 'MEDIA_ROOTS', (self.root,)))
        self.enterContext(patch.object(server, 'probe_media', return_value={'status': 'ok'}))
        self.media, _ = self.video(text=None)
        self.other, _ = self.video(text=None)
        self.scan()

    def saved(self):
        with contextlib.closing(sqlite3.connect(self.db)) as db:
            return json.loads(db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()[0])['items']

    def store(self, items):
        with contextlib.closing(sqlite3.connect(self.db, timeout=10)) as db, db:
            db.execute("UPDATE metadata SET value=? WHERE key='library_scan'", (json.dumps({'items': items}),))

    def fetched(self, media=None, text=OLD):
        target = opensubtitles.target_path(media or self.media)
        target.write_text(text)
        return target

    def mark(self, media=None, **values):
        return opensubtitles.mark_in_library(self.db, str(media or self.media), **values)

    def check(self, media=None):
        item = self.item(media or self.media, self.saved())
        name = opensubtitles.target_path(media or self.media).name
        self.assertIs(item['opensub_sv_exists'], True)
        self.assertIn('sv', item['sidecar_langs'])
        self.assertEqual(item['sidecar_versions'][name]['file'], pub.video_id(opensubtitles.target_path(media or self.media)))
        self.assertFalse(item['ai_sv_exists'])
        return item


class Orders(Library):
    def test_a_scan_saved_while_the_mark_waits_keeps_its_new_rows(self):
        self.fetched()
        added, _ = self.video(text=None)
        rows = self.saved()
        new = dict(rows[0], path=str(added), name=added.name)
        with contextlib.closing(sqlite3.connect(self.db, timeout=10, check_same_thread=False)) as scan:
            scan.execute('BEGIN IMMEDIATE')
            done = []
            thread = threading.Thread(target=lambda: done.append(self.mark()))
            thread.start()
            thread.join(.2)
            self.assertTrue(thread.is_alive())
            scan.execute("UPDATE metadata SET value=? WHERE key='library_scan'", (json.dumps({'items': [*rows, new], 'scanned_at': 'x'}),))
            scan.commit()
            thread.join(15)
        self.assertEqual(done, [True])
        self.assertEqual([row['path'] for row in self.saved()], [*(row['path'] for row in rows), str(added)])
        self.check()
        self.assertEqual(self.item(self.other, self.saved()), self.item(self.other, rows))
        self.assertEqual(self.item(added, self.saved()), new)

    def test_an_older_scan_saved_last_keeps_the_mark_and_rows_added_meanwhile(self):
        for quick, changed in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(quick=quick, changed=changed):
                media, _ = self.video(text=None)
                self.scan(previous=self.saved())
                if changed:
                    media.with_suffix('.en.srt').write_text(OLD)
                scan, added = server.scan_library, []

                def during(*args, **kwargs):
                    result = scan(*args, **kwargs)
                    self.fetched(media)
                    self.assertTrue(self.mark(media))
                    late, _ = self.video(text=None)
                    added.append(late)
                    self.store([*self.saved(), dict(self.item(media, self.saved()), path=str(late), name=late.name,
                                                    video_id=pub.video_id(late))])
                    return result
                with patch.object(server, 'scan_library', during):
                    server.perform_library_scan('movie', quick=quick)
                self.assertEqual(media.with_suffix('.en.srt').name in self.check(media)['sidecar_versions'], changed)
                self.assertIn(str(added[0]), [row['path'] for row in self.saved()])
                self.assertEqual(len({row['path'] for row in self.saved()}), len(self.saved()))

    def test_a_subtitle_removed_again_or_a_video_gone_is_not_brought_back(self):
        scan = server.scan_library

        def during(*args, **kwargs):
            result = scan(*args, **kwargs)
            target = self.fetched()
            self.assertTrue(self.mark())
            target.unlink()
            missing = dict(self.item(self.other, self.saved()), path=str(self.root / 'gone.mkv'))
            self.store([*self.saved(), missing])
            return result
        with patch.object(server, 'scan_library', during):
            server.perform_library_scan('movie')
        self.assertNotIn(str(self.root / 'gone.mkv'), [row['path'] for row in self.saved()])
        server.perform_library_scan('movie')
        self.assertFalse(self.item(self.media, self.saved()).get('opensub_sv_exists'))
        self.assertEqual(sorted(row['path'] for row in self.saved()), sorted(map(str, (self.media, self.other))))


class Versions(Library):
    def test_only_the_right_file_version_is_marked(self):
        before = self.saved()
        self.assertFalse(self.mark())
        self.fetched()
        self.assertFalse(self.mark(video='another version'))
        self.assertFalse(self.mark(self.root / 'unknown.mkv'))
        self.assertEqual(self.saved(), before)
        version = pub.video_id(self.media)
        self.media.write_bytes(b'another film')
        self.assertFalse(self.mark())
        self.assertFalse(self.mark(video=version))
        self.assertEqual(self.saved(), before)
        self.scan()
        self.fetched(text=NEW)
        self.assertTrue(self.mark(video=pub.video_id(self.media)))
        self.check()

    def test_preview_mode_writes_nothing_and_errors_are_never_raised(self):
        self.fetched()
        before = self.saved()
        with patch.dict(os.environ, SUBSYNQ_OUTPUT_MODE='preview'):
            self.assertFalse(self.mark())
        self.assertEqual(self.saved(), before)
        self.assertFalse(opensubtitles.mark_in_library(self.base / 'missing' / 'x.db', str(self.media)))
        self.store([{'path': str(self.media), 'sidecar_versions': 'damaged'}])
        self.assertFalse(self.mark())


class Button(Library):

    def press(self, mode):
        calls = []

        def answer(request, timeout=None):
            calls.append(request.full_url)
            url = request.full_url
            body = ({'token': 't', 'base_url': 'api.opensubtitles.com', 'user': {}} if url.endswith('/login') else
                    {'link': 'https://dl.opensubtitles.org/file.srt', 'remaining': 9} if url.endswith('/download') else None)
            if 'dl.opensubtitles.org' in url:
                return io.BytesIO(SRT.encode())
            if body is None:
                body = {'data': [{'attributes': {'language': 'sv', 'moviehash_match': True, 'release': 'x', 'url': '',
                                                 'files': [{'file_id': 1, 'file_name': 'x.srt'}]}}]}
            return io.BytesIO(json.dumps(body).encode())
        self.active = self.other
        with patch.dict(os.environ, SUBSYNQ_OUTPUT_MODE=mode), \
                patch.object(opensubtitles.urllib.request.OpenerDirector, 'open', lambda _, *a, **k: answer(*a, **k)), \
                patch.object(opensubtitles.urllib.request, 'urlopen', answer), \
                patch.object(opensubtitles, 'movie_hash', return_value='0' * 16), \
                patch.object(opensubtitles, 'load_settings', return_value={
                    'enabled': True, 'automatic': False, 'api_key': 'test', 'username': 'test', 'password': 'test'}), \
                patch.object(views.jobs, 'latest_jobs', return_value={str(self.active): {'status': 'transcribing'}}):
            self.post_form('opensubtitles', {'token': server.SCAN_TOKEN, 'media_path': str(self.media)})
        return calls

    def test_standard_mode_saves_and_marks_and_preview_mode_never_asks_the_service(self):
        self.assertEqual(self.press('preview'), [])
        self.assertFalse(opensubtitles.target_path(self.media).exists())
        self.assertFalse(self.item(self.media, self.saved()).get('opensub_sv_exists'))
        self.assertTrue(self.press(''), server.opensubtitles_notice())
        self.assertTrue(opensubtitles.target_path(self.media).exists(), server.opensubtitles_notice())
        self.check()
