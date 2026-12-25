import json
import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import patch, Mock

import jobs
import library
import server


def probe(*tracks):
    return {"status": "ok", "subtitle": list(tracks)}


class LibraryPolicy(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.root = base / "media"
        self.root.mkdir()
        self.db = base / "state.db"
        self.enterContext(patch.multiple(server, CONFIG=base, DATABASE=self.db))
        self.enterContext(patch.dict(os.environ, SUBSYNQ_OUTPUT_MODE=""))
        server.initialize()

    def switches(self, enabled=True, ignore=False):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.executemany("UPDATE metadata SET value=? WHERE key=?",
                           [(str(int(enabled)), "auto_start_jobs"), (str(int(ignore)), "ignore_existing_subtitle")])

    def starts(self):
        with closing(sqlite3.connect(self.db)) as db:
            return dict(db.execute("SELECT media_path,COUNT(*) FROM subtitle_jobs GROUP BY media_path"))

    def test_same_policy_for_all_libraries_and_entry_points(self):
        cases = [
            ("", probe(), []),
            (".sv-SE.srt", probe(), ["external"]),
            (".sv-FI.sdh.ass", probe(), ["external"]),
            (".sv.forced.srt", probe(), []),
            (".ai.sv.srt", probe(), ["ai"]),
            (".opensub.sv.srt", probe(), ["opensub"]),
            (".en.srt", probe({"language": "sv-FI"}), ["embedded"]),
            ("", probe({"language": "sv-SE", "forced": True}), []),
            ("", probe({"language": "swe", "title": "Signs only"}), []),
            ("", probe({"language": "sv-SE"}), ["embedded"]),
        ]
        for kind in ("episode", "movie", "media"):
            for ignore in (False, True):
                self.switches(ignore=ignore)
                for via in ("scan", "webhook"):
                    root = self.root / f"{kind}-{ignore}-{via}"
                    root.mkdir()
                    expected, tracks, kinds = {}, {}, {}
                    for i, (suffix, result, sources) in enumerate(cases):
                        video = root / f"Sample.en.{i}.mkv"
                        video.touch()
                        if suffix:
                            video.with_suffix(suffix).write_text("text")
                        expected[str(video)] = sources
                        tracks[video] = result
                        kinds[str(video)] = kind
                    items = library.scan_library([root], probe=tracks.get, kind_overrides=kinds)
                    self.assertEqual(server.library_counts(items)[kind], (len(cases), 6))
                    for item in items:
                        path = item["path"]
                        sources = expected[path]
                        self.assertEqual(library.subtitle_sources(item), sources, path)
                        self.assertEqual(library.subtitle_coverage(item)["sv"], bool(sources))
                        if via == "scan":
                            server.auto_start_missing_jobs([item], ignore)
                        else:
                            server.queue_webhook_media(Path(path), ignore, item)
                        wanted = not sources or (ignore and "ai" not in sources)
                        self.assertEqual(self.starts().get(path, 0), int(wanted), path)

    def test_new_and_removed_tracks_are_rechecked_before_scan_or_webhook_queues(self):
        for via in ('scan', 'webhook'):
            for suffix in ('.sv.srt', '.sv-FI.sdh.ass', '.opensub.sv.srt', '.sv.forced.srt'):
                for after, ignore in ((True, False), (False, False), (True, True)):
                    self.switches(ignore=ignore)
                    video = self.root / f'Example-{len(list(self.root.glob("*.mkv")))}.mkv'
                    video.touch()
                    target = video.with_suffix(suffix)
                    if not after:
                        target.write_text('text')
                    item = next(i for i in library.scan_library([self.root], probe=lambda _: probe())
                                if i['path'] == str(video))
                    if after:
                        target.write_text('text')
                    else:
                        target.unlink()
                    if via == 'scan':
                        server.auto_start_missing_jobs([item], ignore)
                    else:
                        server.queue_webhook_media(video, ignore, item)
                    self.assertEqual(str(video) in self.starts(), ignore or not after or 'forced' in suffix,
                                     (via, suffix, after, ignore))

    def test_preflight_honours_tracks_that_arrive_after_automatic_queueing(self):
        for origin, ignore in (('scan', False), ('webhook', False), ('scan', True)):
            self.switches(ignore=ignore)
            video = self.root / f'Example-{origin}-{ignore}.mkv'
            video.touch()
            job = jobs.enqueue_job(self.db, str(video), video.name, origin=origin, ignore_existing=ignore)
            video.with_suffix('.sv.srt').write_text('text')
            if ignore:
                jobs.publication.preflight(self.db, {'id': job}, video)
            else:
                with self.assertRaisesRegex(ValueError, 'tillkom'):
                    jobs.publication.preflight(self.db, {'id': job}, video)

    def test_old_queued_deletion_cannot_erase_a_replacement(self):
        import worker
        video = self.root / 'Sample.mkv'
        video.touch()
        target = video.with_suffix('.ai.sv.srt')
        target.write_text('1\n00:00:00,000 --> 00:00:01,000\nHej\n')
        job = jobs.enqueue_delete(self.db, str(video), video.name, str(target))
        replacement = self.root / 'replacement'
        replacement.write_bytes(target.read_bytes())
        replacement.replace(target)
        with patch.object(worker, 'DATABASE', self.db), self.assertRaises(ValueError):
            worker.remove_existing_subtitle({'id': job, 'output_path': str(target)}, video)
        self.assertTrue(target.exists())
        target.write_text('new')
        with patch.object(worker, 'DATABASE', self.db), self.assertRaises(ValueError):
            worker.remove_existing_subtitle({'id': job, 'output_path': str(target)}, video)
        self.assertEqual(target.read_text(), 'new')

    def test_removal_only_prevents_automatic_recreation_for_that_version(self):
        self.switches()
        video = self.root / 'Sample.mkv'
        video.touch()
        target = video.with_suffix('.ai.sv.srt')
        target.write_text('old')
        item = library.scan_library([self.root], probe=lambda _: probe())[0]
        confirmed = {server.removal_version(item)}
        self.assertNotEqual(confirmed, {''})
        jobs.delete_subtitle_now(self.db, str(video), video.name, str(target), [self.root], confirmed=confirmed)
        server.auto_start_missing_jobs(library.scan_library([self.root], probe=lambda _: probe()))
        self.assertEqual(self.starts(), {str(video): 1})
        video.write_bytes(b'changed')
        server.auto_start_missing_jobs(library.scan_library([self.root], probe=lambda _: probe()))
        self.assertEqual(self.starts(), {str(video): 2})

    def test_deletion_rechecks_identity_under_lock_and_after_moving(self):
        video = self.root / 'Sample.mkv'
        video.touch()
        target = video.with_suffix('.ai.sv.srt')
        target.write_text('old')
        version = server.removal_version(library.scan_library([self.root], probe=lambda _: probe())[0])
        def remove():
            jobs.delete_subtitle_now(self.db, str(video), video.name, str(target), [self.root], confirmed={version})
        original = jobs.publication.locked
        @contextmanager
        def delayed(directory):
            video.with_suffix('.mp4').touch()
            with original(directory) as fd:
                yield fd
        with patch.object(jobs.publication, 'locked', delayed), self.assertRaises(ValueError):
            remove()
        video.with_suffix('.mp4').unlink()
        self.assertEqual(target.read_text(), 'old')
        rename = Path.rename
        def replace_before_move(src, dst):
            other = self.root / 'incoming'
            other.write_text('new')
            other.replace(target)
            return rename(src, dst)
        with patch.object(Path, 'rename', replace_before_move), self.assertRaises(ValueError):
            remove()
        self.assertEqual(target.read_text(), 'new')
        with self.assertRaises(ValueError):
            remove()
        self.assertFalse(self.starts())
        self.assertEqual(target.read_text(), 'new')

    def test_confirmed_version_is_stale_even_when_size_and_mtime_were_restored(self):
        video = self.root / 'Sample.mkv'
        video.touch()
        target = video.with_suffix('.ai.sv.srt')
        target.write_text('old')
        before = target.stat()
        item = library.scan_library([self.root], probe=lambda _: dict(probe(), audio=[], video=[]))[0]
        version = server.removal_version(item)
        self.assertIn(f"name='delete_version' value='{version}'", server.render_media_row(item, token='test'))
        self.assertIn(f"data-delete-version='{version}'", server.render_media_row(item, token='test'))
        target.write_text('new')
        os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
        with self.assertRaises(ValueError):
            jobs.delete_subtitle_now(self.db, str(video), video.name, str(target), [self.root], confirmed={version})
        self.assertEqual(target.read_text(), 'new')

    def test_preview_removal_rejects_replaced_video_even_with_same_subtitle(self):
        with patch.dict(os.environ, SUBSYNQ_OUTPUT_MODE="preview"), patch("subtitle_paths.MEDIA_ROOTS", (self.root,)):
            video = self.root / 'Sample.mkv'
            video.touch()
            target = jobs.subtitle_candidates(video)[0]
            target.write_text('old')
            version = server.removal_version(library.scan_library([self.root], probe=lambda _: probe())[0])
            self.assertTrue(version)
            old_lock = jobs.publication.locked
            @contextmanager
            def delayed(directory):
                video.write_bytes(b'changed')
                with old_lock(directory) as fd:
                    yield fd
            with patch.object(jobs.publication, 'locked', delayed), self.assertRaises(ValueError):
                jobs.delete_subtitle_now(self.db, str(video), video.name, str(target), [self.root], confirmed={version})
            self.assertEqual(target.read_text(), 'old')

    def test_automation_race_cancel_and_replacement(self):
        video = self.root / "Sample.mkv"
        video.touch()
        os.utime(self.root, (100, 100))
        state = {}
        items = library.scan_library([self.root], probe=lambda _: probe(), state=state)
        server.auto_start_missing_jobs(items)
        self.assertIsNotNone(server.queue_webhook_media(video, False, items[0]))
        self.assertEqual(self.starts(), {})
        self.switches()
        with ThreadPoolExecutor(2) as pool:
            a = pool.submit(server.auto_start_missing_jobs, items)
            b = pool.submit(server.queue_webhook_media, video, False, items[0])
            a.result()
            b.result()
        self.assertEqual(self.starts(), {str(video): 1})
        job = jobs.latest_jobs(self.db)[str(video)]
        jobs.request_cancel(self.db, job["id"], str(video))
        server.auto_start_missing_jobs(items)
        self.assertIsNotNone(server.queue_webhook_media(video, False, items[0]))
        self.assertEqual(self.starts(), {str(video): 1})
        video.write_bytes(b"new")
        self.assertIsNotNone(server.queue_webhook_media(video, False, items[0]))
        updated = library.scan_library([self.root], probe=lambda _: probe(), previous=items, directories=state["directories"])
        self.assertNotEqual(updated[0]["video_id"], items[0]["video_id"])
        server.auto_start_missing_jobs(updated)
        self.assertEqual(self.starts(), {str(video): 2})

    def test_remount_keeps_cancelled_intent_and_legacy_scan_reuses_good_probe(self):
        video = self.root / "Sample.mkv"
        video.touch()
        self.switches()
        items = library.scan_library([self.root], probe=lambda _: probe())
        item = items[0]
        server.auto_start_missing_jobs(items)
        job = jobs.latest_jobs(self.db)[str(video)]
        jobs.request_cancel(self.db, job["id"], str(video))
        old = json.dumps([-1, 200, item["size_bytes"], item["mtime_ns"]])
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE subtitle_intents SET video=?", (old,))
        server.auto_start_missing_jobs(items)
        self.assertIsNotNone(server.queue_webhook_media(video, False, item))
        self.assertEqual(self.starts(), {str(video): 1})
        read = Mock(side_effect=AssertionError("unchanged video reopened"))
        for previous in (dict(item, video_id=old), {k: v for k, v in item.items() if k != "video_id"}):
            self.assertEqual(library.scan_library([self.root], probe=read, previous=[previous])[0]["probe"], probe())

    def test_shared_stem_is_neither_coverage_nor_a_safe_automatic_target(self):
        self.switches()
        for name in ("Sample.mkv", "Sample.mp4", "Sample.ai.sv.srt"):
            (self.root / name).write_bytes(b"sample")
        items = library.scan_library([self.root], probe=lambda _: probe())
        self.assertEqual([library.subtitle_sources(item) for item in items], [[], []])
        server.auto_start_missing_jobs(items)
        self.assertEqual(self.starts(), {})
        import worker
        with self.assertRaisesRegex(ValueError, "Flera videor"):
            worker.remove_existing_subtitle({"output_path": str(self.root / "Sample.ai.sv.srt")}, self.root / "Sample.mkv")

    def test_preview_ai_follows_full_filename_and_video_version(self):
        video = self.root / "Sample.mkv"
        video.touch()
        (self.root / "Sample.mp4").touch()
        text = self.root / "Sample.mkv.preview.ai.sv.srt"
        text.touch()
        with patch.dict(os.environ, SUBSYNQ_OUTPUT_MODE="preview"), patch("subtitle_paths.MEDIA_ROOTS", (self.root,)):
            def scan(previous=None):
                return library.scan_library([self.root], probe=lambda _: probe(), previous=previous)
            self.assertFalse(library.subtitle_sources(scan()[0]))
            text.write_text("AI")
            items = scan()
            self.assertEqual([library.subtitle_sources(x) for x in items], [["ai"], []])
            video.write_text("changed")
            self.assertEqual(library.subtitle_sources(scan(items)[0]), [])

    def test_probe_retry_and_old_subtitle_do_not_survive_video_change(self):
        video = self.root / "Sample.mkv"
        video.touch()
        text = video.with_suffix(".sv.srt")
        text.write_text("before")
        os.utime(self.root, (100, 100))
        state = {}
        read = Mock(side_effect=[{"status": "error"}, probe(), probe()])
        items = library.scan_library([self.root], probe=read, state=state)
        def rescan(previous):
            return library.scan_library([self.root], probe=read, previous=previous, directories=state["directories"], state=state)
        items = rescan(items)
        self.assertEqual(items[0]["probe"], probe())
        self.assertEqual(library.subtitle_sources(items[0]), ["external"])
        video.write_bytes(b"new")
        items = rescan(items)
        self.assertEqual(library.subtitle_sources(items[0]), [])
        text.write_text("new")
        self.assertEqual(library.subtitle_sources(rescan(items)[0]), ["external"])
        self.assertEqual(read.call_count, 3)


class AudioSelection(unittest.TestCase):
    def test_opensubtitles_sync_uses_selected_stream_even_with_dub(self):
        import worker
        info = {"duration_seconds": 200, "audio": [
            {"index": 0, "language": "sv"}, {"index": 1, "language": "ja", "default": True},
            {"index": 2, "language": "en"}]}
        with patch.object(worker, "probe_media", return_value=info), patch("subtitle_sync.windows_for", return_value=[(0, 1)]), \
                patch.object(worker.subprocess, "run") as run, patch.object(worker, "get_speech_timestamps", return_value=[]):
            run.return_value.stdout = b""
            for experiment in (True, False):
                with patch.object(worker, "STANDARD_PIPELINE", experiment):
                    for index in (0, 2):
                        worker.speech_for_sync("Example.en.mkv", index)
                        command = run.call_args.args[0]
                        self.assertEqual(command[command.index("-map") + 1], f"0:{index}")
                    with self.assertRaises(worker.opensubtitles.OpenSubtitlesError):
                        worker.speech_for_sync("Example.en.mkv", 9)
