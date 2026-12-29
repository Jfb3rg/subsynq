"""Old scans, independent active jobs and browser confirmations on real temporary files."""
import io
import json
import os
import re
from unittest.mock import Mock, patch
from urllib.parse import urlencode

import jobs
import server
import subtitle_paths
import subtitle_publication as pub
from test_580_files import Base, OLD, NEW


class QueueViews(Base):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(subtitle_paths, 'MEDIA_ROOTS', (self.root,)))
        self.enterContext(patch.object(server, 'probe_media', return_value={'status': 'ok'}))
        # Supply the temporary library in place of the container's mount points.
        self.enterContext(patch.object(server, 'delete_subtitle_now',
                                      lambda *args, **kw: jobs.delete_subtitle_now(*args, roots=[self.root], **kw)))
        self.active, _ = self.video(text=None)
        self.running = jobs.enqueue_job(self.db, str(self.active), self.active.name)
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_jobs SET status='transcribing' WHERE id=?", (self.running,))

    def saved(self):
        with pub.connection(self.db) as db:
            return json.loads(db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()[0])['items']

    def prepare(self, legacy=False, text=OLD):
        self.media, _ = self.video(text=None)
        self.target = subtitle_paths.subtitle_candidates(self.media)[0]
        if text:
            self.target.write_text(text)
        job = jobs.enqueue_job(self.db, str(self.media), self.media.name)
        items = self.scan()
        if legacy:
            item = self.item(self.media, items)
            del item['content_proof']
            for sidecar in item['sidecar_versions'].values():
                sidecar.pop('ai', None)
                sidecar.pop('sha256', None)
        with pub.connection(self.db) as db:
            db.execute("UPDATE subtitle_jobs SET status='completed' WHERE id=?", (job,))
            db.execute("UPDATE metadata SET value=? WHERE key='library_scan'", (json.dumps({'items': items}),))

    def form(self, action):
        item = self.item(self.media, self.saved())
        job = jobs.latest_jobs(self.db)[str(self.media)]
        row = server.render_queue_job_row(job, {str(self.media): item}, server.SCAN_TOKEN, cancellable=False)
        html = row.split(f"action='/jobs/{action}'")[1].split('</form>')[0]
        return dict(re.findall("name='([^']+)' value='([^']*)'", html))

    def post(self, action, form):
        handler = object.__new__(server.Handler)
        data = urlencode(form, doseq=True).encode()
        handler.path = '/jobs/' + action
        handler.headers = {'Content-Length': str(len(data))}
        handler.connection = Mock()
        handler.rfile = io.BytesIO(data)
        handler.respond = handler.send_response = Mock()
        handler.send_header = Mock()
        handler.end_headers = Mock()
        handler.do_POST()
        self.assertEqual(handler.send_response.call_args.args[0], 303, handler.send_response.call_args)
        self.assertEqual(jobs.latest_jobs(self.db)[str(self.active)]['status'], 'transcribing')
        return dict(c.args for c in handler.send_header.call_args_list)['Location']

    def test_old_queue_row_needs_new_confirmation_for_retry_and_delete(self):
        for action in ('retry', 'delete'):
            with self.subTest(action=action):
                self.prepare(legacy=True)
                old = self.form(action)
                self.assertEqual(old.get('view_version', old.get('delete_version')), '')
                self.assertEqual(self.post(action, old), '/queue?job=review')
                self.assertEqual(self.target.read_text(), OLD)
                self.assertEqual(jobs.latest_jobs(self.db)[str(self.media)]['status'], 'completed')
                self.assertEqual(self.post(action, self.form(action)), '/queue?job=' + ('queued' if action == 'retry' else 'deleted'))
                self.assertEqual(self.target.exists(), action == 'retry')

    def test_real_change_keeps_replacement_and_filter(self):
        self.prepare()
        form = self.form('delete')
        form.update(return_kind='movie', return_show='available')
        self.target.write_text(NEW)
        self.assertEqual(self.post('delete', form), '/library?kind=movie&job=review&show=available')
        self.assertEqual(self.target.read_text(), NEW)
        self.assertNotEqual(form['delete_version'], self.form('delete')['delete_version'])

    def test_preview_migration_then_one_click_during_other_job(self):
        with patch.dict(os.environ, SUBSYNQ_OUTPUT_MODE='preview'):
            for action in ('retry', 'delete'):
                self.prepare(legacy=True)
                unrelated, _ = self.video(text=None)
                with patch.object(server, 'probe_media', return_value={'status': 'ok'}) as probe:
                    server.upgrade_legacy_views()
                    server.upgrade_legacy_views()
                    self.assertNotIn(unrelated, [c.args[0] for c in probe.call_args_list])
                item = self.item(self.media, self.saved())
                self.assertEqual(pub.item_view(item), pub.disk_view(self.media))
                self.assertTrue(server.removal_version(item))
                self.assertEqual(self.post(action, self.form(action)), '/queue?job=' + ('queued' if action == 'retry' else 'deleted'))
                self.assertEqual(self.target.exists(), action == 'retry')

    def test_no_proof_and_no_video_id_never_approves_even_with_no_subtitle(self):
        self.prepare(legacy=True, text=None)
        items = self.saved()
        self.item(self.media, items).pop('video_id')
        with pub.connection(self.db) as db:
            db.execute("UPDATE metadata SET value=? WHERE key='library_scan'", (json.dumps({'items': items}),))
        self.assertEqual(self.post('retry', self.form('retry')), '/queue?job=review')
        self.assertEqual(jobs.latest_jobs(self.db)[str(self.media)]['status'], 'completed')
        self.assertEqual(self.post('retry', self.form('retry')), '/queue?job=queued')

    def test_unavailable_keeps_page_and_never_approves(self):
        self.prepare(legacy=True)
        form = dict(self.form('delete'), history_page='2')
        with patch.object(server, 'refresh_changed_view', return_value=False):
            self.assertEqual(self.post('delete', form), '/queue?job=unverified&page=2')
        self.assertEqual(self.target.read_text(), OLD)

    def test_bulk_delete_old_row_is_refreshed_but_skipped(self):
        self.prepare(legacy=True)
        form = dict(self.form('delete'), action='delete', return_kind='movie')
        self.assertIn('done=0&skipped=1', self.post('bulk', form))
        self.assertEqual(self.target.read_text(), OLD)
        self.assertTrue(self.form('delete')['delete_version'])

    def test_publication_during_read_survives_refresh_scan_and_upgrade(self):
        for mode in ('refresh', 'scan', 'upgrade'):
            with self.subTest(mode=mode):
                self.prepare(legacy=True)
                sibling, _ = self.video(text=None)
                self.scan(previous=self.saved())
                items = self.saved()
                self.item(self.media, items).pop('content_proof')
                with pub.connection(self.db) as db:
                    db.execute("UPDATE metadata SET value=? WHERE key='library_scan'", (json.dumps({'items': items}),))
                media = self.media if mode == 'upgrade' else sibling
                target = subtitle_paths.subtitle_candidates(media)[0]
                scan = server.scan_library

                def publish_after_scan(*args, **kwargs):
                    result = scan(*args, **kwargs)
                    target.write_text(NEW)
                    with pub.connection(self.db) as db:
                        pub._refresh(db, media, 'sv', target, pub.video_id(media))
                    return result

                with patch.object(server, 'scan_library', publish_after_scan):
                    if mode == 'scan':
                        server.perform_library_scan('movie')
                    elif mode == 'refresh':
                        self.assertTrue(server.refresh_changed_view(str(self.media)))
                    else:
                        server.upgrade_legacy_views()
                fresh = self.item(media, self.saved())
                self.assertEqual(pub.item_view(fresh), pub.disk_view(media))
                self.assertTrue(server.removal_version(fresh))

    def test_old_rows_without_jobs_upgrade_despite_one_denied_path(self):
        bad, _ = self.video(text=None)
        good, _ = self.video(text=None)
        items = self.scan()
        for item in items:
            item.pop('video_id')
            item.pop('content_proof')
        with pub.connection(self.db) as db:
            db.execute("UPDATE metadata SET value=? WHERE key='library_scan'", (json.dumps({'items': items}),))
        is_file = type(bad).is_file

        def check(path):
            if path == bad:
                raise PermissionError()
            return is_file(path)

        with patch.object(type(bad), 'is_file', check):
            server.upgrade_legacy_views()
        fresh = self.saved()
        self.assertFalse(pub.item_view(self.item(bad, fresh)))
        version = pub.item_view(self.item(good, fresh))
        self.assertEqual(version, pub.disk_view(good))
        self.assertIn('done=1&skipped=0', self.post('bulk', dict(token=server.SCAN_TOKEN, action='start',
                      media_path=str(good), view_version=version, return_kind='movie')))

    def test_concurrent_write_does_not_replace_new_video_or_external_tracks(self):
        self.prepare()
        saved = self.saved()
        with pub.connection(self.db) as db:
            before = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
            self.target.write_text(NEW)
            pub._refresh(db, self.media, 'sv', self.target, pub.video_id(self.media))
            self.media.with_suffix('.sv.srt').write_text(OLD)
            import library
            for replace in (False, True):
                if replace:
                    self.media.write_bytes(b'changed')
                scanned = library.scan_library([self.root], previous=saved)
                server.keep_concurrent_updates(db, before, scanned)
                item = self.item(self.media, scanned)
                self.assertEqual(item['video_id'], pub.video_id(self.media))
                self.assertIn(self.media.with_suffix('.sv.srt').name, item['sidecar_versions'])

    def test_bulk_does_not_wait_per_file_when_scan_is_busy(self):
        self.prepare(legacy=True)
        form = dict(self.form('delete'), action='delete', return_kind='movie')
        with patch.object(server, 'SCAN_LOCK') as lock:
            lock.acquire.return_value = False
            self.assertIn('skipped=1&review=1', self.post('bulk', form))
            lock.acquire.assert_called_once_with(timeout=0)
        self.assertEqual(self.target.read_text(), OLD)
