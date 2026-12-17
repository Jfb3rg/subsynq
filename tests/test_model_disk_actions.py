"""Exercise model storage with a temporary inventory and a simulated Ollama."""
from dataclasses import replace
import http.client
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.parse import urlencode

sys.path.insert(0, '/ai')
import model_manager as mm
import model_pause
import models_card
import server
import worker
from test_model_manager import FakeBackend


class ModelDiskActions(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {'SUBSYNQ_PIPELINE': 'standard',
                                                  'SUBSYNQ_OUTPUT_MODE': '', 'SUBSYNQ_MODEL_AUTODOWNLOAD': '1'}))
        self.config = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.specs = [s for s in mm.load_catalogue(mm.catalogue_paths(self.config), {}).specs if s.kind == 'ollama']
        self.candidate = next(s for s in self.specs if s.role == 'candidate')
        self.active = next(s for s in self.specs if s.role == 'review')
        self.backend = FakeBackend([s.name for s in self.specs])
        self.busy = False
        self.restart()
        self.assertTrue(self.manager.run_once())

    def restart(self):
        self.manager = mm.ModelManager(lambda: mm.Catalogue(self.specs, None, []),
                                       {'ollama': self.backend}, self.config, self.config,
                                       active_ollama=worker.configured_ollama_models(),
                                       free_bytes=lambda: 10**12, is_busy=lambda: self.busy, log=lambda _: None)

    def page(self, lang='sv'):
        return models_card.render_models_page(models_card.load_status(self.config), 'token', lang)

    def request(self, key):
        self.manager.request_path.write_text(json.dumps({'keys': [key]}))

    def test_pause_resume_never_changes_disk_or_active_model_protection(self):
        for paused in (True, False):
            for spec in (self.candidate, self.active):
                model_pause.set_paused(self.config, spec.id, paused)
            self.manager.run_once()
            html = self.page()
            self.assertEqual(html.count("action='/models/remove'"), 2)
            self.assertEqual(html.count("name='key' value='" + self.candidate.key + "'"), 2)
            self.assertNotIn("name='key' value='" + self.active.key + "'", html)
            self.request(self.active.key)
            self.manager.run_once()
            self.assertFalse(self.backend.removed)
            self.assertFalse(self.backend.downloads)

    def test_inactive_removal_survives_restart_and_manual_fetch_preserves_pause(self):
        model_pause.set_paused(self.config, self.candidate.id, True)
        self.request(self.candidate.key)
        self.assertTrue(self.manager.run_once())
        self.assertEqual(self.backend.removed, [self.candidate.name])
        self.assertNotIn(self.candidate.key, self.manager._ledger())
        self.restart()
        self.assertTrue(self.manager.run_once())
        self.assertEqual(self.backend.downloads, [])
        self.assertIn('Pausad · Inte nedladdad', self.page())
        self.assertNotIn("action='/models/remove'", self.page())
        self.assertEqual(self.page('en').count('Download to disk'), 2)
        self.manager.update_request_path.write_text(json.dumps({'fetch': self.candidate.key}))
        self.assertTrue(self.manager.run_once())
        self.assertEqual(self.backend.downloads, [self.candidate.name])
        self.assertTrue(model_pause.choices(self.config)[self.candidate.id])
        self.assertIn('Pausad · Finns på disk', self.page())

    def test_missing_inactive_model_is_only_fetched_when_configured_or_requested(self):
        self.backend.present.discard(self.candidate.name)
        self.restart()
        self.assertTrue(self.manager.run_once())
        self.assertFalse(self.backend.downloads)
        with patch.object(worker, 'CANDIDATE_ENABLED', True):
            self.restart()
            self.assertTrue(self.manager.run_once())
        self.assertEqual(self.backend.downloads, [self.candidate.name])

    def test_legacy_label_and_user_defined_names(self):
        legacy = {'id': 'translategemma-translation', 'kind': 'ollama', 'name': self.candidate.name,
                  'state': 'present', 'role': 'translation', 'inactive': False, 'paused': True}
        for label in ('TranslateGemma 12B (Trial.1 översättning)', 'TranslateGemma 12B (egen)'):
            html = models_card.render_models_page({'models': [dict(legacy, label=label)]}, 'token')
            self.assertNotIn('Trial.1', html)
            self.assertIn('TranslateGemma 12B', html)
            if 'egen' in label:
                self.assertIn(label, html)
            self.assertNotIn("action='/models/remove'", html)

    def test_old_translation_role_and_shared_names_are_protected(self):
        self.specs.append(replace(self.candidate, id='translategemma-translation', role='translation',
                                  name='library/' + self.candidate.name))
        self.request(self.candidate.key)
        self.manager.run_once()
        self.assertNotIn("action='/models/remove'", self.page())
        self.assertFalse(self.backend.removed)

    def test_active_overrides_protect_the_same_tag_even_if_it_was_removed_from_catalogue(self):
        for setting in ('SPECIALIST_TRANSLATION_MODEL', 'REVIEW_MODEL_NAME', 'ALTERNATIVE_MODEL_NAME', 'MODEL_NAME'):
            with self.subTest(setting=setting), patch.object(worker, setting, self.candidate.name):
                self.restart()
                self.request(self.candidate.key)
                self.manager.run_once()
                self.assertFalse(self.backend.removed)
                self.assertNotIn("action='/models/remove'", self.page())
        self.specs.remove(self.candidate)
        with patch.object(worker, 'CANDIDATE_ENABLED', True):
            self.restart()
            self.request(self.candidate.key)
            self.manager.run_once()
            self.assertFalse(self.backend.removed)
            self.assertFalse(self.manager._obsolete)

    def test_failure_retains_the_ledger_and_offers_retry(self):
        self.request(self.candidate.key)
        with patch.object(self.backend, 'remove', side_effect=OSError('busy')):
            self.manager.run_once()
        self.assertIn(self.candidate.key, self.manager._ledger())
        self.assertIn('kunde inte tas bort', self.page())
        self.assertIn("action='/models/remove'", self.page())

    def test_busy_request_is_rechecked_after_role_change(self):
        self.request(self.candidate.key)
        self.busy = True
        self.manager.run_once()
        self.assertTrue(self.manager.request_path.exists())
        self.assertFalse(self.backend.removed)
        self.busy = False
        self.specs[self.specs.index(self.candidate)] = replace(self.candidate, role='translation')
        self.manager.run_once()
        self.assertFalse(self.backend.removed)
        self.assertFalse(self.manager.request_path.exists())

    def test_paused_enabled_pack_is_not_offered_for_removal(self):
        pack = {'id': 'example', 'name': 'reader', 'state': 'present', 'optional': True,
                'language': 'en', 'enabled': True, 'paused': True}
        status = model_pause.overlay({'models': [pack]}, self.config)
        page = models_card.render_models_page(status, 'token')
        self.assertNotIn("action='/models/remove'", page)
        self.assertIn("name='enabled' value='0'", page)

    def test_http_confirmation_actions_and_read_only_storage(self):
        self.enterContext(patch.object(server, 'CONFIG', self.config))
        self.enterContext(patch.object(server, 'auth_settings', return_value=('', '')))
        self.enterContext(patch.object(server.Handler, 'log_message', lambda *args: None))
        with ThreadingHTTPServer(('127.0.0.1', 0), server.Handler) as httpd:
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            def post(action, token=server.SCAN_TOKEN, **fields):
                with self.subTest(action=action, fields=fields):
                    client = http.client.HTTPConnection('127.0.0.1', httpd.server_port, timeout=5)
                    try:
                        client.request('POST', '/models/' + action, urlencode(dict(token=token, **fields)),
                                       {'Content-Type': 'application/x-www-form-urlencoded'})
                        response = client.getresponse()
                        response.read()
                        return response.status
                    finally:
                        client.close()
            try:
                key = self.candidate.key
                with patch.dict(os.environ, {'SUBSYNQ_MODEL_AUTODOWNLOAD': '0'}):
                    self.assertNotIn("action='/models/remove'", self.page())
                    self.assertIn('skrivskyddat', self.page())
                    self.assertEqual(post('remove', key=key), 403)
                    self.assertEqual(post('update', fetch=key), 403)
                self.assertEqual(post('remove', 'invalid', key=key), 403)
                self.assertFalse(self.manager.request_path.exists())
                self.assertEqual(post('remove', key=key), 303)
                self.manager.run_once()
                self.assertEqual(self.backend.removed, [self.candidate.name])
                self.assertEqual(post('update', fetch=self.active.key), 400)
                self.assertEqual(post('update', 'invalid', fetch=key), 403)
                self.assertEqual(post('update', fetch=key), 303)
                self.manager.run_once()
                self.assertEqual(self.backend.downloads, [self.candidate.name])
            finally:
                httpd.shutdown()
                thread.join()
