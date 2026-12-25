"""Check the shipped catalogue, page and worker together with no site settings."""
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
import acoustic_report
import job_performance
import model_manager
import model_pause
import model_storage
import models_card
import server
import subtitle_paths
import worker


class ProductDefaults(unittest.TestCase):
    def setUp(self):
        isolated = {k: v for k, v in os.environ.items() if not k.startswith('SUBSYNQ_')}
        self.enterContext(patch.dict(os.environ, isolated, clear=True))
        self.config = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_normal_output_and_reports(self):
        self.assertTrue(worker.STANDARD_PIPELINE)
        self.assertTrue(worker.LANGUAGE_READERS)
        self.assertTrue(worker.word_check.READABLE)
        self.assertTrue(job_performance.enabled())
        self.assertTrue(acoustic_report.enabled())
        self.assertFalse(subtitle_paths.isolated())
        self.assertEqual(subtitle_paths.subtitle_candidates('/movies/example.mkv')[0].name, 'example.ai.sv.srt')

    def test_catalogue_and_model_roles(self):
        self.assertEqual(worker.MODEL_NAME, 'gemma4:12b')
        self.assertEqual(worker.MODEL_NAME, worker.SPECIALIST_TRANSLATION_MODEL)
        self.assertEqual(worker.MODEL_NAME, worker.REVIEW_MODEL_NAME)
        self.assertFalse(worker.CANDIDATE_ENABLED)
        self.assertEqual(worker.cloud_model_plan('cuda', 24)[0], ['gemma4:26b'] * 2)
        paths = model_manager.catalogue_paths(self.config)
        specs = model_manager.load_catalogue(paths, {'SUBSYNQ_TRANSLATION_MODEL': 'example:12b'}).specs
        self.assertEqual([s.name for s in specs if s.role == 'translation'], ['example:12b'])
        self.assertEqual([s.name for s in specs if s.role == 'review'], ['gemma4:12b'])

    def test_model_page_and_worker_share_pause_choices(self):
        models = model_pause.catalogue(self.config)
        self.assertIn('mrx-dialogue-check', {m['id'] for m in models})
        self.assertEqual(len(models), 24)
        status = {'models': [dict(m, state='present', enabled=not m.get('optional')) for m in models]}
        (self.config / 'models-status.json').write_text(json.dumps(status))
        self.enterContext(patch.object(server, 'CONFIG', self.config))
        self.enterContext(patch.object(server, 'DATABASE', self.config / 'test.db'))
        self.enterContext(patch.object(server, 'auth_settings', return_value=('', '')))
        self.enterContext(patch.object(server.Handler, 'log_message', lambda *args: None))
        self.enterContext(patch.object(model_storage, 'used_bytes', return_value=0))
        page = models_card.render_models_page(models_card.load_status(self.config), server.SCAN_TOKEN)
        self.assertEqual(page.count("action='/models/pause'"), 2 * len(models))
        self.assertIn("action='/models/pack'", page)
        self.assertIn('Återuppta', page)
        original = model_pause.require
        self.enterContext(patch.object(model_pause, 'require', side_effect=lambda path, **kw: original(self.config, **kw)))
        self.enterContext(patch.object(worker, 'MODEL_JOB', threading.local()))
        with self.assertRaises(model_pause.ModelPaused):
            worker.require_active_model(model_id='whisper-large-v2')
        with ThreadingHTTPServer(('127.0.0.1', 0), server.Handler) as httpd:
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                for paused in (True, False):
                    client = http.client.HTTPConnection('127.0.0.1', httpd.server_port, timeout=5)
                    try:
                        data = urlencode(dict(token=server.SCAN_TOKEN, id='whisper-large-v3', paused=int(paused)))
                        client.request('POST', '/models/pause', data, {'Content-Type': 'application/x-www-form-urlencoded'})
                        response = client.getresponse()
                        response.read()
                        self.assertEqual(response.status, 303)
                    finally:
                        client.close()
                    if paused:
                        with self.assertRaises(model_pause.ModelPaused):
                            worker.require_active_model(model_id='whisper-large-v3')
                    else:
                        worker.require_active_model(model_id='whisper-large-v3')
            finally:
                httpd.shutdown()
                thread.join()
