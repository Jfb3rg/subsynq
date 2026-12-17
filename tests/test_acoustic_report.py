import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import acoustic_report as a
import server


class AcousticTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, SUBSYNQ_PIPELINE="standard", SUBSYNQ_ACOUSTIC_REPORTS="1")
        env.start()
        self.addCleanup(env.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.job = dict(id=11, status="completed", media_path="/extra/movie", media_size_bytes=42,
                        media_mtime_ns=1, audio_track=None)
        self.r = dict(schema=1, job_id=11, instance="pipeline", track=0, wav_verified=False,
                      created_at="2026-12-13T12:00:00+00:00", media_size_bytes=42, media_mtime_ns=1,
                      hashes={k: a.digest(b"ok") for k in a.HASHES}, models=["A","B"],
                      counts={"clear": 1, "possible": 1},
                      findings=[dict(id=8, srt=1, side="left", start=1.0, end=2.0, status="possible",
                                     reason="ok", alternatives=["word"], signal="", context="", phrase="", risk=False)])
        self.path = a.path(self.root, 11)
        self.path.parent.mkdir()
        self.path.write_text(json.dumps(self.r))

    def test_select_latest_visible_completed(self):
        jobs = {"movie": self.job}
        self.assertIs(a.selected("job=11", jobs, set()), self.job)
        for q in ["job=0", "job=-1", "job=11&job=11", "job=12", "job=../11", "job=11&job=10"]:
            self.assertIsNone(a.selected(q, jobs, set()))
        self.assertIsNone(a.selected("job=11", jobs, {11}))
        for key in ("SUBSYNQ_PIPELINE", "SUBSYNQ_ACOUSTIC_REPORTS"):
            with patch.dict(os.environ, {key:"0"}):
                self.assertIsNone(a.selected("job=11", jobs, set()))
                self.assertFalse(a.available(self.root, self.job))
        self.job["status"] = "queued"
        self.assertIsNone(a.selected("job=11", jobs, set()))
        self.assertFalse(a.available(self.root, self.job))

    def test_queue_needs_no_doubtful_file_or_full_read(self):
        with patch.object(server, "CONFIG", self.root), patch.object(a, "load", side_effect=AssertionError):
            html = server.render_queue_job_row(self.job, {}, "", cancellable=False)
            self.assertIn("/reports/acoustic?job=11", html)
            self.assertNotIn("/report?job=11", html)

    def test_route_disabled_or_login_required(self):
        request = server.Handler.__new__(server.Handler)
        request.path = "/reports/acoustic?job=11"
        with patch.object(server, "auth_settings", return_value=("hash","secret")), \
                patch.object(request, "authenticated", return_value=False), patch.object(request, "redirect") as redirect:
            request.do_GET()
            self.assertTrue(redirect.call_args.args[0].startswith("/login"))
        with patch.object(server, "auth_settings", return_value=("","")), \
                patch.object(a, "enabled", return_value=False), patch.object(request, "respond") as respond:
            request.do_GET()
            self.assertEqual(respond.call_args.args[0], 404)

    def test_hash_and_identity(self):
        with patch.object(a,"sources",return_value=(b"ok",b"ok")):
            self.assertEqual(a.load(self.root, self.job, "pipeline"), self.r)
            for key in ["audio_track", "media_size_bytes", "media_mtime_ns"]:
                with self.assertRaises(ValueError):
                    a.load(self.root, dict(self.job, **{key:55}), "pipeline")
            with self.assertRaises(ValueError):
                a.load(self.root, self.job, "other")
        with patch.object(a,"sources",return_value=(b"ok",b"changed")), self.assertRaises(ValueError):
            a.load(self.root, self.job, "pipeline")

    def test_missing_corrupt_oversized_and_links(self):
        self.path.unlink()
        self.assertIsNone(a.load(self.root,self.job,"pipeline"))
        for raw in (b"{",b"x"*(a.LIMIT+1)):
            self.path.write_bytes(raw)
            with self.assertRaises(ValueError):
                a.load(self.root,self.job,"pipeline")
        self.path.unlink()
        self.path.symlink_to(self.root/"missing")
        self.assertFalse(a.available(self.root,self.job))
        with self.assertRaises(OSError):
            a.load(self.root,self.job,"pipeline")

    def test_invalid_summary(self):
        for data in (dict(self.r, schema=2),dict(self.r, raw="<sensitive>"),
                     dict(self.r, findings=self.r["findings"]*2),
                     dict(self.r, models=["model", "/extra/file"])):
            with self.assertRaises(ValueError):
                a.validate(data)
