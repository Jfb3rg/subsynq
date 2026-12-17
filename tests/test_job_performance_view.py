import copy
from datetime import datetime, timezone
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import job_performance as jp
from i18n import LANGUAGES, STRINGS, t

ON = {"SUBSYNQ_PIPELINE": "standard", "SUBSYNQ_JOB_PERFORMANCE": "1"}
NOW = datetime(2026, 12, 13, 12, 0, 30, tzinfo=timezone.utc)


def attempt(**overrides):
    base = dict(number=1, device="cpu", started_at="2026-12-13T11:30:00+00:00",
                updated_at="2026-12-13T12:00:00+00:00", outcome="completed", phase="export",
                elapsed_ms=1_034_000, queue_ms=530_000, cleanup="confirmed",
                metrics={"loads": 3, "reuses": 2, "calls": 9, "load_ms": 61_000,
                         "nb_whisper_loads": 1, "nb_whisper_decode_ms": 120_000},
                phases={"asr": 400_000, "review": 346_000, "repair": 200_000},
                memory={"current": 2 * 1024 ** 3, "limit": 8 * 1024 ** 3, "peak": 7 * 1024 ** 3,
                        "available": None, "oom": 0, "oom_kill": 1},
                peaks={"asr": 6 * 1024 ** 3, "review": 3 * 1024 ** 3}, dropped=0,
                events=[dict(at_ms=1000, phase="load", kind="load", model="nb_whisper", ms=61_000)])
    return {**base, **overrides}


def report(**overrides):
    base = dict(schema=1, job_id=7158, instance="inst-1", version="0.8.541", attempts=[attempt()])
    return {**base, **overrides}


def job(**overrides):
    return {"id": 7158, "status": "completed", "media_path": "/movies/a.mkv", **overrides}


def text(html):
    return re.sub(r"<[^>]+>", " ", html)


class ValidationTests(unittest.TestCase):
    def assertInvalid(self, value):
        with self.assertRaises((ValueError, TypeError, KeyError)):
            jp.validate(value)

    def test_valid_report_and_dynamic_keys(self):
        jp.validate(report())
        jp.validate(report(attempts=[attempt(outcome="interrupted", cleanup="unknown", queue_ms=None),
                                     attempt(number=2, started_at="2026-12-13T11:50:00+00:00", outcome="running")]))
        jp.validate(report(attempts=[attempt(memory={}, metrics={}, phases={}, peaks={}, events=[])]))

    def test_rejects_schema_and_identity(self):
        for bad in (report(schema=3), report(schema=True), {**report(), "extra": 1}, report(job_id=0),
                    report(job_id=True), report(instance=""), report(instance="a/b"), report(version="x"),
                    report(attempts=[]), report(attempts=[attempt()] * 3), [], None):
            self.assertInvalid(bad)

    def test_rejects_bad_attempts(self):
        bad = [
            attempt(number=3), attempt(device="gpu"), attempt(outcome="done"), attempt(phase="nap"),
            attempt(cleanup="maybe"), attempt(elapsed_ms=-1), attempt(elapsed_ms=1.5), attempt(elapsed_ms=True),
            attempt(queue_ms="1"), attempt(dropped=-1), attempt(started_at="2026-12-13T11:30:00Z"),
            attempt(started_at="2026-12-13T11:30:00+01:00"), attempt(started_at="2026-12-13T12:30:00+00:00"),
            attempt(metrics={"Bad-Key": 1}), attempt(metrics={"a" * 49: 1}), attempt(metrics={"loads": -1}),
            attempt(metrics={"loads": 1.0}), attempt(phases={"nap": 1}), attempt(peaks={"asr": None}),
            attempt(memory={"swap": 1}), attempt(memory={"current": -1}), attempt(memory={"current": 1.5}),
            attempt(events=[dict(at_ms=0, phase="asr", kind="load", model="", ms=0)] * 65),
            attempt(events=[dict(at_ms=0, phase="asr", kind="Load", model="", ms=0)]),
            attempt(events=[dict(at_ms=0, phase="asr", kind="load", model="a/b", ms=0)]),
            attempt(events=[dict(at_ms=0, phase="asr", kind="load", model="", ms=0, text="hej")]),
            {k: v for k, v in attempt().items() if k != "peaks"},
        ]
        for item in bad:
            self.assertInvalid(report(attempts=[item]))
        self.assertInvalid(report(attempts=[attempt(outcome="running"), attempt(number=2)]))
        self.assertInvalid(report(attempts=[attempt(started_at="2026-12-13T11:40:00+00:00"),
                                            attempt(number=2, started_at="2026-12-13T11:30:00+00:00")]))
        self.assertInvalid(report(attempts=[attempt(metrics={str(n): 1 for n in range(513)})]))


@mock.patch.dict(os.environ, ON)
class AccessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = Path(self.tmp.name)
        (self.config / "job-performance").mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, value, job_id=7158):
        p = self.config / "job-performance" / f"job-{job_id}.json"
        p.write_text(value if isinstance(value, str) else json.dumps(value))
        return p

    def test_switch_required(self):
        self.write(report())
        for env in ({"SUBSYNQ_PIPELINE": "standard", "SUBSYNQ_JOB_PERFORMANCE": "0"},
                    {"SUBSYNQ_PIPELINE": "classic", "SUBSYNQ_JOB_PERFORMANCE": "1"},
                    {"SUBSYNQ_PIPELINE": "", "SUBSYNQ_JOB_PERFORMANCE": "1"}):
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertFalse(jp.enabled())
                self.assertFalse(jp.available(self.config, job()))
                self.assertIsNone(jp.selected("job=7158", {"a": job()}, frozenset()))
                self.assertIsNone(jp.load(self.config, job(), "inst-1"))

    def test_available_for_any_status_when_file_exists(self):
        self.assertFalse(jp.available(self.config, job()))
        self.write(report())
        for status in ("transcribing", "failed", "cancelled", "quality_failed", "completed"):
            self.assertTrue(jp.available(self.config, job(status=status)))
        self.assertFalse(jp.available(self.config, job(id=0)))
        self.assertFalse(jp.available(self.config, job(id="7158")))

    def test_selected_requires_latest_visible_job_and_clean_id(self):
        jobs = {"/movies/a.mkv": job(), "/movies/b.mkv": job(id=160, media_path="/movies/b.mkv")}
        self.assertEqual(jp.selected("job=7158", jobs, frozenset())["id"], 7158)
        self.assertIsNone(jp.selected("job=7158", jobs, frozenset({7158})))
        self.assertIsNone(jp.selected("job=7157", jobs, frozenset()))
        for query in ("job=0", "job=-1", "job=01", "job=7158&job=160", "job=7158&x=1", "job= 7158", "job=1e3",
                      "", "job=", "id=7158", "job=" + "9" * 19):
            self.assertIsNone(jp.selected(query, jobs, frozenset()), query)

    def test_load_valid_missing_and_identity(self):
        self.assertIsNone(jp.load(self.config, job(), "inst-1"))
        self.write(report())
        self.assertEqual(jp.load(self.config, job(), "inst-1")["job_id"], 7158)
        with self.assertRaises(ValueError):
            jp.load(self.config, job(), "other-instance")
        self.write(report(job_id=7159), job_id=160)
        with self.assertRaises(ValueError):
            jp.load(self.config, job(id=160), "inst-1")

    def test_damaged_and_oversized_files(self):
        for raw in ("{", "", "null", '{"schema": NaN}', "[1]"):
            self.write(raw)
            with self.assertRaises(ValueError):
                jp.load(self.config, job(), "inst-1")
        big = report(attempts=[attempt(metrics={"loads": 1})])
        self.write(json.dumps(big) + " " * jp.LIMIT)
        with self.assertRaises(ValueError):
            jp.load(self.config, job(), "inst-1")
        p = self.config / "job-performance" / "job-7158.json"
        p.write_bytes(b"\xff\xfe")
        with self.assertRaises(ValueError):
            jp.load(self.config, job(), "inst-1")

    def test_symlinks_are_refused(self):
        target = self.config / "elsewhere.json"
        target.write_text(json.dumps(report()))
        link = self.config / "job-performance" / "job-7158.json"
        link.symlink_to(target)
        self.assertFalse(jp.available(self.config, job()))
        with self.assertRaises(OSError):
            jp.load(self.config, job(), "inst-1")
        link.unlink()
        other = Path(self.tmp.name) / "real"
        other.mkdir()
        (other / "job-7158.json").write_text(json.dumps(report()))
        (self.config / "job-performance").rmdir()
        (self.config / "job-performance").symlink_to(other)
        self.assertFalse(jp.available(self.config, job()))
        with self.assertRaises(ValueError):
            jp.load(self.config, job(), "inst-1")


class ViewTests(unittest.TestCase):
    def test_keys_exist_in_both_languages(self):
        self.assertEqual(t("perf_link", "sv"), "Prestanda")
        self.assertEqual(t("perf_link", "en"), "Performance")
        for key, entry in STRINGS.items():
            if key.startswith("perf_"):
                for lang in LANGUAGES:
                    self.assertTrue(entry.get(lang, "").strip(), f"{key} lacks {lang}")
        for code in jp.PHASES:
            self.assertIn(f"perf_phase_{code}", STRINGS)
        for code in jp.OUTCOMES:
            self.assertIn(f"perf_outcome_{code}", STRINGS)
        for code in jp.CLEANUPS:
            self.assertIn(f"perf_cleanup_{code}", STRINGS)
        for code in jp.MEMORY:
            self.assertIn(f"perf_mem_{code}", STRINGS)
        for code in jp.METRICS:
            self.assertIn(f"perf_metric_{code}", STRINGS)

    def test_missing_differs_from_unavailable(self):
        missing, broken = jp.render(None), jp.unavailable()
        self.assertIn(t("perf_missing", "sv"), missing)
        self.assertIn(t("perf_unavailable", "sv"), broken)
        self.assertNotIn(t("perf_unavailable", "sv"), missing)
        self.assertIn(t("perf_unavailable", "en"), jp.unavailable("en"))
        self.assertIn(t("perf_missing", "en"), jp.render(None, lang="en"))

    def test_completed_report_order_and_values(self):
        html = jp.render(report(), job(), "sv", NOW)
        order = [html.index("<h2>" + t(k, "sv") + "</h2>") for k in ("perf_timing_heading", "perf_memory_heading",
                                                  "perf_attempts_heading", "perf_models_heading",
                                                  "perf_cleanup_heading")]
        self.assertEqual(order, sorted(order))
        self.assertIn("Första kötid: 8:50", html)
        self.assertIn("minst 17:14", html)
        self.assertIn("Taligenkänning: 6:40 (39 %)", html)
        self.assertIn("Okänd eller ej mätt tid: 1:28", html)
        self.assertIn("Högst 6.00 GiB under Taligenkänning", html)
        self.assertIn("Gräns för containern: 8.00 GiB", html)
        self.assertIn("Ledigt minne på NAS:en: okänt", html)
        self.assertIn("Processer stoppade av minnesbrist (antal): 1", html)
        self.assertIn("Aktuell status i kön: Klart", html)
        self.assertIn(t("perf_cleanup_confirmed", "sv"), html)
        self.assertNotIn(t("perf_incomplete", "sv"), html)
        self.assertNotIn(t("perf_stale", "sv")[:20], html)

    def test_dynamic_model_keys_are_shown(self):
        html = jp.render(report(), job(), "en", NOW)
        self.assertIn("NB-Whisper: model loads: 1", html)
        self.assertIn("NB-Whisper: time in phase Decoding: 2:00", html)
        self.assertNotIn("nb_whisper_loads", html)
        self.assertIn("Model loads: 3", html)
        self.assertIn("Load time: 1:01", html)
        self.assertIn("nb_whisper", html)
        self.assertNotIn("Taligenkänning", html)

    def test_dynamic_keys_readable_in_both_languages(self):
        metrics = {"nb_whisper_load_ms": 114_300, "nb_whisper_loads": 7, "large_v3_reloads": 2,
                   "swedish_language_map_ms": 5_000, "other_asr_ms": 1_000, "parakeet_loads": 1,
                   "large_v2_load_ms": 54_000, "mystery_key": 4, "nb_whisper_nap_ms": 3}
        sv = jp.render(report(attempts=[attempt(metrics=metrics)]), job(), "sv", NOW)
        en = jp.render(report(attempts=[attempt(metrics=metrics)]), job(), "en", NOW)
        for line in ("NB-Whisper: laddningstid: 1:54", "NB-Whisper: modellstarter: 7",
                     "Whisper large-v3: återladdningar: 2", "Svensk Whisper (KB): tid i fasen Språkkarta: 0:05",
                     "Annan taligenkänningsmodell: tid i fasen Taligenkänning: 0:01", "Parakeet: modellstarter: 1",
                     "Whisper large-v2: laddningstid: 0:54"):
            self.assertIn(line, sv)
        for line in ("NB-Whisper: load time: 1:54", "NB-Whisper: model loads: 7", "Whisper large-v3: reloads: 2",
                     "Swedish Whisper (KB): time in phase Language map: 0:05", "Other speech model: time in phase Speech recognition: 0:01"):
            self.assertIn(line, en)
        self.assertIn("mystery_key: 4", sv)
        self.assertIn("nb_whisper_nap_ms: 0:00", sv)
        self.assertLess(sv.index("NB-Whisper: laddningstid"), sv.index("Whisper large-v3"))
        self.assertLess(sv.index("Whisper large-v3"), sv.index("mystery_key"))
        self.assertIn("Summerad laddningstid för Whisper: 2:48 (2 modeller)", sv)
        self.assertIn("Total Whisper load time: 2:48 (2 models)", en)
        for code in jp.MODELS:
            self.assertIn(f"perf_model_{code}", STRINGS)
        for code in jp.KINDS:
            self.assertIn(f"perf_dynamic_{code}", STRINGS)

    def test_new_llm_and_context_metrics(self):
        metrics = {"ctx_changes": 4, "ctx_raised": 3, "ctx_requested": 8192, "ctx_effective": 12288,
                   "prompt_tokens": 51234, "llm_stops": 30, "llm_truncated": 1, "llm_errors": 2,
                   "llm_load_ms": 225_800, "review_blocks": 3, "repairs": 4, "whisper_switches": 6}
        sv = jp.render(report(attempts=[attempt(metrics=metrics)]), job(), "sv", NOW)
        en = jp.render(report(attempts=[attempt(metrics=metrics)]), job(), "en", NOW)
        for line in ("Byten av kontextstorlek: 4", "Anrop med höjd kontextstorlek: 3",
                     "Senast begärd kontextstorlek (token): 8192", "Senast använd kontextstorlek (token): 12288",
                     "Inlästa token i instruktion och underlag: 51234", "Svar som avslutades normalt: 30",
                     "Svar som klipptes vid längdgränsen: 1", "Misslyckade språkmodellsanrop: 2",
                     "Laddningstid för språkmodell: 3:46", "Granskningsblock: 3", "Rättningssteg: 4",
                     "Byten mellan Whisper-modeller: 6", "Summerad laddningstid för språkmodell: 3:46"):
            self.assertIn(line, sv)
        for line in ("Context size changes: 4", "Last requested context size (tokens): 8192",
                     "Last effective context size (tokens): 12288", "Responses cut at the length limit: 1",
                     "Total language model load time: 3:46", "Switches between Whisper models: 6"):
            self.assertIn(line, en)
        self.assertNotIn("ctx_", text(sv))
        self.assertNotIn("llm_", text(sv))
        self.assertNotIn("Summerad laddningstid för Whisper", sv)
        self.assertNotIn("{", text(sv) + text(en))
        jp.validate(report(attempts=[attempt(metrics=metrics)]))

    def test_llm_load_falls_back_to_load_ms_and_old_reports_still_render(self):
        old = jp.render(report(), job(), "sv", NOW)
        self.assertIn("Summerad laddningstid för språkmodell: 1:01", old)
        self.assertNotIn("kontextstorlek", old)
        bare = jp.render(report(attempts=[attempt(metrics={"calls": 2})]), job(), "sv", NOW)
        self.assertNotIn("Summerad", bare)
        self.assertIn("Logiska anrop: 2", bare)
        empty = jp.render(report(attempts=[attempt(metrics={})]), job(), "en", NOW)
        self.assertIn(t("perf_no_metrics", "en"), empty)
        both = jp.render(report(attempts=[attempt(metrics={"llm_load_ms": 10_000, "load_ms": 99_000})]), job(), "en", NOW)
        self.assertIn("Total language model load time: 0:10", both)

    def test_new_metrics_follow_existing_validation(self):
        for bad in ({"ctx_requested": -1}, {"ctx_effective": 1.5}, {"llm_errors": True}, {"prompt_tokens": "9"},
                    {"llm_load_ms": None}, {"ctx_changes": 2 ** 63}):
            with self.assertRaises(ValueError):
                jp.validate(report(attempts=[attempt(metrics=bad)]))

    def test_running_fresh_stale_and_status_mismatch(self):
        running = report(attempts=[attempt(outcome="running", phase="asr", updated_at="2026-12-13T12:00:10+00:00")])
        fresh = jp.render(running, job(status="transcribing"), "sv", NOW)
        self.assertIn(t("perf_incomplete", "sv"), fresh)
        self.assertNotIn("Mätningen är gammal", fresh)
        self.assertIn("Aktuell status i kön: Textar", fresh)
        old = jp.render(running, job(status="transcribing"), "sv", datetime(2026, 12, 13, 12, 5, tzinfo=timezone.utc))
        self.assertIn("Mätningen är gammal", old)
        ended = jp.render(running, job(status="failed"), "sv", NOW)
        self.assertIn("Mätningen är gammal", ended)
        self.assertIn("Aktuell status i kön: Misslyckades", ended)

    def test_interrupted_attempts_and_dropped_events(self):
        html = jp.render(report(attempts=[
            attempt(outcome="interrupted", phase="load", cleanup="unknown"),
            attempt(number=2, started_at="2026-12-13T11:50:00+00:00", outcome="failed", phase="decode",
                    queue_ms=None, dropped=12, phases={}, peaks={})]), job(status="failed"), "sv", NOW)
        self.assertIn("Försök 1", html)
        self.assertIn("Försök 2", html)
        self.assertIn("Workern avbröts", html)
        self.assertIn("Sista kända fas: Avkodning", html)
        self.assertIn("12 äldre händelser", html)
        self.assertIn(t("perf_no_phases", "sv"), html)
        self.assertIn(t("perf_no_peaks", "sv"), html)

    def test_queue_unknown_and_unknown_db_status(self):
        html = jp.render(report(attempts=[attempt(queue_ms=None)]), job(status="weird_state"), "sv", NOW)
        self.assertIn("Första kötid: okänt", html)
        self.assertIn("weird_state", html)

    def test_all_dynamic_text_is_escaped(self):
        evil = "<script>alert(1)</script>"
        html = jp.render(report(instance=evil, version=evil, job_id=evil), job(status=evil), "sv", NOW)
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertNotIn("<script>", jp.render(report(), job(), evil, NOW))

    def test_read_only_mobile_markup(self):
        html = jp.render(report(), job(), "sv", NOW) + jp.unavailable() + jp.render(None)
        for tag in ("<form", "<button", "<input", "<script", "<table", "<img", "src="):
            self.assertNotIn(tag, html)
        self.assertIn("href='/queue'", html)
        self.assertIn("overflow-wrap:anywhere", html)
        self.assertNotIn("{", text(html))

    def test_render_does_not_mutate_report(self):
        value = report()
        before = copy.deepcopy(value)
        jp.render(value, job(), "en", NOW)
        self.assertEqual(value, before)


if __name__ == "__main__":
    unittest.main()
