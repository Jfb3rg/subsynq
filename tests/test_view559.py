import copy
from datetime import datetime, timezone
from html import unescape
import os
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import job_performance as jp
from i18n import LANGUAGES, STRINGS, t

ON = {"SUBSYNQ_PIPELINE": "standard", "SUBSYNQ_JOB_PERFORMANCE": "1"}
NOW = datetime(2026, 12, 18, 12, 0, 30, tzinfo=timezone.utc)


def attempt(**overrides):
    base = dict(number=1, device="cpu", started_at="2026-12-18T11:30:00+00:00",
                updated_at="2026-12-18T12:00:20+00:00", outcome="completed", phase="export",
                elapsed_ms=1_000_000, queue_ms=1_000, cleanup="confirmed", metrics={}, phases={},
                memory={}, peaks={}, dropped=0, events=[])
    return {**base, **overrides}


def report(*attempts, schema=2):
    return dict(schema=schema, job_id=167, instance="inst-1", version="0.8.559",
                attempts=list(attempts) or [attempt()])


def text(markup):
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", markup)))


def render(metrics=None, lang="sv", **kw):
    value = report(attempt(metrics=metrics or {}, **kw))
    jp.validate(value)
    return text(jp.render(value, {"id": 167, "status": "completed"}, lang, NOW))


ML = {"ml_whisper_starts": 3, "ml_whisper_load_ms": 261_908, "ml_whisper_release_switch": 2,
      "ml_whisper_release_end": 1, "ml_nb_starts": 5, "ml_nb_reused": 2, "ml_nb_rejected": 1,
      "ml_nb_release_memory": 0, "ml_gemma_starts": 5, "ml_gemma_load_ms": 303_804,
      "ml_gemma_release_context": 1, "ml_gemma_release_speed": 1, "ml_align_starts": 2,
      "ml_parakeet_release_pause": 1, "ml_qwen_release_error": 1, "ml_other_release_other": 4}


class Catalog(unittest.TestCase):
    def test_every_code_has_both_languages(self):
        keys = [f"perf_ml_{f}" for f in ("starts", "load_ms", "reused", "rejected", "released", "heading", "intro")]
        keys += [f"perf_ml_release_{r}" for r in jp.RELEASES]
        keys += [jp.ML_NAMES.get(m, f"perf_ml_model_{m}") for m in jp.ML_MODELS]
        keys += ["perf_events_dropped", "perf_load_serial_total", "perf_load_serial_parts", "perf_load_not_serial",
                 "perf_final_heading", "perf_final_intro", "perf_final_now", "perf_final_compare",
                 "perf_final_compare_time"]
        for key in keys:
            for lang in LANGUAGES:
                self.assertTrue(STRINGS[key][lang].strip(), (key, lang))
        for key in (*('perf_ml_' + field for field in jp.LOAD_FIELDS), 'perf_gemma_unverified',
                    'perf_comparison_measured', 'perf_missing_metrics'):
            for lang in LANGUAGES:
                self.assertTrue(STRINGS[key][lang].strip(), (key,lang))
        self.assertEqual(len(jp.ML_FIELDS), 24)
        for field in jp.ML_FIELDS:
            self.assertTrue(field in jp.LOAD_FIELDS or field[8:] in jp.RELEASES)

    def test_keys_are_valid_report_metrics(self):
        for model in jp.ML_MODELS:
            for field in jp.ML_FIELDS:
                key = f"ml_{model}_{field}"
                self.assertTrue(jp.CODE.fullmatch(key) and jp.ML.fullmatch(key), key)
        jp.validate(report(attempt(metrics={f"ml_{m}_{f}": 1 for m in jp.ML_MODELS for f in jp.ML_FIELDS})))
        for bad in (-1, 1.5, True, None, "2", 2 ** 63):
            for key in ("ml_nb_starts", "events_dropped", "load_serial"):
                with self.assertRaises(ValueError):
                    jp.validate(report(attempt(metrics={key: bad})))


class ModelLoads(unittest.TestCase):
    def test_swedish(self):
        html = render(ML)
        self.assertIn("Modellstarter och avlastningar", html)
        for line in ("Whisper Starter: 3 Laddningstid: 4:22 Släppt: modellbyte 2, avslut 1",
                     "NB-Whisper Starter: 5 Återanvänd: 2 Avvisad återanvändning: 1 Släppt: minne 0",
                     "Gemma Starter: 5 Laddningstid: 5:04 Släppt: kontextbyte 1, hastighet 1",
                     "Tidsättare Starter: 2", "Parakeet Släppt: paus 1", "Qwen Släppt: fel 1",
                     "Övriga modeller Släppt: annan orsak 4"):
            self.assertIn(line, html)

    def test_english_and_order(self):
        html = render(ML, "en")
        for line in ("Whisper Loads: 3 Load time: 4:22 Released: model switch 2, end of work 1",
                     "NB-Whisper Loads: 5 Reused: 2 Reuse rejected: 1 Released: memory 0",
                     "Gemma Loads: 5 Load time: 5:04 Released: context change 1, speed 1", "Aligner Loads: 2",
                     "Other models Released: other reason 4"):
            self.assertIn(line, html)
        order = [html.index(n) for n in ("Whisper Loads", "NB-Whisper", "Parakeet Released", "Qwen Released",
                                         "Aligner", "Gemma Loads", "Other models")]
        self.assertEqual(order, sorted(order))

    def test_only_measured_values_and_no_duplicates(self):
        html = render({"ml_nb_starts": 1})
        self.assertIn("NB-Whisper Starter: 1", html)
        for absent in ("Laddningstid", "Återanvänd", "Släppt", "Gemma", "Tidsättare", "Inga räknare"):
            self.assertNotIn(absent, html)
        self.assertEqual(html.count("Starter:"), 1)
        full = render(ML)
        self.assertNotIn("ml_", full)
        self.assertEqual(full.count("Starter: 5"), 2)  # NB and Gemma, never repeated in the generic list
        self.assertNotIn("Modellstarter och avlastningar", render({"calls": 1}))

    def test_unknown_codes_stay_raw(self):
        html = render({"ml_bert_starts": 1, "ml_nb_naps": 2})
        self.assertIn("ml_bert_starts: 1", html)
        self.assertIn("ml_nb_naps: 2", html)
        self.assertNotIn("Modellstarter och avlastningar", html)


class Coverage(unittest.TestCase):
    def test_lost_details_are_counted(self):
        sv, en = render({"events_dropped": 10}), render({"events_dropped": 10}, "en")
        self.assertIn("Ofullständig täckning: 10 detaljer gick förlorade", sv)
        self.assertIn("Incomplete coverage: 10 details were lost", en)
        self.assertNotIn("events_dropped", sv + en)
        for quiet in ({"events_dropped": 0}, {}):
            self.assertNotIn("Ofullständig täckning", render(quiet))

    def test_old_event_counter_is_kept_separate(self):
        html = render({"events_dropped": 3}, dropped=12)
        self.assertIn("12 äldre händelser", html)
        self.assertIn("3 detaljer gick förlorade", html)


class LoadTotal(unittest.TestCase):
    PARTS = {"svc_parakeet_load_ms": 102_712, "svc_qwen_load_ms": 59_963, "load_ms": 303_804,
             # Already inside the parts above; must never be added again.
             "llm_review_load_ms": 90_000, "ml_gemma_load_ms": 303_804, "ml_whisper_load_ms": 261_908,
             "nb_whisper_load_ms": 50_000}

    def test_serial_sum_matches_reference_formula(self):
        html = render({**self.PARTS, "load_serial": 1}, phases={"load": 261_908, "decode": 500_000},
                      elapsed_ms=1_772_982)

        self.assertIn("Samlad laddning: 12:08 (41 % av försökets tid)", html)
        self.assertIn("Delarna gick efter varandra och är summerade en gång", html)
        self.assertIn("Parakeet · modelladdning: 1:43", html)
        self.assertIn("Laddningstid för språkmodell: 5:04", html)
        self.assertNotIn("load_serial", html)
        self.assertNotIn("Laddningarna kan ha överlappat", html)
        en = render({**self.PARTS, "load_serial": 1}, "en", phases={"load": 261_908}, elapsed_ms=1_772_982)
        self.assertIn("Total loading: 12:08 (41 % of the attempt's time)", en)

    def test_not_summed_unless_marked_safe(self):
        for flag in ({}, {"load_serial": 0}, {"load_serial": 2}):
            html = render({**self.PARTS, **flag}, phases={"load": 261_908})
            self.assertNotIn("Samlad laddning", html)
            self.assertIn("Laddningarna kan ha överlappat och summeras inte. Andelen av försökets tid är okänd.", html)
            self.assertIn("Modellstart: 4:22", html)

    def test_partial_and_missing_parts(self):
        html = render({"svc_qwen_load_ms": 60_000, "load_serial": 1}, elapsed_ms=0)
        self.assertIn("Samlad laddning: 1:00 (okänt av försökets tid)", html)
        self.assertNotIn("Modellstart:", html)
        single = render({"load_ms": 60_000})
        self.assertNotIn("Laddningarna kan ha överlappat", single)
        self.assertNotIn("Samlad laddning", render({"load_serial": 1}))


class FinalWait(unittest.TestCase):
    METRICS = {"review_blocks": 4, "unique_rows": 31, "review_rows": 40, "repairs": 2, "comparisons": 3,
               "written_cues": 20}
    PHASES = {"translate": 100_000, "review": 192_000, "repair": 40_000, "export": 5_000}

    def test_parts_with_elapsed_time_and_counts(self):
        html = render(self.METRICS, phases=self.PHASES)
        self.assertIn("Väntan kring 97 %", html)
        self.assertIn("Granskning 3:12 · Granskningsblock 4 · Unika granskade rader 31 · "
                      "Granskade radförekomster 40", html)
        self.assertIn("Rättning 0:40 · Rättningssteg 2", html)
        self.assertIn("Jämförelse (egen tid mäts inte, ingår i rättning) · Jämförelser av förslag 3", html)
        self.assertIn("Export 0:05 · SRT · Visningsrutor 20", html)
        self.assertNotIn("Pågår nu", html)
        en = render(self.METRICS, "en", phases=self.PHASES)
        self.assertIn("Waiting around 97 %", en)
        self.assertIn("Review 3:12 · Review blocks 4", en)
        self.assertIn("Comparison (no separate time, included in repair) · Proposal comparisons 3", en)
        self.assertIn("No finish time is estimated", en)

    def test_running_and_only_measured(self):
        html = render({"review_blocks": 1}, phases={"review": 7_000}, outcome="running", phase="review")
        self.assertIn("Pågår nu: Granskning", html)
        self.assertIn("Granskning 0:07 · Granskningsblock 1", html)
        for absent in ("Rättning 0", "Jämförelse (", "Export 0"):
            self.assertNotIn(absent, html)
        self.assertNotIn("Väntan kring 97 %", render({"calls": 1}, phases={"asr": 1_000}))

    def test_no_estimate_words(self):
        html = render(self.METRICS, phases=self.PHASES)
        for word in ("beräknad tid kvar", "klart om", "ETA", "återstår"):
            self.assertNotIn(word, html)


@mock.patch.dict(os.environ, ON)
class LiveLine(unittest.TestCase):
    def live(self, a, status="verifying", lang="sv", now=NOW):
        with mock.patch.object(jp, "load", return_value=report(a)):
            return jp.live(None, {"id": 167, "status": status}, "inst-1", lang, now)

    def test_final_parts_in_queue(self):
        a = attempt(outcome="running", phase="repair", elapsed_ms=1_500_000, phases=FinalWait.PHASES,
                    metrics={"review_blocks": 4, "repairs": 2, "comparisons": 3, "windows": 27})
        sv = self.live(a)
        self.assertEqual(sv, "Rättning · 25:00 · Fönster 27 · Granskning 3:12, Granskningsblock 4 · "
                             "Rättning 0:40, Rättningssteg 2 · Jämförelse (egen tid mäts inte, ingår i rättning), "
                             "Jämförelser av förslag 3 · Export 0:05")
        en = self.live(a, lang="en")
        self.assertIn("Review 3:12, Review blocks 4", en)

    def test_stale_finished_or_inactive(self):
        a = attempt(outcome="running", phase="review", phases={"review": 1_000})
        self.assertTrue(self.live(a))
        self.assertEqual(self.live(a, now=datetime(2026, 12, 18, 12, 5, tzinfo=timezone.utc)), "")
        self.assertEqual(self.live(attempt(phases={"review": 1_000})), "")
        self.assertEqual(self.live(a, status="completed"), "")


class Compatibility(unittest.TestCase):
    def test_format_1_and_older_format_2(self):
        old = report(attempt(metrics={"loads": 3, "load_ms": 61_000}, phases={"asr": 1_000}), schema=1)
        jp.validate(old)
        html = text(jp.render(old, {"id": 167, "status": "completed"}, "sv", NOW))
        self.assertIn("Summerad laddningstid för språkmodell: 1:01", html)
        for absent in ("Modellstarter och avlastningar", "Väntan kring 97 %", "Samlad laddning", "Ofullständig"):
            self.assertNotIn(absent, html)

    def test_previous_attempt_and_markup(self):
        first = attempt(outcome="interrupted", metrics={"ml_nb_starts": 2, "events_dropped": 1},
                        phases={"review": 1_000})
        second = attempt(number=2, started_at="2026-12-18T11:50:00+00:00", metrics={"ml_nb_starts": 1})
        value = report(first, second)
        before = copy.deepcopy(value)
        html = jp.render(value, {"id": 167, "status": "completed"}, "sv", NOW)
        self.assertEqual(value, before)
        details = html[html.index("<details>"):]
        self.assertIn("Starter: 2", details)
        self.assertIn("1 detaljer gick förlorade", details)
        self.assertNotIn("Starter: 2", html[:html.index("<details>")])
        for tag in ("<form", "<button", "<input", "<script", "<table", "<img", "src="):
            self.assertNotIn(tag, html)
        self.assertNotIn("{", text(html))

    def test_escaped(self):
        evil = "<script>x</script>"
        html = jp.render(report(attempt(metrics=ML)), {"id": 167, "status": evil}, evil, NOW)
        self.assertNotIn("<script>", html)


if __name__ == "__main__":
    unittest.main()
