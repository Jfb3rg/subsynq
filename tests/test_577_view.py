import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import job_performance as jp
from i18n import LANGUAGES, STRINGS
from test_job_performance_view import NOW, attempt, report, text

GiB = 1024 ** 3
TRIALS = dict(trial_schema=1, trial_defer=1, trial_unread=2, trial_service=1, trial_prefix=1,
              trial_review=1, trial_short=1, trial_gap=1)
MEMORY = dict(trial_samples=40, trial_anon_bytes=3 * GiB, trial_file_bytes=GiB,
              trial_headroom_bytes=2 * GiB, trial_low_memory=0, trial_gap_ms=850)


def page(metrics, lang="sv", **extra):
    r = report(attempts=[attempt(metrics=metrics, **extra)])
    jp.validate(r)
    return text(jp.render(r, lang=lang, now=NOW))


def trial_line(html, label):
    return re.search(re.escape(label) + r": [^\n]*?(?=\s{2,}|$)", html).group(0)


class TrialView(unittest.TestCase):
    def test_older_report_has_no_trial_section(self):
        for lang in LANGUAGES:
            html = page({"loads": 1}, lang)
            self.assertNotIn(STRINGS["perf_trial_heading"][lang], html)

    def test_all_seven_used_with_counters(self):
        metrics = {**TRIALS, **MEMORY, "deferred_primary": 2, "unread_reuse_verified": 3,
                   "pair_align_reused": 4, "pair_identify_reused": 5, "trial_instructions": 6,
                   "trial_brief": 7, "trial_brief_saved_chars": 900, "trial_short_requested": 8,
                   "trial_short_changed": 1, "gap_index_hits": 9}
        html = page(metrics)
        self.assertIn("Försök i SubSynq", html)
        for expected in ("uppskjutna primärläsningar 2", "verifierade återanvändningar 3",
                         "återanvänd tidsättning 4", "återanvänd identifiering 5", "anrop med instruktioner 6",
                         "granskningsanrop med kort instruktion 7", "begärda 8", "ändrade 1", "indexträffar 9",
                         "900 tecken färre", "återanvändning + skuggkontroll (2)", "kortform (1)",
                         "Högsta anonyma minne: 3.00 GiB", "Högsta filcache: 1.00 GiB",
                         "Minsta marginal till gränsen: 2.00 GiB", "Marginalen räckte",
                         "Längsta mätuppehåll: 850 ms", "Mätprov: 40"):
            self.assertIn(expected, html)
        self.assertNotIn("på, ingen registrerad användning", html)
        self.assertIn("ingen tidsbesparing påstås", html)

    def test_enabled_without_hits_and_off(self):
        metrics = {**TRIALS, **MEMORY, "trial_defer": 0, "pair_align_reused": 0}
        html = page(metrics)
        self.assertIn("Uppskjuten start: av", html)
        self.assertEqual(html.count("på, ingen registrerad användning"), 6)

    def test_alternative_transfer_counter_and_service_mode(self):
        metrics = {**TRIALS, **MEMORY, "trial_defer": 2, "primary_transferred": 4, "trial_service": 2,
                   "pair_identify_reused": 7}
        html = page(metrics, "en")
        self.assertIn("handoff (2) · transferred primary readings 4", html)
        # Alignment-only mode ignores identification counters.
        self.assertIn("Service reuse: alignment (2) · on, no recorded use", html)

    def test_incomplete_and_unknown(self):
        metrics = {**TRIALS, "metrics_dropped": 3, "gap_index_hits": 2}
        del metrics["trial_prefix"]
        metrics["trial_unread"] = 9
        html = page(metrics)
        self.assertIn("Instruktionsprefix: okänt (värde saknas)", html)
        self.assertIn("Återanvändning vid oläst tal: okänt (kod 9)", html)
        self.assertIn("användning okänd (ofullständigt underlag)", html)
        self.assertNotIn("indexträffar", html)
        self.assertIn("Minnesmätning okänd (inga prov)", html)

    def test_low_memory_and_long_gap(self):
        html = page({**TRIALS, **MEMORY, "trial_low_memory": 1, "trial_gap_ms": 75_000})
        self.assertIn("Marginalen var för liten", html)
        self.assertIn("Längsta mätuppehåll: 1:15", html)

    def test_unknown_schema_not_interpreted(self):
        html = page({**TRIALS, "trial_schema": 2})
        self.assertIn("Okänt format på försöksdata", html)
        self.assertNotIn("Uppskjuten start:", html)

    def test_trial_keys_not_repeated_in_generic_list(self):
        r = report(attempts=[attempt(metrics={**TRIALS, **MEMORY, "trial_brief": 2, "loads": 1})])
        jp.validate(r)
        html = jp.render(r, lang="sv", now=NOW)
        models = html[html.index(STRINGS["perf_models_heading"]["sv"]):]
        self.assertNotIn("trial_", models)
        self.assertNotIn("trial_", html)

    def test_per_attempt_and_running_note(self):
        first = attempt(metrics={**TRIALS, **MEMORY}, outcome="failed")
        second = attempt(number=2, started_at="2026-12-13T12:00:00+00:00", updated_at="2026-12-13T12:00:20+00:00",
                         outcome="running", metrics={**TRIALS, "trial_gap": 0})
        r = report(attempts=[first, second])
        jp.validate(r)
        html = text(jp.render(r, lang="sv", now=NOW))
        section = html[html.index("Försök i SubSynq"):]
        self.assertIn("Försök 1", section)
        self.assertIn("Försök 2", section)
        self.assertIn("räknare hittills", section)
        self.assertIn("Luckindex: av", section)

    def test_values_escaped_and_translations_complete(self):
        for key, entry in STRINGS.items():
            if key.startswith("perf_trial"):
                self.assertTrue(all(entry.get(lang) for lang in LANGUAGES), key)
        html = jp.render(report(attempts=[attempt(metrics={**TRIALS})]), lang="en", now=NOW)
        self.assertIn("SubSynq trials", html)
        self.assertNotIn("<script", html)


if __name__ == "__main__":
    unittest.main()
