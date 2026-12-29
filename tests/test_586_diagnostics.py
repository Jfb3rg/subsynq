"""Synthetic translations, no engines or media. Keep report details separate from retry policy."""
import io
import json
import unittest
import urllib.error

import job_performance
import test_585_session as fixture
import translation_settings as settings
from subtitle_layout import format_srt


ORIGINAL_WAIT = fixture.tr.wait_ready


class Diagnostics(unittest.TestCase):
    def setUp(self):
        self.case = fixture.DraftTests()
        self.addCleanup(self.case.doCleanups)
        self.case.setUp()

    def metric(self, key):
        return self.case.metrics['draft_sv_' + key]

    def test_health_histories_differ_even_with_identical_first_and_last(self):
        c = self.case
        for seq in [('timeout',), ('unreachable', 'timeout')]:
            c.metrics.clear()
            c.sender.side_effect = ConnectionRefusedError()
            def probes(url, deadline, check, *, on_probe):
                for code in seq:
                    on_probe(code, None)
                return False
            c.ready.side_effect = probes
            with self.assertRaises(RuntimeError):
                c.translate(fixture.rows(1))
            self.assertEqual(self.metric('first_stage'), settings.STAGES.index('generation'))
            self.assertEqual(self.metric('last_stage'), settings.STAGES.index('probe'))
            self.assertEqual(self.metric('probes'), len(seq))
            self.assertEqual(self.metric('decision'), settings.DECISIONS.index('stopped'))
            self.assertGreaterEqual(self.metric('last_ms'), self.metric('first_ms'))
            for lang, word in [('sv','Hälsokontroll'), ('en','Health check')]:
                self.assertIn(word, job_performance._drafts(c.metrics, lang))

    def test_status_belongs_only_to_that_fault_and_recovery_is_visible(self):
        c = self.case
        c.sender.side_effect = [
            urllib.error.HTTPError(c.url,500,'secret',{},io.BytesIO(b'{"error":"runner process has terminated"}')),
            c.answer(None)]
        def probes(url, deadline, check, *, on_probe):
            on_probe('http', 503)
            on_probe('timeout', None)
            on_probe(None, None)
            return True
        c.ready.side_effect = probes
        c.translate(fixture.rows(1))
        self.assertEqual(self.metric('first_status'), 500)
        self.assertEqual(self.metric('status'), 0)
        self.assertEqual(self.metric('probes'), 3)
        self.assertEqual(self.metric('decision'), settings.DECISIONS.index('resumed'))
        page = job_performance._drafts(c.metrics,'sv')
        self.assertIn('500', page)
        self.assertNotIn('503', page)
        self.assertNotIn('secret', page)

    def test_real_probe_has_its_own_http_status(self):
        c = self.case
        # The function was replaced by the fixture when it was set up.
        c.ready.side_effect = ORIGINAL_WAIT
        c.sender.side_effect = [ConnectionRefusedError(),
            urllib.error.HTTPError(c.url,403,'private',{},io.BytesIO(b''))]
        with self.assertRaises(RuntimeError):
            c.translate(fixture.rows(1))
        self.assertEqual(self.metric('first_status'),0)
        self.assertEqual(self.metric('status'),403)
        self.assertEqual(self.metric('probes'),1)
        self.assertEqual(self.metric('first_try'),1)
        self.assertEqual(self.metric('last_stage'),settings.STAGES.index('probe'))
        self.assertEqual(self.metric('attempts'),1)

    def test_failure_detail_is_diagnostic_only(self):
        c = self.case
        for detail, category in [('out of memory','memory_reported'), ('signal: killed','killed'),
                                 ('unexpected EOF','broken'), ('unknown error','http')]:
            c.metrics.clear()
            c.sender.reset_mock()
            c.sender.side_effect = urllib.error.HTTPError(c.url,500,'secret',{},
                io.BytesIO(json.dumps(dict(error=detail+' private/path')).encode()))
            with self.assertRaisesRegex(RuntimeError,'Tjänstefel'):
                c.translate(fixture.rows(1))
            self.assertEqual(self.metric('last'), settings.FAULTS.index(category))
            self.assertEqual(c.sender.call_count,1)
            self.assertNotIn('private',job_performance._drafts(c.metrics,'en'))

    def test_preload_and_placement_are_not_generation(self):
        c = self.case
        c.local.device = 'cloud-vast'
        fixture.w.TRANSLATE_URL = 'https://invalid/lease/ollama/api/generate'
        for stage, messages in [('preload',[TimeoutError()]),('placement',[io.BytesIO(b'{"ok":1}'),TimeoutError()])]:
            c.metrics.clear()
            c.sender.side_effect = messages
            with self.assertRaisesRegex(RuntimeError,'Tidsgräns'):
                c.translate(fixture.rows(1))
            self.assertEqual(self.metric('last_stage'),settings.STAGES.index(stage))
            self.assertNotIn('draft_sv_attempts', c.metrics)

    def test_complete_replay_matches_reference(self):
        c = self.case
        def render():
            translated = c.translate(fixture.rows(630))
            self.assertTrue(all(r['sv'] == 'Se på himlen.' for r in translated))
            return format_srt([(r['start'], r['end'], r['sv']) for r in translated])
        reference = render()
        self.assertEqual(c.sender.call_count,630)
        fixture.session.discard(fixture.w, c.job,'sv')
        c.claim(2)
        c.fail_at = 230
        with self.assertRaises(RuntimeError):
            render()
        c.claim(3)
        c.fail_at = None
        c.metrics.clear()
        self.assertEqual(reference, render())
        self.assertEqual((self.metric('hits'), self.metric('queries'), c.sender.call_count), (229,401,401))
        self.assertGreaterEqual(self.metric('base_ms'), self.metric('fresh_ms'))
        self.assertGreater(self.metric('verify_count'),0)
        self.assertIn('draft_sv_lookup_ms',c.metrics)
