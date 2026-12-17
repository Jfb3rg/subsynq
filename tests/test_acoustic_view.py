import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import acoustic_view
from i18n import LANGUAGES, STRINGS, t


def finding(**overrides):
    base = dict(id=8, srt=9, side='left', start=61.25, end=63.5, status='possible',
                reason='both families agree across extensions', alternatives=['well'],
                signal='', context='', risk=False)
    return {**base, **overrides}


def report(**overrides):
    base = dict(job_id=7116, created_at='2026-12-13T10:15:00+00:00', wav_verified=True, track=0,
                models=['whisper-large-v2', 'qwen3-asr-1.7b'],
                counts={'clear': 18, 'variant_no_extra': 1, 'untestable': 1, 'short': 2},
                findings=[finding(id=2, srt=3, side='right', status='variant_no_extra', alternatives=[],
                                  reason='variant words without extra')])
    return {**base, **overrides}


def text(html):
    return re.sub(r'<[^>]+>', ' ', html)


class AcousticViewTests(unittest.TestCase):
    def test_new_keys_exist_in_both_languages(self):
        self.assertEqual(t('acoustic_link', 'sv'), 'Akustisk granskning')
        self.assertEqual(t('acoustic_link', 'en'), 'Acoustic review')
        for key, entry in STRINGS.items():
            if key.startswith('acoustic_'):
                for lang in LANGUAGES:
                    self.assertTrue(entry.get(lang, '').strip(), f'{key} lacks {lang}')

    def test_missing_report_differs_from_unavailable(self):
        missing = acoustic_view.render(None)
        stale = acoustic_view.unavailable()
        self.assertIn(t('acoustic_missing', 'sv'), missing)
        self.assertIn(t('acoustic_unavailable', 'sv'), stale)
        self.assertNotIn(t('acoustic_unavailable', 'sv'), missing)
        self.assertNotIn(t('acoustic_missing', 'sv'), stale)
        self.assertIn(t('acoustic_unavailable', 'en'), acoustic_view.unavailable('en'))
        self.assertIn(t('acoustic_missing', 'en'), acoustic_view.render(None, 'en'))
        self.assertNotIn('doubtful-row', stale)

    def test_header_and_coverage_use_every_edge_as_denominator(self):
        html = acoustic_view.render(report())
        self.assertIn('Jobb 7116', html)
        self.assertIn('2026-12-13 10:15', html)
        self.assertIn('whisper-large-v2, qwen3-asr-1.7b', html)
        self.assertIn(t('acoustic_wav_verified', 'sv'), html)
        self.assertIn('19 av 22 kanter gick att bedöma.', html)
        self.assertIn('Inget påvisat tillägg: 18 av 22', html)
        self.assertIn('För kort replik: 2 av 22', html)
        self.assertIn('Ej bedömbar: 1 av 22', html)

    def test_unverified_wav_is_stated(self):
        html = acoustic_view.render(report(wav_verified=False), 'en')
        self.assertIn(t('acoustic_wav_unverified', 'en'), html)
        self.assertNotIn(t('acoustic_wav_verified', 'en'), html)

    def test_english_page(self):
        html = acoustic_view.render(report(findings=[finding()]), 'en')
        self.assertIn('Possible missing words', html)
        self.assertIn('Line 9 (id 8)', html)
        self.assertIn('Start', html)
        self.assertIn('19 of 22 edges could be assessed.', html)
        self.assertNotIn('Möjligt bortfall', html)

    def test_all_dynamic_text_is_escaped(self):
        evil = '<script>alert(1)</script>'
        html = acoustic_view.render(report(
            created_at=evil, track=evil, job_id=evil, models=[evil],
            counts={evil: 1, 'clear': 1},
            findings=[finding(status=evil, reason=evil, alternatives=[evil, '"&'], signal=evil,
                              context=evil, side=evil, srt=evil, id=evil, risk=True)]))
        self.assertNotIn('<script>', html)
        self.assertIn('&lt;script&gt;', html)
        self.assertIn('&quot;&amp;', html)
        self.assertNotIn('<script>', acoustic_view.render(report(), '<script>'))

    def test_sections_in_planned_order(self):
        html = acoustic_view.render(report(findings=[
            finding(id=1, srt=2, status='variant_disagreement'),
            finding(id=3, srt=4, status='neighbour'),
            finding(id=5, srt=6, status='variant_candidate'),
            finding(id=7, srt=8, status='possible'),
        ]))
        positions = [html.index(t(key, 'sv')) for key in (
            'acoustic_possible_heading', 'acoustic_weak_heading', 'acoustic_words_heading', 'acoustic_other_heading')]
        self.assertEqual(positions, sorted(positions))
        self.assertIn(t('acoustic_srt_note', 'sv'), html)

    def test_review_risk_is_weak_candidate(self):
        html = acoustic_view.render(report(findings=[finding(status='review', risk=True)]))
        self.assertIn(t('acoustic_weak_heading', 'sv'), html)
        self.assertNotIn(t('acoustic_possible_heading', 'sv') + '</h2>', html)
        self.assertIn(t('acoustic_risk', 'sv'), html)

    def test_a_finding_is_shown_once(self):
        html = acoustic_view.render(report(findings=[finding(), finding(), finding(side='right')]))
        self.assertEqual(html.count('acoustic-finding'), 2)

    def test_hidden_statuses_are_not_findings(self):
        hidden = [finding(id=n, srt=n + 1, status=status) for n, status in
                  enumerate(('clear', 'short', 'limited', 'overlap', 'untestable'))]
        html = acoustic_view.render(report(findings=hidden))
        self.assertNotIn('acoustic-finding', html)
        self.assertIn(t('acoustic_no_findings', 'sv'), html)
        shown = acoustic_view.render(report(findings=[finding(status='untestable', context='length')]))
        self.assertIn(t('acoustic_context_length', 'sv'), shown)
        self.assertIn(t('acoustic_words_heading', 'sv'), shown)

    def test_zero_findings_is_never_approval(self):
        html = acoustic_view.render(report(findings=[]), 'en')
        self.assertIn('This does not mean that the subtitle is complete.', html)
        self.assertNotIn('acoustic-finding', html)

    def test_signals_and_unknown_codes(self):
        html = acoustic_view.render(report(findings=[
            finding(id=1, status='uncertain', signal='middle_variant_stable'),
            finding(id=2, status='uncertain', signal='extension_spelling'),
            finding(id=3, status='variant_uncertain', signal='veto'),
            finding(id=4, status='variant_new_kind', signal='new_signal'),
        ]))
        for key in ('acoustic_signal_middle_variant_stable', 'acoustic_signal_extension_spelling',
                    'acoustic_signal_veto', 'acoustic_status_variant_uncertain'):
            self.assertIn(t(key, 'sv'), html)
        self.assertIn('variant_new_kind', html)
        self.assertIn('new_signal', html)
        self.assertNotIn('acoustic_status_variant_new_kind', html)

    def test_times_alternatives_and_reason(self):
        html = acoustic_view.render(report(findings=[finding(start=3725.5, end=3727.25, alternatives=['well', 'we'])]))
        self.assertIn('1:02:05.500', html)
        self.assertIn('1:02:07.250', html)
        self.assertIn('well · we', html)
        self.assertIn(t('acoustic_why_possible', 'sv'), html)

    def test_empty_counts(self):
        html = acoustic_view.render(report(counts={}, findings=[]))
        self.assertIn(t('acoustic_coverage_none', 'sv'), html)

    def test_read_only_markup(self):
        html = acoustic_view.render(report(findings=[finding()])) + acoustic_view.unavailable()
        for tag in ('<form', '<button', '<input', '<script', '<table'):
            self.assertNotIn(tag, html)
        self.assertIn("href='/queue'", html)
        visible = text(html)
        self.assertNotIn('{', visible)


if __name__ == '__main__':
    unittest.main()
