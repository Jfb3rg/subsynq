import hashlib
import unittest

import reviewed_layout
from residual_speech import record_export
from speech_timing import checked_layout, export_check
from subtitle_layout import format_srt
from test_578_boundaries import translated
from test_577_view import page
from test_577_trials import LIVE
import test_574_pairs as pairs


def render(rows, key='sv'):
    owners = []
    cues, limits = checked_layout(rows, key, 30, ownership=owners, rescue=True)
    text = format_srt(cues)
    check = export_check(text, rows, key, owners, 30, cues=cues, limits=limits)
    return text, owners, cues, limits, check


class Report(unittest.TestCase):
    def test_partial_and_legacy(self):
        self.assertNotIn('Tal och undertext', page({}))
        metrics = dict(risk_schema=1, risk_found=3, risk_open=2, risk_sv_exported=1, metrics_dropped=1)
        self.assertIn('3 möjliga luckor', page(metrics))
        self.assertIn('ofullständig', page(metrics))
        self.assertNotIn('risk_', page(metrics))
        self.assertIn('1 recovered', page(metrics, 'en'))
        self.assertNotIn('3 possible', page(dict(metrics, risk_schema=2), 'en'))

    def test_display_same_id_and_guard(self):
        row, routing = translated('Kom hit nu. Vi åker i gryningen.')
        job = dict(
            language_reader_plan=dict(regions=[]),
            language_routing=routing,
            reading_context=dict(duration=30, spans=routing['speech']),
        )
        baseline = render([row])

        def result():
            return reviewed_layout.layout(job, [row], 'sv', 30, False, baseline)

        self.assertIs(result(), baseline)
        receipt = dict(reviews=[dict(reviewed_rows=[dict(row)])])
        reviewed_layout.remember(job, receipt, [row], 'sv')
        text, owners, *_ = result()
        self.assertEqual(owners, [(5,), (5,)])
        self.assertEqual(text.count('Kom hit nu.'), 1)
        self.assertEqual(text.count('Vi åker i gryningen.'), 1)
        self.assertNotIn('display_part_578', row)
        receipt.update(open_findings=[dict(id=5)])
        reviewed_layout.remember(job, receipt, [row], 'sv')
        self.assertIs(result(), baseline)

    def test_per_target_all_rows_or_none(self):
        row, routing = translated('Kom hit nu. Vi åker i gryningen.')
        row.update(risk_gap_578=1, en='Come here now. We leave at dawn.')
        entry = dict(
            id=5,
            window_id=1,
            start=row['asr_words'][0]['start'],
            end=row['asr_words'][-1]['end'],
            source_version=hashlib.sha256(row['source'].encode()).hexdigest(),
        )
        report = dict(statuses=dict(inserted=1), insertions=[entry])
        job = dict(language_reader_plan=dict(residual_speech=report))
        for key in ('sv', 'en'):
            text, owners, *_ = render([row], key)
            self.assertEqual(
                ' '.join(t.strip() for t in text.splitlines() if t and '-->' not in t and not t.isdigit()),
                row[key],
            )
            record_export(job, key, [row], owners, True)
            self.assertEqual(report['targets'][key]['exported'], 1)
        for changed, owners, matched in [
            (row, [], True),
            (row, [(5,)], False),
            (dict(row, source='Changed'), [(5,)], True),
        ]:
            record_export(job, 'en', [changed], owners, matched)
            self.assertEqual(report['targets']['en']['missing'], 1)
            self.assertEqual(report['targets']['sv']['exported'], 1)
        report['insertions'].append(dict(entry, id=6))
        record_export(job, 'sv', [row], [(5,)], True)
        self.assertEqual(report['targets']['sv']['missing'], 1)

    def test_version_comparison_uses_identical_active_settings(self):
        case = pairs.Comparison()
        case.setUp()
        self.addCleanup(case.doCleanups)
        series = case.make('baseline', '577/578')
        self.assertEqual(series.check('baseline')['reasons'], ['diagnostic'])
        for i in range(3):
            for side in ('A', 'B'):
                series.edit(i, side, 'trial.json', lambda d: d.update(settings=LIVE))
        self.assertEqual(series.check('active')['reasons'], ['diagnostic'])
        series.edit(0, 'A', 'trial.json', lambda d: d.update(settings={}))
        with self.assertRaisesRegex(ValueError, 'settings'):
            series.check('active')

    def test_bad_optional_evidence_leaves_the_checked_layout(self):
        from unittest.mock import patch

        row, routing = translated('Kom hit nu. Vi åker i gryningen.')
        job = dict(
            language_reader_plan=dict(regions=[]),
            language_routing=routing,
            reading_context=dict(duration=30, spans=routing['speech']),
        )
        baseline = render([row])
        reviewed_layout.remember(job, dict(reviews=[dict(reviewed_rows=[dict(row)])]), [row], 'sv')
        for error in (KeyError(), IndexError()):
            with patch.object(reviewed_layout, 'split_display', side_effect=error):
                self.assertIs(reviewed_layout.layout(job, [row], 'sv', 30, False, baseline), baseline)
