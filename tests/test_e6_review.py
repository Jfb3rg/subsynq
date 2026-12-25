import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import doubtful_report as reports
import worker
from speech_timing import written_evidence
from subtitle_layout import format_srt, parse_srt


def samples():
    return [dict(id=10 + i, start=i * 6., end=i * 6. + 2, source='Come here.', sv='Kom hit.', en='Come here.')
            for i in range(5)]


class Review(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.media = self.root / 'clip.mkv'
        self.media.touch()
        self.job = {'id': 42}
        database = self.root / 'test.db'
        db = sqlite3.connect(database)
        db.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)')
        db.close()
        for mock in (patch.multiple(worker, QUALITY_REPORTS=self.root, DATABASE=database, STANDARD_PIPELINE=True,
                                    DOUBTFUL_REPORTS=self.root / 'doubtful-lines'),
                     patch.object(worker, 'isolated_outputs', return_value=False), patch.object(worker, 'update_job'),
                     patch.object(worker, 'call_ollama', side_effect=AssertionError('unexpected model call'))):
            mock.start()
            self.addCleanup(mock.stop)

    def test_once_shape_warning_still_reviews_every_row_before_export(self):
        rows = samples()
        for row in rows[:2]:
            row['sv'] = 'Jag såg dig och'
        verdict = dict(flags=[], comparisons=[dict(id=r['id'], source_meaning='Come here.',
            target_meaning='Come here.', meaning_preserved=True, scope_preserved=True) for r in rows])
        with patch.object(worker,'FOCUSED_REVIEW',True), patch.object(worker,'call_ollama',
                return_value=dict(response=json.dumps(verdict),done_reason='stop')) as ask:
            worker.review_light(self.job, rows, 'once')
        counts = self.job['review_counts']['sv']
        self.assertEqual((counts['state'], counts['reviewed'], counts['planned']), ('complete', 5, 5))
        self.assertEqual(counts['shape_warnings'],2)
        ask.assert_called_once()
        self.assertEqual(len(parse_srt(worker.write_srt(self.job, self.media, rows).read_text())), 5)

    def test_partial_overlapping_blocks_and_disabled_target_in_both_views(self):
        def partial(rows, audit, **kwargs):
            audit.extend([dict(reviewed_rows=rows[:2]), dict(reviewed_rows=rows[1:3]),
                          dict(ids=[13, 14], status='reviewer_error')])
            raise worker.TranslationReviewResponseError('Ofullständigt <svar>', [13, 14])
        with patch.object(worker, 'assess_translation_quality', side_effect=partial) as assess:
            worker.review_light(self.job, samples(), 'once')
            worker.review_light(self.job, samples(), 'off', target_key='en', target_language='English')
            assess.assert_called_once()
        worker.save_doubtful_report(self.job, self.media, [])
        data = reports.load_report(self.root, 42)
        self.assertEqual(data['review_counts']['sv']['state'], 'partial')
        self.assertEqual(data['review_counts']['en']['state'], 'off')
        for html in (reports.render_report_content(data), reports.queue_review(self.root, 42, 'sv')):
            self.assertIn('SV · Granskning · Delvis utförd · 3 av 5', html)
            self.assertIn('EN · Granskning · Avstängd · 0 av 5', html)
            self.assertIn('&lt;svar&gt;', html)
        self.assertIn('Partial · 3 of 5', reports.render_report_content(data, 'en'))

    def test_one_repair_does_not_clear_another_defect(self):
        rows = samples()
        rows[0]['sv'] = 'Hej, Иван.'
        def review(items, audit, **kwargs):
            audit.append(dict(reviewed_rows=items, flags=[dict(id=10, category='meaning', target_quote='Hej', reason='Ordval')]))
        fixed = [dict(rows[0], sv='Hejsan, Иван.'), *rows[1:]]
        with patch.object(worker, 'assess_translation_quality', side_effect=review) as check, \
                patch.object(worker, 'checked_translation_repair', return_value=fixed) as repair:
            worker.review_light(self.job, rows, 'once')
            check.assert_called_once()
            repair.assert_called_once()
        counts = self.job['review_counts']['sv']
        self.assertEqual((counts['state'], counts['changed']), ('complete', 1))
        # Replacing a greeting with another greeting never restored "Come here".
        # The single-row summary shows the first issue. Both distinct issues
        # must still be traceable in the full per-language report.
        findings = self.job['review_findings']['sv']
        self.assertEqual(self.job['doubtful_rows'][0]['reason'], 'Ordval')
        self.assertEqual(len({f['finding_id'] for f in findings}), 2)
        self.assertTrue(any('Иван' in f['reason'] for f in findings))
        self.assertEqual(counts['remaining'], 2)
        self.assertEqual(json.loads((self.root / 'job-42.json').read_text())['review_counts'], counts)

    def test_proven_repair_leaves_the_independent_finding(self):
        rows = samples()
        rows[0]['sv'] = 'Hej, Иван.'
        def review(items, audit, **kwargs):
            issue = dict(id=10, category='meaning', target_quote='Hej', source_quote='Come here',
                         required_fact='Kom hit', reason='Ordval')
            audit.append(dict(reviewed_rows=items, flags=[issue]))
        fixed = [dict(rows[0], sv='Kom hit, Иван.'), *rows[1:]]
        with patch.object(worker, 'assess_translation_quality', side_effect=review), \
                patch.object(worker, 'checked_translation_repair', return_value=fixed):
            worker.review_light(self.job, rows, 'once')
        self.assertEqual(self.job['review_counts']['sv']['remaining'], 1)
        self.assertIn('Иван', self.job['doubtful_rows'][0]['reason'])

    def test_both_targets_strip_annotations_preserve_directions_and_measure_the_written_file(self):
        for target in ('sv', 'en'):
            with self.subTest(target=target):
                row = dict(id=19, source='Go!', start=.0004, end=.5006)
                row[target] = 'Go! [laughs] (unclear source audio)'
                worker.review_light(self.job, [row], 'off', target_key=target)
                text = worker.write_srt(self.job, self.media, [row], target_key=target).read_text()
                self.assertEqual(parse_srt(text), [(0., .501, 'Go! [laughs]')])
                self.assertEqual(self.job['reading_shortages'][target][0]['missing_ms'], 699)
        worker.save_doubtful_report(self.job, self.media, [])
        html = reports.render_report_content(reports.load_report(self.root, 42))
        for lang in ('SV', 'EN'):
            self.assertIn(f'{lang} · SRT 1 · 699 ms', html)

    def test_split_target_and_moved_word_keep_source_id_and_cue_numbers(self):
        trace = dict(pair=[17, 18], before=[dict(text='Go very quickly.'), dict(text='Stop!')])
        rows = [dict(id=17, en='Go', redivided=trace), dict(id=18, en='very quickly. Stop!', redivided=trace)]
        flags = [dict(id=17, target_quote='very quickly'), dict(id=18, target_quote='Stop')]
        text = format_srt([(0, 1, 'Go'), (1, 2, 'very'), (2, 4, 'quickly. Stop!')])
        written_evidence(text, rows, 'en', flags)
        self.assertEqual([f['cues'] for f in flags], [[2, 3], [3]])

    def test_distinct_speakers_and_language_survive_without_reading_context(self):
        for key in ('speaker', 'translation_source_language'):
            rows = [dict(id=11, start=0, end=1, sv='Jag vill', **{key: 'A'}),
                    dict(id=12, start=1.1, end=2, sv='gå hem.', **{key: 'B'})]
            path = worker.write_srt(self.job, self.root / (key + '.mkv'), rows)
            self.assertEqual(len(parse_srt(path.read_text())), 2)

    def test_distinct_numeric_speakers_and_numbered_labels_block_continuation(self):
        from speech_timing import boundary_between
        from specialist_translation import fragment_of
        for key, a, b in [('speaker_id', 0, 1), ('speaker', 0, 1), ('speaker', 'SPEAKER_00', 'SPEAKER_01')]:
            rows = [dict(id=10, source='I want', start=0, end=1, **{key: a}),
                    dict(id=11, source='to go.', start=1.1, end=2, **{key: b})]
            self.assertEqual(boundary_between(*rows), 'speaker_change')
            self.assertIsNone(fragment_of(rows[0], rows, {10: 0, 11: 1}, {10: 'en', 11: 'en'}, 'en'))

    def test_persistently_invalid_review_is_not_a_verdict(self):
        with patch.object(worker, 'call_ollama', return_value={'response': 'not json'}):
            worker.review_light(self.job, samples(), 'once')
        payload = json.loads((self.root / 'job-42.json').read_text())
        self.assertEqual(payload['status'], 'usable')
        self.assertEqual(payload['review_counts']['state'], 'not_reviewed')
        self.assertIn('inget giltigt svar', payload['review_error'])
        self.assertNotIn('repair_attempts', payload)
