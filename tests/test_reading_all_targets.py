import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
import worker
from speech_timing import _clause_split, checked_layout, pad_reading_time, redivide_with_reasons
from subtitle_layout import layout_cues, parse_srt

LONG = {'sv': 'Vi måste gå om en stund, eftersom det redan börjar bli sent och tåget går om bara fem minuter.',
        'en': 'We have to leave in a little while, because it is getting late and the train leaves in five minutes.',
        'de': 'Wir müssen gleich gehen, weil es schon spät wird und der Zug in nur fünf Minuten abfährt, leider.'}
SHORT = {'sv': ('Nu!', 'Ja!', 'Kom hit!'), 'en': ('Now!', 'Yes!', 'Come here!'), 'de': ('Los!', 'Ja!', 'Komm her!')}


def row(i, a, b, text, key, **extra):
    # Only the target's own key: the layout must never fall back to another language's text.
    return {'id': i, 'start': a, 'end': b, key: text, 'source_language': 'fr', 'speaker': 'A', **extra}


def display(rows, key):
    spans = [{'start': r['start'], 'end': r['end']} for r in rows]
    return pad_reading_time(rows, spans, 10., target_key=key, readable=True)[0]


def readable():
    return (patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker.word_check, 'READABLE', True))


class SameRulesForEveryTarget(unittest.TestCase):
    def test_readable_padding_is_the_same_for_every_target(self):
        for key in ('sv', 'en', 'de', 'ja'):
            with self.subTest(key=key):
                fixed, changes = pad_reading_time([row(1, 38.07, 38.49, 'OK.', key)], [{'start': 38., 'end': 38.5}], 100.,
                                                  target_key=key, readable=True)
                self.assertEqual((fixed[0]['start'], fixed[0]['end']), (38.07, 39.27))
                self.assertEqual(changes[0]['target_end'], 39.27)

    def test_long_cue_gets_readable_screens_in_every_target(self):
        for key, text in LONG.items():
            with self.subTest(key=key):
                rows = display([row(4, 1., 4.9, text, key), row(5, 4.9, 6.6, 'Ende.', key)], key)
                cues, _ = checked_layout(rows, key, 10.)
                self.assertEqual(len(cues), 3)
                self.assertEqual((cues[0][0], cues[1][1]), (1., 4.9), 'outer bounds never move')
                self.assertEqual(cues[0][1], cues[1][0])
                self.assertTrue(all(b - a >= 1.2 for a, b, _ in cues))
                self.assertTrue(all(len(line) <= 42 for _, _, s in cues for line in s.splitlines()))
                self.assertEqual(' '.join(t for _, _, t in cues).split(), (text + ' Ende.').split(), 'every word once, in order')

    def test_protections_hold_in_every_target(self):
        for key, text in LONG.items():
            for extra in ({'locked': True}, {'reading_time_limit': 'no_speech_evidence'}):
                with self.subTest(key=key, extra=extra):
                    r = dict(display([row(1, 0., 3.9, text, key), row(2, 3.9, 6., 'Ende.', key)], key)[0], **extra)
                    self.assertEqual(checked_layout([r], key, 10.)[0], layout_cues([(r['start'], r['end'], text)]),
                                     'a protected row keeps the plain layout')

    def test_short_lead_ins_only_join_with_explicit_metadata_in_every_target(self):
        for key, (a, b, c) in SHORT.items():
            with self.subTest(key=key):
                rows = display([row(3, 5., 5.14, a, key), row(4, 5.14, 5.16, b, key), row(5, 5.16, 6.76, c, key)], key)
                self.assertEqual(len(checked_layout(rows, key, 10.)[0]), 3, 'separate by default')
                self.assertEqual(len(checked_layout(rows, key, 10., join_short=True)[0]), 1)
                rows[-1]['speaker'] = 'B'
                self.assertEqual(len(checked_layout(rows, key, 10., join_short=True)[0]), 3, 'never across a speaker change')

    def test_clause_words_are_target_grammar_and_punctuation_is_universal(self):
        self.assertTrue(_clause_split(['Jag', 'kom', 'och', 'gick'], 2, 'sv'))
        self.assertTrue(_clause_split(['Jag', 'kom', 'och', 'gick'], 2, 'sv-SE'))
        self.assertFalse(_clause_split(['I', 'met', 'och', 'Anna'], 2, 'en'), 'never another language\'s grammar')
        for key in ('sv', 'en', 'de'):
            self.assertTrue(_clause_split(['I', 'came,', 'she', 'left'], 2, key))
            self.assertFalse(_clause_split(['I', 'came.', 'och', 'left'], 2, key))

    def test_redivide_keeps_every_row_without_word_times_in_every_target(self):
        for key in ('sv', 'en'):
            rows = [row(1, 0., .6, 'One two three four five six,', key), row(2, .6, 3., 'seven eight.', key)]
            out, notes = redivide_with_reasons(rows, [{'start': 0., 'end': 3.}], 10., key)
            self.assertEqual(out, rows)
            self.assertEqual([n['reason'] for n in notes], ['no_word_times'])


class WorkerUsesOnePathForEveryTarget(unittest.TestCase):
    CONTEXT = {'spans': [{'start': 0., 'end': .5}], 'duration': 10.}

    def test_display_times_is_readable_for_every_target_and_doubtful_rows_stay_with_the_main_subtitle(self):
        a, b = readable()
        with a, b:
            for key in ('sv', 'en', 'de'):
                with self.subTest(key=key):
                    job = {'doubtful_rows': [{'id': 1, 'start': 0., 'end': .5}]}
                    padded, changes = worker.display_times(job, [row(1, 0., .5, 'OK.', key)], self.CONTEXT, key)
                    self.assertEqual(padded[0]['end'], 1.2)
                    self.assertIsNone(padded[0]['reading_time_limit'])
                    self.assertEqual(len(changes), 1)
                    self.assertEqual(job['doubtful_rows'][0]['end'], 1.2 if key == 'sv' else .5)

    def test_missing_evidence_is_reported_per_target(self):
        a, b = readable()
        with a, b, patch.object(worker.performance, 'add') as add:
            job, payload = {}, {}
            worker.reading_coverage(job, {'duration': 10.}, payload, 'en')
            self.assertEqual(payload['reading_time_skipped'], 'missing_spans')
            self.assertEqual(job['display_report']['en']['reading_time_skipped'], 'missing_spans')
            self.assertNotIn('reading_time_skipped', job, 'the main subtitle report is untouched')
            add.assert_called_once_with('en_missing_spans', 1)
            self.assertEqual(worker.display_checks(job, 'en')[0]['reason'], 'missing_spans')
            self.assertEqual(worker.display_checks(job), [])
            worker.reading_coverage(job, {'spans': [{'start': 0., 'end': 1.}]}, {}, 'sv')
            self.assertEqual(job['reading_time_skipped'], 'missing_duration')

    def test_written_srt_check_and_report_for_both_targets(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            db = root / 'test.db'
            with sqlite3.connect(db) as conn:
                conn.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)')
            conn.close()
            a, b = readable()
            with a, b, patch.object(worker, 'DATABASE', db), patch.object(worker, 'update_job'), \
                    patch.object(worker, 'isolated_outputs', return_value=False), \
                    patch.dict(os.environ, {'SUBSYNQ_JOIN_SHORT': '0'}):
                job, media = {'id': 1, 'reading_context': {'duration': 10.}}, root / 'sample.mkv'
                written = {}
                for key in ('sv', 'en'):
                    x, y, z = SHORT[key]

                    rows = display([row(3, 5., 5.24, x, key), row(4, 5.24, 5.46, y, key), row(5, 5.46, 6.76, z, key)], key)
                    written[key] = worker.write_srt(job, media, rows, target_key=key).read_text(encoding='utf-8')
                self.assertEqual([c[2] for c in parse_srt(written['en'])], list(SHORT['en']))
                self.assertEqual(job['written_metrics']['cues'], 3)
                for key in ('sv', 'en'):
                    report = job['display_report'][key]
                    self.assertEqual(report['written_metrics']['cues'], 3)
                    self.assertEqual(len(report['_written_cue_times']), 3)
                    self.assertTrue(report['layout_limits'])
                self.assertIs(job['layout_limits'], job['display_report']['sv']['layout_limits'])
                english = worker.display_checks(job, 'en')
                self.assertEqual([item['srt'] for item in english], [1, 2])
                self.assertEqual([item['chars'] for item in english], [4, 4])
                self.assertEqual([item['srt'] for item in worker.display_checks(job)], [1, 2])

    def test_failed_final_check_writes_no_file_in_any_target(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a, b = readable()
            with a, b, patch.object(worker, 'update_job'), patch.object(worker, 'isolated_outputs', return_value=False):
                job = {'id': 1, 'reading_context': {'duration': 10.}}
                rows = [row(1, 2., 3., 'A.', 'en'), row(2, 1., 1.5, 'B.', 'en')]
                with self.assertRaises(ValueError):
                    worker.write_srt(job, root / 'sample.mkv', rows, target_key='en')
                self.assertFalse(worker.subtitle_candidates(root / 'sample.mkv', 'en')[0].exists())


if __name__ == '__main__':
    unittest.main()
