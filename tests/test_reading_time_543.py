import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
from speech_timing import checked_layout, limitation_counts, pad_reading_time, visible_text
from subtitle_layout import format_srt, layout_cues, parse_srt


def row(identifier, start, end, text, **extra):
    return {'id': identifier, 'start': start, 'end': end, 'source': 'x', 'sv': text, **extra}


SPEECH = [{'start': 0.0, 'end': 0.5}]


class ReadablePaddingTests(unittest.TestCase):
    def test_short_answer_gets_one_point_two_seconds_and_keeps_its_start(self):
        rows = [row(1, 38.07, 38.49, 'Ja.')]
        fixed, changes = pad_reading_time(rows, [{'start': 38.0, 'end': 38.5}], 100., readable=True)
        self.assertEqual(fixed[0]['start'], 38.07)
        self.assertEqual(fixed[0]['end'], 39.27)
        self.assertEqual(fixed[0]['reading_time_source_end'], 38.49)
        self.assertIsNone(fixed[0]['reading_time_limit'])
        self.assertEqual(changes[0]['target_end'], 39.27)
        self.assertEqual(rows[0]['end'], 38.49, 'the input rows are not changed')

    def test_target_is_sixteen_visible_characters_per_second(self):
        text = 'x' * 40
        fixed, _ = pad_reading_time([row(1, 1., 2.5, text)], [{'start': 1., 'end': 2.5}], 10., readable=True)
        self.assertEqual(fixed[0]['end'], 3.5)
        fixed, _ = pad_reading_time([row(1, 1., 2.5, text)], [{'start': 1., 'end': 2.5}], 10.)
        self.assertEqual(fixed[0]['end'], 3.0, 'without readable the earlier 20 characters per second remain')

    def test_line_breaks_and_formatting_give_no_extra_time(self):
        self.assertEqual(visible_text('<i>Ja,</i>\n  {\\an8}visst  då.'), 'Ja, visst då.')
        plain, _ = pad_reading_time([row(1, 0., .9, 'x' * 20 + ' ' + 'y' * 5)], SPEECH, 10., readable=True)
        marked, _ = pad_reading_time([row(1, 0., .9, '<i>' + 'x' * 20 + '</i>\n' + 'y' * 5)], SPEECH, 10., readable=True)
        self.assertEqual(plain[0]['end'], 1.625)
        self.assertEqual(marked[0]['end'], 1.625)

    def test_small_increase_under_100_ms_is_applied_only_in_readable_mode(self):
        rows = [row(1, 0., 1.15, 'Ja.')]
        self.assertEqual(pad_reading_time(rows, [{'start': 0., 'end': 1.1}], 10., readable=True)[0][0]['end'], 1.2)
        self.assertEqual(pad_reading_time(rows, [{'start': 0., 'end': 1.1}], 10.)[0][0]['end'], 1.15)

    def test_a_row_already_long_enough_is_never_shortened(self):
        rows = [row(1, 0., 4., 'Kort.')]
        fixed, changes = pad_reading_time(rows, SPEECH, 10., readable=True)
        self.assertEqual(fixed[0]['end'], 4.)
        self.assertNotIn('reading_time_source_end', fixed[0])
        self.assertEqual(changes, [])

    def test_bounds_are_kept_and_named(self):
        long_text = 'x' * 100
        cases = [
            ([row(1, 0., .4, 'Vad?'), row(2, .9, 2., 'Ingenting.')], [{'start': 0., 'end': .4}], 10., .82, 'next_cue'),
            ([row(1, 0., .4, 'Vad?')], [{'start': 0., 'end': .4}, {'start': .7, 'end': 1.}], 10., .62, 'next_voice'),
            ([row(1, 0., .4, 'Vad?')], [{'start': 0., 'end': .4}], .9, .9, 'media_end'),
            ([row(1, 0., 1., long_text)], [{'start': 0., 'end': 1.}], 20., 2., 'hold_cap'),
            ([row(1, 0., 6.5, 'x' * 200)], [{'start': 0., 'end': 6.5}], 20., 7., 'max_duration'),
        ]
        for rows, spans, duration, end, reason in cases:
            with self.subTest(reason=reason):
                fixed, _ = pad_reading_time(rows, spans, duration, readable=True)
                self.assertEqual(fixed[0]['end'], end)
                self.assertEqual(fixed[0]['start'], rows[0]['start'])
                self.assertEqual(fixed[0]['reading_time_limit'], reason)

    def test_no_room_keeps_the_times_and_says_why(self):
        rows = [row(1, 0., .4, 'Vad?'), row(2, .45, 2., 'Ingenting alls.')]
        fixed, changes = pad_reading_time(rows, [{'start': 0., 'end': .4}], 10., readable=True)
        self.assertEqual([r['end'] for r in fixed], [.4, 2.])
        self.assertEqual(fixed[0]['reading_time_limit'], 'next_cue')
        self.assertNotIn('reading_time_source_end', fixed[0])
        self.assertEqual(changes, [])

    def test_missing_speech_evidence_keeps_times_and_is_noted(self):
        rows = [row(1, 0., .4, 'Vad?'), row(2, 3., 5., 'Ingenting alls.')]
        fixed, changes = pad_reading_time(rows, [], 10., readable=True)
        self.assertEqual([r['end'] for r in fixed], [.4, 5.])
        self.assertEqual([r['reading_time_limit'] for r in fixed], ['no_speech_evidence', None])
        self.assertEqual(changes, [])
        self.assertEqual(pad_reading_time(rows, [], 10.), (rows, []), 'the earlier mode is unchanged')

    def test_repeated_runs_give_the_same_ends_and_report(self):
        rows = [row(i, i * 1.0, i * 1.0 + .3, 'Ja, visst.') for i in range(5)]
        spans = [{'start': r['start'], 'end': r['end']} for r in rows]
        once = pad_reading_time(rows, spans, 10., readable=True)
        twice = pad_reading_time(once[0], spans, 10., readable=True)
        self.assertEqual(once, twice)
        for r in once[0]:
            self.assertEqual(round(r['end'], 3), r['end'], 'whole milliseconds')

    def test_reading_time_follows_a_corrected_text_but_never_goes_below_speech(self):
        padded, _ = pad_reading_time([row(1, 0., 1., 'x' * 30)], [{'start': 0., 'end': 1.}], 10., readable=True)
        self.assertEqual(padded[0]['end'], 1.875)
        corrected = [{**padded[0], 'sv': 'Ja.'}]
        fixed, changes = pad_reading_time(corrected, [{'start': 0., 'end': 1.}], 10., readable=True)
        self.assertEqual(fixed[0]['end'], 1.2)
        shorter = [{**padded[0], 'end': 1.875, 'reading_time_source_end': 1.5, 'sv': 'Ja'}]
        fixed, changes = pad_reading_time(shorter, [{'start': 0., 'end': 1.5}], 10., readable=True)
        self.assertEqual(fixed[0]['end'], 1.5, 'back to the speech end, never shorter')
        self.assertNotIn('reading_time_source_end', fixed[0])
        self.assertEqual(changes, [])

    def test_existing_padding_that_now_reaches_a_new_neighbour_is_recomputed(self):
        padded, _ = pad_reading_time([row(1, 0., .4, 'x' * 30)], [{'start': 0., 'end': .4}], 10., readable=True)
        self.assertEqual(padded[0]['end'], 1.4)
        rows = padded + [row(2, 1., 2., 'Hej.')]
        fixed, _ = pad_reading_time(rows, [{'start': 0., 'end': .4}], 10., readable=True)
        self.assertEqual(fixed[0]['end'], .92)
        self.assertEqual(fixed[0]['reading_time_limit'], 'next_cue')

    def test_invalid_input_is_refused(self):
        for rows, spans, duration in [([row(1, 1., .5, 'Ja.')], SPEECH, 10.),
                                      ([row(1, 0., .5, 'Ja.')], [{'start': float('nan'), 'end': 1.}], 10.),
                                      ([row(1, 0., .5, 'Ja.')], SPEECH, float('inf')),
                                      ([row(1, 0., .5, 'Ja.', reading_time_source_end=.6)], SPEECH, 10.)]:
            with self.assertRaises(ValueError):
                pad_reading_time(rows, spans, duration, readable=True)


class CheckedLayoutTests(unittest.TestCase):
    def test_unhandled_rows_give_exactly_layout_cues_and_the_written_srt(self):
        rows = [row(1, 0., 2., 'Vi gick till'), row(2, 2.3, 4., 'affären sen.'),
                row(3, 5., 12., 'Det här är en ganska lång replik som inte får plats på två rader om fyrtiotvå tecken var.')]
        cues, limitations = checked_layout(rows, 'sv', 20.)
        self.assertEqual(cues, layout_cues([(r['start'], r['end'], r['sv']) for r in rows]))
        self.assertEqual(len(cues), 3, 'a fragment joined, a long row split')
        self.assertEqual(limitations, [])

    def test_srt_bytes_are_those_write_srt_writes(self):
        import worker
        rows = [row(1, 0.333, 1.5, 'Vad?'), row(2, 1.6, 2.2, 'Ingenting.'),
                row(3, 5., 12., 'Det här är en ganska lång replik som inte får plats på två rader om fyrtiotvå tecken var.')]
        cues, _ = checked_layout(rows, 'sv', 20.)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            database = root / 'test.db'
            with sqlite3.connect(database) as db:
                db.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)')
            with patch.object(worker, 'DATABASE', database), patch.object(worker, 'update_job'):
                output = worker.write_srt({'id': 5}, root / 'video.mp4', rows)
            self.assertEqual(output.read_text(encoding='utf-8'), format_srt(cues))

    def test_reading_time_does_not_join_cues_across_a_real_pause(self):
        rows = [row(1, 0., .4, 'Vi gick till'), row(2, 1.4, 2.5, 'affären sen.')]
        spans = [{'start': 0., 'end': .4}, {'start': 1.4, 'end': 2.5}]
        padded, _ = pad_reading_time(rows, spans, 10., readable=True)
        self.assertEqual([r['end'] for r in padded], [1.2, 2.6])
        joined = layout_cues([(r['start'], r['end'], r['sv']) for r in padded])
        self.assertEqual(len(joined), 1, 'without the protection the padding alone would join them')
        cues, limitations = checked_layout(padded, 'sv', 10.)
        self.assertEqual(cues, [(0., 1.2, 'Vi gick till'), (1.4, 2.6, 'affären sen.')])
        self.assertEqual(limitations, [])

    def test_fragments_within_the_join_pause_are_still_joined(self):
        rows = [row(1, 0., .6, 'Vi gick till'), row(2, .9, 2.5, 'affären sen.')]
        padded, _ = pad_reading_time(rows, [{'start': 0., 'end': .6}, {'start': .9, 'end': 2.5}], 10., readable=True)
        cues, limitations = checked_layout(padded, 'sv', 10.)
        self.assertEqual(cues, [(0., 2.5, 'Vi gick till affären sen.')])
        self.assertEqual(limitations, [])

    def test_quick_question_and_answer_stay_separate_with_a_reason(self):
        rows = [row(1, 86.18, 86.7, 'Kommer du?'), row(2, 87.04, 88.5, 'Ja, strax.')]
        spans = [{'start': 86.18, 'end': 86.7}, {'start': 87.04, 'end': 88.5}]
        padded, _ = pad_reading_time(rows, spans, 100., readable=True)
        cues, limitations = checked_layout(padded, 'sv', 100.)
        self.assertEqual([cue[0] for cue in cues], [86.18, 87.04])
        self.assertEqual(cues[0][1], 86.96)
        self.assertEqual(len(limitations), 1)
        item = limitations[0]
        self.assertEqual((item['start'], item['end'], item['reason'], item['ids'], item['cue']), (86.18, 86.96, 'next_cue', [1], 1))
        self.assertEqual(item['kinds'], ['short', 'under_one_second'])
        self.assertNotIn('text', item)
        self.assertEqual(limitation_counts(limitations)['reasons'], {'next_cue': 1})

    def test_unextended_rows_are_reported_as_not_extended(self):
        rows = [row(1, 0., .5, 'Ja.'), row(2, 2., 2.5, 'Nej, det gör jag inte alls.')]
        _, limitations = checked_layout(rows, 'sv', 10.)
        self.assertEqual([(item['ids'], item['reason']) for item in limitations], [([1], 'not_extended'), ([2], 'not_extended')])
        self.assertEqual(limitations[1]['kinds'], ['short', 'under_one_second', 'fast', 'very_fast'])
        counts = limitation_counts(limitations)
        self.assertEqual((counts['short'], counts['under_one_second'], counts['fast'], counts['very_fast']), (2, 2, 1, 1))

    def test_a_split_part_and_the_last_row_have_reasons(self):
        text = 'Det här är en ganska lång replik som inte får plats på två rader om fyrtiotvå tecken var och en.'
        rows = [row(1, 0., 2.2, text), row(2, 9.6, 9.9, 'Hej då.')]
        padded, _ = pad_reading_time(rows, [{'start': 0., 'end': 2.2}, {'start': 9.6, 'end': 9.9}], 10., readable=True)
        cues, limitations = checked_layout(padded, 'sv', 10.)
        self.assertEqual(len(cues), 3)
        self.assertEqual(cues[-1], (9.6, 10.0, 'Hej då.'))
        reasons = {(tuple(item['ids']), item['reason']) for item in limitations}
        self.assertIn(((2,), 'media_end'), reasons)
        self.assertTrue(any(reason == 'layout_split' for ids, reason in reasons if ids == (1,)))
        self.assertTrue(all(item['reason'] not in ('unexplained', 'not_extended') for item in limitations))

    def test_a_cue_too_short_to_split_reports_its_long_line(self):
        text = 'Det här är en ganska lång replik som inte får plats på två rader om fyrtiotvå tecken var och en.'
        cues, limitations = checked_layout([row(1, 0., 1.5, text)], 'sv', 10.)
        self.assertEqual(len(cues), 1)
        self.assertIn('too_short_to_split', [item['reason'] for item in limitations])

    def test_existing_overlap_is_reported_but_a_new_one_stops_the_file(self):
        rows = [row(1, 0., 1.5, 'Vad?'), row(2, 1., 2.5, 'Ingenting.')]
        _, limitations = checked_layout(rows, 'sv', 10.)
        self.assertEqual([(item['reason'], item['kinds']) for item in limitations], [('source_overlap', ['overlap'])])
        stale = [row(1, 0., 1.5, 'Vad?', reading_time_source_end=.8), row(2, 1., 2.5, 'Ingenting.')]
        with self.assertRaises(ValueError):
            checked_layout(stale, 'sv', 10.)

    def test_padding_past_the_media_end_stops_the_file(self):
        with self.assertRaises(ValueError):
            checked_layout([row(1, 0., 1.5, 'Vad?', reading_time_source_end=.5)], 'sv', 1.)
        _, limitations = checked_layout([row(1, 0., 1.5, 'Vad?')], 'sv', 1.)
        self.assertEqual([item['reason'] for item in limitations], ['source_past_media_end'])

    def test_unreadable_or_empty_output_is_refused(self):
        for rows in ([row(1, 0., 1., '')], [row(1, 0., 1., '   ')], [row(1, 2., 3., 'A.'), row(2, 1., 1.5, 'B.')]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                checked_layout(rows, 'sv', 10.)
        self.assertEqual(checked_layout([], 'sv', 10.), ([], []))

    def test_english_target_and_unchanged_words(self):
        rows = [{'id': 1, 'start': 0., 'end': .5, 'sv': 'Ja.', 'en': 'Yes, of course I will.'}]
        padded, _ = pad_reading_time(rows, SPEECH, 10., target_key='en', readable=True)
        self.assertEqual(padded[0]['end'], 1.375)
        cues, _ = checked_layout(padded, 'en', 10.)
        self.assertEqual(parse_srt(format_srt(cues)), [(0., 1.375, 'Yes, of course I will.')])

    def test_dialogue_scene_has_no_unexplained_short_cue_and_is_stable(self):
        lines = ['Vad?', 'Ingenting.', 'Ja, visst.', 'Kom hit nu!', 'Nej.', 'Varför då?', 'Därför att jag säger det.', 'Okej.']
        rows, spans, at = [], [], 1.0
        for index, text in enumerate(lines):
            rows.append(row(index, round(at, 3), round(at + .42, 3), text))
            spans.append({'start': round(at, 3), 'end': round(at + .42, 3)})
            at += 0.9 if index % 2 == 0 else 2.0
        padded, _ = pad_reading_time(rows, spans, 60., readable=True)
        cues, limitations = checked_layout(padded, 'sv', 60.)
        again = checked_layout(pad_reading_time(padded, spans, 60., readable=True)[0], 'sv', 60.)
        self.assertEqual((cues, limitations), again)
        self.assertEqual(len(cues), len(rows))
        self.assertEqual([cue[0] for cue in cues], [r['start'] for r in rows])
        self.assertTrue(limitations)
        self.assertTrue(all(item['reason'] in ('next_cue', 'next_voice') for item in limitations))
        quick = sum(1 for start, end, _ in cues if end - start < 1.2)
        self.assertEqual(quick, len(limitations))


if __name__ == '__main__':
    unittest.main()
