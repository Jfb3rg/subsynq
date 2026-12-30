import copy
import json
import os
import random
import unittest
from unittest.mock import patch

import reading_budget as rb
import speech_timing as st
from speech_timing import (BREAK_KEY, UNCERTAIN_SOURCE_KEYS, checked_layout, earlier_start_preview, export_check,
                           pad_reading_time, screen_rank, written_evidence, written_metrics)
from subtitle_layout import MAX_LINES, format_srt, parse_srt, units

# Two sentences: the ordinary layout puts the 84 characters of the first one on one screen and the short reply on its own.
TWO = 'Vi måste lämna staden innan det blir mörkt och alla vägar stängs av polisen i kväll. Kom nu, Anna.'
LONG = 'Du vet att vi inte kan stanna här, så vi går nu och tar med oss allt vi har kvar i bilen.'
FIRST, REPLY = TWO[:84], TWO[85:]


def words(start, end, count=6, **extra):
    step = (end - start) / count
    return [dict(start=round(start + i * step, 3), end=round(start + (i + .9) * step, 3), word=f'w{i}', **extra)
            for i in range(count)]


def row(i, start, end, text, **extra):
    base = dict(id=i, start=start, end=end, sv=text, source_language='en', words=words(start, end),
                reading_time_limit='next_cue')
    base.update(extra)
    base.setdefault('source', ' '.join(w.get('word', '') for w in base.get('words') or ()) or 'x')
    return base


def layout(rows, key='sv', duration=60, **kwargs):
    owners, notes = [], []
    cues, limits = checked_layout(rows, key, duration, ownership=owners, rescue=True, notes=notes, **kwargs)
    return cues, limits, owners, notes


def lengths(cues):
    return [st._ms(b) - st._ms(a) for a, b, _ in cues]


class Display:
    @staticmethod
    def readable_display():
        return True

    @staticmethod
    def display_times(job, rows, context, key):
        return pad_reading_time(rows, context['spans'], context['duration'], target_key=key, readable=True)


# ---------------------------------------------------------------- balance of free time inside one source row
class Balance(unittest.TestCase):
    def test_reference_division_and_balance_on_the_same_row(self):
        rows = [row(1, 10.0, 18.0, TWO)]
        reference = layout(rows, same_id=False)[0]
        divided, _, _, divided_notes = layout(rows, balance=False)
        balanced, limits, owners, notes = layout(rows)
        self.assertEqual(lengths(reference), [6928, 1072])
        self.assertEqual([t for _, _, t in reference], [FIRST.replace('mörkt ', 'mörkt\n'), REPLY])

        self.assertNotEqual([t.replace('\n', ' ') for _, _, t in divided], [FIRST, REPLY])
        self.assertEqual([t for _, _, t in balanced], [t for _, _, t in reference])
        self.assertEqual(lengths(balanced), [6800, 1200])
        self.assertEqual((balanced[0][0], balanced[-1][1]), (10.0, 18.0))      # speech start and row end unchanged
        self.assertEqual(notes[0]['outcome'], 'redivided')
        self.assertEqual((notes[0]['rank_before'], notes[0]['rank_after'], notes[0]['moved_ms']),
                         ([0, 0, 1, 128, 128], [0, 0, 0, 0, 0], 128))
        self.assertTrue(notes[0]['balanced'])
        self.assertEqual(notes[0]['balance_version'], st.BALANCE_VERSION)
        self.assertFalse(divided_notes[0]['balanced'])
        self.assertEqual(owners, [(1,), (1,)])
        self.assertEqual([l for l in limits if 'short' in l['kinds']], [])
        self.assertEqual(sum((units(t) for _, _, t in balanced), []), units(TWO))
        check = export_check(format_srt(balanced), rows, 'sv', owners, 60, cues=balanced, limits=limits)
        self.assertEqual((check['blocked'], check['minimum_ms'], check['characters_ms']), (0, 0, 0))
        # Strictly measurable improvement from the written SRT, the same words, no source ID worse.
        before, after = rb.measure(format_srt(reference), [(1,), (1,)]), rb.measure(format_srt(balanced), owners)
        self.assertEqual(rb.compare(before, after)['status'], 'improved')
        self.assertEqual((before['totals']['short'], after['totals']['short']), (1, 0))

    def test_switch_off_gives_exactly_the_576_layout(self):
        rows = [row(1, 10.0, 18.0, TWO)]
        with patch.dict(os.environ, SUBSYNQ_SCREEN_BALANCE='0'):
            off = layout(rows)
        self.assertEqual(off[0], layout(rows, balance=False)[0])
        self.assertNotIn('balance_version', off[3][0])
        self.assertNotEqual(off[0], layout(rows)[0])

    def test_shift_bounded_by_250_ms_and_proportion(self):

        self.assertEqual(lengths(layout([row(1, 10.0, 17.5, TWO)])[0]), [6300, 1200])
        long_reply = REPLY
        parts = [(0, 7000, FIRST), (7000, 7949, long_reply)]
        for second, moved in [(949, 250), (950, 250), (951, 249), (1199, 1), (1200, 0), (1201, 0)]:
            with self.subTest(second=second):
                result, shift = st._balance([(0, 7000, FIRST), (7000, 7000 + second, long_reply)], 10 ** 6)
                self.assertEqual(shift, moved)
                self.assertEqual(result[-1][1], 7000 + second)                 # outer end never moves
                self.assertEqual(result[0][0], 0)
                self.assertEqual(result[1][1] - result[1][0], second + moved)

        result, shift = st._balance([(0, 1200, 'Ja.'), (1200, 1500, 'Nej.')], 10 ** 6)
        self.assertEqual(shift, 0)
        result, shift = st._balance([(0, 1450, 'Ja.'), (1450, 2400, 'Nej.')], 10 ** 6)
        self.assertEqual(shift, 250)
        self.assertEqual([b - a for a, b, _ in result], [1200, 1200])
        result, shift = st._balance([(0, 1300, 'Ja.'), (1300, 1500, 'Nej.')], 10 ** 6)
        self.assertEqual(shift, 100)                                           # donor keeps its full need
        self.assertEqual(result[0][1] - result[0][0], 1200)
        _, shift = st._balance(parts, 10 ** 6)
        self.assertEqual(shift, 250)

    def test_donor_never_below_need_and_later_never_past_speech_end(self):
        parts = [(0, 1100, 'Kom nu.'), (1100, 4000, 'Vi måste lämna staden nu, Anna.')]
        for latest, moved in [(5000, 100), (1150, 50), (1100, 0), (1000, 0)]:
            with self.subTest(latest=latest):
                result, shift = st._balance(parts, latest)
                self.assertEqual(shift, moved)
                self.assertEqual(result[0][1], 1100 + moved)
                self.assertGreaterEqual(result[1][1] - result[1][0], st._need(parts[1][2]))
        # No surplus anywhere: nothing moves even if both lack time.
        self.assertEqual(st._balance([(0, 900, 'Kom nu.'), (900, 2000, 'Vi går nu.')], 10 ** 6)[1], 0)
        # Three screens: the middle one gives to both sides without falling below its own need.
        result, shift = st._balance([(0, 1100, 'Ja.'), (1100, 5000, FIRST[:40]), (5000, 6100, 'Nej.')], 10 ** 6)
        self.assertEqual([b - a for a, b, _ in result], [1200, 3700, 1200])
        self.assertEqual(shift, 200)

    def test_rank_order_of_the_plan(self):
        for ms, expected in [(199, (1, 1, 1)), (200, (0, 1, 1)), (999, (0, 1, 1)), (1000, (0, 0, 1)), (1001, (0, 0, 1)),
                             (1199, (0, 0, 1)), (1200, (0, 0, 0)), (1201, (0, 0, 0))]:
            with self.subTest(ms=ms):
                self.assertEqual(screen_rank([(0, ms, 'Ja.')])[:3], expected)
        # Worst before total: a lower largest shortage wins even with an equal total.
        self.assertLess(screen_rank([(0, 1000, 'Ja.'), (0, 1000, 'Ja.')]), screen_rank([(0, 800, 'Ja.'), (0, 1200, 'Ja.')]))
        self.assertTrue(st._better((0, 0, 0, 1, 2), (0, 0, 1, 1, 2)))
        self.assertFalse(st._better((0, 0, 0, 1, 3), (0, 0, 1, 1, 2)))      # one value grows: not accepted
        self.assertFalse(st._better((0, 0, 1, 1, 2), (0, 0, 1, 1, 2)))      # equal keeps the original

    def test_16_and_20_characters_per_second(self):
        for chars, ms, fast, very in [(16, 1000, 0, 0), (17, 1000, 1, 0), (20, 1000, 1, 0), (21, 1000, 1, 1)]:
            with self.subTest(chars=chars):
                counts, _ = written_metrics(format_srt([(0, ms / 1000, 'A' * chars)]))
                self.assertEqual((counts['fast'], counts['very_fast']), (fast, very))
        # The balance reaches 16 characters per second when the donor has surplus.
        result, _ = st._balance([(0, 6000, 'A' * 40), (6000, 7750, 'B' * 32)], 10 ** 6)
        self.assertEqual([b - a for a, b, _ in result], [5750, 2000])
        counts, _ = written_metrics(format_srt([(a / 1000, b / 1000, t) for a, b, t in result]))
        self.assertEqual((counts['fast'], counts['missing_ms']), (0, 0))

    def test_uncertain_sources_keep_the_reference(self):
        rows = [row(1, 10.0, 18.0, TWO)]
        reference = layout(rows, same_id=False)[0]
        for key in (*UNCERTAIN_SOURCE_KEYS, 'locked', 'protected', 'sv_protected', 'redivided'):
            with self.subTest(key=key):
                guarded = [dict(rows[0], **{key: 'Kom nu' if key == 'source_retry_fragment' else True})]
                cues, _, _, notes = layout(guarded)
                self.assertEqual(cues, reference)
                self.assertEqual((notes[0]['outcome'], notes[0]['reason'], notes[0]['moved_ms']), ('kept', 'protected', 0))

    def test_other_obstacles_keep_the_reference(self):
        base = row(1, 10.0, 18.0, TWO)
        cases = [(dict(words=[dict(w, speaker=n % 2) for n, w in enumerate(base['words'])]), 'speaker_change'),
                 (dict(words=None), 'no_word_times'),
                 (dict(source='w0 w1', words=[dict(base['words'][0], end=10.1), dict(base['words'][1], start=10.7, end=17.9)]), 'pause'),
                 (dict(sv='- ' + TWO), 'dialogue_or_format')]
        for changes, reason in cases:
            with self.subTest(reason=reason):
                rows = [{**base, **changes}]
                cues, _, _, notes = layout(rows)
                self.assertEqual(notes[0]['reason'], reason)
                self.assertEqual(cues, layout(rows, same_id=False)[0])

    def test_neighbours_media_end_and_overlap_untouched(self):
        rows = [row(0, 5.0, 9.92, 'Hej.'), row(1, 10.0, 18.0, TWO), row(2, 18.08, 19.4, 'Ja.')]
        reference = layout(rows, same_id=False)[0]
        cues, limits, owners, _ = layout(rows)
        self.assertEqual((cues[0], cues[-1]), (reference[0], reference[-1]))
        self.assertEqual([round(cues[n + 1][0] * 1000) - round(cues[n][1] * 1000) for n in (0, 2)], [80, 80])
        self.assertEqual(lengths(cues)[1:3], [6800, 1200])
        # The row reaches the media end: the outer end never passes it.
        end = [row(1, 10.0, 18.0, TWO)]
        cues, _, _, _ = layout(end, duration=18.0)
        self.assertEqual(cues[-1][1], 18.0)
        self.assertEqual(lengths(cues), [6800, 1200])
        # Measured simultaneous speech stays exactly as it was.
        overlap = [row(1, 10.0, 18.0, TWO, reading_time_source_end=18.0), row(2, 17.5, 19.0, 'Ja.')]
        simultaneous, limits, _, _ = layout(overlap)
        self.assertIn('source_overlap', [item['reason'] for item in limits])
        self.assertEqual((simultaneous[-2][1], simultaneous[-1][0]),(18.,17.5))
        self.assertEqual(layout(overlap[:1])[0], layout(end)[0])

    def test_idempotent_and_independent_of_target_language(self):
        rows = [dict(row(1, 10.0, 18.0, TWO), en=TWO)]
        once = layout(rows)[0]
        self.assertEqual(layout(copy.deepcopy(rows))[0], once)
        self.assertEqual(layout(rows, key='en')[0], once)
        # Wide script is not divided or balanced (no word spaces); right-to-left keeps the logical word order.
        wide = '私たちはここにいられないので、今すぐ車に残っているものを全部持って出発しなければなりません。それから家に帰ります。'
        self.assertTrue(all(n['reason'] == 'wide_script' for n in layout([row(1, 10.0, 18.0, wide)])[3]))
        rtl = 'אנחנו לא יכולים להישאר כאן, אז אנחנו הולכים עכשיו ולוקחים איתנו את כל מה שנשאר במכונית. בואי, אנה.'
        cues = layout([row(1, 10.0, 18.0, rtl)])[0]
        self.assertEqual(sum((units(t) for _, _, t in cues), []), rtl.split())

    def test_random_rows_never_lose_words_sync_or_neighbours(self):
        generator = random.Random(578)
        vocabulary = ('vi', 'går', 'nu,', 'hem', 'och', 'sedan', 'kom.', 'Anna', 'bilen', 'staden', 'mörkt.', 'Ja.', 'kväll',
                      'polisen', 'stänger', 'vägarna', 'innan', 'det', 'blir')
        balanced_rows = 0
        for case in range(120):
            cursor, rows = 1.0, []
            for i in range(generator.randint(1, 4)):
                text = ' '.join(generator.choice(vocabulary) for _ in range(generator.randint(2, 22)))
                text = text[0].upper() + text[1:]
                length = round(generator.uniform(.6, 9.0), 3)
                if i == 0 and case % 10 == 0:
                    text, length = TWO, round(generator.uniform(7.4,8.0),3)
                extra = {}
                if generator.random() < .15:
                    extra[generator.choice(UNCERTAIN_SOURCE_KEYS)] = True
                rows.append(row(i, cursor, round(cursor + length, 3), text, **extra))
                cursor = round(cursor + length + generator.choice((.08, .2, .6, 1.5)), 3)
            try:
                divided = layout(rows, balance=False)
            except ValueError:
                with self.assertRaises(ValueError):
                    layout(rows)
                continue
            cues, limits, owners, notes = layout(rows)
            self.assertEqual(sum((units(t) for _, _, t in cues), []), sum((units(r['sv']) for r in rows), []))
            balanced_rows += sum(n['balanced'] for n in notes)
            for n in notes:
                if n['balanced']:
                    self.assertFalse(any(rows[[r['id'] for r in rows].index(n['id'])].get(k) for k in UNCERTAIN_SOURCE_KEYS))
            for _, _, text in cues:
                self.assertLessEqual(len(text.split('\n')), MAX_LINES)
            check = export_check(format_srt(cues), rows, 'sv', owners, 60, cues=cues, limits=limits)
            old = export_check(format_srt(divided[0]), rows, 'sv', divided[2], 60, cues=divided[0], limits=divided[1])
            self.assertLessEqual(check['blocked'], old['blocked'])
            before, after = rb.measure(format_srt(divided[0]), divided[2]), rb.measure(format_srt(cues), owners)
            result = rb.compare(before, after)
            self.assertIn(result['status'], ('improved', 'unchanged'), case)
            for r in rows:                                                        # start and end of every row unchanged
                first = next(a for (a, _, _), ids in zip(cues, owners) if r['id'] in ids)
                last = [b for (_, b, _), ids in zip(cues, owners) if r['id'] in ids][-1]
                self.assertEqual((st._ms(first), st._ms(last)), (st._ms(r['start']), st._ms(r['end'])))
        self.assertGreater(balanced_rows, 3)                                     # the generator exercises the balance


# ---------------------------------------------------------------- part 4 boundary: never joined, parts share an id
class Boundary(unittest.TestCase):
    def two_parts(self, start=10.0, gap=.3):
        first = row(1, start, start + 1.0, 'Vi går nu', words=words(start, start + 1.0, 3))
        second = row(1, start + 1.0 + gap, start + 2.3 + gap, 'och sedan hem.', words=words(start + 1.0 + gap, start + 2.3 + gap, 3))
        first['display_part_578'] = dict(id=1, part=0, parts=2)
        second.update(display_part_578=dict(id=1, part=1, parts=2), break_before_578=True)
        return [first, second]

    def test_fragment_join_blocked(self):
        a, b = row(1, 10.0, 11.0, 'Vi går nu'), row(2, 11.3, 12.6, 'och sedan hem.')
        self.assertEqual(len(layout([a,b])[0]), 2)  # unknown voices stay separate
        a, b = dict(a, speaker=0), dict(b, speaker=0)
        self.assertEqual(len(layout([a, b])[0]), 1)
        cues = layout([a, dict(b, **{BREAK_KEY: True})])[0]
        self.assertEqual([t for _, _, t in cues], ['Vi går nu', 'och sedan hem.'])
        # Even after padding has closed the pause to 80 ms.
        spans = [dict(start=10.0, end=11.0), dict(start=11.3, end=12.6)]
        padded, _ = pad_reading_time([a, dict(b, **{BREAK_KEY: True})], spans, 60, readable=True)
        self.assertEqual(len(layout(padded)[0]), 2)
        self.assertEqual(len(layout(pad_reading_time([a, b], spans, 60, readable=True)[0])[0]), 1)

    def test_flash_pair_and_short_lead_in_blocked(self):
        def short(i, start, end, source, text, **extra):
            return dict(id=i, start=start, end=end, source=source, sv=text, source_language='en', speaker=0,
                        reading_time_limit='next_cue', words=[dict(start=start + .01, end=end - .01, word=source)], **extra)
        rows = [short(1, 1.0, 1.15, 'No', 'Nej'), short(2, 1.2, 1.9, 'Stop', 'Sluta')]
        self.assertEqual(len(layout(rows, duration=10)[0]), 1)
        self.assertEqual(len(layout([rows[0], dict(rows[1], **{BREAK_KEY: True})], duration=10)[0]), 2)

        def lead(i, start, end, text):
            return dict(id=i, start=start, end=end, source='w0 w1', sv=text, speaker='A', source_language='en',
                        reading_time_limit='next_cue', words=words(start, end, 2))
        rows = [lead(1, 1.0, 1.3, 'Vänta'), lead(2, 1.3, 3.0, 'Vi kommer snart.')]
        self.assertEqual(len(layout(rows, duration=10, join_short=True)[0]), 1)
        self.assertEqual(len(layout([rows[0], dict(rows[1], **{BREAK_KEY: True})], duration=10, join_short=True)[0]), 2)

    def test_speaker_boundary_at_any_gap(self):
        for gap in (.08, .499, .5, .501, 1.199, 1.2, 1.201):
            with self.subTest(gap=gap):
                parts = self.two_parts(gap=gap)
                cues, limits, owners, _ = layout(parts)
                self.assertEqual(owners, [(1,), (1,)])
                self.assertEqual(sum((units(t) for _, _, t in cues), []), units('Vi går nu och sedan hem.'))
                check = export_check(format_srt(cues), parts, 'sv', owners, 60, cues=cues, limits=limits)
                self.assertEqual(check['blocked'], 0)
                # The remaining shortage of the forced boundary is reported, never hidden.
                self.assertTrue(any('short' in l['kinds'] for l in limits))

    def test_shared_id_only_for_consecutive_display_parts(self):
        parts = self.two_parts()
        self.assertTrue(st.display_parts_valid(parts))
        broken = [
            [parts[0], {k: v for k, v in parts[1].items() if k != BREAK_KEY}],
            [parts[0], {k: v for k, v in parts[1].items() if k != 'display_part_578'}],
            [parts[0], dict(parts[1], display_part_578=dict(id=1, part=2, parts=3))],
            [parts[0], row(2, 12.0, 13.0, 'Ja.'), dict(parts[1], start=14.0, end=15.0, words=words(14.0, 15.0))],
            [row(1, 10.0, 11.0, 'Ja.'), row(1, 12.0, 13.0, 'Nej.')],
        ]
        for rows in broken:
            with self.subTest(rows=[r.get('display_part_578') for r in rows]):
                self.assertFalse(st.display_parts_valid(rows))
                cues, limits, owners, _ = layout(rows)
                with self.assertRaises(ValueError):
                    export_check(format_srt(cues), rows, 'sv', owners, 60, cues=cues, limits=limits)

    def test_flash_inside_shared_id_uses_the_exact_part(self):
        parts = self.two_parts()
        parts[1].update(start=11.3, end=11.45, sv='Hem.', source='Home.', words=[dict(start=11.31, end=11.44, word='Home.')])
        cues = [(10.0, 11.0, 'Vi går nu'), (11.3, 11.45, 'Hem.')]
        check = export_check(format_srt(cues), parts, 'sv', [(1,), (1,)], 60, cues=cues)
        self.assertEqual([e['reason'] for e in check['events']], ['unsupported_time'])     # a shared id never passes as clear
        self.assertEqual(check['blocked'], 1)

    def test_findings_cover_every_part_of_the_id(self):
        parts = self.two_parts()
        cues, _, owners, _ = layout(parts)
        findings = [dict(id=1, target_quote='sedan hem.')]
        written_evidence(format_srt(cues), parts, 'sv', findings)
        self.assertEqual(findings[0]['cues'], [2])
        findings = [dict(id=1)]
        written_evidence(format_srt(cues), parts, 'sv', findings)
        self.assertEqual(findings[0]['cues'], [1, 2])


# ---------------------------------------------------------------- earlier start: still unpublished, stronger guards
class EarlierStart(unittest.TestCase):
    def preview(self, rows, spans, **kwargs):
        owners = []
        cues, _ = checked_layout(rows, 'sv', 60, ownership=owners, rescue=True, same_id=False)
        frozen = copy.deepcopy((cues, rows))
        kwargs.setdefault('target_key', 'sv')
        result = earlier_start_preview(cues, owners, rows, spans, 60, **kwargs)
        self.assertEqual((cues, rows), frozen)
        self.assertFalse(result['published'])
        return result

    def known(self, previous_end=9.0, length=.95, **changes):
        rows = [row(1, 7.0, previous_end, 'Förra repliken.', speaker=0, words=words(7.0, previous_end - .05, 3, speaker=0)),
                row(2, 10.0, 10.0 + length, 'Vi går nu.', speaker=0, words=words(10.0, 10.0 + length, 3, speaker=0))]
        rows[1].update(changes)
        spans = [dict(start=8.0, end=previous_end - .05), dict(start=10.0, end=10.0 + length)]
        return rows, spans

    def test_249_250_251_and_eligible_only_with_known_information(self):
        for length, shift in [(.951, 249), (.95, 250), (.949, 250)]:
            with self.subTest(length=length):
                rows, spans = self.known(length=length)
                entry = self.preview(rows, spans, boundaries=[], open_gaps=[])['proposals'][-1]
                self.assertEqual((entry['status'], entry['shift_ms'], entry['eligible']), ('proposed', shift, True))
                self.assertEqual(entry['deficit_after_ms'], 1200 - round(length * 1000) - shift)
        rows, spans = self.known()
        result = self.preview(rows, spans)
        self.assertEqual(result['proposals'][-1]['preview_reasons'], ['boundaries_unknown', 'gaps_unknown'])
        self.assertEqual((result['counts']['eligible'], result['counts']['preview_only']), (0, 1))
        cases = [(dict(speaker=None, words=words(10.0, 10.95, 3)), 'speaker_unknown'),
                 (dict(source_language=None), 'language_unknown'),
                 (dict(words=None), 'source_unverified')]
        for changes, code in cases:
            with self.subTest(code=code):
                rows, spans = self.known(**changes)
                entry = self.preview(rows, spans, boundaries=[], open_gaps=[])['proposals'][-1]
                self.assertEqual((entry['status'], entry['eligible'], entry['preview_reasons']), ('proposed', False, [code]))
        rows, spans = self.known()
        entry = self.preview(rows, [spans[0], dict(start=10.2, end=10.95)], boundaries=[], open_gaps=[])['proposals'][-1]
        self.assertEqual(entry['preview_reasons'], ['coverage_unknown'])

    def test_79_80_81_ms_to_the_previous_screen(self):
        for previous_end, shift in [(9.921, 0), (9.92, 0), (9.919, 1)]:
            with self.subTest(previous_end=previous_end):
                rows, spans = self.known(previous_end=previous_end)
                entry = self.preview(rows, spans, boundaries=[], open_gaps=[])['proposals'][-1]
                self.assertEqual(entry['shift_ms'], shift)
                self.assertEqual(entry['status'], 'proposed' if shift else 'blocked')

    def test_media_start(self):
        rows = [row(1, .1, 1.0, 'Vi går nu.', speaker=0, words=words(.1, 1.0, 3, speaker=0))]
        entry = self.preview(rows, [dict(start=.1, end=1.0)], boundaries=[], open_gaps=[])['proposals'][0]
        self.assertEqual((entry['proposed_start_ms'], entry['shift_ms'], entry['eligible']), (0, 100, True))

    def test_cut_off_uncertain_boundary_other_words_and_open_gaps(self):
        cases = [(dict(source_retry_fragment='Vi går'), {}, 'cut_off_source'),
                 (dict(source_cut_off=True), {}, 'cut_off_source'),
                 (dict(source_context_conflict=True), {}, 'protected'),
                 (dict(pause_word_uncertain=True), {}, 'protected'),
                 (dict(source_unclear=True), {}, 'protected'),
                 (dict(break_before_578=True), {}, 'utterance_boundary'),
                 ({}, dict(open_gaps=[dict(start=9.8, end=9.9)]), 'open_gap'),
                 ({}, dict(open_gaps=[(9.7, 9.85)]), 'open_gap')]
        for changes, kwargs, reason in cases:
            with self.subTest(reason=reason, changes=changes):
                rows, spans = self.known(**changes)
                result = self.preview(rows, spans, boundaries=[], **{'open_gaps': [], **kwargs})
                self.assertEqual(result['proposals'][-1]['reason'], reason)
                self.assertEqual((result['counts']['proposed'], result['counts']['eligible']), (0, 0))
        # A gap that ends 80 ms before the moved start does not block.
        rows, spans = self.known()
        self.assertEqual(self.preview(rows, spans, boundaries=[], open_gaps=[(9.6, 9.67)])['proposals'][-1]['eligible'], True)
        # Words of another row inside the moved interval (no detected speech there).
        rows, spans = self.known()
        rows[0]['words'] = rows[0]['words'] + [dict(start=9.85, end=9.9, word='x')]
        self.assertEqual(self.preview(rows, spans, boundaries=[], open_gaps=[])['proposals'][-1]['reason'], 'other_words')

    def test_shared_id_matched_by_word_position(self):
        parts = Boundary().two_parts(gap=.6)
        parts[1]['end']=12.6
        spans = [dict(start=10.0, end=10.9), dict(start=11.6, end=12.9)]
        owners = []
        cues, _ = checked_layout(parts, 'sv', 60, ownership=owners, rescue=True)
        result = earlier_start_preview(cues, owners, parts, spans, 60, target_key='sv', boundaries=[], open_gaps=[])
        self.assertEqual([p['reason'] for p in result['proposals']], [None, 'utterance_boundary'])
        self.assertEqual(earlier_start_preview(cues, owners, parts, spans, 60)['counts']['invalid'], 1)


# ---------------------------------------------------------------- report per target and the short form budget
class Report(unittest.TestCase):
    def job_rows(self, **changes):
        rows = [dict(row(1, 5.0, 6.5, 'Hej.'), en='Hi.'), dict(row(2, 10.0, 17.92, TWO, **changes), en=TWO),
                dict(row(3, 18.0, 19.4, 'Ja.'), en='Yes.')]
        job = dict(id=1, reading_context=dict(spans=[dict(start=5.0, end=6.5), dict(start=10.0, end=17.92),
                                                     dict(start=18.0, end=19.4)], duration=40.0))
        return job, rows

    def test_balance_measured_against_the_576_division(self):
        job, rows = self.job_rows()
        rows[1]['sv']='A'*40+' och '+'B'*40+'. Kom nu, Anna.'
        frozen = copy.deepcopy((job, rows))
        report = rb.report(Display, job, rows, 'sv')
        self.assertEqual((job, rows), frozen)
        self.assertEqual((report['version'], report['status']), (rb.REPORT_VERSION, 'measured'))
        self.assertEqual(report['balance']['comparison']['status'], 'improved')
        self.assertEqual((report['balance']['rows'], report['balance']['screens']), (1, 3))
        self.assertGreater(report['balance']['moved_ms'], 0)
        self.assertEqual(report['same_id']['comparison']['status'], 'improved')
        self.assertEqual(report['stops'], dict(reference=False, computed=False))
        self.assertEqual(report['computed']['short'], 0)
        self.assertEqual(report['reference']['short'], 1)
        row2 = next(r for r in report['ids'] if r['id'] == 2)
        self.assertEqual((row2['reference_minimum_ms'],row2['divided_minimum_ms'],row2['minimum_ms'],row2['reasons']),
                         (160,149,0,[]))
        dumped = json.dumps(report, ensure_ascii=False)
        for text in ('Hej', 'staden', 'Anna', 'Yes'):
            self.assertNotIn(text, dumped)
        with patch.dict(os.environ, SUBSYNQ_SCREEN_BALANCE='0'):
            off = rb.report(Display, job, rows, 'sv')
        self.assertEqual(off['balance']['comparison']['status'], 'unchanged')
        self.assertEqual((off['balance']['enabled'], off['balance']['rows']), (False, 0))
        self.assertEqual(off['computed'], off['divided'])

    def test_uncertain_source_unchanged_and_reasons_reported(self):
        job, rows = self.job_rows(source_retry_fragment='Vi måste')
        report = rb.report(Display, job, rows, 'sv')
        self.assertEqual(report['same_id']['comparison']['status'], 'unchanged')
        self.assertEqual(report['balance']['rows'], 0)
        self.assertEqual(report['computed'], report['reference'])
        row2 = next(r for r in report['ids'] if r['id'] == 2)
        self.assertEqual(row2['reasons'], ['layout_split'])
        self.assertEqual(report['remaining'], {'layout_split': 1})

    def test_earlier_start_stays_unpublished_with_a_separate_eligible_column(self):
        job, rows = self.job_rows()
        rows[2].update(start=19.0, end=19.9, words=words(19.0, 19.9))
        job['reading_context']['spans'][-1] = dict(start=19.0, end=19.9)
        report = rb.report(Display, job, rows, 'sv')
        earlier = report['unpublished']['earlier_start']
        self.assertFalse(earlier['published'])
        self.assertEqual(earlier['version'], st.EARLIER_VERSION)
        self.assertEqual(earlier['counts']['eligible'], 0)                    # no boundary or gap information
        self.assertEqual(earlier['eligible_comparison']['status'], 'unchanged')
        self.assertIn(earlier['comparison']['status'], ('improved', 'unchanged'))
        published = rb.report(Display, job, rows, 'sv')['computed']
        known = copy.deepcopy(job)
        known['reading_context'].update(boundaries=[], open_gaps=[])
        again = rb.report(Display, known, rows, 'sv')
        self.assertEqual(again['computed'], published)


class ShortFormBudget(unittest.TestCase):
    def setUp(self):
        import worker as w
        import specialist_translation as sp
        self.w = w
        self.enterContext(patch.multiple(w, STANDARD_PIPELINE=True, REDIVIDE=False))
        self.enterContext(patch.dict(os.environ, SUBSYNQ_SHORT_FORM='1'))
        self.enterContext(patch.object(w, 'readable_display', return_value=True))
        self.enterContext(patch.object(w, 'review_paused', return_value=False))
        self.job = {'id': 15, 'reading_context': dict(spans=[{'start': 0., 'end': 1.28}], duration=1.28)}
        rows = [dict(id=4, start=0., end=1.28, source='We have to leave immediately.', source_language='en')]
        self.rows = sp.translate_rows(rows, model='test', target_key='sv', target_language='Swedish',
                                      identify_language=lambda row: 'en', cancelled=lambda: None,
                                      language_basis={4: 'specialist'},
                                      call=lambda req: dict(done_reason='stop', response='Vi måste ge oss av med en enda gång.'))

    def plan(self, rows, job=None):
        report = dict(reviews=[dict(reviewed_rows=copy.deepcopy(rows), flags=[])])
        return rb.plan(self.w, job or self.job, rows, 'sv', report, set())

    def test_uncertain_source_never_gets_a_budget(self):
        self.assertEqual(self.plan(self.rows), {4: 20})
        for key in UNCERTAIN_SOURCE_KEYS:
            with self.subTest(key=key):
                self.assertEqual(self.plan([dict(self.rows[0], **{key: True})]), {})
        # Preview information (boundaries, open gaps) never lowers the published budget.
        known = copy.deepcopy(self.job)
        known['reading_context'].update(boundaries=[], open_gaps=[])
        self.assertEqual(self.plan(self.rows, known), {4: 20})


# ---------------------------------------------------------------- measurement read back from the SRT
class Measurement(unittest.TestCase):
    def test_both_srt_measurements_agree(self):
        generator = random.Random(578)
        for _ in range(60):
            cursor, cues = 0.0, []
            for _ in range(generator.randint(1, 8)):
                ms = generator.choice((150, 199, 200, 640, 880, 999, 1000, 1001, 1080, 1199, 1200, 1201, 2500))
                cues.append((cursor, round(cursor + ms / 1000, 3), 'A' * generator.randint(1, 40)))
                cursor = round(cursor + ms / 1000 + generator.choice((.079, .08, .081, .5)), 3)
            text = format_srt(cues)
            counts, _ = written_metrics(text)
            totals = rb.measure(text, [(n,) for n in range(len(cues))])['totals']
            self.assertEqual(counts['missing_ms'], totals['minimum_ms'] + totals['characters_ms'])
            self.assertEqual(counts['worst_ms'], totals['worst_ms'])
            self.assertEqual(counts['short'], totals['short'])
            self.assertEqual([(round(a,3),round(b,3),t) for a,b,t in parse_srt(text)], cues)


if __name__ == '__main__':
    unittest.main()
