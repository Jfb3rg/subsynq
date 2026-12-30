import copy
import json
import os
import unittest
from unittest.mock import patch

import numpy as np

import reading_budget as rb
import voice_compare as vc
from speech_intervals import keep_speaker, neighbour_relations, speaker_label, speaker_relation, speaker_support
from speech_timing import (checked_layout, cue_speakers, earlier_start_preview, export_check, pad_reading_time,
                           redivide_with_reasons)
from subtitle_layout import format_srt, units, width

RATE = 16000
LONG = 'Du vet att vi inte kan stanna här, så vi går nu och tar med oss allt vi har kvar i bilen.'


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


# ---------------------------------------------------------------- synthetic voices (source-filter, de-identified)
VOWELS = [(730, 1090, 2440), (270, 2290, 3010), (300, 870, 2240), (530, 1840, 2480), (570, 840, 2410), (440, 1020, 2240)]
LOW = dict(f0=115, scale=1.0, tilt=.5)
HIGH = dict(f0=210, scale=1.17, tilt=.9)


def voice(f0, scale, seconds, seed, tilt=.5, sing=False, noise=0.0):
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    out = np.zeros(n)
    segment = int((.5 if sing else .18) * RATE)
    order = list(rng.permutation(len(VOWELS))) * 10
    phase, level = 0.0, f0
    for k, s in enumerate(range(0, n, segment)):
        e = min(n, s + segment)
        m = e - s
        formants = [f * scale for f in VOWELS[order[k]]]
        if sing:
            contour = f0 * 2 ** (rng.integers(-3, 4) / 12) * np.ones(m)
        else:
            target = f0 * 2 ** rng.normal(0, .2)
            contour = np.linspace(level, target, m)
            level = target
        ph = phase + 2 * np.pi * np.cumsum(contour) / RATE
        phase = ph[-1]
        signal = np.zeros(m)
        for h in range(1, int(4000 / contour.max())):
            fh = h * contour.mean()
            amplitude = sum(1 / (1 + ((fh - F) / (60 + .06 * F)) ** 2) for F in formants) / h ** tilt
            signal += amplitude * np.sin(h * ph)
        ramp = np.minimum(1, np.minimum(np.arange(m), m - np.arange(m)) / (.02 * RATE))
        out[s:e] = signal * (.3 + .7 * ramp)
    out /= np.abs(out).max()
    return out + noise * rng.normal(size=n)


def pair(first, second, seed, seconds=1.5, gap=.3):
    a, b = voice(seconds=seconds, seed=seed, **first), voice(seconds=seconds, seed=seed + 100, **second)
    return np.concatenate([a, np.zeros(int(gap * RATE)), b]), (0, seconds), (seconds + gap, 2 * seconds + gap)


class Display:
    @staticmethod
    def readable_display():
        return True

    @staticmethod
    def display_times(job, rows, context, key):
        return pad_reading_time(rows, context['spans'], context['duration'], target_key=key, readable=True)


# ---------------------------------------------------------------- 6.1 speaker support
class SpeakerSupport(unittest.TestCase):
    def test_zero_is_a_speaker_and_scope_binds_ids(self):
        a, b = row(1, 0, 1, 'A', speaker=0), row(2, 1.1, 2, 'B', speaker=0)
        self.assertEqual(speaker_label(0), 0)
        self.assertIsNone(speaker_label(True))
        self.assertIsNone(speaker_label(-1))
        self.assertEqual(speaker_relation(a, b), ('same', None))
        self.assertEqual(speaker_relation(a, dict(b, speaker=1)), ('different', None))
        for key in ('track', 'source_reader', 'segmentation'):
            self.assertEqual(speaker_relation(dict(a, **{key: 1}), dict(b, **{key: 2})), ('unknown', 'scope_differs'))
        self.assertEqual(speaker_relation(a, dict(b, speaker='0')), ('unknown', 'label_type'))

    def test_unknown_conflict_and_two_voices_within_one_id(self):
        a = row(1, 0, 1, 'A')
        self.assertEqual(speaker_support(a)['reason'], 'missing')
        self.assertEqual(speaker_support(dict(a, speaker='unknown'))['reason'], 'invalid_label')
        two = dict(a, words=[dict(w, speaker=n % 2) for n, w in enumerate(a['words'])])
        self.assertEqual(speaker_support(two)['reason'], 'two_voices')
        partial = dict(a, words=[dict(w, speaker=0) if n else w for n, w in enumerate(a['words'])])
        self.assertEqual(speaker_support(partial)['reason'], 'partial_words')
        labelled = dict(a, speaker=1, words=[dict(w, speaker=0) for w in a['words']])
        self.assertEqual(speaker_support(labelled)['reason'], 'conflict')
        verified = dict(a, words=[dict(w, speaker=0) for w in a['words']])
        self.assertEqual(speaker_support(verified)['basis'], 'words')
        self.assertEqual(speaker_relation(two, verified)[0], 'unknown')
        self.assertEqual([r['relation'] for r in neighbour_relations([verified, two, verified])], ['unknown', 'unknown'])

    def test_scoped_zero_survives_native_reader_change(self):
        from language_readers import timed_rows
        from speech_intervals import speaker_origin
        origin = dict(speaker_id=0, track=1, source_reader='segmenter', segmentation=1)
        region = dict(start=0., end=1., language='es', reader={'id':'whisper-spanish'}, **speaker_origin(origin))
        reading = dict(text='Hola',items=[dict(text='Hola',start=.1,end=.8)])
        result = timed_rows(reading,region)[0]
        self.assertEqual(speaker_relation(origin,result)[0], 'same')
        self.assertEqual(speaker_relation(dict(origin,segmentation=2),result)[0], 'unknown')
        self.assertNotIn('speaker',keep_speaker([origin],[{}])[0])

    def test_kept_through_split_and_region_change(self):
        before = [row(1, 0, 2, 'A B', speaker=0, track=1, source_reader='r')]
        split = [dict(id=1, start=0, end=1, sv='A'), dict(id=1, start=1, end=2, sv='B', source_language='de')]
        kept = keep_speaker(before, split)
        self.assertEqual([(r['speaker'], r['track'], r['source_reader']) for r in kept], [(0, 1, 'r')] * 2)
        self.assertEqual(speaker_relation(*kept)[0], 'same')
        changed = keep_speaker(before, [dict(id=1, start=0, end=1, sv='A', speaker=3)])
        self.assertTrue(changed[0]['speaker_conflict'])
        self.assertEqual(speaker_support(changed[0])['reason'], 'conflict')
        self.assertEqual(keep_speaker(before, [dict(id=9, sv='C')]), [dict(id=9, sv='C')])

    def test_unverified_speakers_never_move_words_between_ids(self):
        rows = [row(1, 0, .8, 'Vi går nu och sedan', speaker=0), row(2, .85, 3.0, 'tar vi bilen hem.', speaker=0)]
        spans = [dict(start=0, end=3.0)]
        for changes, reason in [(dict(speaker=1), 'speaker_change'), (dict(speaker=None), 'speaker_unknown'),
                                (dict(words=[dict(w, speaker=n % 2) for n, w in enumerate(rows[1]['words'])]),
                                 'speaker_unknown')]:
            second = {**rows[1], **changes}
            result, notes = redivide_with_reasons([rows[0], second], spans, 10)
            self.assertEqual(notes[0]['reason'], reason)
            self.assertEqual(result, [rows[0], second])
        # ID 0 on both sides is verified support: the pair is tried (no speaker reason).
        _, notes = redivide_with_reasons(rows, spans, 10)
        self.assertNotIn(notes[0]['reason'], ('speaker_unknown', 'speaker_change'))

    def test_short_pair_is_joined_only_with_verified_same_speaker(self):
        def short(i, start, end, source, text, **extra):
            return dict(id=i, start=start, end=end, source=source, sv=text, source_language='en', speaker=0,
                        reading_time_limit='next_cue',
                        words=[dict(start=start + .01, end=end - .01, word=source.split()[0])], **extra)
        rows = [short(1, 1.0, 1.15, 'No', 'Nej'), short(2, 1.2, 1.9, 'Stop', 'Sluta')]
        owners = []
        cues, limits = checked_layout(rows, 'sv', 10, ownership=owners, rescue=True)
        self.assertEqual(len(cues), 1)
        self.assertEqual(export_check(format_srt(cues), rows, 'sv', owners, 10, cues=cues, limits=limits)['blocked'], 0)
        rows[1]['words'] = [dict(rows[1]['words'][0], speaker=1)]     # word label conflicts with row label
        owners = []
        cues, limits = checked_layout(rows, 'sv', 10, ownership=owners, rescue=True)
        self.assertEqual(len(cues), 2)

    def test_screen_relations_and_dialogue_dash_measured(self):
        rows = [row(1, 0, 1.5, '- Kom.', speaker=0), row(2, 1.6, 3, 'Nu.', speaker=0), row(3, 3.1, 4.5, 'Ja.')]
        owners = []
        cues, _ = checked_layout(rows, 'sv', 10, ownership=owners, rescue=True)
        result = cue_speakers(cues, owners, rows)
        self.assertEqual([p['relation'] for p in result['pairs']], ['same', 'unknown'])
        self.assertEqual(result['dash_without_support'], 1)


# ---------------------------------------------------------------- 6.3 division of one source row
class SameIdDivision(unittest.TestCase):
    def layout(self, rows, **kwargs):
        notes, owners = [], []
        cues, limits = checked_layout(rows, 'sv', 60, ownership=owners, rescue=True, notes=notes, **kwargs)
        return cues, notes, owners

    def test_lower_largest_deficit_same_words_and_outer_times(self):
        rows = [row(0, 5.0, 6.5, 'Hej.'), row(1, 10.0, 13.0, LONG), row(2, 13.1, 14.6, 'Ja.')]
        before, _, _ = self.layout(rows, same_id=False)
        after, notes, owners = self.layout(rows)
        self.assertEqual(notes[0]['outcome'], 'redivided')
        self.assertEqual((notes[0]['before'], notes[0]['after']), ([0, 1336, 2501], [0, 1250, 2500]))
        self.assertEqual(sum((units(t) for _, _, t in after), []), sum((units(t) for _, _, t in before), []))
        self.assertEqual(len(after), len(before))
        self.assertEqual((after[0], after[-1]), (before[0], before[-1]))     # neighbours unchanged
        self.assertEqual((after[1][0], after[2][1]), (10.0, 13.0))           # speech start and row end unchanged
        self.assertEqual(owners, [(0,), (1,), (1,), (2,)])
        for _, _, text in after:
            self.assertLessEqual(len(text.split('\n')), 2)
            self.assertTrue(all(width(line) <= 42 for line in text.split('\n')))

    def test_equal_result_keeps_original(self):
        rows = [row(1, 10.0, 12.4, 'Nej, det tror jag inte alls på. Vi måste åka härifrån nu innan det blir mörkt och kallt.')]
        before, _, _ = self.layout(rows, same_id=False)
        after, notes, _ = self.layout(rows)
        self.assertEqual(after, before)
        self.assertEqual((notes[0]['outcome'], notes[0]['reason']), ('kept', 'no_better_division'))

    def test_blocked_rows(self):
        base = row(1, 10.0, 13.0, LONG)
        cases = [(dict(words=[dict(w, speaker=n % 2) for n, w in enumerate(base['words'])]), 'speaker_change'),
                 (dict(words=None), 'no_word_times'),
                 (dict(source='w0 w1', words=[dict(base['words'][0], end=10.1), dict(base['words'][1], start=10.7, end=12.9)]), 'pause'),
                 (dict(sv='- ' + LONG), 'dialogue_or_format'),
                 (dict(locked=True), 'protected'),
                 (dict(source_unclear=True), 'protected')]
        reference, _, _ = self.layout([base], same_id=False)
        for changes, reason in cases:
            with self.subTest(reason=reason):
                rows = [{**base, **changes}]
                after, notes, _ = self.layout(rows)
                self.assertEqual(notes[0]['reason'], reason)
                self.assertEqual(after, self.layout(rows, same_id=False)[0])
        # Unknown speaker is no obstacle inside one ID; verified same speaker neither.
        self.assertEqual(self.layout([dict(base, speaker=0)])[1][0]['outcome'], 'redivided')
        self.assertNotEqual(self.layout([base])[0], reference)

    def test_switch_and_right_to_left_order(self):
        with patch.dict(os.environ, SUBSYNQ_SAME_ID_DIVISION='0'):
            self.assertEqual(self.layout([row(1, 10.0, 13.0, LONG)])[1], [])
        rtl = 'אנחנו לא יכולים להישאר כאן, אז אנחנו הולכים עכשיו ולוקחים איתנו את כל מה שנשאר במכונית.'
        cues, notes, _ = self.layout([row(1, 10.0, 13.0, rtl)])
        self.assertEqual(sum((units(t) for _, _, t in cues), []), rtl.split())
        for _, _, text in cues:
            self.assertTrue(all(width(line) <= 42 for line in text.split('\n')))
        wide = '私たちはここにいられないので、今すぐ車に残っているものを全部持って出発しなければなりません。それから家に帰ります。'
        _, notes, _ = self.layout([row(1, 10.0, 13.0, wide)])
        self.assertTrue(all(n['reason'] == 'wide_script' for n in notes))


# ---------------------------------------------------------------- 6.4 earlier start, preview only
class EarlierStart(unittest.TestCase):
    def preview(self, rows, spans, **kwargs):
        owners = []
        cues, _ = checked_layout(rows, 'sv', 60, ownership=owners, rescue=True, same_id=False)
        frozen = copy.deepcopy((cues, rows))
        result = earlier_start_preview(cues, owners, rows, spans, 60, **kwargs)
        self.assertEqual((cues, rows), frozen)                     # never changes a screen or a row
        self.assertFalse(result['published'])
        return result

    def test_bounded_by_250_deficit_previous_screen_and_speech(self):
        for previous_end, shift in [(9.5, 250), (9.67, 250), (9.75, 170), (9.9, 20), (9.92, 0), (9.95, 0)]:
            with self.subTest(previous_end=previous_end):
                rows = [row(1, 8.0, previous_end, 'Förra repliken.'), row(2, 10.0, 10.9, 'Vi går nu.')]
                spans = [dict(start=8.0, end=min(previous_end, 9.0)), dict(start=10.0, end=10.9)]
                entry = self.preview(rows, spans)['proposals'][-1]
                self.assertEqual(entry['shift_ms'], shift)
                self.assertEqual(entry['status'], 'proposed' if shift else 'blocked')
                if shift:
                    self.assertEqual(entry['deficit_after_ms'], 300 - shift)
                    self.assertEqual(entry['proposed_start_ms'], 10000 - shift)
        # Never more than the cue's own deficit.
        rows = [row(1, 10.0, 11.1, 'Vi går nu.')]
        self.assertEqual(self.preview(rows, [dict(start=10.0, end=11.1)])['proposals'][0]['shift_ms'], 100)

    def test_blocked_reasons(self):
        rows = [row(1, 5.0, 6.5, 'Förra repliken.'), row(2, 10.0, 11.0, 'Vi går nu.')]
        speech = [dict(start=5.0, end=6.5), dict(start=10.0, end=11.0)]
        cases = [(rows, [*speech, dict(start=9.95, end=10.2)], {}, 'audio_not_free'),
                 (rows, speech, dict(boundaries=[10.0]), 'clip_boundary'),
                 (rows, [], {}, 'no_speech_evidence'),
                 ([rows[0], dict(rows[1], source_language='de')], speech, {}, 'language_boundary'),
                 ([dict(rows[0], speaker=0), dict(rows[1], speaker=1)], speech, {}, 'speaker_boundary'),
                 ([rows[0], dict(rows[1], timing_disputed=True)], speech, {}, 'protected')]
        for rows_, spans, kwargs, reason in cases:
            with self.subTest(reason=reason):
                result = self.preview(rows_, spans, **kwargs)
                self.assertEqual(result['proposals'][-1]['reason'], reason)
                self.assertEqual(result['counts']['proposed'], 0)
        # A seam far enough before the start only limits the shift.
        limited = self.preview(rows, speech, boundaries=[9.85])['proposals'][-1]
        self.assertEqual(limited['proposed_start_ms'], 9930)


# ---------------------------------------------------------------- 6.2 local acoustic comparison, measurement only
class Acoustic(unittest.TestCase):
    def test_unknown_for_short_noise_singing_overlap_channel_support_and_distance(self):
        rng = np.random.default_rng(7)
        clean = voice(seconds=1.5, seed=1, **LOW)
        other = voice(seconds=1.5, seed=9, **HIGH)
        other *= np.sqrt((clean ** 2).mean() / (other ** 2).mean())       # two voices at the same level
        gap = np.zeros(int(.3 * RATE))
        stereo = np.zeros((len(clean) * 2 + len(gap), 2))
        stereo[:len(clean), 0] = clean
        stereo[len(clean) + len(gap):, 1] = voice(seconds=1.5, seed=2, **LOW)
        cases = [
            (np.concatenate([clean[:int(.4 * RATE)], gap, clean]), (0, .4), (.7, 2.2), {}, 'short'),
            (np.concatenate([rng.normal(size=24000), gap, rng.normal(size=24000)]), (0, 1.5), (1.8, 3.3), {}, 'noise'),
            (np.concatenate([voice(seconds=1.5, seed=1, sing=True, **LOW), gap,
                             voice(seconds=1.5, seed=2, sing=True, **LOW)]), (0, 1.5), (1.8, 3.3), {}, 'singing'),
            (np.concatenate([clean + other, gap, clean]), (0, 1.5), (1.8, 3.3), {}, 'overlap'),
            (stereo, (0, 1.5), (1.8, 3.3), {}, 'channel_change'),
            (pair(LOW, LOW, 1)[0], (0, 1.5), (1.8, 3.3), dict(supported=(True, False)), 'no_support'),
            (np.concatenate([clean, np.zeros(3 * RATE), clean]), (0, 1.5), (4.5, 6.0), {}, 'not_nearby'),
            (np.full(RATE * 4, np.nan), (0, 1.5), (1.8, 3.3), {}, 'invalid_audio'),
        ]
        for signal, first, second, kwargs, reason in cases:
            with self.subTest(reason=reason):
                result = vc.compare(signal, RATE, first, second, **kwargs)
                self.assertEqual((result['relation'], result['reason']), ('unknown', reason))
                self.assertFalse(result['published'])

    def test_calibrated_on_separate_voices_and_evaluated_on_independent_episodes(self):
        def ratios(seeds):
            for seed in seeds:
                for truth, a, b in (('same', LOW, LOW), ('same', HIGH, HIGH), ('different', LOW, HIGH)):
                    signal, first, second = pair(a, b, seed)
                    yield vc.compare(signal, RATE, first, second).get('ratio'), truth
        calibration = list(ratios(range(4)))
        thresholds = vc.calibrate(calibration)
        self.assertLess(thresholds['same_max'], min(r for r, t in calibration if t == 'different'))
        independent = [(vc.decide(r, thresholds['same_max'], thresholds['different_min']), t) for r, t in ratios(range(4, 8))]
        report = vc.evaluate(independent)
        self.assertEqual(report['false_merge'], 0)
        self.assertEqual((report['same_pairs'], report['different_pairs']), (8, 4))
        self.assertEqual(report['missed'], sum(m != 'same' for m, t in independent if t == 'same'))
        self.assertGreater(sum(m == 'different' for m, t in independent if t == 'different'), 0)
        self.assertIsNone(vc.calibrate([(1.0, 'same')]))

    def test_no_profile_kept_between_calls_and_rows_unchanged(self):
        signal, first, second = pair(LOW, HIGH, 3)
        once = vc.compare(signal, RATE, first, second)
        vc.compare(*pair(HIGH, HIGH, 5)[:1], RATE, first, second)
        self.assertEqual(vc.compare(signal, RATE, first, second), once)
        rows = [dict(id=1, start=0, end=1.5, words=words(0, 1.5), speaker=0),
                dict(id=2, start=1.8, end=3.3, words=words(1.8, 3.3), speaker=0)]
        frozen = copy.deepcopy(rows)
        result = vc.measure_neighbours(rows, signal, RATE)
        self.assertEqual(rows, frozen)
        self.assertFalse(result['published'])
        self.assertEqual(result['pairs'][0]['verified'], 'same')     # verified support reported apart from acoustics

    def test_evaluate_counts_separately(self):
        report = vc.evaluate([('same', 'different'), ('unknown', 'same'), ('different', 'same'), ('same', 'same')])
        self.assertEqual((report['false_merge'], report['missed'], report['false_split'], report['unknown']), (1, 2, 1, 1))
        self.assertEqual(report['unknown_share'], .25)


# ---------------------------------------------------------------- 6.5 measurement and the unchanged export protection
class Measurement(unittest.TestCase):
    def test_need_minimum_and_characters_from_srt(self):
        for ms in (1, 20, 80, 180, 199, 200, 201, 1199, 1200, 1201, 2000):
            for chars in (16, 19, 20, 32, 33):
                with self.subTest(ms=ms, chars=chars):
                    text = format_srt([(1, 1 + ms / 1000, '<i>' + 'A' * chars + '</i>')])
                    totals = rb.measure(text, [(1,)])['totals']
                    need = max(1200, -(-chars * 1000 // 16))
                    self.assertEqual(totals['minimum_ms'], max(0, 1200 - ms))
                    self.assertEqual(totals['minimum_ms'] + totals['characters_ms'], max(0, need - ms))
                    self.assertEqual(totals['extreme'], ms < 200)
        self.assertEqual(rb.need_ms('A' * 32), 2000)
        self.assertEqual(rb.need_ms('A' * 33), 2063)

    def test_export_protection_unchanged(self):
        def rows_for(times):
            return [dict(id=n, start=a, end=b, source='No', sv='Nej', words=[dict(start=a, end=b, word='No')])
                    for n, (a, b) in enumerate(times)]
        for ms in (0, -20):
            rows = rows_for([(1.0, 1.0 + ms / 1000)])
            cues = [(1.0, 1.0 + ms / 1000, 'Nej')]
            with self.assertRaises(ValueError):
                export_check(format_srt(cues), rows, 'sv', [(0,)], 10, cues=cues)
        for gap, reason in [(79, 'extreme_sequence'), (80, 'extreme_sequence'), (81, 'extrem_kort')]:
            times = [(1.0, 1.15), (1.15 + gap / 1000, 1.3 + gap / 1000)]
            cues = [(a, b, 'Nej') for a, b in times]
            check = export_check(format_srt(cues), rows_for(times), 'sv', [(0,), (1,)], 10, cues=cues)
            self.assertEqual({e['reason'] for e in check['events']}, {reason})
            self.assertEqual(check['blocked'], int(reason != 'extrem_kort'))
        # A short supported exclamation alone is allowed with a warning; a shared or unsupported one stops.
        rows = rows_for([(1.0, 1.15)])
        cues = [(1.0, 1.15, 'Nej')]
        self.assertEqual(export_check(format_srt(cues), rows, 'sv', [(0,)], 10, cues=cues)['blocked'], 0)
        rows[0]['source'] = 'Yes'
        self.assertEqual(export_check(format_srt(cues), rows, 'sv', [(0,)], 10, cues=cues)['blocked'], 1)
        # Media end stays an error when the speech did not reach it.
        with self.assertRaises(ValueError):
            checked_layout([dict(row(1, 9.0, 10.5, 'Hej.'), reading_time_source_end=9.8)], 'sv', 10.2)

    def test_compare_strict_improvement(self):
        def m(cues, owners=((1,), (1,), (2,))):
            return rb.measure(format_srt(cues), list(owners))
        base = m([(0, .4, 'Hej'), (.4, 2.0, 'där borta.'), (2.1, 3.0, 'Ja.')])
        better = m([(0, 1.0, 'Hej'), (1.0, 2.0, 'där borta.'), (2.1, 3.0, 'Ja.')])
        self.assertEqual(rb.compare(base, better)['status'], 'improved')
        self.assertEqual(rb.compare(better, base)['reasons'], ['worse_neighbour'])
        self.assertEqual(rb.compare(base, base)['status'], 'unchanged')
        later = m([(0, 1.0, 'Hej'), (1.0, 2.0, 'där borta.'), (2.2, 3.0, 'Ja.')])
        self.assertEqual(rb.compare(base, later)['reasons'], ['sync', 'worse_neighbour'])
        lost = m([(0, 1.0, 'Hej'), (1.0, 2.0, 'där.'), (2.1, 3.0, 'Ja.')])
        self.assertIn('coverage', rb.compare(base, lost)['reasons'])
        self.assertEqual(rb.compare(base, better, blocked=(False, True))['reasons'], ['new_stop'])
        earlier = m([(0, .4, 'Hej'), (.4, 2.0, 'där borta.'), (2.08, 3.0, 'Ja.')])
        self.assertEqual(rb.compare(base, earlier)['reasons'], ['sync'])
        self.assertEqual(rb.compare(base, earlier, allowed_shift_ms=250)['status'], 'improved')
        # The same source ID is compared even when its number of screens changes.
        joined = m([(0, 2.0, 'Hej där borta.'), (2.1, 3.0, 'Ja.')], ((1,), (2,)))
        result = rb.compare(base, joined)
        self.assertEqual((result['before']['screens'], result['after']['screens'], result['status']), (3, 2, 'improved'))

    def test_report_per_target_without_text_or_side_effects(self):
        rows = [dict(row(1, 5.0, 6.0, 'Hej.'), en='Hi.'), dict(row(2, 10.0, 13.0, LONG), en=LONG.replace('å', 'a')),
                dict(row(3, 13.6, 14.4, 'Ja.'), en='Yes.')]
        job = dict(id=1, reading_context=dict(spans=[dict(start=5.0, end=6.0), dict(start=10.0, end=13.0),
                                                     dict(start=13.6, end=14.4)], duration=30.0))
        # Padding reaches 13.52 s; the row's two screens keep the same total but a lower largest shortage.
        frozen = copy.deepcopy((job, rows))
        signal = np.concatenate([np.zeros(10 * RATE), voice(seconds=3.0, seed=1, **LOW), np.zeros(int(.6 * RATE)),
                                 voice(seconds=.8, seed=2, **LOW), np.zeros(16 * RATE)])
        reports = {key: rb.report(Display, job, rows, key, audio=(signal, RATE)) for key in ('sv', 'en')}
        self.assertEqual((job, rows), frozen)
        sv = reports['sv']
        self.assertEqual(sv['status'], 'measured')
        self.assertEqual(sv['same_id']['comparison']['status'], 'improved')
        self.assertEqual(sv['stops'], dict(reference=False, computed=False))
        self.assertLess(max(n['after'][1] for n in sv['same_id']['notes'] if n['outcome'] == 'redivided'),
                        max(n['before'][1] for n in sv['same_id']['notes'] if n['outcome'] == 'redivided'))
        earlier = sv['unpublished']['earlier_start']
        self.assertFalse(earlier['published'])
        self.assertIn(earlier['comparison']['status'], ('improved', 'unchanged'))
        row3 = next(r for r in sv['ids'] if r['id'] == 3)
        self.assertLessEqual(row3['unpublished_minimum_ms'], row3['minimum_ms'])
        self.assertFalse(sv['unpublished']['acoustic']['published'])
        self.assertEqual(reports['en']['target'], 'en')
        dumped = json.dumps(reports, ensure_ascii=False)
        for text in ('Hej', 'stanna', 'Yes', 'bilen'):
            self.assertNotIn(text, dumped)
        self.assertEqual(rb.report(Display, dict(job, reading_context={}), rows, 'sv')['status'], 'skipped')

    def test_budget_preview_uses_the_export_layout(self):
        rows = [row(1, 10.0, 13.0, LONG)]
        job = dict(id=1, reading_context=dict(spans=[dict(start=10.0, end=13.0)], duration=30.0))
        owners = []
        shown = Display.display_times(job, copy.deepcopy(rows), job['reading_context'], 'sv')[0]
        cues, _ = checked_layout(shown, 'sv', 30.0, ownership=owners, rescue=True,
                                 join_short=os.getenv('SUBSYNQ_JOIN_SHORT') == '1')
        _, preview_owners, _, every = rb.preview(Display, job, rows, 'sv')
        self.assertEqual(preview_owners, owners)
        self.assertEqual(len(every), len(cues))


if __name__ == '__main__':
    unittest.main()
