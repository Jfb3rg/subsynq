import unittest

import speech_timing as T
import specialist_translation as S
import subtitle_layout as L


def row(i, start, end, sv, speaker='Anna', language='en', **extra):
    return {'id': i, 'start': start, 'end': end, 'sv': sv, 'speaker': speaker, 'source_language': language, **extra}


def exported(rows, duration, join_short=False, spans=None):
    padded, _ = T.pad_reading_time(rows, spans if spans is not None else [{'start': 0.0, 'end': duration}], duration, readable=True)
    cues, limitations = T.checked_layout(padded, duration=duration, join_short=join_short)
    text = L.format_srt(cues)
    parsed = L.parse_srt(text)
    return padded, cues, limitations, text, parsed


class SrtInvariants(unittest.TestCase):
    def test_unknown_rows_cannot_erase_a_known_boundary(self):
        for join in (True, False):
            for gap in (0, .03, .12, .3, .499, .5, .501, 7.999, 8, 8.001):
                for spans in ([], None):
                    for who, lang in (([0, None, 1], ['de'] * 3), (['A'] * 3, ['en', None, 'fr']),
                                      ([0, 1, 2], ['fr'] * 3)):
                        rows = [row(i, 1+i*(.3+gap), 1.3+i*(.3+gap), text,
                                    speaker=who[i], language=lang[i])
                                for i, text in enumerate(('Jag vet', 'inte', 'om det stämmer'))]
                        parsed = exported(rows, 25, join, spans)[-1]
                        self.assert_clean(parsed)
                        self.assertGreaterEqual(len(parsed), 3 if who[1] == 1 else 2)
                        self.assertEqual(' '.join(t for _, _, t in parsed).split(), 'Jag vet inte om det stämmer'.split())
                        self.assertEqual(exported(rows, 25, join, spans)[-1], parsed)

    def assert_clean(self, parsed):
        self.assertIsNotNone(parsed)
        for index, (start, end, text) in enumerate(parsed):
            self.assertLess(round(start * 1000), round(end * 1000), 'nolltid')
            if index:
                self.assertGreaterEqual(round(start * 1000), round(parsed[index - 1][1] * 1000), 'överlapp')
            self.assertTrue(any(char.isalnum() for char in text), 'fristående interpunktion')


class BoundaryTests(SrtInvariants):
    def test_speaker_change_is_never_joined_at_half_and_eight_seconds(self):
        for gap in (0.0, .499, .5, .501, 7.999, 8., 8.001):
            for join_short in (False, True):
                rows = [row(1, 1.0, 1.3, 'Jag vet inte', speaker='Anna'),
                        row(2, 1.3 + gap, 3.0 + gap, 'om det stämmer', speaker='Bo')]
                _, cues, _, _, parsed = exported(rows, 20.0, join_short)
                self.assert_clean(parsed)
                self.assertEqual(len(cues), 2, (gap, join_short))
                self.assertEqual(cues[0][2], 'Jag vet inte')

    def test_language_change_is_never_joined(self):
        for join_short in (False, True):
            rows = [row(1, 1.0, 1.3, 'Jag vet inte', language='en'), row(2, 1.5, 3.0, 'om det stämmer', language='fr')]
            _, cues, _, _, _ = exported(rows, 20.0, join_short)
            self.assertEqual(len(cues), 2)

    def test_same_speaker_fragment_still_joins(self):
        rows = [row(1, 1.0, 1.3, 'Jag vet inte'), row(2, 1.5, 3.0, 'om det stämmer')]
        _, cues, _, _, _ = exported(rows, 20.0, False, spans=[])
        self.assertEqual([c[2] for c in cues], ['Jag vet inte om det stämmer'])

    def test_different_diarisation_ids_block_a_merge(self):
        self.assertEqual(T.boundary_between({'speaker': 'SPEAKER_01'}, {'speaker': 'SPEAKER_02'}), 'speaker_change')
        self.assertEqual(T.boundary_between({'speaker': 'Anna'}, {'speaker': 'Bo'}), 'speaker_change')
        self.assertEqual(T.boundary_between({'language': 'en'}, {'language': 'sv'}), 'language_change')

    def test_translation_fragment_not_linked_across_speakers(self):
        context = [{'id': 1, 'source': 'I want', 'start': 0, 'end': 1, 'speaker': 'Anna'},
                   {'id': 2, 'source': 'to go home.', 'start': 1.2, 'end': 2, 'speaker': 'Bo'}]
        positions = {1: 0, 2: 1}
        languages = {1: 'en', 2: 'en'}
        self.assertIsNone(S.fragment_of(context[0], context, positions, languages, 'en'))
        self.assertIsNone(S.fragment_of(context[1], context, positions, languages, 'en'))
        same = [dict(item, speaker='Anna') for item in context]
        self.assertEqual(S.fragment_of(same[0], same, positions, languages, 'en')[0], 'after')

    def test_hindi_danda_ends_a_sentence_for_translation(self):
        self.assertFalse(S._dangling('मैं घर।'))
        self.assertTrue(S._dangling('मैं घर'))


class WritingTests(SrtInvariants):
    def test_ordinal_date_and_short_forms_are_no_sentence_ends(self):
        self.assertFalse(L.ends_sentence('3.'))
        self.assertFalse(L.ends_sentence('Dr.'))
        self.assertTrue(L.ends_sentence('slut.'))
        self.assertTrue(L.ends_sentence('है।'))
        self.assertTrue(L.ends_sentence('です。'))
        wrapped = L.wrap_lines('Vi ses den 3. maj i Stockholm hos Dr. Lind och sedan reser vi')
        for line in wrapped.split('\n'):
            self.assertFalse(line.endswith('3.'))
            self.assertFalse(line.endswith('Dr.'))

    def test_date_fragment_joins_with_its_month(self):
        joined = L.join_fragments([(0, 1, 'Vi ses den 3.'), (1.2, 2.5, 'maj i Stockholm')])
        self.assertEqual(len(joined), 1)

    def test_leading_dots_never_stand_alone(self):
        text = '... och sedan gick vi hem till honom igen för att vila en liten stund'
        for line in L.wrap_lines(text).split('\n'):
            self.assertTrue(L.has_content(line))
        rows = [row(1, 1.0, 5.0, text)]
        _, _, _, _, parsed = exported(rows, 10.0)
        self.assert_clean(parsed)

    def test_bare_punctuation_cue_is_refused(self):
        with self.assertRaises(ValueError):
            T.checked_layout([row(1, 1.0, 2.0, '...')], duration=5.0)

    def test_hindi_danda_split(self):
        text = 'मैं कल बाज़ार गया था और वहाँ बहुत भीड़ थी। फिर मैं घर वापस आया और खाना खाया।'
        cues = L.layout_cue(0.0, 8.0, text)
        self.assertTrue(cues[0][2].replace('\n', ' ').endswith('।'))
        self.assertEqual(L.units(' '.join(c[2] for c in cues)), L.units(text))

    def test_japanese_thirteen_and_a_half_seconds(self):
        text = '今日は本当にいい天気ですね。でも明日は雨が降るそうです、傘を忘れないでください。それから駅の前で待ち合わせしましょう。'
        rows = [row(1, 10.0, 23.5, text, language='ja')]
        _, cues, limitations, srt, parsed = exported(rows, 30.0)
        self.assert_clean(parsed)
        self.assertGreater(len(cues), 1)
        self.assertEqual(''.join(c[2].replace('\n', '') for c in cues), text)
        for _, _, part in cues:
            for line in part.split('\n'):
                self.assertLessEqual(L.width(line), L.MAX_LINE)
        self.assertFalse([item for item in limitations if 'long_line' in item['kinds']])

    def test_japanese_long_cue_splits_at_every_sentence_end(self):
        text = '今日は本当にいい天気ですね。でも明日は雨が降るそうです、傘を忘れないでください。それから駅の前で待ち合わせしましょう。'
        cues = L.layout_cues([(10.0, 23.5, text)])
        self.assertEqual([c[2].replace('\n', '') for c in cues],
                         ['今日は本当にいい天気ですね。', 'でも明日は雨が降るそうです、傘を忘れないでください。', 'それから駅の前で待ち合わせしましょう。'])
        for index, (start, end, _) in enumerate(cues):
            self.assertLessEqual(end - start, L.MAXIMUM_WIDE_CUE_SECONDS)
            self.assertGreaterEqual(end - start, L.MINIMUM_PART_SECONDS)
            if index:
                self.assertEqual(start, cues[index - 1][1])
        self.assertEqual((cues[0][0], cues[-1][1]), (10.0, 23.5))
        rows = [row(1, 10.0, 23.5, text, language='ja')]
        _, exported_cues, _, _, parsed = exported(rows, 30.0)
        self.assert_clean(parsed)
        self.assertTrue(all(end - start <= 7.5 for start, end, _ in parsed), parsed)

    def test_long_japanese_without_sentence_end_is_not_split_at_a_clause(self):
        text = '明日は雨が降るそうです、傘を忘れないでください'
        self.assertEqual(L.layout_cue(0.0, 9.0, text), [(0.0, 9.0, L.wrap_lines(text))])

    def test_short_japanese_sentences_stay_one_cue(self):
        text = 'はい。そうです。'
        self.assertEqual(L.layout_cue(0.0, 3.0, text), [(0.0, 3.0, text)])

    def test_japanese_relayout_is_idempotent(self):
        text = '今日は本当にいい天気ですね。でも明日は雨が降るそうです、傘を忘れないでください。それから駅の前で待ち合わせしましょう。'
        srt = L.format_srt(L.layout_cues([(10.0, 23.5, text)]))
        self.assertIsNone(L.relayout_srt(srt))
        self.assertFalse(L.needs_relayout(srt))
        self.assertEqual(''.join(t for _, _, t in L.parse_srt(srt)), text)
        # One long Japanese line (width over 42 although fewer than 42 characters) is laid out, then stays.
        once = L.relayout_srt(L.format_srt([(10.0, 23.5, text)]))
        self.assertIsNotNone(once)
        self.assertIsNone(L.relayout_srt(once))
        self.assertNotIn(' ', ''.join(t for _, _, t in L.parse_srt(once)))

    def test_parse_keeps_space_between_latin_lines(self):
        self.assertEqual(L.parse_srt('1\n00:00:01,000 --> 00:00:02,000\nHej där\nvännen\n')[0][2], 'Hej där vännen')
        self.assertEqual(L.parse_srt('1\n00:00:01,000 --> 00:00:02,000\n東京\nTokyo\n')[0][2], '東京 Tokyo')

    def test_hindi_vowel_signs_are_inside_words(self):
        self.assertEqual(S._words('हिंदी में बात करो'), ['हिंदी', 'में', 'बात', 'करो'])
        self.assertTrue(S._dangling('हिंदी किताबें'))
        self.assertFalse(S._dangling('मैं कल बाज़ार गया'))
        self.assertEqual(S._comparable('Café हिंदी'), ['café', 'हिंदी'])
        self.assertEqual(L.width('हिंदी'), 4)          # virama/anusvara take no column; spacing vowel signs do
        self.assertEqual(L.width('é'), 1)

    def test_hindi_line_length_counts_columns_not_code_points(self):
        text = 'हिंदी में बात करो और किताबें पढ़ो ठीक है'
        self.assertGreater(len(text), L.width(text))
        self.assertLessEqual(L.width(text), L.MAX_LINE)
        self.assertEqual(L.wrap_lines(text), text)

    def test_mixed_scripts_keep_latin_and_devanagari_words_whole(self):
        self.assertEqual(L.units('Café東京へ नमस्ते東京'), ['Café', '東', '京', 'へ', 'नमस्ते', '東', '京'])
        text = '私はCaféでiPhoneを買いました。それからTokyo駅に行きました。नमस्ते東京の友達に会いました。'
        cues = L.layout_cue(0.0, 12.0, text)
        self.assertEqual(L.units(''.join(c[2].replace('\n', '') for c in cues)), L.units(text))
        for _, _, part in cues:
            self.assertNotRegex(part.replace('\n', '|'), r'Caf\|é|iPh\|one|नम\|')
            for line in part.split('\n'):
                self.assertLessEqual(L.width(line), L.MAX_LINE)
                self.assertTrue(L.has_content(line))
        srt = L.format_srt(L.layout_cues([(0.0, 12.0, text)]))
        self.assertIsNone(L.relayout_srt(srt))

    def test_latin_units_are_split(self):
        self.assertEqual(L.units('a  b\nc'), ['a', 'b', 'c'])


class ReadingTimeTests(SrtInvariants):
    def test_zero_length_nej_gets_display_time(self):
        rows = [row(1, 2.0, 2.0, 'Nej.'), row(2, 4.0, 6.0, 'Jag kommer inte.')]
        padded, cues, _, srt, parsed = exported(rows, 10.0)
        self.assert_clean(parsed)
        self.assertTrue(padded[0]['reading_time_zero_length'])
        self.assertEqual(parsed[0][0], 2.0)
        # The one-second hold after the (unmeasured) speech end is kept: the row is shown, and the remaining shortfall is reported.
        self.assertEqual(parsed[0][1], 3.0)
        self.assertEqual(padded[0]['reading_time_limit'], 'hold_cap')

    def test_zero_length_without_room_is_refused(self):
        with self.assertRaises(ValueError):
            T.pad_reading_time([row(1, 2.0, 2.0, 'Nej.'), row(2, 2.0, 3.0, 'Ja.')], [], 10.0, readable=True)

    def test_zero_length_without_padding_is_never_exported(self):
        with self.assertRaises(ValueError):
            T.checked_layout([row(1, 2.0, 2.0, 'Nej.')], duration=5.0)

    def test_short_display_reports_row_and_deficit(self):
        rows = [row(1, 1.0, 1.5, 'Det här är en ganska lång replik.'), row(2, 1.6, 3.0, 'Ja.', speaker='Bo')]
        _, _, limitations, _, _ = exported(rows, 10.0)
        short = [item for item in limitations if 'short' in item['kinds'] or 'fast' in item['kinds']]
        self.assertTrue(short)
        self.assertEqual(short[0]['ids'], [1])
        self.assertGreater(short[0]['deficit_seconds'], 0)
        self.assertEqual(short[0]['reason'], 'next_cue')

    def test_media_end_bounds_padding(self):
        rows = [row(1, 9.5, 9.7, 'Hej då allihop.')]
        padded, _, limitations, _, parsed = exported(rows, 10.0)
        self.assertLessEqual(parsed[-1][1], 10.0)
        self.assertEqual(padded[0]['reading_time_limit'], 'media_end')

    def test_export_after_millisecond_rounding_is_stable(self):
        rows = [row(1, 1.0004, 1.4006, 'Vi ses den 3. maj.'), row(2, 2.0, 2.0, 'Nej.', speaker='Bo'),
                row(3, 5.12345, 7.5, '... och sedan gick vi hem.', language='sv')]
        padded, cues, limitations, srt, parsed = exported(rows, 12.0)
        self.assert_clean(parsed)
        again, _ = T.pad_reading_time(padded, [{'start': 0.0, 'end': 12.0}], 12.0, readable=True)
        cues2, limitations2 = T.checked_layout(again, duration=12.0)
        self.assertEqual(L.format_srt(cues2), srt)
        self.assertEqual(limitations2, limitations)
        reparsed = [(s, e, t.replace('\n', ' ')) for s, e, t in parsed]
        self.assertEqual(L.parse_srt(L.format_srt(parsed)), reparsed)


if __name__ == '__main__':
    unittest.main()
