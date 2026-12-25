import copy
import json
import unittest

import utterance_boundaries as ub
from asr_windows import validate_episode_segments
from language_readers import READERS, offsets_hold, timed_rows

LEFT = [('Come', .0, .3), ('here', .35, .6), ('right', .65, .9), ('now', .95, 1.2)]
RIGHT = [('we', .0, .24), ('leave', .29, .54), ('at', .59, .69), ('dawn', .74, 1.04), ('tomorrow', 1.09, 1.74)]
BASE = 10.0
SECOND = 8.0                                # the second reading's clip starts 2 s earlier: other window, own times


def reader(language='en'):
    return dict(READERS.get(language) or {'id': f'reader-{language}', 'kind': 'whisper', 'language': language, 'name': language})


def region(start=0.0, end=40.0, language='en', **extra):
    return {'start': start, 'end': end, 'language': language, 'reader': reader(language), **extra}


def reading(words, text=None, offset=0.0, shift=0.0):
    items = [{'text': t, 'start': round(a - offset + shift, 4), 'end': round(b - offset + shift, 4)} for t, a, b in words]
    return {'text': text if text is not None else ' '.join(t for t, _, _ in words), 'items': items}


def timeline(gap, left=LEFT, right=RIGHT, base=BASE):
    first = [(t, base + a, base + b) for t, a, b in left]
    start = first[-1][2] + gap
    return first + [(t, start + a, start + b) for t, a, b in right]


def primary(words, language='en', **row_extra):
    rows = timed_rows(reading(words), region(language=language))
    for row in rows:
        row.update(row_extra)
    return rows


def maps(words, cut=3, pad=.05):
    a, b = words[0][1], words[cut][2]
    c, d = words[cut + 1][1], words[-1][2]
    return {'speech': [{'start': a - pad, 'end': b + pad}, {'start': c - pad, 'end': d + pad}],
            'strict_speech': [{'start': a, 'end': b}, {'start': c, 'end': d}]}


def record(words, text, start=SECOND, end=SECOND + 10, language='en', shift=.02, **extra):
    return {'start': start, 'end': end, 'owner_start': start + 1, 'owner_end': end - 1, 'language': language,
            'reader': reader(language), 'status': 'timed', 'timed_reading': reading(words, text, offset=start, shift=shift), **extra}


def stop(words, cut=3, mark='.', capital=True):
    result = []
    for i, (t, a, b) in enumerate(words):
        if i == cut:
            t += mark
        if i == cut + 1 and capital:
            t = t[:1].upper() + t[1:]
        if i == len(words) - 1:
            t += '.'
        result.append((t, a, b))
    return result


def text_of(words):
    return ' '.join(t for t, _, _ in words)


def case(gap=.96, second=True, **row_extra):
    words = timeline(gap)
    rows = primary(words, **row_extra)
    plan = {'readings': [record(stop(words), text_of(stop(words)))] if second else []}
    return words, rows, maps(words), plan


def triples(rows):
    return [(w['text'], w['start'], w['end']) for row in rows for w in row['asr_words']]


class SourceSplit(unittest.TestCase):
    def test_960_ms_with_second_reading_sentence_end_splits_once(self):
        words, rows, routing, plan = case()
        self.assertEqual(len(rows), 1)
        neighbour = {'start': 30.0, 'end': 31.0, 'source': 'Later.', 'source_reader': 'x', 'source_language': 'en',
                     'asr_words': [{'text': 'Later.', 'start': 30.0, 'end': 31.0}]}
        rows.append(neighbour)
        original, before = rows[0], copy.deepcopy(rows)
        same_list = rows
        counts = ub.split_rows(rows, routing, plan)
        self.assertIs(rows, same_list)
        self.assertIs(rows[-1], neighbour)                         # an untouched row keeps its identity
        self.assertEqual(counts['split'], 1)
        self.assertEqual(counts['uncertain'], 0)
        self.assertEqual(counts['rows_split'], 1)
        self.assertEqual(counts['rows_added'], 1)
        self.assertTrue(all(type(v) is int for v in counts.values()))
        first, second = rows[0], rows[1]
        self.assertEqual(first['source'], 'Come here right now')
        self.assertEqual(second['source'], 'we leave at dawn tomorrow')
        self.assertNotIn('break_before_578', first)
        self.assertIs(second['break_before_578'], True)
        self.assertEqual(second['utterance_boundary_578'], {'reason': 'sentence_end', 'gap_ms': 960, 'kind': 'source'})
        self.assertEqual(first['utterance_parent_578']['key'], second['utterance_parent_578']['key'])
        self.assertEqual(first['utterance_parent_578']['words'], [0, 4])
        self.assertEqual(second['utterance_parent_578']['words'], [4, 9])
        self.assertEqual((first['start'], second['end']), (original['start'], original['end']))
        self.assertEqual(second['start'], round(words[4][1], 3))
        self.assertTrue(all(offsets_hold(r) for r in rows[:2]))
        self.assertEqual(triples(rows), triples(before))          # no word lost, doubled or moved over the boundary
        for part in rows[:2]:
            self.assertEqual(part['source_reader'], original['source_reader'])
            self.assertEqual(part['source_language'], 'en')
            self.assertNotEqual(part['asr_source_sha256'], original['asr_source_sha256'])
        validate_episode_segments(rows)
        diagnosis = plan['utterance_boundaries']
        self.assertEqual(diagnosis['counts'], counts)
        self.assertEqual([d['status'] for d in diagnosis['decisions']], ['split'])
        self.assertEqual(diagnosis['decisions'][0]['gap_ms'], 960)
        self.assertNotIn('Come', json.dumps(diagnosis))             # times, ids and codes only
        again = copy.deepcopy(rows)
        counts2 = ub.split_rows(rows, routing, plan)
        self.assertEqual(rows, again)                               # idempotent
        self.assertEqual(counts2['split'], 0)

    def test_960_ms_without_evidence_is_an_observation(self):
        _, rows, routing, plan = case(second=False)
        before = copy.deepcopy(rows)
        counts = ub.split_rows(rows, routing, plan)
        self.assertEqual(rows, before)
        self.assertEqual((counts['split'], counts['uncertain'], counts['candidates']), (0, 1, 1))
        self.assertEqual(plan['utterance_boundaries']['decisions'][0]['reason'], 'no_second_reading')

    def test_second_reading_without_sentence_end(self):
        words, rows, routing, _ = case(second=False)
        plan = {'readings': [record(words, text_of(words))]}
        ub.split_rows(rows, routing, plan)
        self.assertEqual(len(rows), 1)
        self.assertEqual(plan['utterance_boundaries']['decisions'][0]['reason'], 'no_sentence_end')

    def test_comma_in_second_reading_is_no_sentence_end(self):
        words, rows, routing, _ = case(second=False)
        heard = stop(words, mark=',', capital=False)
        plan = {'readings': [record(heard, text_of(heard))]}
        ub.split_rows(rows, routing, plan)
        self.assertEqual(len(rows), 1)
        self.assertEqual(plan['utterance_boundaries']['decisions'][0]['reason'], 'no_sentence_end')

    def test_changed_word_sequence_gives_no_split(self):
        words, rows, routing, _ = case(second=False)
        heard = stop(words)
        heard[1] = ('there', heard[1][1], heard[1][2])
        plan = {'readings': [record(heard, text_of(heard))]}
        ub.split_rows(rows, routing, plan)
        self.assertEqual(len(rows), 1)
        self.assertEqual(plan['utterance_boundaries']['decisions'][0]['reason'], 'changed_words')

    def test_word_at_another_time_gives_no_split(self):
        words, rows, routing, _ = case(second=False)
        heard = stop(words)
        plan = {'readings': [record(heard, text_of(heard), shift=.4)]}
        ub.split_rows(rows, routing, plan)
        self.assertEqual(len(rows), 1)
        self.assertIn(plan['utterance_boundaries']['decisions'][0]['reason'], ('changed_words',))

    def test_two_second_readings_that_disagree_give_conflict(self):
        words, rows, routing, _ = case(second=False)
        plan = {'readings': [record(stop(words), text_of(stop(words))),
                             record(words, text_of(words), start=9.0, end=19.0, shift=.01)]}
        ub.split_rows(rows, routing, plan)
        self.assertEqual(len(rows), 1)
        self.assertEqual(plan['utterance_boundaries']['decisions'][0]['reason'], 'conflict')

    def test_two_agreeing_second_readings_split(self):
        words, rows, routing, _ = case(second=False)
        plan = {'readings': [record(stop(words), text_of(stop(words))),
                             record(stop(words), text_of(stop(words)), start=9.0, end=19.0, shift=.01)]}
        counts = ub.split_rows(rows, routing, plan)
        self.assertEqual((len(rows), counts['split'], counts['second_readings']), (2, 1, 2))

    def test_own_reading_is_never_a_second_reading(self):
        words, rows, routing, _ = case(second=False)
        own = record(stop(words), text_of(stop(words)), rows=[rows[0]])
        ub.split_rows(rows, routing, {'readings': [own]})
        self.assertEqual(len(rows), 1)

    def test_second_reading_in_another_language_is_not_evidence(self):
        words, rows, routing, _ = case(second=False)
        plan = {'readings': [record(stop(words), text_of(stop(words)), language='sv')]}
        ub.split_rows(rows, routing, plan)
        self.assertEqual(plan['utterance_boundaries']['decisions'][0]['reason'], 'no_second_reading')

    def test_second_reading_that_does_not_cover_the_row(self):
        words, rows, routing, _ = case(second=False)
        plan = {'readings': [record(stop(words), text_of(stop(words)), start=11.0, end=21.0)]}
        ub.split_rows(rows, routing, plan)
        self.assertEqual(plan['utterance_boundaries']['decisions'][0]['reason'], 'no_second_reading')

    def test_rejected_or_untimed_reading_is_not_evidence(self):
        words, rows, routing, _ = case(second=False)
        bad = record(stop(words), text_of(stop(words)))
        bad['timed_reading']['items'][2]['start'] = -1             # invalid native time
        untimed = record(stop(words), text_of(stop(words)), status='timing_rejected')
        counts = ub.split_rows(rows, routing, {'readings': [bad, untimed]})
        self.assertEqual((len(rows), counts['unusable_readings']), (1, 1))

    def test_lower_case_after_full_stop_is_continuing_grammar(self):
        words, rows, routing, _ = case(second=False)
        heard = stop(words, capital=False)
        plan = {'readings': [record(heard, text_of(heard))]}
        counts = ub.split_rows(rows, routing, plan)
        self.assertEqual((len(rows), counts['protected']), (1, 1))
        self.assertEqual(plan['utterance_boundaries']['decisions'][0]['reason'], 'grammar')


class Thresholds(unittest.TestCase):
    def outcome(self, gap):
        words, rows, routing, plan = case(gap=gap)
        counts = ub.split_rows(rows, routing, plan)
        return len(rows), counts

    def test_499_500_501(self):
        self.assertEqual(self.outcome(.499)[0], 1)
        self.assertEqual(self.outcome(.499)[1]['candidates'], 0)
        self.assertEqual(self.outcome(.5)[0], 1)
        self.assertEqual(self.outcome(.5)[1]['candidates'], 0)
        self.assertEqual(self.outcome(.501)[0], 2)

    def test_1199_1200_1201(self):
        self.assertEqual(self.outcome(1.199)[0], 2)

        for gap in (1.2, 1.201):
            words = timeline(gap)
            self.assertEqual(len(primary(words)), 2)
            row = {'start': words[0][1], 'end': words[-1][2], 'source': text_of(words), 'source_reader': 'r',
                   'source_language': 'en', 'asr_words': [{'text': t, 'start': a, 'end': b} for t, a, b in words]}
            rows = [row]
            plan = {'readings': [record(stop(words), text_of(stop(words)))]}
            counts = ub.split_rows(rows, maps(words), plan)
            self.assertEqual((len(rows), counts['pause_rule'], counts['candidates']), (1, 1, 0))

    def test_counter_invariant(self):
        for gap in (.3, .499, .5, .501, .7, .96, 1.199):
            for second in (True, False):
                words, rows, routing, plan = case(gap=gap, second=second)
                counts = ub.split_rows(rows, routing, plan)
                self.assertEqual(counts['candidates'], counts['split'] + counts['uncertain'])


class SpeechMaps(unittest.TestCase):
    def reason(self, routing):
        words, rows, _, plan = case()
        ub.split_rows(rows, routing, plan)
        decisions = plan['utterance_boundaries']['decisions']
        return len(rows), decisions[0]['reason'] if decisions else None

    def test_missing_map(self):
        words = timeline(.96)
        for key in ('speech', 'strict_speech'):
            routing = maps(words)
            routing[key] = []
            self.assertEqual(self.reason(routing), (1, 'missing_speech_map'))
        self.assertEqual(self.reason({}), (1, 'missing_speech_map'))

    def test_speech_inside_the_pause(self):
        words = timeline(.96)
        routing = maps(words)
        routing['strict_speech'].insert(1, {'start': 11.5, 'end': 11.8})
        routing['speech'].insert(1, {'start': 11.5, 'end': 11.8})
        self.assertEqual(self.reason(routing), (1, 'speech_in_pause'))

    def test_bridged_pause_in_both_maps(self):
        words = timeline(.96)
        routing = {key: [{'start': words[0][1] - .05, 'end': words[-1][2] + .05}] for key in ('speech', 'strict_speech')}
        self.assertEqual(self.reason(routing), (1, 'pause_not_free'))

    def test_maps_that_disagree(self):
        words = timeline(.96)
        routing = maps(words)
        routing['speech'] = [{'start': words[0][1] - .05, 'end': words[-1][2] + .05}]
        self.assertEqual(self.reason(routing), (1, 'conflicting_speech_maps'))

    def test_no_support_on_one_side(self):
        words = timeline(.96)
        routing = maps(words)
        routing['strict_speech'] = routing['strict_speech'][:1]
        self.assertEqual(self.reason(routing), (1, 'no_speech_support'))

    def test_padding_that_touches_the_words_keeps_the_pause_free(self):
        words = timeline(.96)
        routing = maps(words, pad=.3)
        self.assertEqual(self.reason(routing), (2, 'sentence_end'))


class Protected(unittest.TestCase):
    def run_words(self, left_word, right_word='we', language='en', mark='.', **row_extra):
        left = LEFT[:-1] + [(left_word, .95, 1.2)]
        right = [(right_word, .0, .24)] + RIGHT[1:]
        words = timeline(.96, left=left, right=right)
        rows = primary(words, language=language, **row_extra)
        heard = stop(words, mark=mark)
        plan = {'readings': [record(heard, text_of(heard), language=language)]}
        counts = ub.split_rows(rows, maps(words), plan)
        decisions = plan['utterance_boundaries']['decisions']
        return len(rows), (decisions[0]['reason'] if decisions else None), counts

    def test_title_abbreviation_number_name_grammar(self):
        self.assertEqual(self.run_words('Mr')[:2], (1, 'title'))
        self.assertEqual(self.run_words('U.S')[:2], (1, 'abbreviation'))
        self.assertEqual(self.run_words('J')[:2], (1, 'abbreviation'))   # 'J.' in the second reading is an initial
        self.assertEqual(self.run_words('1999')[:2], (1, 'number'))
        self.assertEqual(self.run_words('Paris', right_word='Texas')[:2], (1, 'name'))
        self.assertEqual(self.run_words('the')[:2], (1, 'grammar'))

    def test_quotation_left_open(self):
        left = [('He', .0, .2), ('said', .25, .5), ('"come', .55, .8), ('now', .95, 1.2)]
        words = timeline(.96, left=left)
        rows = primary(words)
        heard = stop(words)
        plan = {'readings': [record(heard, text_of(heard))]}
        ub.split_rows(rows, maps(words), plan)
        self.assertEqual((len(rows), plan['utterance_boundaries']['decisions'][0]['reason']), (1, 'quotation'))

    def test_unknown_language_and_generalist_abstain(self):
        self.assertEqual(self.run_words('now', language='hi')[:2], (1, 'unknown_language'))
        self.assertEqual(self.run_words('now', language='ar')[:2], (1, 'unknown_language'))      # right-to-left: no known support yet
        words = timeline(.96)
        rows = primary(words, source_reader=ub.GENERALIST_READER)
        plan = {'readings': [record(stop(words), text_of(stop(words)))]}
        ub.split_rows(rows, maps(words), plan)
        self.assertEqual(plan['utterance_boundaries']['decisions'][0]['reason'], 'unknown_language')

    def test_script_without_spaces_abstains(self):
        left = [('今日は', .0, .5), ('雨', .55, 1.2)]
        right = [('明日', .0, .5), ('晴れ', .55, 1.4)]
        words = timeline(.96, left=left, right=right)
        row = {'start': words[0][1], 'end': words[-1][2], 'source': '今日は雨 明日晴れ', 'source_reader': 'r', 'source_language': 'en',
               'asr_words': [{'text': t, 'start': a, 'end': b} for t, a, b in words]}
        rows = [row]
        plan = {}
        ub.split_rows(rows, maps(words, cut=1), plan)
        self.assertEqual((len(rows), plan['utterance_boundaries']['decisions'][0]['reason']), (1, 'no_spaces_script'))

    def test_protected_seam(self):
        words, rows, routing, plan = case()
        plan['boundary_forbidden'] = [(11.0, 11.3)]
        ub.split_rows(rows, routing, plan)
        self.assertEqual((len(rows), plan['utterance_boundaries']['decisions'][0]['reason']), (1, 'seam'))

    def test_unresolved_source_and_bound_evidence(self):
        for key, reason in (('timing_disputed', 'unresolved_source'), ('pause_word_uncertain', 'unresolved_source'),
                            ('confirmed_prefix', 'bound_evidence')):
            words, rows, routing, plan = case(**{key: True})
            ub.split_rows(rows, routing, plan)
            self.assertEqual((len(rows), plan['utterance_boundaries']['decisions'][0]['reason']), (1, reason))

    def test_zero_length_word(self):
        words, rows, routing, plan = case()
        rows[0]['asr_words'][1]['end'] = rows[0]['asr_words'][1]['start']
        ub.split_rows(rows, routing, plan)
        self.assertEqual((len(rows), plan['utterance_boundaries']['decisions'][0]['reason']), (1, 'non_positive_times'))

    def test_offsets_that_do_not_reproduce_the_text(self):
        words, rows, routing, plan = case()
        rows[0]['source'] = rows[0]['source'].replace('right', 'rite')
        ub.split_rows(rows, routing, plan)
        self.assertEqual((len(rows), plan['utterance_boundaries']['decisions'][0]['reason']), (1, 'no_offsets'))


class ReadingTime(unittest.TestCase):
    def test_short_second_part_without_room(self):
        right = [('yes', .0, .3)]
        words = timeline(.96, right=right)
        rows = primary(words)
        heard = stop(words)
        heard[-1] = ('Yes.', heard[-1][1], heard[-1][2])
        plan = {'readings': [record(heard, text_of(heard))]}
        counts = ub.split_rows(rows, maps(words), plan)
        self.assertEqual((len(rows), counts['no_room']), (1, 1))
        self.assertEqual(plan['utterance_boundaries']['decisions'][0]['reason'], 'no_room')

    def test_free_time_after_the_row_gives_room(self):
        right = [('yes', .0, .3)]
        words = timeline(.96, right=right)
        rows = primary(words)
        later = {'start': 15.0, 'end': 16.0, 'source': 'Later.', 'source_reader': 'x', 'source_language': 'en',
                 'asr_words': [{'text': 'Later.', 'start': 15.0, 'end': 16.0}]}
        rows.append(later)
        heard = stop(words)
        heard[-1] = ('Yes.', heard[-1][1], heard[-1][2])
        plan = {'readings': [record(heard, text_of(heard))]}
        counts = ub.split_rows(rows, maps(words), plan)
        self.assertEqual((len(rows), counts['split']), (3, 1))
        self.assertEqual((rows[1]['start'], rows[1]['end']), (round(words[-1][1], 3), round(words[-1][2], 3)))
        self.assertIs(rows[2], later)                               # the neighbour is not moved

    def test_next_row_too_close_gives_no_room(self):
        right = [('yes', .0, .3)]
        words = timeline(.96, right=right)
        rows = primary(words)
        rows.append({'start': words[-1][2] + .3, 'end': words[-1][2] + 1.3, 'source': 'Later.', 'source_reader': 'x',
                     'source_language': 'en', 'asr_words': [{'text': 'Later.', 'start': words[-1][2] + .3,
                                                             'end': words[-1][2] + 1.3}]})
        heard = stop(words)
        heard[-1] = ('Yes.', heard[-1][1], heard[-1][2])
        counts = ub.split_rows(rows, maps(words), {'readings': [record(heard, text_of(heard))]})
        self.assertEqual((len(rows), counts['no_room']), (2, 1))


def labelled(words, labels, **word_extra):
    rows = primary(words)
    for word, label in zip(rows[0]['asr_words'], labels):
        if label is not None:
            word['speaker'] = label
        word.update(word_extra)
    return rows


class Speakers(unittest.TestCase):
    WORDS = timeline(.1)

    def test_verified_change_including_speaker_0_is_always_a_boundary(self):
        rows = labelled(self.WORDS, [0, 0, 1, 1, 1, 1, 1, 1, 1])
        before = triples(rows)
        plan = {}
        counts = ub.split_rows(rows, {}, plan)                     # no map and no second reading are needed for a verified change
        self.assertEqual((len(rows), counts['split'], counts['forced']), (2, 1, 1))
        self.assertIs(rows[1]['break_before_578'], True)
        self.assertEqual(rows[1]['utterance_boundary_578']['reason'], 'speaker_change')
        self.assertEqual(triples(rows), before)
        self.assertGreater(counts['shortfall_ms'], 0)              # the first part has under 1.2 s before the next part: reported
        self.assertEqual(plan['utterance_boundaries']['decisions'][0]['shortfall_ms'], counts['shortfall_ms'])

    def test_unknown_speaker_is_not_a_verified_change(self):
        for labels in ([0, 0, 0, None, 1, 1, 1, 1, 1], [0, 0, 0, 0, 'unknown', 1, 1, 1, 1]):
            rows = labelled(self.WORDS, labels)
            plan = {}
            counts = ub.split_rows(rows, {}, plan)
            self.assertEqual((len(rows), counts['split']), (1, 0))

    def test_partly_labelled_change_is_reported(self):
        rows = labelled(self.WORDS, [0, 0, 0, 0, 1, 1, None, 1, 1])
        plan = {}
        counts = ub.split_rows(rows, {}, plan)
        self.assertEqual((len(rows), counts['uncertain']), (1, 1))
        self.assertEqual(plan['utterance_boundaries']['decisions'][0]['reason'], 'unverified_speaker_change')

    def test_switched_channel_or_conflict_is_not_verified(self):
        rows = labelled(self.WORDS, [0, 0, 0, 0, 1, 1, 1, 1, 1])
        rows[0]['asr_words'][5]['track'] = 2
        self.assertEqual(ub.split_rows(rows, {}, {})['split'], 0)
        rows = labelled(self.WORDS, [0, 0, 0, 0, 1, 1, 1, 1, 1])
        rows[0]['speaker_conflict'] = True
        self.assertEqual(ub.split_rows(rows, {}, {})['split'], 0)
        rows = labelled(self.WORDS, [0, 0, 0, 0, 1, 1, 1, 1, 1])
        rows[0]['speaker_verified'] = False
        self.assertEqual(ub.split_rows(rows, {}, {})['split'], 0)

    def test_voice_likeness_alone_is_never_used(self):
        rows = primary(self.WORDS)
        for i, word in enumerate(rows[0]['asr_words']):
            word['voice_similarity'] = .1 if i > 3 else .9
        self.assertEqual(ub.split_rows(rows, {}, {})['split'], 0)

    def test_same_speaker_everywhere_changes_nothing(self):
        rows = labelled(self.WORDS, [0] * 9)
        self.assertEqual(ub.split_rows(rows, {}, {})['candidates'], 0)


class Languages(unittest.TestCase):
    def test_language_change_between_words_is_left_to_the_existing_rule(self):
        words = timeline(.96)
        row = {'start': words[0][1], 'end': words[-1][2], 'source': text_of(words), 'source_reader': 'sensevoice-chinese',
               'source_language': 'en',
               'asr_words': [{'text': t, 'start': a, 'end': b, 'language': 'en' if i < 4 else 'de'}
                             for i, (t, a, b) in enumerate(words)]}
        rows, plan = [row], {'readings': [record(stop(words), text_of(stop(words)))]}
        counts = ub.split_rows(rows, maps(words), plan)
        self.assertEqual((len(rows), counts['candidates'], counts['split']), (1, 0, 0))
        self.assertEqual(plan['utterance_boundaries']['decisions'][0]['reason'], 'language_boundary')

    def test_swedish_and_spanish_split_the_same_way(self):
        for language, left, right in (('sv', [('Kom', .0, .3), ('hit', .35, .6), ('nu', .65, 1.2)],
                                       [('vi', .0, .3), ('åker', .35, .8), ('i', .85, .95), ('morgon', 1.0, 1.7)]),
                                      ('es', [('Ven', .0, .3), ('aquí', .35, .7), ('ahora', .75, 1.2)],
                                       [('nos', .0, .3), ('vamos', .35, .8), ('mañana', .85, 1.7)])):
            words = timeline(.96, left=left, right=right)
            rows = primary(words, language=language)
            heard = stop(words, cut=len(left) - 1)
            plan = {'readings': [record(heard, text_of(heard), language=language)]}
            counts = ub.split_rows(rows, maps(words, cut=len(left) - 1), plan)
            self.assertEqual((language, len(rows), counts['split']), (language, 2, 1))
            self.assertTrue(all(offsets_hold(r) for r in rows))


class SeveralCuts(unittest.TestCase):
    def test_two_boundaries_in_one_row_and_stable_parent(self):
        third = [('then', .0, .3), ('we', .35, .55), ('rest', .6, 1.6)]
        words = timeline(.96)
        start = words[-1][2] + .8
        words += [(t, start + a, start + b) for t, a, b in third]
        rows = primary(words)
        self.assertEqual(len(rows), 1)
        heard = stop(stop(words), cut=8)
        heard[8] = ('tomorrow.', heard[8][1], heard[8][2])
        plan = {'readings': [record(heard, text_of(heard), end=SECOND + 12)]}
        routing = {'speech': [{'start': 9.95, 'end': 11.25}, {'start': 12.16, 'end': 13.9}, {'start': start, 'end': start + 1.6}],
                   'strict_speech': [{'start': 10.0, 'end': 11.2}, {'start': 12.16, 'end': 13.9}, {'start': start, 'end': start + 1.6}]}
        before = triples(rows)
        counts = ub.split_rows(rows, routing, plan)
        self.assertEqual((len(rows), counts['split']), (3, 2))
        self.assertEqual([r['source'] for r in rows], ['Come here right now', 'we leave at dawn tomorrow', 'then we rest'])
        self.assertEqual([r['utterance_parent_578']['words'] for r in rows], [[0, 4], [4, 9], [9, 12]])
        self.assertEqual(len({r['utterance_parent_578']['key'] for r in rows}), 1)
        self.assertEqual([bool(r.get('break_before_578')) for r in rows], [False, True, True])
        self.assertEqual(triples(rows), before)
        validate_episode_segments(rows)
        snapshot = copy.deepcopy(rows)
        ub.split_rows(rows, routing, plan)
        self.assertEqual(rows, snapshot)


def translated(target, source=None, **extra):
    words = timeline(.96)
    if source is None:
        source = 'Come here right now, we leave at dawn tomorrow.'
    texts = source.split()
    timed = [(t, a, b) for t, (_, a, b) in zip(texts, words)]
    row = timed_rows(reading(timed, source), region())[0]
    row.update(id=5, sv=target, **extra)
    return row, maps(words)


class DisplaySplit(unittest.TestCase):
    def test_corresponding_clause_boundaries_split_display_with_same_id(self):
        row, routing = translated('Kom hit nu. Vi åker i gryningen.')
        rows, plan = [row], {}
        counts = ub.split_display(rows, routing, plan, target_key='sv', target_language='sv', reviewed_ids={5})
        self.assertEqual((len(rows), counts['split']), (2, 1))
        self.assertEqual(rows[0]['start'], 10.0)
        self.assertEqual(rows[1]['end'], 13.9)
        self.assertEqual([r['id'] for r in rows], [5, 5])
        self.assertEqual([r['sv'] for r in rows], ['Kom hit nu.', 'Vi åker i gryningen.'])
        self.assertEqual([r['source'] for r in rows], ['Come here right now,', 'we leave at dawn tomorrow.'])
        self.assertIs(rows[1]['break_before_578'], True)
        self.assertEqual(rows[1]['display_part_578']['part'], 1)
        self.assertTrue(all(offsets_hold(r) for r in rows))
        self.assertEqual(plan['utterance_boundaries']['display']['sv']['counts'], counts)
        again = copy.deepcopy(rows)
        ub.split_display(rows, routing, plan, target_key='sv', target_language='sv', reviewed_ids={5})
        self.assertEqual(rows, again)

    def test_display_split_needs_review_and_unambiguous_correspondence(self):
        for target, reviewed, reason in (('Kom hit nu. Vi åker i gryningen.', set(), None),
                                         ('Kom hit nu Vi åker i gryningen.', {5}, 'ambiguous_target'),
                                         ('Kom, hit nu. Vi åker i gryningen.', {5}, 'ambiguous_target'),
                                         ('Kom hit nu. Vi åker i gryningen.', {5}, 'no_source_clause')):
            source = 'Come here right now we leave at dawn tomorrow.' if reason == 'no_source_clause' else None
            row, routing = translated(target, source)
            rows, plan = [row], {}
            ub.split_display(rows, routing, plan, target_key='sv', target_language='sv', reviewed_ids=reviewed)
            self.assertEqual(len(rows), 1, target)
            decisions = (plan.get('utterance_boundaries') or {}).get('display', {}).get('sv', {}).get('decisions', [])
            self.assertEqual(decisions[0]['reason'] if decisions else None, reason)

    def test_display_split_protections(self):
        row, routing = translated('Kom hit nu. Vi åker i gryningen.')
        rows = [row]
        plan = {}
        ub.split_display(rows, routing, plan, target_key='sv', target_language='ja', reviewed_ids={5})
        self.assertEqual(len(rows), 1)
        self.assertEqual(plan['utterance_boundaries']['display']['ja']['decisions'][0]['reason'], 'unknown_language')
        row, routing = translated('Kom hit U.S. Vi åker i gryningen.')
        rows, plan = [row], {}
        ub.split_display(rows, routing, plan, target_key='sv', target_language='sv', reviewed_ids={5})
        self.assertEqual(len(rows), 1)
        self.assertEqual(plan['utterance_boundaries']['display']['sv']['decisions'][0]['reason'], 'abbreviation')
        row, routing = translated('Kom hit nu. Vi åker i gryningen.', timing_disputed=True)
        rows, plan = [row], {}
        ub.split_display(rows, routing, plan, target_key='sv', target_language='sv', reviewed_ids={5})
        self.assertEqual(plan['utterance_boundaries']['display']['sv']['decisions'][0]['reason'], 'unresolved_source')

    def test_longer_target_text_without_room_is_not_split(self):
        row, routing = translated('Kom hit nu. Vi åker i gryningen i morgon.')
        rows, plan = [row], {}
        counts = ub.split_display(rows, routing, plan, target_key='sv', target_language='sv', reviewed_ids={5})
        self.assertEqual((len(rows), counts['no_room'], counts['split']), (1, 1, 0))

    def test_speaker_change_in_display_needs_target_evidence(self):
        row, routing = translated('Kom hit nu och vi åker i gryningen.')
        for i, word in enumerate(row['asr_words']):
            word['speaker'] = 0 if i < 4 else 1
        rows, plan = [row], {}
        counts = ub.split_display(rows, routing, plan, target_key='sv', target_language='sv', reviewed_ids={5})
        self.assertEqual((len(rows), counts['forced'], counts['split']), (1, 0, 0))

    def test_source_diagnosis_keeps_display_diagnosis(self):
        row, routing = translated('Kom hit nu. Vi åker i gryningen.')
        plan = {}
        ub.split_display([row], routing, plan, target_key='sv', target_language='sv', reviewed_ids={5})
        _, rows, routing2, _ = case(second=False)
        ub.split_rows(rows, routing2, plan)
        self.assertIn('sv', plan['utterance_boundaries']['display'])
        self.assertIn('counts', plan['utterance_boundaries'])


class Properties(unittest.TestCase):
    def test_random_rows_never_lose_change_or_move_words(self):
        import random
        from language_readers import refresh_text_offsets
        from speech_intervals import keep_speaker
        generator = random.Random(578)
        vocabulary = ['go', 'now', 'we', 'stay', 'here', 'they', 'run', 'back', 'home', 'soon', 'maybe', 'later']
        splits = 0
        for _ in range(300):
            words, cursor, sentences = [], 10.0, []
            for clause in range(generator.randint(2, 4)):
                for position in range(generator.randint(2, 6)):
                    length = generator.choice((.15, .25, .4))
                    words.append((generator.choice(vocabulary), round(cursor, 4), round(cursor + length, 4)))
                    cursor += length + .05
                sentences.append(len(words) - 1)
                cursor += generator.choice((.3, .499, .5, .501, .8, .96, 1.199))
            rows = primary(words)
            heard = list(words)
            for index in sentences:
                if generator.random() < .6 or index == len(words) - 1:
                    t, a, b = heard[index]
                    heard[index] = (t + '.', a, b)
                    if index + 1 < len(heard):
                        n, c, d = heard[index + 1]
                        heard[index + 1] = (n.capitalize(), c, d)
            routing = {'speech': [{'start': a - .02, 'end': b + .02} for _, a, b in words],
                       'strict_speech': [{'start': a, 'end': b} for _, a, b in words]}
            plan = {'readings': [record(heard, text_of(heard), start=5.0, end=cursor + 5, shift=generator.choice((0, .01, .03)))]}
            before = copy.deepcopy(rows)
            counts = ub.split_rows(rows, routing, plan)
            splits += counts['split']
            self.assertEqual(triples(rows), triples(before))
            self.assertEqual(' '.join(r['source'] for r in rows).split(), ' '.join(r['source'] for r in before).split())
            self.assertTrue(all(offsets_hold(r) for r in rows))
            self.assertEqual(counts['candidates'], counts['split'] + counts['uncertain'])
            self.assertEqual(len(rows), len(before) + counts['rows_added'])
            validate_episode_segments(rows)
            for row in rows:
                if row.get('break_before_578'):
                    previous = rows[rows.index(row) - 1]
                    self.assertGreater(round((row['start'] - previous['end']) * 1000), 500)
            snapshot = copy.deepcopy(rows)
            self.assertEqual(ub.split_rows(rows, routing, plan)['split'], 0)
            self.assertEqual(rows, snapshot)
            # The inventory then numbers the rows and refreshes offsets: the parts survive unchanged.
            numbered = [{**refresh_text_offsets(row), 'id': i} for i, row in enumerate(rows)]
            self.assertEqual([{k: v for k, v in r.items() if k != 'id'} for r in numbered], rows)
            self.assertEqual(keep_speaker(numbered, numbered), numbered)
        self.assertGreater(splits, 20)                               # the generator really exercises splits


if __name__ == '__main__':
    unittest.main()
