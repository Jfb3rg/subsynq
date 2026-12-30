import copy
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import reading_budget as rb
import specialist_translation as sp
import test_574_reading as reading
import utterance_boundaries as ub
import worker as w
from speech_timing import (BREAK_KEY, GRAMMAR, checked_layout, export_check, holds_next, pad_reading_time, redivide_with_reasons,
                           written_metrics)
from subtitle_layout import format_srt, parse_srt
from test_578_boundaries import LEFT, RIGHT, maps, primary, record, stop, text_of, timeline


class Grammar(unittest.TestCase):
    def split(self, last, right='We', *, language='en', gap=1.04, heard=None, mapped=True, **extra):
        words = timeline(gap, left=LEFT[:-1] + [(last, .95, 1.2)], right=[(right, .0, .24)] + RIGHT[1:])
        rows = primary(words, language=language, **extra)
        plan = {'readings': []}
        for left, following in heard or ():
            second = list(words)
            second[3], second[4] = (left, *second[3][1:]), (following, *second[4][1:])
            plan['readings'].append(record(second, text_of(second), language=language))
        ub.split_rows(rows, maps(words) if mapped else {}, plan)
        self.assertEqual(' '.join(r['source'] for r in rows), text_of(words))
        return [r['source'] for r in rows], [d['reason'] for d in plan['utterance_boundaries']['decisions']]

    def test_finished_english_sentence_ends_at_the_pause(self):
        for last in ('in.', 'men.', 'on.', 'den.'):
            with self.subTest(last=last):
                rows, _ = self.split(last)
                self.assertEqual(rows, [f'Come here right {last}', 'We leave at dawn tomorrow'])

    def test_unmarked_word_needs_a_second_reading_that_ends_the_sentence(self):
        for last in ('in', 'men'):
            self.assertEqual(len(self.split(last, 'we')[0]), 1)
            self.assertEqual(len(self.split(last, 'we', heard=[(last + '.', 'We')])[0]), 2)
            self.assertEqual(len(self.split(last, 'we', heard=[(last, 'we')])[0]), 1)
            self.assertEqual(len(self.split(last, 'we', heard=[(last + '.', 'We'), (last, 'we')])[0]), 1)

    def test_own_full_stop_never_beats_a_second_reading_or_missing_support(self):
        self.assertEqual(len(self.split('in.', heard=[('in', 'we')])[0]), 1)
        self.assertEqual(self.split('in.', mapped=False), (['Come here right in. We leave at dawn tomorrow'], ['missing_speech_map']))
        self.assertEqual(len(self.split('in.', gap=.4)[0]), 1)
        self.assertEqual(len(self.split('in.', source_unclear=True)[0]), 1)

    def test_continuations_names_titles_and_short_forms_stay_together(self):
        for last, right, second, reason in [
                ('in', 'we', 'in…', 'grammar'), ('in', 'we', 'in...', 'grammar'), ('in,', 'we', 'in.', 'grammar'),
                ('but.', 'We', 'but.', 'grammar'), ('the', 'we', 'the.', 'grammar'), ('Mr.', 'Weston', 'Mr.', 'title'),
                ('Dr.', 'Weston', 'Dr.', 'title'), ('st', 'louis', 'St.', 'abbreviation')]:
            with self.subTest(last=last, second=second):
                rows, reasons = self.split(last, right, heard=[(second, right.capitalize())])
                self.assertEqual((len(rows), reasons), (1, [reason]))
        self.assertEqual(self.split('in', 'Boston', heard=[('in.', 'Boston')])[1], ['name'])
        self.assertEqual(len(self.split('in', 'I', heard=[('in.', 'I')])[0]), 2)

    def test_swedish_binding_words_are_protected_and_particles_are_not(self):
        for last in ('men.', 'och.', 'att.', 'som.', 'eller.', 'när.'):
            with self.subTest(last=last):
                self.assertEqual(self.split(last, 'Vi', language='sv', heard=[(last, 'Vi')]),
                                 ([f'Come here right {last} Vi leave at dawn tomorrow'], ['grammar']))
        self.assertEqual(len(self.split('in.', 'Vi', language='sv')[0]), 2)
        self.assertEqual(len(self.split('det.', 'Vi', language='sv')[0]), 2)
        self.assertEqual(self.split('men.', 'Vi', language='no')[1], ['grammar'])

    def test_language_without_writing_support_abstains_with_a_reason(self):
        self.assertEqual(self.split('in.', language='hi')[1], ['unknown_language'])
        self.assertEqual(set(GRAMMAR), set(ub.SUPPORTED_LANGUAGES))
        self.assertTrue(all(not binding & open_words for binding, open_words in GRAMMAR.values()))

    def test_screen_cut_uses_the_target_language(self):
        self.assertTrue(holds_next('men', 'sv'))
        self.assertFalse(holds_next('men', 'en'))
        self.assertTrue(holds_next('und', 'de'))
        self.assertTrue(holds_next('the', 'pt'))

    def test_reviewed_target_ends_in_its_own_language(self):
        words = timeline(1.04, left=LEFT[:-1] + [('in.', .95, 1.2)], right=[('We', .0, .24)] + RIGHT[1:])
        row = dict(primary(words)[0], id=5)
        for target, language, parts in [('Kom in. Vi åker i gryningen.', 'sv', 2), ('Kom hit men. Vi åker i gryningen.', 'sv', 1)]:
            with self.subTest(target=target):
                rows = [dict(row, sv=target)]
                ub.split_display(rows, maps(words), {}, target_key='sv', target_language=language, reviewed_ids=[5])
                self.assertEqual(len(rows), parts)
                self.assertEqual(' '.join(r['sv'] for r in rows), target)


def words(start, end, count, pause=None):
    step = (end - start) / count
    pause = step / 10 if pause is None else pause
    return [dict(text=f'w{n}', start=round(start + n*step, 3), end=round(start + (n+1)*step - pause, 3)) for n in range(count)]


def row(i, start, end, text, **extra):
    result = {**dict(id=i, start=start, end=end, sv=text, source_language='en', speaker=0, asr_words=words(start, end, 4)), **extra}
    result.setdefault('source', ' '.join(word['text'] for word in result['asr_words'] or ()) or 'x')
    return result


class Display(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(w, 'STANDARD_PIPELINE', True))
        self.enterContext(patch.object(w, 'REDIVIDE', False))
        self.enterContext(patch.object(w, 'readable_display', return_value=True))

    def shown(self, rows, spans, duration=30., **job):
        return w.display_times(job, copy.deepcopy(rows), dict(spans=spans, duration=duration), 'sv')[0]

    def written(self, rows, spans, duration=30.):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with sqlite3.connect(folder/'t.db') as db:
            db.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)')
        db.close()
        job = dict(id=1, reading_context=dict(duration=duration, spans=spans))
        with patch.object(w, 'DATABASE', folder/'t.db'), patch.object(w, 'update_job'), patch.object(w, 'isolated_outputs', return_value=False):
            text = w.write_srt(job, folder/'a.mkv', self.shown(rows, spans, duration)).read_text(encoding='utf-8')
        return text, job

    def test_longer_hold_only_in_measured_silence(self):
        long = row(1, 1., 2., 'x'*44)
        speech = dict(start=1., end=2.)
        self.assertEqual(self.shown([long], [speech])[0]['end'], 3.75)
        for spans, end, limit in [
                ([speech, dict(start=3.2, end=4.)], 3.12, 'next_voice'),
                ([dict(start=1., end=3.4)], 3., 'hold_cap'),
                ([dict(start=1., end=2.)], 3.75, None)]:
            with self.subTest(spans=spans):
                shown = self.shown([long], spans)[0]
                self.assertEqual((shown['end'], shown['reading_time_limit'], shown['start'], shown.get('reading_time_source_end')),
                                 (end, limit, 1., 2.))
        after = self.shown([long, row(2, 3.3, 5., 'Nu går vi.')], [speech, dict(start=3.3, end=5.)])
        self.assertEqual((after[0]['end'], after[1]['start']), (3.22, 3.3))
        self.assertEqual(self.shown([dict(long, sv='x'*90)], [speech])[0]['end'], 4.)
        weak = dict(weak_speech=dict(mode='apply'), gap_warnings=[dict(start=3.1, end=3.3)])
        self.assertEqual(self.shown([long], [speech], language_reader_plan=weak)[0]['end'], 3.02)
        self.assertEqual(self.shown(self.shown([long], [speech]), [speech])[0]['end'], 3.75)

    def test_words_move_only_where_a_longer_display_was_not_enough(self):
        spans = [dict(start=0., end=2.05)]
        raw = [row(1, 0., 1.2, 'Vi går hem till', asr_words=words(0., 1.2, 3, pause=.1)),
               row(2, 1.25, 2.05, 'oss, och sedan äter vi.', asr_words=words(1.25, 2.05, 6, pause=.1))]
        self.assertEqual(redivide_with_reasons(raw, spans, 30.)[1][0]['outcome'], 'redivided')
        with patch.object(w, 'REDIVIDE', True):
            free = self.shown(raw, spans)
            self.assertEqual([r['sv'] for r in free], [r['sv'] for r in raw])
            self.assertFalse(any('redivided' in r for r in free))
            tight = self.shown([*raw, row(3, 2.15, 4.15, 'Kom.')], [*spans, dict(start=2.15, end=4.15)])
        self.assertEqual([r['sv'] for r in tight], ['Vi går hem till oss,', 'och sedan äter vi.', 'Kom.'])
        self.assertEqual((tight[0]['start'], tight[2]['start']), (0., 2.15))
        self.assertTrue(all(a['end'] <= b['start'] for a, b in zip(tight, tight[1:])))

    def test_another_division_never_adds_short_screens(self):

        rows = [row(1, 0., 1.4, 'Jag vet inte riktigt vad du menar, sedan', asr_words=words(0., 1.4, 8, pause=.1)),
                row(2, 1.45, 2.85, 'går vi hem till oss.', asr_words=words(1.45, 2.85, 5, pause=.1))]
        result, _ = redivide_with_reasons(rows, [dict(start=0., end=2.85)], 30.)
        self.assertEqual(sum(r['end'] - r['start'] < 1.1995 for r in result), 0)

    CLAUSE = [row(1, 1., 1.4, 'Jag kom med'), row(2, 1.45, 3.2, 'Anna igår kväll.')]
    SPEECH = [dict(start=1., end=3.2)]

    def test_unfinished_clause_joins_last_in_the_written_file(self):
        text, job = self.written(self.CLAUSE, self.SPEECH)
        with patch.dict(os.environ, SUBSYNQ_SAFE_JOIN='0'):
            before, _ = self.written(self.CLAUSE, self.SPEECH)
        self.assertEqual(parse_srt(text), [(1., 3.2, 'Jag kom med Anna igår kväll.')])
        self.assertEqual(len(parse_srt(before)), 2)
        old, new = written_metrics(before)[0], written_metrics(text)[0]
        self.assertGreater(old['missing_ms'], 0)
        self.assertEqual((new['missing_ms'], new['short'], new['overlap']), (0, 0, 0))
        joining = job['reading_576']['joining']
        self.assertEqual((joining['joined'], joining['gained_ms'], joining['comparison']['status']), (1, old['missing_ms'], 'improved'))
        self.assertNotIn('Anna', json.dumps(job['reading_576']))

    def test_shifts_of_speaker_language_and_meaning_are_kept(self):
        first, second = self.CLAUSE
        cases = [(first, dict(second, speaker=1), 'speaker_change'), (dict(first, speaker=None), dict(second, speaker=None), 'speaker_unknown'),
                 (first, dict(second, source_language='de'), 'language_change'), (dict(first, sv='Jag vet det'), second, 'no_continuation'),
                 (dict(first, sv='Kom nu.'), second, 'sentence_end'),
                 (dict(first, sv='Kom nu?'), second, 'dialogue_or_format'), (first, dict(second, sv='– Anna igår kväll.'), 'dialogue_or_format'),
                 (first, {**second, BREAK_KEY: True}, 'utterance_boundary'), (first, dict(second, source_unclear=True), 'protected'),
                 (first, dict(second, pause_word_uncertain=True), 'protected'), (first, dict(second, asr_words=None), 'no_word_times'),
                 (first, dict(second, start=1.55, asr_words=words(1.55, 3.2, 4)), 'too_early')]
        for a, b, reason in cases:
            with self.subTest(reason=reason, b=b['sv']):
                joins, owners = [], []
                rows = self.shown([a, b], self.SPEECH)
                cues, limits = checked_layout(rows, 'sv', 30., rescue=True, joins=joins, ownership=owners)
                self.assertEqual((len(cues), [j['reason'] for j in joins]), (2, [reason]))
                self.assertEqual(export_check(format_srt(cues), rows, 'sv', owners, 30., cues=cues, limits=limits)['blocked'], 0)

    def test_measures_in_order_and_sequences(self):
        measure = lambda cues: rb.measure(format_srt(cues), [(n,) for n in range(len(cues))])
        times = [(0., 1.1, 'Ja'), (1.2, 2.3, 'Nej'), (2.4, 3.5, 'Jo'), (4., 6., 'Kom nu.'), (7., 8., 'Hej')]
        totals = measure(times)['totals']
        self.assertEqual((totals['short_sequences'], totals['longest_short_sequence'], totals['short']), (1, 3, 4))
        a = measure([(0., 3., 'x'*60), (3.1, 4.4, 'Hej')])
        b = copy.deepcopy(a)
        b['totals'].update(short=1, worst_ms=0, characters_ms=0)
        self.assertEqual(rb.compare(a, b)['reasons'], ['worse_measure'])


class ShortForm(reading.Budget):
    def another(self):
        self.job['reading_context'] = dict(spans=[dict(start=0., end=1.28), dict(start=5., end=9.)], duration=9.)
        self.rows.append(dict(id=9, start=5., end=9., source='The house is red.', source_language='en', sv='Huset är blå.'))
        self.rows[0]['end'] = 1.28
        self.rows.insert(1, dict(id=5, start=1.36, end=4.5, source='Now.', source_language='en', sv='Nu så.'))
        self.job['reading_context']['spans'].insert(1, dict(start=1.36, end=4.5))

    def test_repair_first_then_shortening(self):
        self.another()
        order = []
        def repair(job, rows, flags, *, budgets=None, record=None, target_key='sv', **_):
            order.append((sorted(f['id'] for f in flags), dict(budgets or {})))
            text = {9: 'Huset är rött.'} if flags else {4: 'Vi måste gå nu.'}
            return [{**r, 'sv': text.get(r['id'], r['sv'])} for r in rows]
        self.flags = [dict(id=9, category='meaning', source_quote='red', target_quote='blå', reason='Fel färg.')]
        with patch.object(w, 'checked_translation_repair', side_effect=repair):
            data = self.run_once()
        self.assertEqual(order, [([9], {}), ([], {4: 20})])
        self.assertEqual([r['sv'] for r in self.rows], ['Vi måste gå nu.', 'Nu så.', 'Huset är rött.'])
        self.assertEqual((data['reading_budget']['requested'], data['reading_budget']['accepted']), (1, 1))

    def test_questions_answers_and_won_time_are_counted(self):
        data = self.run_once()
        stats = data['reading_budget']
        self.assertEqual((stats['asked'], stats['questions'], stats['comparisons'], stats['accepted'], stats['reused']), (1, 1, 2, 1, 0))
        self.assertEqual(stats['gained_ms'], 970)
        self.assertGreaterEqual(stats['possible_ms'], stats['gained_ms'])
        self.assertEqual(self.job['reading_budget']['sv'], stats)

    def again(self, rows, budgets=None):
        budgets = budgets or {4: 20}
        with patch.object(w, 'call_ollama', side_effect=self.reply):
            return rb.shorten(w, self.job, rows, budgets, 'sv', 'Swedish', None)

    def test_unchanged_basis_is_never_asked_again(self):
        start = copy.deepcopy(self.rows)
        first, _ = self.again(start)
        asked = len(self.calls)
        second, stats = self.again(start)
        self.assertEqual((second, len(self.calls)), (first, asked))
        self.assertEqual((stats['reused'], stats['asked'], stats['questions'], stats['accepted'], stats['gained_ms']), (1, 0, 0, 1, 970))
        for change in (dict(source='We have to leave at once.'), dict(end=1.2)):
            self.again([dict(start[0], **change)])
            self.assertGreater(len(self.calls), asked)
            asked = len(self.calls)

    def test_a_judged_refusal_is_remembered_but_a_failed_answer_is_not(self):
        self.evidence = False
        rows, stats = self.again(self.rows)
        asked = len(self.calls)
        self.assertEqual((rows[0]['sv'], stats['accepted'], stats['gained_ms']), (self.rows[0]['sv'], 0, 0))
        self.again(self.rows)
        self.assertEqual(len(self.calls), asked)
        self.job.pop('_short_form_cache')
        with patch.object(w, 'call_ollama', side_effect=w.OutputTruncated('cut')) as failing:
            _, stats = rb.shorten(w, self.job, self.rows, {4: 20}, 'sv', 'Swedish', None)
            self.assertEqual((failing.call_count, stats['questions']), (1, 1))
        self.assertEqual(self.job['_short_form_cache'], {})

    def test_no_time_won_or_a_lost_fact_is_thrown_away(self):
        for text, reason in [('Vi måste ge oss iväg med en enda gång.', 'no_measured_gain'), ('Vi måste inte gå nu.', 'meaning')]:
            with self.subTest(reason=reason):
                self.job.pop('_short_form_cache', None)
                self.candidate, steps, self.calls = text, [], []
                with patch.object(w, 'call_ollama', side_effect=self.reply):
                    rows, stats = rb.shorten(w, self.job, self.rows, {4: 20}, 'sv', 'Swedish', steps.append)
                self.assertEqual((rows[0]['sv'], stats['accepted'], stats['comparisons']), (self.rows[0]['sv'], 0, 0))
                self.assertEqual([s['reasons'] for s in steps if s.get('stage') == 'reading_budget'], [{'4': reason}])

    def test_impossible_shortening_is_reported_without_a_question(self):
        self.assertEqual(rb.possible_gain('Inte Bertil, Cecilia Svensson!', 1280)[1], 0)
        self.assertEqual(rb.possible_gain('Ordförandeskapskandidaterna!', 1280)[1], 0)
        self.assertEqual(rb.possible_gain('Vi måste ge oss av med en enda gång.', 1280), (20, 970))
        self.assertGreater(rb.possible_gain('私たちは今すぐここを出発しなければなりません。それから帰ります。', 1280)[1], 0)
        self.assertGreater(rb.possible_gain('เราต้องออกเดินทางจากที่นี่เดี๋ยวนี้เลยนะครับทุกคน', 1280)[1], 0)
        self.rows[0]['sv'] = 'Ordförandeskapskandidaterna!'
        self.rows[0]['translation_origins']['sv']['target_sha256'] = sp.text_sha256(self.rows[0]['sv'])
        data = self.run_once()
        self.assertEqual(self.calls, [])
        self.assertEqual(data['reading_budget'], dict(requested=0, changed=0, unchanged=0, excluded=dict(no_possible_gain=1)))


for _name in [n for n in dir(reading.Budget) if n.startswith('test_')]:
    if _name not in vars(ShortForm):
        setattr(ShortForm, _name, None)


if __name__ == '__main__':
    unittest.main()
