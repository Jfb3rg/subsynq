import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
import cue_tails
import generalist_reader
import specialist_reread
import meaning_guard
import model_families
import source_vote
from language_readers import GENERALIST, READERS, timed_rows
from region_routing import join_seams
from subtitle_layout import format_srt, parse_srt


def _word(text, a, b):
    return SimpleNamespace(word=f' {text}', start=a, end=b, probability=.9)


def _segment(words, language='en'):
    return SimpleNamespace(start=words[0].start, end=words[-1].end, text=''.join(w.word for w in words),
                           language=language, language_probability=.95, no_speech_prob=.01, avg_logprob=-.2, words=words)


class OverlapInsideOneReading(TestCase):

    def read(self, words, language='en'):
        model = SimpleNamespace(transcribe=lambda *a, **k: (iter([_segment(words, language)]), SimpleNamespace()))
        models = SimpleNamespace(create_whisper=lambda *a, **k: model, active=model)
        worker = SimpleNamespace(native_whisper=SimpleNamespace(DEVICE_ID='nvidia-cuda'), require_active_model=lambda **k: None)
        region = {'start': 10., 'end': 14., 'language': language, 'reader': dict(GENERALIST)}
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(generalist_reader, 'cut_window', return_value=2.), \
                patch.object(generalist_reader, 'capture_segment_languages', side_effect=lambda m: __import__('contextlib').nullcontext()):
            return generalist_reader.read(worker, {'id': -1}, Path('m'), models, 'cpu', region, Path(folder) / 'c.wav'), region

    def test_not_is_kept_once_with_and_without_the_overlap(self):
        for overlap in (0., .02):
            with self.subTest(overlap=overlap):
                words = [_word('I', 8.2, 8.4), _word('do', 8.45, 8.7), _word('not', 8.7 - overlap, 8.95), _word('agree.', 9.0, 9.4)]
                result, region = self.read(words)
                self.assertEqual(result['text'], 'I do not agree.')
                self.assertEqual([i['text'] for i in result['raw_items']], ['I', 'do', 'not', 'agree.'])
                self.assertEqual(bool(result.get('timing_conflicts')), bool(overlap))
                if overlap:
                    conflict = result['timing_conflicts'][0]
                    self.assertEqual(conflict['text'], 'not')
                    self.assertAlmostEqual(conflict['raw_start'], .68, places=6)     # the decoder's own time is kept
                    self.assertTrue(result['retime_required'])
                rows = timed_rows(result, region)
                self.assertEqual(' '.join(r['source'] for r in rows), 'I do not agree.')
                self.assertEqual(sum(w['text'] == 'not' for r in rows for w in r['asr_words']), 1)

    def test_a_word_inside_the_previous_word_is_kept_as_a_measured_instant(self):
        words = [_word('I', 8.2, 8.4), _word('do', 8.45, 8.9), _word('not', 8.6, 8.8), _word('agree', 9.0, 9.3), _word('now.', 9.35, 9.6)]
        result, _ = self.read(words)
        self.assertEqual(result['text'], 'I do not agree now.')
        item = next(i for i in result['items'] if i['text'] == 'not')
        self.assertEqual(item['start'], item['end'])               # no length is invented
        self.assertIn('time_conflict', item)


def _record(region, items):
    reading = {'text': ' '.join(i['text'] for i in items),
               'items': [{**i, 'start': i['start'] - region['start'], 'end': i['end'] - region['start']} for i in items]}
    rows = timed_rows(reading, region)
    return {**region, 'status': 'timed', 'rows': rows, 'timed_reading': reading}


def _seam(left_items, right_items, boundary=84., total=100., language='sv'):
    reader = dict(READERS[language])
    left = _record({'start': 0., 'end': boundary + 2, 'owner_start': 0., 'owner_end': boundary, 'language': language, 'reader': reader}, left_items)
    right = _record({'start': boundary - 2, 'end': total, 'owner_start': boundary, 'owner_end': total, 'language': language, 'reader': reader}, right_items)
    rows = [*left['rows'], *right['rows']]
    outcomes = join_seams([left, right], rows)
    rows.sort(key=lambda r: (r['start'], r['end']))
    return rows, outcomes


def _w(text, a, b, **extra):
    return {'text': text, 'start': a, 'end': b, **extra}


def _no_overlap(test, rows):
    for a, b in zip(rows, rows[1:]):
        test.assertLessEqual(a['end'], b['start'] + 1e-6)
    for row in rows:
        test.assertLess(row['start'], row['end'])
        test.assertEqual(row['asr_source_sha256'], hashlib.sha256(row['source'].encode()).hexdigest())


def _srt(rows):
    return parse_srt(format_srt([(r['start'], r['end'], r['source']) for r in rows]))


class SeamBetweenReadings(TestCase):

    def case(self, left_mid, right_mid, boundary=84., total=100., words=('Det', 'gör', 'jag', 'inte.'), language='sv', negation='inte'):
        b = boundary
        prefix = [_w(words[0], b - 1.6, b - 1.3), _w(words[1], b - 1.25, b - 1.0), _w(words[2], b - .95, b - .3)]
        last = words[3]
        left = [_w('Före.', b - 5, b - 4.5), *prefix, _w(last, left_mid - .12, left_mid + .12)]
        right = [*[_w(w['text'], w['start'] + .01, w['end'] + .01) for w in prefix], _w(last, right_mid - .12, right_mid + .12),
                 _w('Sedan', b + 1.5, b + 1.8), _w('går', b + 1.85, b + 2.1), _w('vi.', b + 2.15, b + 2.5)]
        rows, outcomes = _seam(left, right, boundary, total, language)
        _no_overlap(self, rows)
        words_out = [w['text'] for r in rows for w in r['asr_words']]
        self.assertEqual(sum(meaning_guard.core(t) == negation for t in words_out), 1, words_out)
        source = ' '.join(r['source'] for r in rows)
        self.assertIn(' '.join(words), source)
        srt = ' '.join(text for _, _, text in _srt(rows))
        self.assertEqual(sum(meaning_guard.core(t) == negation for t in srt.split()), 1)
        return rows, outcomes

    def test_twenty_ms_in_both_directions_keeps_the_negation_exactly_once(self):
        _, lost = self.case(84.010, 83.990)          # both readings dropped it before
        self.assertEqual([o['status'] for o in lost if o['text'] == 'inte.'], ['lost_word_kept'])
        _, both = self.case(83.990, 84.010)
        self.assertEqual([o['status'] for o in both if o['text'] == 'inte.'], ['duplicate_removed'])
        _, fine = self.case(84.0, 84.0)
        self.assertFalse([o for o in fine if o['text'] == 'inte.'])

    def test_the_seam_can_be_anywhere(self):
        for boundary, total in ((12., 30.), (45.5, 100.), (84., 100.), (89.9, 120.)):
            for mids in ((boundary + .01, boundary - .01), (boundary - .01, boundary + .01)):
                with self.subTest(boundary=boundary, mids=mids):
                    self.case(*mids, boundary=boundary, total=total)

    def test_english_and_other_languages(self):
        for language, words, negation in (('en', ('I', 'do', 'not', 'agree.'), 'not'), ('de', ('Das', 'glaube', 'ich', 'nicht.'), 'nicht'),
                                          ('da', ('Det', 'gør', 'jeg', 'ikke.'), 'ikke')):
            for mids in ((84.01, 83.99), (83.99, 84.01)):
                with self.subTest(language=language, mids=mids):
                    self.case(*mids, words=words, language=language, negation=negation)

    def test_a_real_repetition_keeps_both_words(self):
        b = 84.
        left = [_w('Nej,', b - .5, b - .25), _w('nej.', b - .1, b + .2)]          # second "nej" mid 84.05: left leaves it
        right = [_w('Nej,', b - .49, b - .24), _w('nej.', b - .12, b + .18)]       # right: mid 84.03 kept
        rows, outcomes = _seam(left, right)
        self.assertEqual([meaning_guard.core(w['text']) for r in rows for w in r['asr_words']], ['nej', 'nej'])
        self.assertFalse([o for o in outcomes if o['status'] != 'seam_unmatched'])
        left = [_w('Nej,', b - .5, b - .25), _w('nej.', b - .2, b + .18)]          # both kept the second: one is removed, the first stays
        right = [_w('Nej,', b - .49, b - .24), _w('nej.', b - .1, b + .2)]
        rows, _ = _seam(left, right)
        self.assertEqual([meaning_guard.core(w['text']) for r in rows for w in r['asr_words']], ['nej', 'nej'])
        _no_overlap(self, rows)

    def test_the_same_word_from_two_speakers_is_never_merged(self):
        b = 84.
        left = [_w('Ja.', b - .2, b + .02, speaker='A')]           # mid 83.91: left keeps
        right = [_w('Ja.', b - .02, b + .3, speaker='B')]          # mid 84.14: right keeps
        rows, outcomes = _seam(left, right)
        self.assertEqual(len(rows), 2)
        self.assertFalse([o for o in outcomes if o['status'] in ('duplicate_removed', 'lost_word_kept')])

    def test_two_different_words_in_one_place_are_reported_not_guessed(self):
        b = 84.
        left = [_w('Det', b - 1, b - .7), _w('nu.', b - .1, b + .2)]
        right = [_w('Det', b - .99, b - .69), _w('inte.', b - .2, b + .1), _w('Sedan.', b + 1.5, b + 1.9)]
        rows, outcomes = _seam(left, right)
        self.assertEqual([o['status'] for o in outcomes if o['text'] in ('nu.', 'inte.')], ['seam_conflict', 'seam_conflict'])
        self.assertTrue(all(o.get('reread') for o in outcomes if o['status'] == 'seam_conflict'))
        self.assertEqual(' '.join(r['source'] for r in rows), 'Det Sedan.')      # neither word is guessed into the text


class MeaningGuard(TestCase):
    def test_negations_numbers_signs_and_names(self):
        self.assertEqual(meaning_guard.meaning_change('Jag vill inte resa.', 'Jag vill gärna resa.'), ['negation'])
        self.assertEqual(meaning_guard.meaning_change('Wir warten 15 Minuten.', 'Wir warten 50 Minuten.'), ['number'])
        self.assertEqual(meaning_guard.meaning_change('det var −15', 'Det var 15.'), ['number'])
        self.assertEqual(meaning_guard.meaning_change('jag fick 50 %', 'Jag fick 50.'), ['number'])
        self.assertEqual(meaning_guard.meaning_change('vi fick 500€', 'Vi fick 500.'), ['number'])
        self.assertEqual(meaning_guard.meaning_change('vi vann 5-0', 'Vi vann 5 0.'), ['number'])
        self.assertEqual(meaning_guard.meaning_change('I cannot go.', "I can't go."), [])
        self.assertEqual(meaning_guard.meaning_change('Jag ser recieve där.', 'Jag ser receive där.'), [])


class VoteKeepsMeaning(TestCase):

    @staticmethod
    def vote(current, heard, language, **options):
        readings = [{'name': 'v2', 'text': heard, 'confidence': .6},
                    {'name': 'qwen', 'text': heard, 'confidence': .5, **({'language': options.pop('qwen_language')} if 'qwen_language' in options else {})}]
        return source_vote.vote_substitution(current, readings, [], language=language, **options)

    def test_every_language_keeps_negation_and_numbers(self):
        for current, heard, language in (('I can not see you.', 'I can now see you.', 'en'),
                                         ('Ich kann nicht gehen.', 'Ich kann jetzt gehen.', 'de'),
                                         ('Jag vill inte resa.', 'Jag vill gärna resa.', 'sv'),
                                         ('Yo no quiero salir.', 'Yo sí quiero salir.', 'es'),
                                         ('Io non voglio partire.', 'Io ora voglio partire.', 'it'),
                                         ('Je le dis jamais.', 'Je le dis demain.', 'fr'),
                                         ('Det gør jeg ikke.', 'Det gør jeg nu.', 'da'),
                                         ('Wir warten 15 Minuten.', 'Wir warten 50 Minuten.', 'de'),
                                         ('There are 15 minutes.', 'There are 50 minutes.', 'en')):
            with self.subTest(current=current):
                text, record = self.vote(current, heard, language)
                self.assertIsNone(text)
                self.assertTrue(record.get('meaning_conflict') or record.get('negation_conflict'))

    def test_spanish_language_after_a_german_specialist_failure_cannot_give_50(self):
        text, record = self.vote('Wir warten 15 Minuten.', 'Wir warten 50 Minuten.', 'de', qwen_language='Spanish', specialist_failed=True)
        self.assertIsNone(text)
        # no number at stake: the language conflict alone keeps the original
        text, record = self.vote('Wir warden zehn Minuten.', 'Wir warten zehn Minuten.', 'de', qwen_language='Spanish')
        self.assertIsNone(text)
        self.assertIn('language_conflict', record)
        text, record = self.vote('Wir warden zehn Minuten.', 'Wir warten zehn Minuten.', 'de', specialist_failed=True)
        self.assertIsNone(text)
        self.assertTrue(record['specialist_failed'])

    def test_a_documented_misspelling_can_still_be_corrected(self):
        text, record = self.vote('I will recieve it today.', 'I will receive it today.', 'en', qwen_language='English')
        self.assertEqual(text, 'I will receive it today.')
        self.assertEqual(record['decision'], 'ersatt (ordbyte)')

    def test_family_count_is_report_only(self):
        # Swedish specialist (a Whisper fine-tune) + Whisper large-v2: one Whisper voice, so only Qwen is independent.
        text, record = self.vote('Jag ser recieve där.', 'Jag ser receive där.', 'sv', specialist='kb-swedish')
        self.assertEqual(text, 'Jag ser receive där.')                        # report only: the decision is unchanged
        report = record['family_vote']
        self.assertEqual((report['mode'], report['independent_families'], report['would_apply']), ('report', ['qwen'], False))
        # Tamil: Qwen as specialist and as witness is one voice.
        report = model_families.independent_report('qwen-tamil', ['whisper-large-v2', 'qwen3-asr'], 'ta')
        self.assertEqual(report['independent_families'], ['whisper'])
        # Two Whisper variants are one family.
        self.assertEqual(model_families.independent_report('parakeet-en-v2', ['whisper-large-v2', 'whisper-large-v3'])['independent_families'], ['whisper'])
        self.assertTrue(model_families.independent_report('parakeet-en-v2', ['whisper-large-v2', 'qwen3-asr'])['would_apply'])
        # Norwegian has no supported Qwen witness: a visible gap.
        self.assertTrue(model_families.independent_report('nb-norwegian', ['whisper-large-v2'], 'no')['independent_support_missing'])

    def test_word_check_and_vote_share_one_catalogue(self):
        import word_check
        self.assertIs(word_check.FAMILIES, model_families.FAMILIES)
        self.assertEqual(word_check.family('kb-swedish'), 'whisper')
        self.assertEqual(word_check.family('qwen-tamil'), 'qwen')


class FailedSpecialistIsNotSettled(TestCase):
    def test_a_failed_specialist_reread_stays_unresolved_even_after_a_vote(self):
        row = {'id': 1, 'source': 'Wir warten 15 Minuten.', 'source_reader': 'whisper-german', 'source_language': 'de'}
        record = {'id': 1, 'current': row['source'], 'error': 'Specialisten gav ogiltiga ordtider.',
                  'vote': {'after': row['source'], 'before': row['source']}}
        self.assertEqual(specialist_reread.unresolved_specialist_rows([row], [record], [1]), {1})
        record = {'id': 1, 'current': row['source'], 'vote': {'meaning_conflict': ['number']}}
        self.assertEqual(specialist_reread.unresolved_specialist_rows([row], [record], [1]), {1})

    def test_missing_independent_reader_is_visible(self):
        worker = SimpleNamespace(SOURCE_VOTE_ENABLED=True, SECOND_READER_ENABLED=True)
        row = {'id': 1, 'source': 'Det er fint.', 'source_reader': 'nb-norwegian', 'source_language': 'no',
               'asr_words': [{'text': t, 'start': i, 'end': i + .5} for i, t in enumerate('Det er fint.'.split())]}
        record = {'second_reader': {'text': 'Det er fint.'}, 'qwen_reader': {'skipped': 'Qwen3-ASR saknar språket'}}
        self.assertFalse(specialist_reread.apply_vote(worker, {}, [row], row, record))
        gap = record['independent_support_missing']
        self.assertEqual(gap['readers'], {'qwen3-asr': 'Qwen3-ASR saknar språket'})
        self.assertTrue(gap['family_vote']['independent_support_missing'])


class LastWordCheck(TestCase):

    def plan(self, last, detached=True):
        words = [{'text': t, 'start': 10 + .3 * i, 'end': 10 + .3 * i + .25} for i, t in enumerate(['Det', 'gör', 'jag', 'nog'])]
        extra = {'text': last, 'start': 11.3, 'end': 11.55}
        words = words[:3] + [extra]
        if detached:
            words.append({'text': '.', 'start': 11.56, 'end': 11.6})
            source = ' '.join(w['text'] for w in words[:-1]) + '.'
        else:
            words[-1] = {**extra, 'text': last + '.'}
            source = ' '.join(w['text'] for w in words)
        row = {'id': 1, 'start': 10., 'end': 11.6, 'source': source, 'asr_words': words, 'source_language': 'sv', 'source_reader': 'kb-swedish'}
        left = {'id': 0, 'start': 8., 'end': 9.7, 'source': 'Före.', 'source_language': 'sv', 'source_reader': 'kb-swedish'}
        right = {'id': 2, 'start': 11.7, 'end': 12.5, 'source': 'Efter.', 'source_language': 'sv', 'source_reader': 'kb-swedish'}
        job = {'language_routing': {'status': 'complete', 'whole_track_exhausted': True, 'strict_speech': [{'start': 8., 'end': 11.2}, {'start': 11.7, 'end': 12.5}]},
               'language_reader_plan': {'windows': [{'reader': dict(READERS['sv']), 'start': 0., 'end': 30.}]}}
        return list(cue_tails.plans(job, [left, row, right]))

    def test_negations_are_never_offered_for_deletion(self):
        for last in ('inte', 'ikke', 'nicht', 'jamais', 'not'):
            for detached in (True, False):
                with self.subTest(last=last, detached=detached):
                    self.assertEqual(self.plan(last, detached), [])

    def test_an_ordinary_unsupported_word_is_still_checked(self):
        self.assertEqual(len(self.plan('nogo', True)), 1)

    def test_supported_tail_refuses_a_meaning_change(self):
        prefix = [{'text': 'Det', 'start': 10., 'end': 10.25}, {'text': 'gör', 'start': 10.3, 'end': 10.55}, {'text': 'jag', 'start': 10.6, 'end': 10.85}]
        row = {'source': 'Det gör jag inte.', 'start': 10.}
        with patch.object(cue_tails, 'timed_rows', return_value=[{'source': 'Före.'}, {'source': 'Det gör jag.', 'start': 10., 'end': 10.85}, {'source': 'Efter.'}]):
            plan = ({'source': 'Före.'}, row, {'source': 'Efter.'}, prefix, {})
            reading = {'text': 'Före. Det gör jag. Efter.'}
            self.assertIsNone(cue_tails.supported_tail(plan, reading, reading))


if __name__ == '__main__':
    unittest.main()
