import hashlib
import os
import unittest
from unittest.mock import patch

import source_units
import target_repeats
import word_validity
import worker
from language_readers import refresh_text_offsets
from reader_timing import display_evidence
from speech_timing import _safe_words, _supported_short, checked_layout, export_check
from subtitle_layout import format_srt
from translation_qa import deterministic_flags


def row(words=(('Go', 1., 1.4), ('home', 1.4, 1.9)), **extra):
    words = [dict(text=t, start=a, end=b) for t, a, b in words]
    text = ' '.join(w['text'] for w in words)
    return refresh_text_offsets({**dict(id=0, start=1., end=1.9, source=text, sv='Gå hem', source_language='en',
                                        asr_source_sha256=hashlib.sha256(text.encode()).hexdigest(), asr_words=words), **extra})


def decisions(item):
    shown = display_evidence([item])[0]
    return {source_units.spans(item) is not None, _safe_words(item) is not None, _safe_words(shown) is not None,
            word_validity.reason(item) is None}


class WordTimes(unittest.TestCase):
    def test_overlap_and_overrun_get_one_decision_everywhere(self):
        for ms, valid in ((0, True), (1, False), (5, False)):
            s = ms/1000
            for name, item in dict(overlap=row((('Go', 1., 1.4+s), ('home', 1.4, 1.9))), end=row(end=1.9-s), start=row(start=1.+s)).items():
                with self.subTest(ms=ms, name=name):
                    self.assertEqual(decisions(item), {valid})

    def test_only_rounding_is_tolerated(self):
        sample = 1/16000
        for item, valid in ((row((('Go', 1., 1.4+sample*.99), ('home', 1.4, 1.9))), True),
                            (row((('Go', 1., 1.4+sample*1.5), ('home', 1.4, 1.9))), False),
                            (row((('Go', 1., 1.4), ('home', 1.4, 1.9004))), True),
                            (row((('Go', 1., 1.4), ('home', 1.4, 1.9006))), False)):
            with self.subTest(words=item['asr_words']):
                self.assertEqual(decisions(item), {valid})

    def test_changed_text_ends_the_old_times_and_punctuation_does_not(self):
        for text in ('Go there', 'Go home now', 'Go', 'home Go'):
            with self.subTest(text=text):
                self.assertEqual(decisions(row(source=text)), {False})
                self.assertEqual(decisions({**row(), 'source': text, 'asr_source_sha256': source_units.digest(text)}), {False})
        for text in ('Go home.', 'Go, home!', 'go home'):
            with self.subTest(text=text):
                self.assertEqual(decisions(row(source=text, source_before_punctuation='Go home', punctuated_source=text)), {True})

    def test_new_time_coupling_makes_the_row_usable_again(self):
        item = row()
        positions = source_units.spans(item)
        proposal = source_units.project(item, 'Go here', [dict(index=1, before='home', after='here')], positions)
        self.assertEqual(decisions({**item, **proposal}), {True})

    def test_short_row_with_old_times_loses_its_support_in_preview_and_file(self):
        short = row((('Go', 1., 1.15),), start=1., end=1.15, sv='Gå')
        self.assertTrue(_supported_short(short))
        stale = {**short, 'source': 'Stop'}
        self.assertFalse(_supported_short(stale))
        rejected = []
        for item in (short, stale):
            shown, owners = display_evidence([item]), []
            cues, limits = checked_layout(shown, 'sv', 10., ownership=owners)
            rejected.append(export_check(format_srt(cues), shown, 'sv', owners, 10., cues=cues, limits=limits)['rejected'])
        self.assertEqual(rejected, [0, 1])


def pair(first, second, **extra):
    rows = [dict(id=1, start=1., end=2., source=first[0], sv=first[1], source_language='en'),
            dict(id=2, start=2.1, end=3., source=second[0], sv=second[1], source_language='en')]
    for key, values in extra.items():
        for r, value in zip(rows, values):
            r[key] = value
    return rows


ADDED = (('We are going down to the', 'Vi går ner till hamnen'), ('harbour to look at the boats', 'hamnen för att se båtarna'))


class TargetRepeats(unittest.TestCase):
    def test_one_source_word_on_two_target_edges_gives_one_finding_with_both_rows(self):
        rows = pair(*ADDED)
        found = [f for f in deterministic_flags(rows) if f.get('check') == target_repeats.VERSION]
        self.assertEqual(len(found), 1)
        self.assertEqual((found[0]['row_ids'], found[0]['target_quote'], found[0]['category']), ([1, 2], 'hamnen', 'meaning'))
        self.assertEqual([f['id'] for f in target_repeats.requests(rows)], [1, 2])
        self.assertEqual([r['sv'] for r in rows], [t for _, t in ADDED])

    def test_real_repetition_echo_idiom_and_emphasis_are_protected(self):
        cases = dict(
            source_repeats=pair(('We go to the harbour', 'Vi går till hamnen'), ('harbour, not the town', 'hamnen, inte staden')),
            speakers=pair(*ADDED, speaker=(0, 1)),
            emphasis=pair(('Never', 'Aldrig,'), ('do that again', 'aldrig mer')),
            sentence=pair(('He went home.', 'Han gick hem.'), ('The way is long', 'Hem är långt')),
            alone=pair(('Look', 'Titta'), ('over there', 'titta')),
            dash=pair(ADDED[0], (ADDED[1][0], '- hamnen för att se')),
            idiom=pair(('Bye now', 'hej hej'), ('my old friend', 'hej min vän')),
            grammar=pair(('Is that the thing', 'Är det det'), ('you want to have', 'det du vill ha')),
            function=pair(('He thinks about', 'Han tänker på'), ('Saturday all day long', 'på lördag hela dagen')),
            far=pair(*ADDED, start=(1., 9.), end=(2., 10.)))
        for name, rows in cases.items():
            with self.subTest(name=name):
                self.assertEqual(target_repeats.findings(rows, 'sv'), [])

    def test_a_doubled_reading_is_a_source_question_not_a_translation_error(self):
        rows = pair(('We go to the harbour', 'Vi går till hamnen'), ('harbour to look', 'hamnen för att titta'))
        for r, words in zip(rows, ([('harbour', 1.6, 2.)], [('harbour', 1.62, 2.02)])):
            r['asr_words'] = [dict(text=t, start=a, end=b) for t, a, b in words]
        found, = target_repeats.findings(rows, 'sv')
        self.assertEqual((found['kind'], found['category']), ('asr_duplicate', 'source_uncertain'))
        self.assertEqual(target_repeats.requests(rows), [])

    def test_other_target_languages_use_the_same_rule(self):
        rows = pair(*ADDED)
        for r, text in zip(rows, ('Wir gehen runter zum Hafen', 'Hafen, um Boote zu sehen')):
            r['de'] = text
        self.assertEqual(len([f for f in deterministic_flags(rows, 'de') if f.get('check') == target_repeats.VERSION]), 1)

    def test_light_review_asks_for_one_repair_with_both_rows_and_reports_what_remains(self):
        import tempfile
        from pathlib import Path
        for repaired in (True, False):
            rows, asked = pair(*ADDED), []
            def repair(job, rows, flags, **options):
                asked.append(flags)
                return [{**r, 'sv': 'Vi går ner till'} if repaired and r['id'] == 1 else dict(r) for r in rows]
            def assess(rows, *, audit, **options):
                audit.append(dict(ids=[2], bad_ids=[2], flags=deterministic_flags(rows), deterministic='non_latin_and_units'))
            job = dict(id=1)
            with self.subTest(repaired=repaired), tempfile.TemporaryDirectory() as folder, \
                    patch.object(worker, 'QUALITY_REPORTS', Path(folder)), patch.object(worker, 'SV_GUARD', False), \
                    patch.object(worker, 'assess_translation_quality', side_effect=assess), \
                    patch.object(worker, 'checked_translation_repair', side_effect=repair), \
                    patch('reading_budget.plan', return_value={}), \
                    patch('reading_budget.shorten', side_effect=lambda w, j, rows, *a: (rows, {})), \
                    patch('quality_notes.check_rows'), patch('quality_notes.require_clean'):
                worker.review_light(job, rows, 'once')
            self.assertEqual([sorted(f['id'] for f in flags) for flags in asked], [[1, 2]])
            self.assertEqual(len(job['doubtful_rows']), 0 if repaired else 1)


if __name__ == '__main__':
    unittest.main()
