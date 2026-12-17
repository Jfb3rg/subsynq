import copy
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _path in ('/app', '/ai', str(_ROOT / 'app'), str(_ROOT / 'ai')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import swedish_grammar
from speech_timing import checked_layout, pad_reading_time, redivide, redivide_with_reasons


class SwedishDeterminerTests(unittest.TestCase):
    def rows(self, *texts):
        return [{'id': index, 'sv': text} for index, text in enumerate(texts)]

    def test_lexicon_is_versioned(self):
        self.assertEqual(swedish_grammar.LEXICON_VERSION, 'sv-noun-0.8.545.1')
        self.assertEqual(len(swedish_grammar.LEXICON_SHA256), 64)

    def test_en_troll_and_den_trollet(self):
        rows = self.rows('Jag såg en troll i skogen.', 'Den trollet var stort.', 'Hej hopp.')
        self.assertEqual(swedish_grammar.proposals(rows), {0: 'Jag såg ett troll i skogen.', 1: 'Det trollet var stort.'})

    def test_correct_text_and_greeting_unchanged(self):
        rows = self.rows('Hej hopp.', 'Jag såg ett troll.', 'Det trollet sov.', 'Är du där?', 'Min bok.')
        self.assertEqual(swedish_grammar.proposals(rows), {})

    def test_possessive(self):
        self.assertEqual(swedish_grammar.proposals(self.rows('Det här är mitt bok.')), {0: 'Det här är min bok.'})

    def test_numerus_ambiguity_abstains(self):
        self.assertEqual(swedish_grammar.proposals(self.rows('Det är min troll.')), {})

    def test_pronoun_reading_abstains(self):
        self.assertEqual(swedish_grammar.proposals(self.rows('Ge den trollet mat.')), {})
        self.assertEqual(swedish_grammar.proposals(self.rows('Det boken säger stämmer.')), {})

    def test_names_quotes_unknown_adjectives_and_multiple_abstain(self):
        rows = self.rows('Jag såg en Troll.', 'Han sa "en troll".', 'Jag såg en glimz.', 'Jag såg en stort troll.',
                         'En troll och ett bok.', 'Jag har 2 troll.')
        self.assertEqual(swedish_grammar.proposals(rows), {})

    def test_protected_rows_and_other_keys(self):
        rows = [{'id': 0, 'sv': 'Jag såg en troll.', 'protected': True}, {'id': 1, 'sv': None}, {'id': 2}]
        self.assertEqual(swedish_grammar.proposals(rows), {})
        self.assertEqual(swedish_grammar.proposals([{'id': 0, 'nb': 'en troll'}], target_key='nb'), {0: 'ett troll'})

    def test_case_and_spacing_preserved(self):
        self.assertEqual(swedish_grammar.proposals(self.rows('En  troll\nkom.')), {0: 'Ett  troll\nkom.'})

    def test_safe(self):
        self.assertTrue(swedish_grammar.safe('Jag såg en troll.', 'Jag såg ett troll.'))
        self.assertFalse(swedish_grammar.safe('Jag såg en troll.', 'Jag såg ett troll!'))
        self.assertFalse(swedish_grammar.safe('Jag såg en troll.', 'Vi såg ett troll.'))
        self.assertFalse(swedish_grammar.safe('Jag såg en troll.', 'Jag såg trollet.'))
        self.assertFalse(swedish_grammar.safe('Jag såg ett troll.', 'Jag såg en troll.'))
        self.assertFalse(swedish_grammar.safe('Hej hopp.', 'Hej hopp.'))
        self.assertFalse(swedish_grammar.safe(None, 'x'))

    def test_input_not_mutated(self):
        rows = self.rows('Jag såg en troll.')
        snapshot = copy.deepcopy(rows)
        swedish_grammar.proposals(rows)
        self.assertEqual(rows, snapshot)


def _words(start, end, count):
    step = (end - start) / count
    return [{'start': round(start + i * step, 3), 'end': round(start + (i + 1) * step - .1, 3), 'probability': .9}
            for i in range(count)]


class RedivideTests(unittest.TestCase):
    def pair(self, **changes):
        first = {'speaker':'A', 'id': 0, 'start': 10.0, 'end': 10.6, 'sv': 'Vi gick', 'words': _words(10.0, 10.6, 2)}
        second = {'speaker':'A', 'id': 1, 'start': 10.7, 'end': 14.0, 'sv': 'till stan, men sedan regnade det.',
                  'words': _words(10.7, 14.0, 6)}
        first.update(changes.get('first', {}))
        second.update(changes.get('second', {}))
        return [first, second], [{'start': 9.9, 'end': 14.1}]

    def test_moves_words_at_clause_boundary_and_improves(self):
        rows, spans = self.pair()
        result, notes = redivide_with_reasons(rows, spans, 100.0)
        self.assertEqual(notes[-1]['outcome'], 'redivided', notes)
        self.assertEqual(' '.join(r['sv'] for r in result), ' '.join(r['sv'] for r in rows))
        self.assertEqual(result[0]['start'], 10.0)
        self.assertEqual(result[1]['end'], 14.0)
        self.assertEqual((result[0]['sv'], result[1]['sv']), ('Vi gick till stan,', 'men sedan regnade det.'))
        self.assertGreater(result[1]['start'], 10.7)
        self.assertIn(result[1]['start'], [w['start'] for w in rows[0]['words'] + rows[1]['words']])
        self.assertGreaterEqual(round(result[1]['start'] - result[0]['end'], 3), .08)
        self.assertEqual(result[0]['redivided']['before'][0]['text'], rows[0]['sv'])
        checked_layout(result, 'sv', 100.0)
        self.assertEqual(redivide(rows, spans, 100.0), result)

    def test_sentence_end_hej_hopp_and_question_kept(self):
        rows, spans = self.pair(first={'sv': 'Hej hopp.'})
        self.assertEqual(redivide(rows, spans, 100.0), rows)
        rows, spans = self.pair(first={'sv': 'Är du där?'})
        self.assertEqual(redivide(rows, spans, 100.0), rows)

    def test_speaker_language_pause_and_dash_kept(self):
        for changes in ({'second': {'speaker': 'B'}, 'first': {'speaker': 'A'}},
                        {'second': {'language': 'en'}, 'first': {'language': 'sv'}},
                        {'second': {'sv': '- kom fram.'}}):
            rows, spans = self.pair(**changes)
            self.assertEqual(redivide(rows, spans, 100.0), rows, changes)
        rows, _ = self.pair()
        self.assertEqual(redivide(rows, [{'start': 9.9, 'end': 10.6}, {'start': 10.7, 'end': 14.0}], 100.0), rows)
        self.assertEqual(redivide(rows, [], 100.0), rows)

    def test_missing_or_weak_word_times_kept(self):
        rows, spans = self.pair()
        del rows[1]['words']
        self.assertEqual(redivide(rows, spans, 100.0), rows)
        rows, spans = self.pair()
        rows[0]['words'][1]['probability'] = .1
        self.assertEqual(redivide(rows, spans, 100.0), rows)
        rows, spans = self.pair()
        rows[0]['words'][0]['start'] = 9.0
        self.assertEqual(redivide(rows, spans, 100.0), rows)

    def test_direction_must_match(self):
        rows, spans = self.pair()
        result = redivide(rows, spans, 100.0)
        moved = len(result[0]['sv'].split()) - len(rows[0]['sv'].split())
        self.assertGreater(moved, 0)
        self.assertGreater(len(result[0]['words']), len(rows[0]['words']))

    def test_no_clause_boundary_kept(self):
        rows, spans = self.pair(second={'sv': 'till den mörka stan i regnet.'})
        self.assertEqual(redivide(rows, spans, 100.0), rows)

    def test_protected_padded_and_invalid_input_kept(self):
        rows, spans = self.pair(first={'protected': True})
        self.assertEqual(redivide(rows, spans, 100.0), rows)
        rows, spans = self.pair(first={'reading_time_source_end': 10.5})
        self.assertEqual(redivide(rows, spans, 100.0), rows)
        rows, spans = self.pair()
        self.assertEqual(redivide(rows, spans, float('nan')), rows)
        self.assertEqual(redivide(rows, [{'start': 'x', 'end': 1}], 100.0), rows)
        self.assertEqual(redivide([{'id': 0, 'start': 5, 'end': 4, 'sv': 'x'}], spans, 100.0),
                         [{'id': 0, 'start': 5, 'end': 4, 'sv': 'x'}])

    def test_readable_pairs_untouched_and_input_not_mutated(self):
        rows, spans = self.pair(first={'sv': 'Ja, och', 'end': 11.5, 'words': _words(10.0, 11.5, 2)},
                                second={'start': 11.6, 'words': _words(11.6, 14.0, 4)})
        self.assertEqual(redivide(rows, spans, 100.0), rows)
        rows, spans = self.pair()
        snapshot = copy.deepcopy(rows)
        redivide(rows, spans, 100.0)
        self.assertEqual(rows, snapshot)

    def test_deterministic_and_padding_still_runs(self):
        rows, spans = self.pair()
        first = redivide(rows, spans, 100.0)
        self.assertEqual(redivide(rows, spans, 100.0), first)
        padded, _ = pad_reading_time(first, spans, 100.0, readable=True)
        checked_layout(padded, 'sv', 100.0)


if __name__ == '__main__':
    unittest.main()
