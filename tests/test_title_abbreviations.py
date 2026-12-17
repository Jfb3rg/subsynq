import sys
import unittest

sys.path[:0] = ['/app', '/ai']
import language_readers
from test_language_readers import language_map


def rows_of(items, text=None):
    region = language_readers.plan(language_map())[0]
    text = text or ' '.join(word for word, _, _ in items)
    return language_readers.timed_rows({'text': text, 'items': [{'text': w, 'start': s, 'end': e} for w, s, e in items]}, region)


class TitleTests(unittest.TestCase):
    def test_a_title_stays_with_the_name_it_belongs_to(self):
        rows = rows_of([('Mr.', 1.0, 1.16), ('Gunn,', 1.24, 1.5), ('I', 1.6, 1.7), ('presume?', 1.7, 2.2)])
        self.assertEqual([r['source'] for r in rows], ['Mr. Gunn, I presume?'])
        self.assertEqual((rows[0]['start'], rows[0]['end']), (1.0, 2.2))
        self.assertEqual([w['text'] for w in rows[0]['asr_words']], ['Mr.', 'Gunn,', 'I', 'presume?'])

    def test_every_common_title_and_any_capitalisation(self):
        for title in ('Mr.', 'MR.', 'mr.', 'Mrs.', 'Ms.', 'Dr.', 'Prof.', 'Sgt.', 'Capt.', 'Lt.', 'Col.', 'Gen.', 'Maj.', 'Mme.', 'Mlle.'):
            with self.subTest(title=title):
                rows = rows_of([(title, 1.0, 1.2), ('Gunn', 1.3, 1.6), ('left.', 1.7, 2.0)])
                self.assertEqual(len(rows), 1)

    def test_a_real_sentence_end_still_ends_the_row(self):
        rows = rows_of([('Hello.', 1.0, 1.4), ('Gunn', 1.5, 1.8), ('left.', 1.9, 2.2)])
        self.assertEqual([r['source'] for r in rows], ['Hello.', 'Gunn left.'])
        self.assertEqual(len(rows_of([('Wait.', 1.0, 1.3), ('Gunn?', 1.4, 1.8)])), 2)

    def test_a_title_that_ends_the_speech_or_is_followed_by_a_long_pause_does_not_swallow_the_next_row(self):
        self.assertEqual([r['source'] for r in rows_of([('Mr.', 1.0, 1.2)])], ['Mr.'])
        rows = rows_of([('Mr.', 1.0, 1.2), ('Gunn,', 3.0, 3.3), ('hi.', 3.4, 3.6)])
        self.assertEqual([r['source'] for r in rows], ['Mr.', 'Gunn, hi.'])

    def test_a_title_in_the_middle_of_a_sentence_does_not_cut_it(self):
        rows = rows_of([('I', 1.0, 1.1), ('met', 1.1, 1.3), ('Dr.', 1.3, 1.5), ('Smith', 1.6, 1.9), ('today.', 1.9, 2.3)])
        self.assertEqual([r['source'] for r in rows], ['I met Dr. Smith today.'])

    def test_other_words_ending_in_a_full_stop_are_not_treated_as_titles(self):
        for word in ('Mister.', 'Door.', 'Hmm.', 'Mr', 'Doctor.'):
            with self.subTest(word=word):
                self.assertEqual(len(rows_of([(word, 1.0, 1.3), ('Gunn', 1.4, 1.7), ('left.', 1.8, 2.1)])), 2 if word.endswith('.') else 1)


if __name__ == '__main__':
    unittest.main()
