import sys
import unittest
from unittest import TestCase

sys.path[:0] = ['/app', '/ai']
import meaning_guard
import source_vote
from meaning_guard import meaning_change, protected_word, quantities


def vote(current, heard, language):
    readings = [{'name': 'v2', 'text': heard, 'confidence': .6}, {'name': 'qwen', 'text': heard, 'confidence': .5}]
    return source_vote.vote_substitution(current, readings, [], language=language)


class ReviewCases(TestCase):

    def test_number_word_and_written_currency_are_refused(self):
        self.assertEqual(meaning_change('I paid fifteen dollars today', 'I paid fifty dollars today'), ['number'])
        self.assertEqual(meaning_change('I paid 15 dollars today', 'I paid 15 euros today'), ['number'])

    def test_the_vote_keeps_the_original_and_marks_it(self):
        for before, after in (('I paid fifteen dollars today', 'I paid fifty dollars today'),
                              ('I paid 15 dollars today', 'I paid 15 euros today')):
            with self.subTest(after=after):
                text, record = vote(before, after, 'en')
                self.assertIsNone(text)
                self.assertEqual(record['meaning_conflict'], ['number'])
                self.assertIn('kräver separat ljudkontroll', record['decision'])

    def test_controls_from_the_review_still_hold(self):
        self.assertEqual(meaning_change('I can not see you.', 'I can now see you.'), ['negation'])
        self.assertEqual(meaning_change('There are 15 minutes.', 'There are 50 minutes.'), ['number'])
        text, record = vote('I will recieve fifteen dollars.', 'I will receive fifteen dollars.', 'en')
        self.assertEqual(text, 'I will receive fifteen dollars.')
        self.assertEqual(record['decision'], 'ersatt (ordbyte)')


class SameAmountWrittenAnotherWay(TestCase):

    def assertSame(self, *texts):
        first = quantities(texts[0])
        self.assertTrue(first, texts[0])
        for text in texts[1:]:
            with self.subTest(text=text):
                self.assertEqual(quantities(text), first)
                self.assertEqual(meaning_change(texts[0], text), [])

    def test_english(self):
        self.assertSame('I paid fifteen dollars today', 'I paid 15 dollars today', 'I paid $15 today',
                        'I paid $ 15 today', 'I paid 15$ today')
        # The same amount; "USD" mid-sentence is still a capitalised word for the separate name check.
        self.assertEqual(quantities('I paid 15 USD today'), quantities('I paid fifteen dollars today'))
        self.assertSame('It was twenty-five percent', 'It was 25 %', 'It was 25%', 'It was 25 per cent')
        self.assertSame('a thousand dollars', '1,000 dollars', '1000 dollars', 'one thousand dollars')
        self.assertSame('two million dollars', '2 million dollars', '2,000,000 dollars')
        self.assertSame('one hundred and five miles', '105 miles', 'one hundred five miles')

    def test_germanic(self):
        self.assertSame('Das kostet fünfzehn Euro', 'Das kostet 15 Euro')
        self.assertSame('Das kostet zweitausendfünfhundert Euro', 'Das kostet 2500 Euro', 'Das kostet 2.500 Euro')
        self.assertSame('Wir warten eine Stunde', 'Wir warten 1 Stunde')
        self.assertSame('Het kost vijfentwintig euro', 'Het kost 25 euro', 'Het kost €25')

    def test_scandinavian(self):
        self.assertSame('det kostar femton kronor', 'det kostar 15 kronor', 'det kostar 15 kr')
        self.assertSame('det kostar tjugofem kronor', 'det kostar 25 kr')
        self.assertSame('det tar en timme', 'det tar 1 timme')
        self.assertSame('femtio procent', '50 %')
        self.assertSame('det koster tjuefem kroner', 'det koster 25 kroner', 'det koster femogtjue kroner')
        self.assertSame('det koster femogtyve kroner', 'det koster 25 kr')

    def test_romance(self):
        self.assertSame('pagué quince dólares hoy', 'pagué 15 dólares hoy', 'pagué $15 hoy')
        self.assertSame('pagué dos mil quinientos euros', 'pagué 2500 euros', 'pagué 2.500 €')
        self.assertSame('veintiún euros', '21 euros')
        self.assertSame("j'ai payé quatre-vingt-dix-sept euros", "j'ai payé 97 euros", "j'ai payé 97 €")
        self.assertSame('cinquante pour cent', '50 %')
        self.assertSame('ho pagato ventitré euro', 'ho pagato 23 euro')
        self.assertSame('paguei vinte e cinco euros', 'paguei 25 euros', 'paguei 25 €')

    def test_signs_decimals_and_units(self):
        self.assertSame('minus 15 grader', '-15 grader', '−15 grader')
        self.assertSame('3,5 km', '3.5 km', '3.5km')
        self.assertEqual(quantities('20 °C'), quantities('20°C'))
        self.assertEqual(quantities('20 °C'), quantities('20 celsius'))
        self.assertSame('50 km/h', '50 kmh')
        self.assertSame('$1.50', '1,50 dollars')

    def test_ranges(self):
        self.assertSame('15-20 minutes', '15–20 minutes', '15 - 20 minutes', '15 to 20 minutes',
                        'fifteen to twenty minutes', '15 minutes to 20 minutes')
        self.assertSame('15 bis 20 Minuten', '15-20 Minuten')
        self.assertSame('15 till 20 minuter', '15-20 minuter')
        self.assertSame('de 10 a 20 euros', 'de 10-20 euros')
        self.assertSame('$15-20', '$15-$20', '15-20 dollars')

    def test_series(self):
        self.assertSame('one, two, three', '1, 2, 3', '1 2 3')
        self.assertSame('three, two, one', '3, 2, 1')
        self.assertSame('uno, dos, tres', '1, 2, 3')


class ChangedQuantityIsRefused(TestCase):

    def assertChanged(self, before, after):
        with self.subTest(before=before, after=after):
            self.assertIn('number', meaning_change(before, after))

    def test_number_words(self):
        for before, after in (('I paid fifteen dollars today', 'I paid fifty dollars today'),
                              ('I paid fifteen dollars today', 'I paid 50 dollars today'),
                              ('Das kostet fünfzehn Euro', 'Das kostet fünfzig Euro'),
                              ('det kostar femton kronor', 'det kostar femtio kronor'),
                              ('det koster femten kroner', 'det koster femti kroner'),
                              ('pagué quince dólares hoy', 'pagué cincuenta dólares hoy'),
                              ("j'ai payé quinze euros", "j'ai payé cinquante euros"),
                              ('ho pagato quindici euro', 'ho pagato cinquanta euro'),
                              ('paguei quinze euros', 'paguei cinquenta euros'),
                              ('het kost vijftien euro', 'het kost vijftig euro'),
                              ('I paid one dollar', 'I paid two dollars'),
                              ('un euro', 'dos euros'), ('en krona', 'två kronor'), ('ein Euro', 'zwei Euro'),
                              ('two million dollars', 'two billion dollars'), ('15 thousand dollars', '15 dollars'),
                              ('dos mil euros', 'dos euros'), ('half an hour', 'an hour')):
            self.assertChanged(before, after)

    def test_currencies(self):
        for before, after in (('I paid 15 dollars today', 'I paid 15 euros today'),
                              ('I paid $15 today', 'I paid €15 today'), ('I paid $15 today', 'I paid 15 today'),
                              ('I paid fifteen dollars', 'I paid fifteen'),
                              ('det kostar 15 kronor', 'det kostar 15 euro'),
                              ('pagué 15 dólares', 'pagué 15 euros'), ("j'ai payé 15 euros", "j'ai payé 15 dollars"),
                              ('paid in dollars', 'paid in euros'), ('50 cents', '50 dollars'),
                              ('vi fick 500€', 'Vi fick 500.')):
            self.assertChanged(before, after)

    def test_units_and_percent(self):
        for before, after in (('5 km', '5 miles'), ('5 kg', '5 g'), ('15 minutes', '15 hours'),
                              ('Wir warten 15 Minuten', 'Wir warten 15 Stunden'), ('15 minuter', '15 timmar'),
                              ('15 minutos', '15 horas'), ('jag fick 50 %', 'Jag fick 50.'),
                              ('fifty percent', 'fifty'), ('20 °C', '20 °F'), ('15 km per hour', '15 km per day'),
                              ('två mil', 'två km')):
            self.assertChanged(before, after)

    def test_signs_decimals_ranges_and_order(self):
        for before, after in (('det var −15', 'Det var 15.'), ('minus 15', '15'), ('3.5 km', '35 km'),
                              ('vi vann 5-0', 'Vi vann 5 0.'), ('15-20 minutes', '15-25 minutes'),
                              ('15 to 20 dollars', '15 or 20 dollars'), ('1 2 3', '1 3 2'),
                              ('one two three', 'one three two'), ('12:30', '12:50'), ('the 15th', 'the 15'),
                              ('007', '7'), ('una vez', 'dos veces'), ('the one', 'the two'), ('sex år', 'sju år')):
            self.assertChanged(before, after)

    def test_every_route_shares_the_check_through_the_vote(self):
        for before, after, language in (('Pagué quince dólares hoy.', 'Pagué cincuenta dólares hoy.', 'es'),
                                        ('Jag betalade femton kronor.', 'Jag betalade femtio kronor.', 'sv'),
                                        ('Ich zahlte fünfzehn Euro.', 'Ich zahlte fünfzig Euro.', 'de'),
                                        ("J'ai payé quinze euros.", "J'ai payé quinze dollars.", 'fr')):
            with self.subTest(after=after):
                text, record = vote(before, after, language)
                self.assertIsNone(text)
                self.assertIn('number', record['meaning_conflict'])


class OrdinaryWordsAreNotQuantities(TestCase):

    def test_no_quantity(self):
        for text in ('I want to go', 'I want too go', 'Jag har en katt', 'Il est en retard', 'Er hat ein Haus',
                     'The one I saw', 'Ni hablar', 'Det var fire', 'Je ne sais pas', 'Io ora voglio partire',
                     'The time is right'):
            with self.subTest(text=text):
                self.assertEqual(quantities(text), [])

    def test_corrections_go_through(self):
        for before, after in (('I want too go', 'I want to go'), ('Jag har ett katt', 'Jag har en katt'),
                              ('I will recieve fifteen dollars.', 'I will receive fifteen dollars.'),
                              ('Er hat eine Haus', 'Er hat ein Haus'), ('up to five', 'up to 5'),
                              ('en trois jours', 'en 3 jours'), ('Pagué quince dolares.', 'Pagué quince dólares.'),
                              ('vi tog dos casas', 'vi tog das casas'), ('un chat', 'une chatte')):
            with self.subTest(after=after):
                self.assertEqual(meaning_change(before, after), [])

    def test_a_following_word_is_not_given_the_left_unit(self):
        self.assertEqual(quantities('I paid 15 dollars to 20 people'),
                         [('n', '15', 'dollar', False), ('-',), ('n', '20', None, False)])

    def test_known_ambiguity_is_documented(self):
        # Danish "tres" (60) is written like Spanish "tres" (3): Spanish wins, so a Danish 60 -> 3 is refused.
        self.assertEqual(meaning_guard.PHRASE_CONFLICTS, frozenset({('tres',)}))
        self.assertIn('number', meaning_change('tres kroner', '60 kroner'))
        # Spanish "mil" is a thousand only before a number, a currency or "millones"; otherwise it may be a
        # Swedish mile, and "dos mil" is not claimed equal to 2000.
        self.assertIn('number', meaning_change('en el año dos mil', 'en el año 2000'))


class KnownSourceLanguage(TestCase):

    def test_language_settles_shared_spellings(self):
        self.assertEqual(meaning_change('det är sex', 'det är 6', 'sv'), [])
        self.assertIn('number', meaning_change('det är sex', 'det är 6'))
        self.assertIn('number', meaning_change('det är sex', 'det är sju', 'sv'))
        self.assertEqual(meaning_change('tengo dos perros', 'tengo 2 perros', 'es'), [])
        self.assertEqual(meaning_change('en el año dos mil', 'en el año 2000', 'es'), [])
        self.assertEqual(meaning_change('en el año dos mil', 'en el año 2000', 'es-MX'), [])
        self.assertIn('number', meaning_change('två mil', 'två km', 'sv'))
        self.assertEqual(meaning_change('tres kroner', '60 kroner', 'da'), [])
        self.assertEqual(meaning_change('tres euros', '3 euros', 'es'), [])

    def test_the_vote_passes_the_language(self):
        text, record = vote('Tengo dos perros.', 'Tengo tres perros.', 'es')
        self.assertIsNone(text)
        self.assertIn('number', record['meaning_conflict'])

    def test_other_scripts_and_ordinary_words(self):
        self.assertIn('number', meaning_change('十五', '十六'))
        self.assertEqual(meaning_change('I try again', 'I tried again', 'en'), [])


class SingleWordProtection(TestCase):
    def test_quantity_words_are_protected(self):
        for word in ('fifteen', 'femton', 'quince', 'fünfzehn', 'dollars', 'kronor', 'euros', 'procent', '€', '15',
                     'minutes', 'zweitausend'):
            with self.subTest(word=word):
                self.assertTrue(protected_word(word))
        for word in ('house', 'receive', 'katt'):
            with self.subTest(word=word):
                self.assertFalse(protected_word(word))


if __name__ == '__main__':
    unittest.main()
