from itertools import permutations
import unittest

import source_facts
from repair_comparison import choose_candidate
from sentence_facts import amounts, critical_contradiction, semantic_risk
from translation_facts import fact_change, proposal_issue

PEOPLE = ('1s', '2', '3m', '3f', '1p', '3p')
SUBJECT = {'sv': 'jag du han hon vi de', 'en': 'I you he she we they', 'no': 'jeg du han hun vi de', 'da': 'jeg du han hun vi de',
           'fr': 'je tu il elle nous ils', 'es': 'yo tú él ella nosotros ellos', 'it': 'io tu lui lei noi loro', 'de': 'ich du er - wir -'}
OBJECT = {'sv': 'mig dig honom henne oss dem', 'en': 'me you him her us them', 'no': 'meg deg ham henne oss dem', 'da': 'mig dig ham hende os dem',
          'fr': 'me te le la nous les', 'es': 'me te lo la nos los', 'it': 'mi ti lo la ci li', 'de': 'mich dich ihn - uns -'}
FORMS = {'sv': '{s} räddade {o}.', 'en': '{s} saved {o}.', 'no': '{s} reddet {o}.', 'da': '{s} reddede {o}.', 'fr': '{s} {o} voit.',
         'es': '{s} {o} salvó.', 'it': '{s} {o} vede.', 'de': '{s} hat {o} gerettet.'}
PASSIVE = {'sv': '{s} blev räddad av {o}.', 'en': '{s} was saved by {o}.'}


def say(language, agent, patient, passive=False):
    s, o = (dict(zip(PEOPLE, table[language].split())) for table in (SUBJECT, OBJECT))
    if passive:
        agent, patient = patient, agent
    text = (PASSIVE if passive else FORMS)[language].format(s=s[agent], o=o[patient])
    return None if '-' in (s[agent], o[patient]) else text[0].upper() + text[1:]


def rows(text):
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split('|')]
        yield (*parts[:4], parts[4] if len(parts) > 4 else 'sv')


class Roles(unittest.TestCase):
    def test_every_pair_of_people_in_every_language_and_both_targets(self):
        checked = 0
        for language in FORMS:
            for target in ('sv', 'en'):
                if target == language:
                    continue
                for a, b in permutations(PEOPLE, 2):
                    source = say(language, a, b)
                    if not source:
                        continue
                    right, wrong = [say(target, a, b, p) for p in (False, True)], [say(target, b, a, p) for p in (False, True)]
                    for short in (False, True):
                        def issue(old, new):
                            return proposal_issue(source, old, new, target_key=target, source_language=language, shortening=short)
                        for old in (0, 1):
                            for new in (0, 1):
                                with self.subTest(source=source, target=target, short=short, old=old, new=new):
                                    self.assertIsNone(issue(wrong[old], right[new]))
                                    self.assertTrue(issue(right[old], wrong[new]))
                                    self.assertIsNone(issue(right[old], right[new]))
                                    checked += 1
        self.assertGreater(checked, 2000)

    def test_an_unreadable_or_unclear_source_supports_no_exchange(self):
        for source, language in (('彼女は彼を救った。', 'ja'), ('彼女は彼を救った。', None), ('Она спасла его.', 'ru'), ('Ela salvou-o.', 'pt'),
                                 ('She saved him.', 'ja'), ('...', None), ('', None), ('Saved!', 'en')):
            for old, new in (('Hon räddade honom.', 'Han räddade henne.'), ('Han räddade henne.', 'Hon räddade honom.')):
                for short in (False, True):
                    with self.subTest(source=source, language=language, new=new):
                        self.assertTrue(proposal_issue(source, old, new, source_language=language, shortening=short))

    def test_restored_roles(self):
        for language, source, old, new, target in rows('''
                en | I sent it to him.          | Han skickade den till mig. | Jag skickade den till honom.
                en | She was saved by him.      | Hon räddade honom.         | Han räddade henne.
                en | It was him who saved her.  | Hon räddade honom.         | Han räddade henne.
                en | He asked me to help her.   | Han bad henne hjälpa mig.  | Han bad mig hjälpa henne.
                en | Do they trust you?         | Litar du på dem?           | Litar de på dig?
                en | Maria killed Tomas.        | Tomas dödade Maria.        | Maria dödade Tomas.
                en | Anna was saved by Erik.    | Anna räddade Erik.         | Erik räddade Anna.
                de | Er wurde von ihr gerettet. | Han räddade henne.         | Hon räddade honom.
                sv | Han blev slagen av henne.  | He hit her.                | He was hit by her.   | en
                en | She came.                  | Han kom.                   | Hon kom.
                en | His book is here.          | Hennes bok är här.         | Hans bok är här.'''):
            # A row of two names and a verb does not tell its language: then nothing is restored.
            unclear = source in ('Maria killed Tomas.', 'Er wurde von ihr gerettet.')
            if source == 'Maria killed Tomas.':
                self.assertTrue(proposal_issue(source, old, new, target_key=target))
            for given in (language,) if unclear else (language, None):
                with self.subTest(new=new, given=given):
                    self.assertIsNone(proposal_issue(source, old, new, target_key=target, source_language=given))

    def test_unsupported_exchanges(self):
        for language, source, old, new, target in rows('''
                en | I sent it to him.           | Jag skickade den till honom.     | Han skickade den till mig.
                en | I sent it to him.           | Jag skickade den till honom.     | Jag skickade den från honom.
                en | Introduce her to him.       | Presentera henne för honom.      | Presentera honom för henne.
                en | Tell him I saved her.       | Säg till honom att jag räddade henne. | Säg till henne att jag räddade honom.
                en | I go and he stays.          | Jag går och han stannar.         | Han går och jag stannar.
                en | The boy who saved me left.  | Pojken som räddade mig gick.     | Pojken som jag räddade gick.
                en | The dog bit the cat.        | Hunden bet katten.               | Katten bet hunden.
                en | The doctor saved me.        | Läkaren räddade mig.             | Jag räddade läkaren.
                en | She saved him.              | Hon räddade honom.               | Hon räddade henne.
                en | She saved him.              | Hon räddade honom.               | Hon räddade.
                en | Someone came.               | Någon kom.                       | Hon kom.
                en | Go with him.                | Gå med honom.                    | Gå utan honom.
                en | He took his book.           | Han tog sin bok.                 | Han tog hans bok.
                fr | Elle me manque.             | Jag saknar henne.                | Hon saknar mig.
                es | Me gusta ella.              | Jag gillar henne.                | Hon gillar mig.
                de | Sie hat ihn gesehen.        | Han såg henne.                   | De såg honom.
                sv | Hon tog hans bil.           | She took his car.                | She took her car.  | en'''):
            for short in (False, True):
                with self.subTest(new=new, short=short):
                    self.assertTrue(proposal_issue(source, old, new, target_key=target, source_language=language, shortening=short))

    def test_the_current_error_is_not_support_for_another_one(self):
        # Neither wording says what the source says.
        self.assertTrue(proposal_issue('She saved him.', 'Han räddade henne.', 'De räddade honom.', source_language='en'))
        self.assertTrue(proposal_issue('Come today.', 'Kom imorgon.', 'Kom på fredag.', source_language='en'))


RESTORED = '''
    en | Turn left.                        | Sväng höger.                 | Sväng vänster.
    es | Gire a la izquierda.              | Turn right.                  | Turn left.             | en
    fr | Tournez à droite.                 | Sväng vänster.               | Sväng höger.
    sv | Sväng höger efter bron.           | Turn left after the bridge.  | Turn right after the bridge. | en
    en | You must go.                      | Du kanske går.               | Du måste gå.
    de | Wir müssen gehen.                 | We might go.                 | We must go.            | en
    fr | Peut-être demain.                 | Definitely today.            | Maybe tomorrow.        | en
    es | Tal vez vengas.                   | You must come.               | Maybe you come.        | en
    en | You don't have to go.             | Du måste gå.                 | Du behöver inte gå.
    en | You must not go.                  | Du behöver inte gå.          | Du får inte gå.
    en | Did you ask?                      | Du frågade.                  | Frågade du?
    es | ¿Ella viene mañana?               | Hon kommer idag.             | Kommer hon imorgon?
    sv | Kommer du?                        | You are coming.              | Are you coming?        | en
    en | He came yesterday.                | Han kom idag.                | Han kom igår.
    it | Forse viene domani.               | He must come today.          | Maybe he comes tomorrow. | en
    en | He ran.                           | Han springer.                | Han sprang.
    en | He runs.                          | Han sprang.                  | Han springer.
    en | He didn't come.                   | Han kom.                     | Han kom inte.
    en | He came.                          | Han kom inte.                | Han kom.
    fr | Il n'est pas venu.                | Han kom.                     | Han kom inte.
    da | Han kommer ikke i dag.            | He is coming today.          | He is not coming today. | en
    en | I did not say that he came.       | Jag sa att han inte kom.     | Jag sa inte att han kom.
    sv | Han sa att hon inte ljög.         | He did not say that she lied.| He said that she did not lie. | en
    en | Go only if you are ready.         | Gå om du är redo.            | Gå bara om du är redo.
    de | Geh nur wenn du bereit bist.      | Go if you are ready.         | Go only if you are ready. | en
    en | Go unless you are tired.          | Gå om du är trött.           | Gå om du inte är trött.
    en | Eat before you go.                | Ät efter att du har gått.    | Ät innan du går.
    en | At least ten.                     | Högst tio.                   | Minst tio.
    en | He came to me because he was sick.| Han kom till mig så han var sjuk. | Han kom till mig eftersom han var sjuk.'''

BROKEN = '''
    en | You're right.                | Du ska åt vänster.            | Du ska åt höger.
    en | He left.                     | Han gick åt höger.            | Han gick åt vänster.
    en | Left, then right.            | Vänster, sedan höger.         | Höger, sedan vänster.
    en | You may leave.               | Du kanske går.                | Du måste gå.
    en | You can go, but he must stay.| Du kan gå, men han måste stanna. | Du måste gå, men han kan stanna.
    es | No debes ir.                 | Du får inte gå.               | Du behöver inte gå.
    sv | Du måste inte gå.            | You must not go.              | You do not have to go. | en
    en | you came                     | Du kom.                       | Kom du?
    en | I didn't say he came.        | Jag sa inte att han kom.      | Jag sa att han inte kom.
    en | If you don't come, I'll go.  | Om du inte kommer går jag.    | Om du kommer går jag inte.
    en | Call me if you don't find it.| Ring mig om du inte hittar det. | Ring mig inte om du hittar det.
    en | Not all came.                | Inte alla kom.                | Alla kom inte.
    en | He hardly came.              | Han kom inte.                 | Han kom.
    en | Yes, go.                     | Ja, gå.                       | Nej, gå.
    en | Unless he comes, I stay.     | Om han inte kommer stannar jag. | Om han kommer stannar jag.
    en | I go today and he goes tomorrow. | Jag går idag och han går imorgon. | Jag går imorgon och han går idag.
    sv | Bara om han vill.            | Only if he wants to.          | If he wants to.        | en
    en | He runs.                     | Han springer.                 | Han sprang.
    ja | 左に曲がって。                | Sväng höger.                  | Sväng vänster.
    ja | 行かないで。                  | Gå.                           | Gå om du vill.'''

SAME = '''
    en | He saved her.               | Han räddade henne.           | Hon räddades av honom.
    en | He gave it to me.           | Han gav den till mig.        | Jag fick den av honom.
    en | I'm afraid of him.          | Jag är rädd för honom.       | Han skrämmer mig.
    en | We were attacked by wolves. | Vi attackerades av vargar.   | Vargar attackerade oss.
    en | Nobody knows.               | Ingen vet.                   | Det är ingen som vet.
    en | I never said that.          | Jag sa aldrig det.           | Det har jag aldrig sagt.
    en | He isn't coming today.      | Han kommer inte idag.        | Idag kommer han inte.
    en | If it rains, we stay.       | Om det regnar stannar vi.    | Vi stannar om det regnar.
    en | He will come.               | Han kommer att komma.        | Han ska komma.
    en | I told you to stay here.    | Jag sa åt dig att stanna här. | Jag sa ju att du skulle stanna här.
    en | Can you help me?            | Kan du hjälpa mig?           | Skulle du kunna hjälpa mig?
    en | She was looking for her keys. | Hon letade efter sina nycklar. | Hon sökte sina nycklar.
    en | Maybe tomorrow.             | Kanske i morgon.             | Möjligen imorgon.
    en | He took his book.           | Han tog hans bok.            | Han tog sin bok.
    en | I don't know.               | Ingen aning.                 | Jag vet inte.
    en | Let's go.                   | Låt oss gå.                  | Nu går vi.
    en | I'm sorry.                  | Jag är ledsen.               | Förlåt.
    en | Elle and Robin came.        | Elle och Robin kom.          | Robin och Elle kom.
    ja | 彼は来た。                   | Han kom.                     | Han anlände.
    sv | Ingen såg oss.              | Nobody saw us.               | No one saw us.         | en
    sv | Jag gav henne nyckeln.      | I gave her the key.          | I gave the key to her. | en
    sv | Vi måste gå nu.             | We must go now.              | We have to go now.     | en'''


class Scope(unittest.TestCase):
    def test_a_fact_restored_from_the_source_is_allowed(self):
        for language, source, old, new, target in rows(RESTORED):
            with self.subTest(new=new):
                self.assertIsNone(proposal_issue(source, old, new, target_key=target, source_language=language))

    def test_the_same_change_backwards_is_refused(self):
        for language, source, old, new, target in rows(RESTORED):
            with self.subTest(new=old):
                self.assertTrue(proposal_issue(source, new, old, target_key=target, source_language=language))

    def test_changes_the_source_contradicts_or_does_not_settle(self):
        for language, source, old, new, target in rows(BROKEN):
            for given in (language, None):
                with self.subTest(new=new, given=given):
                    self.assertTrue(proposal_issue(source, old, new, target_key=target, source_language=given))

    def test_rewordings_with_the_same_facts_go_on_to_the_comparison(self):
        for language, source, old, new, target in rows(SAME):
            with self.subTest(new=new):
                self.assertIsNone(proposal_issue(source, old, new, target_key=target, source_language=language))
                self.assertIsNone(proposal_issue(source, old, new, target_key=target))

    def test_a_contraction_in_the_source_is_a_negation(self):
        self.assertIsNone(fact_change("They haven't left.", 'De har gått.', 'De har inte gått.'))
        self.assertEqual(fact_change('They have left.', 'De har gått.', 'De har inte gått.'), 'negation_added')

    def test_a_guessed_language_must_agree_in_every_reading(self):
        self.assertEqual(source_facts.languages('Si.'), ('fr', 'es', 'it'))
        self.assertEqual(source_facts.languages('左に'), ())
        self.assertEqual(source_facts.languages('Turn left', 'pt'), ())
        self.assertEqual(source_facts.languages('hva', 'nb-NO'), ('no',))
        # The caller's language decides, also when the words look like another one.
        self.assertTrue(semantic_risk('Turn left.', 'Sväng höger.', 'Sväng vänster.', target_key='sv', source_language='ja'))

    def test_a_correct_proposal_is_chosen_and_a_wrong_one_is_dropped_before_ranking(self):
        flag = dict(id=1, category='meaning', source_quote='She saved him.', target_quote='Han räddade henne.', reason='Rollerna är omkastade.')
        for order in (1, -1):
            options = [('bounded', 'De räddade honom.'), ('whole_row', 'Hon räddade honom.')][::order]
            chosen, report = choose_candidate('Han räddade henne.', options, [flag], source='She saved him.')
            self.assertEqual(chosen, 'Hon räddade honom.')
            self.assertIsNone(report['runner_up'])


class Amounts(unittest.TestCase):
    EQUAL = '''
        en | An hour and 30 minutes          | sv | 90 minuter
        en | one hour and thirty minutes     | sv | 90 minuter
        en | an hour and a half              | sv | en och en halv timme
        en | two and a half hours            | sv | 150 minuter
        en | half an hour                    | sv | 30 minuter
        de | Eine Stunde und 30 Minuten      | en | 90 minutes
        de | anderthalb Stunden              | sv | 90 minuter
        fr | Une heure et demie              | sv | 90 minuter
        fr | trois quarts d'heure            | en | 45 minutes
        es | Una hora y media                | en | 90 minutes
        it | Un'ora e mezza                  | sv | 90 minuter
        no | En og en halv time              | sv | 90 minuter
        da | Halvanden time                  | en | 90 minutes
        sv | en timme och en kvart           | en | 75 minutes
        en | 1 km and 500 meters             | sv | 1,5 km
        en | 2 kg 300 g                      | sv | 2,3 kilo
        en | 2 euros and 50 cents            | sv | 2,50 euro'''

    def pairs(self, text):
        return [[p.strip() for p in line.split('|')] for line in text.strip().splitlines()]

    def test_an_amount_in_parts_is_one_value(self):
        for language, source, target_key, target in self.pairs(self.EQUAL):
            with self.subTest(source=source):
                self.assertTrue(amounts(source, language))
                self.assertEqual(amounts(source, language), amounts(target, target_key))
                self.assertIsNone(critical_contradiction(source, target, target_key, language))
        self.assertNotEqual(amounts('An hour and 30 minutes', 'en'), amounts('60 minuter', 'sv'))
        self.assertNotEqual(amounts('1 hour, then 30 minutes', 'en'), amounts('90 minuter', 'sv'))

    def test_what_is_not_fully_read_never_stops_an_export(self):
        for source, target in self.pairs('''
                An hour and 30 minutes. | 60 minuter.
                More than 15 euros. | 50 euro.
                Not 15 euros. | 50 euro.
                I won't pay 15 euros. | Jag betalar 50 euro.
                No, 15 euros. | 50 euro.
                15 euros and a half. | 50 euro.
                15 euros. | Nästan 50 euro.
                15 dollars. | 50 dollar.
                $15 | 15 kr
                1,500 euros. | 1,50 euro.
                100 minutes. | 1,7 timmar.
                14.99 euros. | 15 euro.
                -15 euros. | 50 euro.
                15-20 euros. | 50 euro.
                A dozen, 15 euros. | 180 euro.
                15 euros for two hours. | 50 euro.
                A day and 15 hours. | 39 timmar.
                3/4 hour. | 45 minuter.
                15 euros? | 50 euro.'''):
            with self.subTest(source=source):
                self.assertIsNone(critical_contradiction(source, target, 'sv', 'en'))

    def test_a_simple_verified_difference_still_stops(self):
        for language, source, target_key, target in self.pairs('''
                en | Pay 15 EUR. | sv | Betala 50 euro.
                en | It took 15 minutes. | sv | Det tog 50 minuter.
                en | It weighs 2 kg. | sv | Den väger 500 gram.
                en | Pay 15 USD. | sv | Betala 50 USD.
                en | Give me 15%. | sv | Ge mig 50 %.
                de | Es kostet 15 Euro. | sv | Det kostar 50 euro.
                fr | Ça coûte 15 euros. | en | It costs 50 euros.
                es | Cuesta 15 euros. | sv | Det kostar 50 euro.
                it | Costa 15 euro. | en | It costs 50 euros.
                no | Det koster 15 euro. | sv | Det kostar 50 euro.
                da | Det koster 15 euro. | en | It costs 50 euros.
                sv | Det tar 15 minuter. | en | It takes 50 minutes.
                ja | 50%です | sv | 15 procent.'''):
            with self.subTest(source=source):
                self.assertEqual(critical_contradiction(source, target, target_key, language), 'amount_contradiction')
                for unknown in (None, 'unknown', 'pt'):
                    self.assertIsNone(critical_contradiction(source, target, target_key, unknown))

    def test_a_restored_amount_passes_and_an_invented_one_does_not(self):
        source = 'An hour and 30 minutes.'
        self.assertIsNone(proposal_issue(source, '30 minuter.', '90 minuter.', source_language='en'))
        self.assertIsNone(proposal_issue(source, 'En timme och 30 minuter.', '90 minuter.', source_language='en'))
        self.assertTrue(proposal_issue(source, '90 minuter.', '80 minuter.', source_language='en'))


if __name__ == '__main__':
    unittest.main()
