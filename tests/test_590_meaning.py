import unittest

from sentence_facts import amount_check, source_check
from translation_facts import (fact_flags, final_fact_check, proposal_evidence, proposal_issue, risk_class, special_term)
from translation_qa import deterministic_flags, file_consistency_flags, swedish_context_flags


def table(text):
    return [[cell.strip() for cell in line.split('|')] for line in text.strip().splitlines()]


def row(i, source, sv, language='en', **extra):
    return dict(id=i, start=i * 3., end=i * 3. + 2, source=source, sv=sv, source_language=language, **extra)


SEAL = 'He was a Navy SEAL for ten years.'
BUDS = "We've been in the teams together since Bud's."


class Designations(unittest.TestCase):
    def test_a_supported_designation_goes_on_to_review(self):
        for source, old, new in table('''
                The CIA sent him the file.   | Byrån skickade honom filen.   | CIA skickade honom filen.
                The ATF raided us.           | Tullen slog till mot oss.     | ATF slog till mot oss.
                She works for the FBI now.   | Hon jobbar för polisen nu.    | Hon jobbar för FBI nu.
                He joined the Drug Enforcement Administration. | Han gick med i polisen. | Han gick med i DEA.'''):
            with self.subTest(new=new):
                self.assertIsNone(proposal_issue(source, old, new, source_language='en'))

    def test_the_special_term_needs_its_context(self):
        old, new = "Vi har varit i teamen sedan Bud's tid.", 'Vi har varit i teamen sedan BUD/S.'
        self.assertIsNone(proposal_issue(BUDS, old, new, source_language='en', context=[SEAL]))
        evidence = proposal_evidence(BUDS, old, new, source_language='en', context=[SEAL])
        self.assertEqual((evidence['issue'], evidence['status']), (None, 'restored'))
        self.assertIsNotNone(proposal_issue(BUDS, old, new, source_language='en'))
        self.assertIsNotNone(proposal_issue(BUDS, new, old, source_language='en', context=[SEAL]))

    def test_exchanged_names_and_roles_stay_stopped(self):
        for source, old, new in table('''
                Anna called Erik.             | Anna ringde Erik.        | Anna ringde Oskar.
                Anna called Erik.             | Anna ringde Erik.        | Erik ringde Anna.
                The FBI called Erik.          | FBI ringde Erik.         | CIA ringde Erik.
                AL called me.                 | AL ringde mig.           | ED ringde mig.
                He called the CIA.            | Polisen ringde honom.    | CIA ringde honom.
                Anna from the FBI called Erik. | Anna ringde Erik.       | FBI ringde Erik.
                The CIA paid the FBI.         | Polisen betalade CIA.    | FBI betalade CIA.
                TJ called me.                 | TJ ringde mig.           | FBI ringde mig.'''):
            with self.subTest(new=new):
                self.assertIsNotNone(proposal_issue(source, old, new, source_language='en'))

    def test_a_designation_never_hides_another_change(self):
        for old, new in (('Byrån skickade inte filen.', 'CIA skickade filen.'), ('Byrån skickade honom 2 filer.', 'CIA skickade honom 3 filer.')):
            self.assertIsNotNone(proposal_issue('The CIA did not send him 2 files.', old, new, source_language='en'))


class SpecialTerm(unittest.TestCase):
    WRONG = "Vi har varit i samma team sedan Bud's tid."

    def flagged(self, source, sv=WRONG, before=()):
        rows = [row(i, text, 'Text.') for i, text in enumerate(before)] + [row(9, source, sv)]
        return [f for f in swedish_context_flags(rows) if 'BUD/S' in f['reason']]

    def test_unequivocal_context_only(self):
        self.assertTrue(self.flagged(BUDS, before=[SEAL]))
        self.assertTrue(self.flagged('He has been a Navy SEAL since Bud’s.'))
        for source, before in ((BUDS, ()), ('We played on the same teams since Bud\'s.', ()),
                               ('Nobody has seen her since Bud\'s training session.', ()),
                               ('I am tired after Bud\'s military training.', ()),
                               ('He was a Navy SEAL. He slept after Bud\'s wedding.', ()),
                               (BUDS, [SEAL, 'Bud said hello.']),
                               ('The teams wait from buds to flowers in spring.', [SEAL]),
                               ('The seals have been in the water since Bud\'s.', ())):
            with self.subTest(source=source, before=before):
                self.assertEqual(self.flagged(source, before=before), [])

    def test_the_term_is_questioned_where_the_context_denies_it(self):
        def ids(source, before=()):
            rows = [row(i, t, 'Text.') for i, t in enumerate(before)] + [row(9, source, 'Trött efter BUD/S.')]
            return [f['id'] for f in file_consistency_flags(rows) if f['target_quote'] == 'BUD/S']
        self.assertEqual(ids("Tired after Bud's yoga class."), [9])
        self.assertEqual(ids('Did you forget, bud?'), [9])
        self.assertEqual(ids(BUDS, [SEAL]), [])
        self.assertEqual(ids(BUDS), [])

    def test_three_answers(self):
        self.assertEqual(special_term(BUDS), 'unknown')
        self.assertEqual(special_term(BUDS, [SEAL]), 'term')
        self.assertEqual(special_term("Tired after Bud's yoga class."), 'other')
        self.assertIsNone(special_term('Nothing here.'))


class SourceCheck(unittest.TestCase):
    def codes(self, source, target, language='en', key='sv', **kw):
        return {f['fact']: (f['status'], f['reason']) for f in source_check(source, target, key, language, **kw)['facts']}

    def test_certain_contradictions(self):
        for language, source, wrong, right, fact in table('''
                en | I don't know.                | Jag vet.                       | Jag vet inte.                | negation
                en | He did not come.             | Han kom.                       | Han kom inte.                | negation
                en | I know him.                  | Jag känner inte honom.         | Jag känner honom.            | negation
                no | Jeg vet ikke.                | Jag vet.                       | Jag vet inte.                | negation
                de | Ich weiß nicht.              | Jag vet.                       | Jag vet inte.                | negation
                en | He saved her.                | Hon räddade honom.             | Han räddade henne.           | participants
                en | She saved him.               | Han räddade honom.             | Hon räddade honom.           | participants
                en | Turn left.                   | Sväng höger.                   | Sväng vänster.               | direction
                en | Wait five minutes.           | Vänta fem timmar.              | Vänta fem minuter.           | amount
                en | Wait 5 minutes.              | Vänta fem timmar.              | Vänta 300 sekunder.          | amount
                en | It takes 5 days.             | Det tar 5 timmar.              | Det tar 5 dagar.             | amount
                en | It costs 15 euros.           | Det kostar 15 dollar.          | Det kostar 15 euro.          | amount
                en | It costs 5 million euros.    | Det kostar 5 miljarder euro.   | Det kostar fem miljoner euro. | amount
                en | It is 5 miles.               | Det är 5 km.                   | Det är 8 km.                 | amount
                en | She is my aunt.              | Hon är min farbror.            | Hon är min moster.           | relation'''):
            with self.subTest(source=source):
                self.assertEqual(self.codes(source, wrong, language)[fact][0], 'contradiction')
                self.assertNotEqual(self.codes(source, right, language).get(fact, ('',))[0], 'contradiction')

    def test_rephrasing_is_never_a_certain_contradiction(self):
        for source, target in table('''
                I can't wait.                    | Jag väntar med spänning.
                Don't I know it.                 | Det vet jag.
                You're not wrong.                | Du har rätt.
                I don't want to lose.            | Jag vill vinna.
                I won't go until tomorrow.       | Jag går i morgon.
                You don't have to go.            | Du får gå.
                Don't worry.                     | Ta det lugnt.
                I don't work anymore.            | Jag har slutat jobba.
                Not left!                        | Höger!
                He took it and left.             | Han tog den och gick till höger.
                Why don't we go.                 | Vi går.
                Didn't he come?                  | Kom han?
                He pleased her.                  | Hon gillade honom.
                You're a great uncle.            | Du är en fantastisk farbror.
                Two minutes.                     | Ett par minuter.
                It costs 15 bucks.               | Det kostar 15 euro.
                Wait a minute.                   | Vänta fem minuter.
                It costs 100 dollars.            | Det kostar 1000 kronor.
                Not everyone knows.              | Alla vet.
                I have nothing but time.         | Jag har tid.'''):
            with self.subTest(source=source):
                self.assertNotEqual(source_check(source, target, 'sv', 'en')['status'], 'contradiction')

    def test_unsupported_precision_and_language_are_visible_not_stopped(self):
        self.assertEqual(self.codes('She is my aunt.', 'Hon är min faster.')['relation'], ('unknown', 'side_unsupported'))
        self.assertNotIn('relation', self.codes('She is my aunt.', 'Hon är min faster.', neighbours=["She is my father's sister."]))
        self.assertEqual(self.codes('You are not wrong.', 'Du har rätt.')['negation'][0], 'unknown')
        self.assertEqual(self.codes('If he comes, run.', 'Han kommer, spring.')['condition'][0], 'unknown')
        for language, reason in ((None, 'language_missing'), ('ko', 'language_unsupported'), ('ja', 'language_unsupported')):
            check = source_check('彼は来ない。', 'Han kommer.', 'sv', language)
            self.assertEqual((check['status'], check['reason']), ('unknown', reason))

    def test_english_target(self):
        self.assertEqual(self.codes('Jag vet inte.', 'I know.', 'sv', 'en')['negation'][0], 'contradiction')
        self.assertEqual(self.codes('Vänta 5 minuter.', 'Wait 5 hours.', 'sv', 'en')['amount'][0], 'contradiction')

    def test_words_and_digits_give_the_same_amount(self):
        self.assertEqual(amount_check('Wait five minutes.', 'Vänta 5 minuter.', 'sv', 'en')['status'], 'consistent')
        for source, target in (('Wait five or six minutes.', 'Vänta fem timmar.'), ('Five men, 5 minutes.', 'Fem män, 5 timmar.')):
            self.assertEqual(amount_check(source, target, 'sv', 'en')['status'], 'unknown')

        self.assertEqual(amount_check('En billion euro.', 'En miljard euro.', 'sv', 'da')['status'], 'unknown')


class SameRiskAtEveryStage(unittest.TestCase):
    CASES = (("I don't know.", 'Jag vet inte.', 'Jag vet.', 'stop'), ('It costs 15 euros.', 'Det kostar 15 euro.', 'Det kostar 15 dollar.', 'stop'),
             ('Turn left.', 'Sväng vänster.', 'Sväng höger.', 'stop'), ('She is my aunt.', 'Hon är min förälders syster.', 'Hon är min faster.', 'uncertain'))

    def test_first_draft_repair_short_form_and_final_text(self):
        for source, good, wrong, risk in self.CASES:
            with self.subTest(source=source):
                stages = {'draft': source_check(source, wrong, 'sv', 'en')['risk']}
                for name, short in (('repair', False), ('short', True)):
                    issue = proposal_issue(source, good, wrong, source_language='en', shortening=short)
                    self.assertIsNotNone(issue)
                    stages[name] = risk_class(source, wrong, 'sv', 'en')
                facts = final_fact_check([row(1, source, wrong)], 'sv')
                stages['final'] = 'stop' if facts['findings'] else 'uncertain' if facts['uncertain'] else None
                self.assertEqual(set(stages.values()), {risk}, stages)
                self.assertEqual(final_fact_check([row(1, source, good)], 'sv')['findings'], 0)

    def test_the_first_draft_gets_a_finding_the_repair_can_answer(self):
        flags = [f for f in deterministic_flags([row(1, "I don't know.", 'Jag vet.')]) if f.get('check')]
        self.assertEqual([(f['id'], f['category'], f['fact']['role']) for f in flags], [(1, 'meaning', 'negation')])
        self.assertIsNone(proposal_issue("I don't know.", 'Jag vet.', 'Jag vet inte.', flags, source_language='en'))
        self.assertEqual(fact_flags([row(1, "I don't know.", 'Jag vet.', source_unclear=True)]), [])
        self.assertEqual(fact_flags([row(1, "I don't know.", 'Jag vet.', language=None)]), [])

    def test_missing_support_is_counted(self):
        facts = final_fact_check([row(1, '彼は来ない。', 'Han kommer.', 'ja'), row(2, 'Hi.', 'Hej.')], 'sv')
        self.assertEqual((facts['findings'], facts['language_unsupported'], facts['supported']), (0, 1, False))
        self.assertTrue(final_fact_check([row(2, 'Hi.', 'Hej.')], 'sv')['supported'])


if __name__ == '__main__':
    unittest.main()
