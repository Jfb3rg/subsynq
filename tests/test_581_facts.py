import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from meaning_guard import meaning_change, negation_state, negations
from sentence_facts import amount_check, critical_contradiction, fact_outcomes, semantic_risk
from translation_facts import proposal_evidence, proposal_issue


def table(text):
    for line in text.strip().splitlines():
        yield [part.strip() for part in line.split('|')]


def punctuated(raw, new, language, **fields):
    return dict(id=1, start=0., end=3., source=new, source_before_punctuation=raw, punctuated_source=new,
                asr_source_sha256=hashlib.sha256(raw.encode()).hexdigest(), source_language=language, **fields)


class Denials(unittest.TestCase):
    def test_state_follows_language_and_construction(self):
        for language, text, state in table('''
                nn | Ei bok kostar 15 euro.          | absent
                nb | Han kjøpte ei stor bok.         | absent
                no | Eit hus kostar 15 euro.         | absent
                no | Jeg vet ei.                     | present
                no | Han er ei her.                  | present
                no | Betaler du eller ei             | present
                no | Ei kjempe kom.                  | unclear
                no | Hun sa «ei bok».                | unclear
                fi | Ei maksa 15 euroa.              | present
                sv | Det kostar ej 15 euro.          | present
                nb | Jeg betaler i mai.              | absent
                no | Vi ses 17. mai                  | absent
                no | Mai kommer.                     | unclear
                it | Non pago mai.                   | present
                it | Non pago in maggio.             | present
                de | Ich zahle im Mai.               | absent
                fr | Je paie en mai.                 | absent
                fr | Chaque personne paie 15 euros.  | absent
                fr | 15 euros par personne.          | absent
                fr | La personne n’est pas venue.    | present
                fr | Personne ne paie.               | present
                fr | Personne.                       | present
                fr | Je vois personne.               | unclear
                fr | C’est pas vrai.                 | present
                fr | Pas de problème.                | present
                fr | Un pas coûte 15 euros.          | absent
                fr | C’est un pas deux.              | unclear
                fr | Touche les pas.                 | unclear'''):
            with self.subTest(text=text, language=language):
                self.assertEqual(negation_state(text, language), state)

    def test_an_unknown_language_frees_no_word(self):
        for text in ('ei bok', 'eit hus', 'i mai', 'chaque personne', 'un pas'):
            for language in (None, '', 'und', 'pl'):
                with self.subTest(text=text, language=language):
                    self.assertTrue(negations(text, language))
                    self.assertEqual(negations(text), negations(text, language))

    def test_noun_and_denial_in_the_same_sentence(self):
        text = 'Une personne ne paie pas, personne ne vient.'
        self.assertEqual(negations(text, 'fr')['personne'], 1)
        self.assertEqual(negations(text)['personne'], 2)

    def test_automatic_source_changes_stay_guarded(self):
        for language, before, after, kinds in (
                ('nn', 'ei bok', 'en bok', []), ('nn', 'ei bok', 'to bok', ['number']),
                ('no', 'jeg vet ei', 'jeg vet', ['negation']), ('no', 'i mai', 'i juni', ['negation']),
                ('fr', 'une personne', 'une maison', ['negation']),
                # The same word, but a noun in one wording and the denial in the other.
                ('fr', 'une personne ne paie', 'personne ne paie', ['negation']),
                (None, 'ei bok', 'en bok', ['negation'])):
            with self.subTest(before=before, after=after, language=language):
                self.assertEqual(meaning_change(before, after, language), kinds)


class Amounts(unittest.TestCase):
    def test_ordinary_words_no_longer_hide_a_wrong_amount(self):
        for language, source, wrong, right in table('''
                nn | Ei bok kostar 15 euro.         | En bok kostar 50 euro.    | En bok kostar 15 euro.
                no | Eit hus kostar 15 euro.        | Ett hus kostar 50 euro.   | Ett hus kostar 15 euro.
                nb | Jeg betaler 15 euro i mai.     | Jag betalar 50 euro i maj. | Jag betalar 15 euro i maj.
                fr | Chaque personne paie 15 euros. | Alla betalar 50 euro.     | Alla betalar 15 euro.
                fr | Un pas coûte 15 euros.         | Ett steg kostar 50 euro.  | Ett steg kostar 15 euro.'''):
            with self.subTest(source=source):
                self.assertEqual(critical_contradiction(source, wrong, 'sv', language), 'amount_contradiction')
                self.assertEqual(amount_check(source, right, 'sv', language)['status'], 'consistent')

    def test_no_proof_gives_a_reason_and_never_a_stop(self):
        for language, source, target, reason, side in table('''
                fr | Personne ne paie 15 euros.  | Ingen betalar 50 euro.  | negated              | source
                no | Ei kjempe betaler 15 euro.  | En jätte betalar 50 euro. | negation_unclear   | source
                hi | नहीं 15 euro                 | 50 euro                 | negated              | source
                en | It costs 15 euros?          | Det kostar 50 euro.     | question             | source
                en | About 15 euros.             | 50 euro.                | inexact_amount       | source
                en | -15 euros.                  | 50 euro.                | signed_amount        | source
                en | 15 euros and 20 euros.      | 50 euro.                | several_numbers      | source
                en | 1.500 euros.                | 50 euro.                | ambiguous_notation   | source
                en | It costs 15.                | Det kostar 50 euro.     | unit_missing         | source
                en | It costs 15 euros.          | Det kostar inte 50 euro. | negated             | target
                und | It costs 15 euros.         | Det kostar 50 euro.     | language_unsupported | source
                  | It costs 15 euros.           | Det kostar 50 euro.     | language_missing     | source'''):
            with self.subTest(source=source, target=target):
                self.assertEqual(amount_check(source, target, 'sv', language),
                                 dict(status='unknown', reason=reason, side=side))
        self.assertEqual(amount_check('100 minutes', '1,7 timmar', 'sv', 'en')['reason'], 'possible_rounding')
        self.assertEqual(amount_check('90 minutes', '1,5 timmar', 'sv', 'en')['status'], 'consistent')
        self.assertEqual(amount_check('15 euros', '15 km', 'sv', 'en')['reason'], 'different_units')

    def test_presentation_never_creates_evidence(self):
        for raw, new in (('it costs 15 euros?', 'It costs 15 euros.'), ('5 100 euros', '5, 100 euros'),
                         ('no it costs 15 euros', 'It costs 15 euros.')):
            with self.subTest(raw=raw):
                self.assertEqual(amount_check(new, 'Det kostar 50 euro.', 'sv', 'en', original=raw)['status'], 'unknown')


class Restored(unittest.TestCase):
    def test_three_outcomes_for_an_exchange_of_roles(self):
        he, she = 'Han räddade henne.', 'Hon räddade honom.'
        for source, language, old, new, status, reason in (
                ('She saved him.', 'en', he, she, 'restored', 'stated_by_source'),
                ('She was saved by him.', 'en', she, he, 'restored', 'stated_by_source'),
                ('She saved him.', 'en', she, he, 'contradicted', 'source_states_current'),
                ('彼女は彼を救った。', 'ja', he, she, 'undetermined', 'source_language_unsupported'),
                ('...', None, he, she, 'undetermined', 'source_language_unknown'),
                ('Saved!', 'en', he, she, 'undetermined', 'source_participants_missing'),
                ('They saved him.', 'en', he, she, 'undetermined', 'participants_differ')):
            with self.subTest(source=source, new=new):
                evidence = proposal_evidence(source, old, new, source_language=language)
                roles = next(f for f in evidence['facts'] if f['fact'] == 'roles')
                self.assertEqual((evidence['status'], roles['outcome'], roles['reason']), (status, status, reason))
                self.assertEqual(evidence['issue'], proposal_issue(source, old, new, source_language=language))
                self.assertEqual(evidence['issue'] is None, status == 'restored')

    def test_the_first_risk_is_the_decision(self):
        for source, old, new in (('Come today.', 'Kom imorgon.', 'Kom på fredag.'), ('Turn left.', 'Sväng höger.', 'Sväng vänster.'),
                                 ('He came.', 'Han kom.', 'Han kom inte.'), ('Yes, go.', 'Ja, gå.', 'Nej, gå.')):
            with self.subTest(new=new):
                facts = fact_outcomes(source, old, new, source_language='en')
                self.assertTrue(facts)
                self.assertEqual(semantic_risk(source, old, new, source_language='en'),
                                 next((f['risk'] for f in facts if f['risk']), None))
                self.assertTrue(all((f['risk'] is None) == (f['outcome'] == 'restored') for f in facts))

    def test_amounts_and_unchanged_facts(self):
        def status(old, new):
            return proposal_evidence('Wait 15 minutes.', old, new, source_language='en')['status']
        self.assertEqual(status('Vänta 50 minuter.', 'Vänta 15 minuter.'), 'restored')
        self.assertEqual(status('Vänta 15 minuter.', 'Vänta 50 minuter.'), 'contradicted')
        self.assertEqual(status('Vänta 50 minuter.', 'Vänta 40 minuter.'), 'undetermined')
        self.assertEqual(status('Vänta 50 minuter.', 'Vänta 50 minuter.'), 'unchanged')
        # A wrong amount that both wordings share is not listed as supported.
        self.assertEqual(proposal_evidence('Wait 15 minutes.', 'Vänta 50 minuter.', 'Avvakta 50 minuter.',
                                           source_language='en')['facts'], [])

    def test_a_denial_outside_the_lexicon_supports_no_removal(self):
        evidence = proposal_evidence('Eg veit ei.', 'Jag vet inte.', 'Jag vet.', source_language='nn')
        self.assertEqual((evidence['issue'], evidence['facts'][0]['reason']), ('negation_lost', 'negation_unclear'))


class AcousticSource(unittest.TestCase):
    def test_the_same_decision_before_and_after_punctuation(self):
        import worker
        raw, new = 'it costs 15 euros', 'It costs 15 euros.'
        formatted = punctuated(raw, new, 'en')
        untouched = dict(source=raw, asr_source_sha256=formatted['asr_source_sha256'], source_language='en')
        for row, state in ((untouched, 'original'), (formatted, 'presentation')):
            self.assertEqual(worker.acoustic_source_state(row), (state, None))
            self.assertTrue(worker.matches_acoustic_source(row))
            self.assertEqual(worker.acoustic_amount_check(row, 'Det kostar 50 euro.')['status'], 'contradiction')
            self.assertEqual(worker.acoustic_amount_check(row, 'Det kostar 15 euro.')['status'], 'consistent')

    def test_a_broken_chain_is_unknown(self):
        import worker
        row = punctuated('it costs 15 euros', 'It costs 15 euros.', 'en')
        for change, reason in (({'asr_source_sha256': '0' * 64}, 'source_changed'), ({'asr_source_sha256': None}, 'source_checksum_missing'),
                               ({'source': 'It costs 16 euros.'}, 'source_changed'), ({'punctuated_source': None}, 'source_changed'),
                               ({'source': 'It costs 16 euros.', 'punctuated_source': 'It costs 16 euros.'}, 'presentation_changed_words'),
                               ({'source_unclear': True}, 'source_unclear')):
            with self.subTest(change=change):
                check = worker.acoustic_amount_check({**row, **change}, 'Det kostar 50 euro.')
                self.assertEqual((check['status'], check['reason']), ('unknown', reason))
        for raw, new in (('nu .5 euro', 'Nu 5 euro.'), ('nu -15 euro', 'Nu 15 euro.'), ('nu 1.5 euro', 'Nu 1,5 euro.')):
            self.assertEqual(worker.acoustic_source_state(punctuated(raw, new, 'sv')), (None, 'presentation_changed_words'))
        self.assertEqual(worker.acoustic_source_state({}), (None, 'source_checksum_missing'))

    def test_a_new_reading_is_not_held_back_by_an_older_punctuation(self):
        import worker
        row = punctuated('it costs 15 euros', 'It costs 15 euros.', 'en')
        text = 'It costs 20 euros.'
        row.update(source=text, asr_source_sha256=hashlib.sha256(text.encode()).hexdigest())
        self.assertEqual(worker.acoustic_source_state(row), ('original', None))
        self.assertEqual(worker.acoustic_amount_check(row, 'Det kostar 50 euro.')['status'], 'contradiction')

    def test_export_keeps_the_previous_file_after_punctuation(self):
        import worker
        with tempfile.TemporaryDirectory() as directory:
            media, output = Path(directory) / 'input.mkv', Path(directory) / 'out.srt'
            media.touch()
            output.write_bytes(b'previous')

            def publish(db, job, media, key, candidate, *args):
                output.write_text(candidate, encoding='utf-8')
                return output
            for target, stopped in (('Det kostar 50 euro.', True), ('Det kostar 15 euro.', False)):
                row = punctuated('it costs 15 euros', 'It costs 15 euros.', 'en', sv=target)
                job = dict(id=581, execution_device='cpu', reading_context=dict(duration=4))
                with patch.object(worker, 'update_job'), patch.object(worker.publication, 'publish', side_effect=publish), \
                        patch.object(worker, '_describe_written'), patch.object(worker, 'note_report_error'), \
                        patch.object(worker, 'save_doubtful_report'):
                    if stopped:
                        with self.assertRaises(worker.ExportQualityError):
                            worker.write_srt(job, media, [row])
                        self.assertEqual(job['export_checks']['sv']['reason'], 'amount_contradiction')
                        self.assertEqual(output.read_bytes(), b'previous')
                    else:
                        worker.write_srt(job, media, [row])
                        self.assertIn('15 euro', output.read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
