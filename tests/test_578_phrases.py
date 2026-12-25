from unittest import TestCase
from translation_facts import fact_change, relation_fact, final_fact_check
from translation_qa import deterministic_flags


def flags(source, target):
    return deterministic_flags([dict(id=4, start=1.0, end=3.0, source=source, sv=target)])


class Phrases(TestCase):
    def test_degree_needs_an_adjective_not_a_bare_noun(self):
        for phrase in ('en ganska resa', 'ett extremt läge', 'ett synnerligen beslut'):
            self.assertIn(phrase, [f['target_quote'] for f in flags('Quite a journey!', phrase + '!')])
        for phrase in ('En ganska lång resa.', 'Ett extremt dåligt läge.', 'En ganska ny hemförsäkring.'):
            self.assertFalse(flags('An example.', phrase))

    def test_generations_and_unknown_branch(self):
        self.assertEqual(relation_fact('His nephew.', 'Hennes systerson.')['role'], 'owner')
        self.assertEqual(relation_fact('My niece.', 'Min brorson.')['aspect'], 'gender')
        self.assertEqual(relation_fact('My nephew.', 'Min systerson.')['status'], 'unsupported_precision')
        self.assertEqual(fact_change('Our nephew.', 'Vårt syskonbarn.', 'Vår brorson.'), 'side_invented')
        self.assertIsNone(relation_fact('His brother’s daughter.', 'Hans brorsdotter.'))
        self.assertIsNone(relation_fact('Her niece.', 'Hennes syskonbarn.'))
        self.assertEqual(relation_fact("Her sister's son.", 'Hennes brorson.')['aspect'], 'side')

    def test_wrong_role_requires_anchored_relation(self):
        self.assertTrue(flags('Her nephew.', 'Hennes brudgumsson.'))
        summary = final_fact_check([dict(id=4, source='Her nephew.', sv='Hennes brudgumsson.')])
        self.assertEqual(summary['contradiction_relation'], 1)
        self.assertFalse(flags('Her niece.', 'Hennes syskonbarn.'))
        self.assertFalse(flags('Her niece.', 'Hennes sommarflicka.'))
        self.assertFalse(flags('Her friend.', 'Hennes brudgumsson.'))
        self.assertEqual(fact_change('His nephew.', 'Hans syskonbarn.', 'Hans makeson.'), 'malformed_term')
