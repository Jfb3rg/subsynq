import unittest
import source_facts
import target_outcome
import test_590_meaning_export as export


class Final(unittest.TestCase):
    def test_instruction_and_question_tag(self):
        tag = 'Turn left, right?'
        self.assertEqual(source_facts._values(source_facts.read(tag, 'en'), 'direction'), ['LEFT'])
        for source in (tag, 'Turn left or right.', 'Go right, then left.'):
            with self.subTest(source=source):
                check, written = export.Export().write([export.row(1, 1., 4., source, 'Sväng vänster, eller hur?')])
                self.assertIsNotNone(written)
                self.assertFalse(check['blocked'])
                self.assertEqual(check['facts']['uncertain']['direction_ambiguous'], 1)
        check, written = export.Export().write([export.row(1, 1., 4., 'Turn right.', 'Sväng vänster.')])
        self.assertIsNone(written)
        self.assertEqual(check['conflicts'][0]['reason'], 'direction_changed')

    def test_sampling_language_switches_is_not_full_coverage(self):
        rows = [dict(id=1, source='Test', sv='Prov')]
        switch = dict(status='complete', checks=[dict(status='proposed')])
        job = dict(language_routing=dict(switch_report=switch),
                   review_counts=dict(sv=dict(state='complete', current=1, planned=1)),
                   _review_text=dict(sv=target_outcome.version(rows, 'sv')))
        for scopes, grade in ((20,'uncertain'), (1,'approved')):
            switch['available_scopes'] = scopes
            self.assertEqual(target_outcome.prepare(job, rows, 'sv', dict(blocked=0))['grade'], grade)
