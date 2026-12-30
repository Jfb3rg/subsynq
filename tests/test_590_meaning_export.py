import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import worker
from sentence_facts import owner_texts
from subtitle_layout import parse_srt
from test_readable_screens import display


def row(i, start, end, source, sv, language='en', **extra):
    return dict(id=i, start=start, end=end, source=source, sv=sv, source_language=language, speaker='A',
                asr_source_sha256=hashlib.sha256(source.encode()).hexdigest(), **extra)


class Export(unittest.TestCase):

    def write(self, rows, *, join=False, key='sv', job=None):
        job = dict(id=590, execution_device='cpu', reading_context=dict(duration=30.)) if job is None else job
        with tempfile.TemporaryDirectory() as folder:
            media, output = Path(folder) / 'video.mkv', Path(folder) / 'out.srt'
            media.touch()
            output.write_bytes(b'previous')

            def publish(db, job, media, key, candidate, *args):
                output.write_text(candidate, encoding='utf-8')
                return output
            with patch.object(worker, 'update_job'), patch.object(worker.publication, 'publish', side_effect=publish), \
                    patch.object(worker, '_describe_written'), patch.object(worker, 'note_report_error'), \
                    patch.object(worker, 'save_doubtful_report'), patch.object(worker, 'isolated_outputs', return_value=False), \
                    patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker.word_check, 'READABLE', True), \
                    patch.dict(os.environ, {'SUBSYNQ_JOIN_SHORT': '1' if join else '0'}):
                try:
                    worker.write_srt(job, media, rows, target_key=key)
                except worker.ExportQualityError:
                    self.assertEqual(output.read_bytes(), b'previous', 'a stop keeps the file that was there')
                    return job['export_checks'][key], None
            return job['export_checks'][key], parse_srt(output.read_text(encoding='utf-8'))


    def shapes(self, spoken, sv):
        long = f'{sv} Så länge har vi suttit här nere på det gamla kontoret vid hamnen och väntat på besked från dem.'
        return dict(
            one=([row(1, 1., 4., spoken, sv)], False, 1),
            two=([row(1, 1., 9., spoken + ' That is how long we have been sitting down here at the old office by the harbour waiting to hear from them.', long)], False, 2),
            shared=(display([row(3, 5., 5.24, 'Now!', 'Nu!'), row(4, 5.24, 5.46, spoken, sv), row(5, 5.46, 8.06, 'Come here!', 'Kom hit!')]), True, 1))

    def test_five_minutes_and_five_hours_stop_alike_in_every_shape(self):
        for shape, (rows, join, cues) in self.shapes('Five minutes.', '5 timmar.').items():
            with self.subTest(shape=shape):
                check, written = self.write(rows, join=join)
                self.assertIsNone(written)
                self.assertEqual(check['reason'], 'amount_contradiction')
                (conflict,) = check['conflicts']
                self.assertEqual((conflict['fact'], conflict['reason']), ('amount', 'amount_contradiction'))
                self.assertEqual(conflict['id'], 4 if shape == 'shared' else 1)
        for shape, (rows, join, cues) in self.shapes('Five minutes.', '5 minuter.').items():
            with self.subTest(shape=shape, right=True):
                check, written = self.write(rows, join=join)
                self.assertEqual(len(written), cues, written)
                self.assertEqual((check['facts']['contradictions'], check['facts']['unmapped'], check['facts']['supported']), (0, {}, True))

    def test_an_equivalent_unit_is_written_in_every_shape(self):
        for shape, (rows, join, cues) in self.shapes('60 minutes.', '1 timme.').items():
            with self.subTest(shape=shape):
                self.assertEqual(len(self.write(rows, join=join)[1] or ()), cues)

    def test_another_certain_fact_stops_with_its_own_reason(self):
        for source, wrong, reason in (("I don't know him.", 'Jag känner honom.', 'negation_lost'),
                                      ('Turn left!', 'Sväng höger!', 'direction_changed'),
                                      ('It costs 15 euros.', 'Det kostar 15 kronor.', 'currency_contradiction')):
            with self.subTest(reason=reason):
                check, written = self.write([row(1, 1., 4., source, wrong)])
                self.assertIsNone(written)
                self.assertEqual(check['conflicts'][0]['reason'], reason)
                self.assertEqual(check['reason'], 'amount_contradiction' if 'currency' in reason else 'fact_contradiction')

    def test_what_nobody_could_check_is_counted_and_never_verified(self):
        spoken, sv = 'Five minutes.', '5 timmar.'
        for change, reason in (({'asr_source_sha256': None}, 'source_checksum_missing'), ({'source_unclear': True}, 'source_unclear')):
            check, written = self.write([{**row(1, 1., 4., spoken, sv), **change}])
            self.assertTrue(written)
            self.assertEqual((check['facts']['unverified'], check['facts']['checked'], check['facts']['supported']), ({reason: 1}, 0, False))
        check, written = self.write([row(1, 1., 4., 'मैं उसे नहीं जानता', 'Jag känner honom.', 'hi')])
        self.assertTrue(written)
        self.assertEqual((check['facts']['unsupported'], check['facts']['supported']), ({'language_unsupported': 1}, False))

    def test_an_uncoupled_file_is_never_checked_or_verified(self):
        rows = [row(1, 1., 4., 'Five minutes.', '5 timmar.')]
        with patch('sentence_facts.owner_texts', return_value=[dict(id=1, text=None, parts=[], reason='text_changed')]):
            check, written = self.write(rows)
        self.assertTrue(written)
        self.assertEqual((check['facts']['unmapped'], check['facts']['checked'], check['facts']['supported']), ({'text_changed': 1}, 0, False))

    def test_the_earlier_wording_comes_back_only_when_it_states_the_fact(self):
        from review_recovery import remember
        for earlier, back in (('Jag känner inte honom.', True), ('Ingen aning om den där.', False)):
            with self.subTest(earlier=earlier):
                before = [row(1, 1., 4., "I don't know him.", earlier)]
                after = [dict(before[0], sv='Jag känner honom.')]
                job = dict(id=590, execution_device='cpu', reading_context=dict(duration=30.), review_counts={'sv': {}},
                           review_findings={'sv': []})
                remember(job, before, after, 'sv', {1}, [])
                check, written = self.write(after, job=job)
                self.assertEqual([c[2] for c in written] if written else None, [earlier] if back else None)


class ProposalContext(unittest.TestCase):
    def test_a_special_term_is_proposed_only_beside_its_own_evidence(self):
        spoken = "We've been in the teams together since Bud's."
        flag = dict(id=2, category='meaning', source_quote="Bud's", target_quote="Bud's tid", reason='The course, not a person.')
        for beside, chosen in (('He was a Navy SEAL for ten years.', True), ('He was a football coach for ten years.', False)):
            with self.subTest(beside=beside):
                rows = [row(1, 0., 2., beside, 'Han höll på i tio år.'), row(2, 3., 5., spoken, "Vi har varit i samma team sedan Bud's tid.")]
                fixed = [rows[0], dict(rows[1], sv='Vi har varit i samma team sedan BUD/S.')]
                with patch.object(worker, 'load_glossary', return_value=[]):
                    result = worker.choose_repair_candidates(dict(id=590), rows, fixed, None, [flag], {})
                self.assertEqual(result[1]['sv'], (fixed if chosen else rows)[1]['sv'])


class Coupling(unittest.TestCase):
    ROWS = [dict(id=1, sv='Fem minuter till dess.'), dict(id=2, sv='Kom hit nu.')]

    def texts(self, rows, cues, owners):
        parsed = [(float(n), n + 1., text) for n, text in enumerate(cues)]
        return [(t['id'], t['text'], t['reason']) for t in owner_texts(rows, 'sv', parsed, owners)]

    def test_each_owner_keeps_its_own_interval(self):
        result = owner_texts(self.ROWS, 'sv', [(0., 1., 'Fem minuter'), (1., 2., 'till dess.\nKom hit nu.')], [(1,), (1, 2)])
        self.assertEqual([t['text'] for t in result], ['Fem minuter till dess.', 'Kom hit nu.'])
        self.assertEqual(result[0]['parts'], [dict(cue=1, start=0., end=1., first=0, last=1), dict(cue=2, start=1., end=2., first=0, last=1)])
        self.assertEqual(result[1]['parts'], [dict(cue=2, start=1., end=2., first=2, last=4)])

    def test_an_unclear_coupling_gives_no_text(self):
        for cues, owners, reason in ((['Fem minuter till dess.'], [(1,), (2,)], 'cue_count'),
                                     (['Fem timmar till dess.', 'Kom hit nu.'], [(1,), (2,)], 'text_changed'),
                                     (['Kom hit nu.', 'Fem minuter till dess.'], [(2,), (1,)], 'text_changed'),
                                     (['Fem minuter till dess.', 'Kom hit nu.'], [(2,), (1,)], 'owner_mismatch')):
            with self.subTest(reason=reason):
                self.assertEqual({(t, why) for _i, t, why in self.texts(self.ROWS, cues, owners)}, {(None, reason)})
        twice = [self.ROWS[0], dict(self.ROWS[1], id=1)]
        self.assertEqual({r[2] for r in self.texts(twice, ['Fem minuter till dess.', 'Kom hit nu.'], [(1,), (1,)])}, {'duplicate_row'})

    def test_moved_words_go_back_to_the_row_they_translate(self):
        trace = dict(pair=[1, 2], before=[dict(start=0, end=1, text='Vänta fem'), dict(start=1, end=2, text='minuter till dess.')])
        rows = [dict(id=1, sv='Vänta fem minuter', redivided=trace), dict(id=2, sv='till dess.', redivided=trace)]
        cues, owners = ['Vänta fem minuter', 'till dess.'], [(1,), (2,)]
        self.assertEqual(self.texts(rows, cues, owners), [(1, 'Vänta fem', None), (2, 'minuter till dess.', None)])
        changed = [rows[0], dict(rows[1], sv='till slutet.')]
        self.assertEqual({r[2] for r in self.texts(changed, ['Vänta fem minuter', 'till slutet.'], owners)}, {'moved_words'})


if __name__ == '__main__':
    unittest.main()
