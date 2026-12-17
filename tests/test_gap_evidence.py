import sys
import unittest

sys.path[:0] = ['/app', '/ai']
import weak_speech
from weak_speech import _conflict_kind, conflict_span

OWNER = (3.0, 6.0)


def read(words):
    return [{'source': ' '.join(w for w, _, _ in words), 'source_language': 'no',
             'asr_words': [{'text': w, 'start': s, 'end': e} for w, s, e in words]}]


FIRST = read([('Det', 3.6, 3.9), ('er', 3.95, 4.2), ('ikke', 4.22, 4.5), ('bra.', 4.52, 4.8)])
SECOND = read([('Det', 3.61, 3.9), ('er', 3.94, 4.2), ('ikke', 4.23, 4.49), ('bra.', 4.5, 4.81)])


class ConflictSpanTest(unittest.TestCase):
    def span(self, witness, reads=(FIRST, SECOND), owner=OWNER):
        return conflict_span(list(reads), witness, *owner)

    def test_lone_conflict_covers_both_reads(self):
        self.assertEqual(self.span('det er ikke bare'), (4.5, 4.81))

    def test_backend_scalars_reach_display_as_native_seconds(self):
        class BackendFloat(float):
            def __round__(self, digits):
                return BackendFloat(super().__round__(digits))
        backend = read([('Det', 3.6, 3.9), ('er', 3.95, 4.2), ('ikke', 4.22, 4.5),
                        ('bra.', BackendFloat(4.5), BackendFloat(4.81))])
        span = self.span('det er ikke bare', reads=(FIRST, backend))
        self.assertEqual(span, (4.5, 4.81))
        self.assertTrue(all(type(v) is float for v in span))

    def test_lone_negation_conflict_is_located_and_still_manual(self):
        self.assertEqual(self.span('det er altså bra'), (4.22, 4.5))
        self.assertEqual(_conflict_kind('Det er ikke bra.', 'det er altså bra'), 'manual_check')

    def test_no_span_without_lone_conflict(self):
        self.assertIsNone(self.span('det er ikke bra'))
        self.assertIsNone(self.span('det var altså bra'))
        self.assertIsNone(self.span('det er ikke så bra'))
        self.assertIsNone(self.span(''))

    def test_both_reads_must_be_stable(self):
        self.assertIsNone(self.span('det er ikke bare', reads=(FIRST,)))
        other = read([('Det', 3.6, 3.9), ('er', 3.95, 4.2), ('ikkje', 4.22, 4.5), ('bra.', 4.52, 4.8)])
        self.assertIsNone(self.span('det er ikke bare', reads=(FIRST, other)))
        apart = read([('Det', 3.6, 3.9), ('er', 3.95, 4.2), ('ikke', 4.22, 4.5), ('bra.', 5.0, 5.3)])
        self.assertIsNone(self.span('det er ikke bare', reads=(FIRST, apart)))

    def test_unknown_or_invalid_times_give_no_span(self):
        for bad in (None, float('nan'), float('inf'), True, '4.6'):
            broken = read([('Det', 3.6, 3.9), ('er', 3.95, 4.2), ('ikke', 4.22, 4.5), ('bra.', 4.5, 4.81)])
            broken[0]['asr_words'][3]['end'] = bad
            self.assertIsNone(self.span('det er ikke bare', reads=(FIRST, broken)), bad)
        reversed_word = read([('Det', 3.6, 3.9), ('er', 3.95, 4.2), ('ikke', 4.22, 4.5), ('bra.', 4.8, 4.5)])
        self.assertIsNone(self.span('det er ikke bare', reads=(FIRST, reversed_word)))
        missing = read([('Det', 3.6, 3.9), ('er', 3.95, 4.2), ('ikke', 4.22, 4.5), ('bra.', 4.52, 4.8)])
        del missing[0]['asr_words'][3]['start']
        self.assertIsNone(self.span('det er ikke bare', reads=(FIRST, missing)))

    def test_span_stays_inside_owner(self):
        self.assertIsNone(self.span('det er ikke bare', owner=(3.0, 4.7)))
        self.assertIsNone(self.span('det er ikke bare', owner=(3.0, float('nan'))))
        self.assertIsNone(self.span('det er ikke bare', owner=(5.0, 3.0)))

    def test_ambiguous_tokenisation_gives_no_span(self):
        split = read([('Det', 3.6, 3.9), ('er', 3.95, 4.2), ('ikke', 4.22, 4.5), ('bra fint', 4.52, 4.8)])
        self.assertIsNone(self.span('det er ikke bare bra', reads=(split, split)))

    def test_inputs_are_not_changed(self):
        before = repr((FIRST, SECOND))
        self.span('det er ikke bare')
        self.assertEqual(repr((FIRST, SECOND)), before)


class NegationRiskTest(unittest.TestCase):

    def test_shared_negation_alone_is_not_manual(self):
        self.assertEqual(_conflict_kind('Det er ikke bra.', 'det er ikke bare'), 'disagreement')

    def test_repeated_or_moved_negation_requires_manual_review(self):
        self.assertEqual(_conflict_kind('ikke jeg ikke', 'ikke jeg vet'), 'manual_check')
        self.assertEqual(_conflict_kind('ikke nå', 'nå ikke'), 'manual_check')


class ListedFieldsTest(unittest.TestCase):
    def test_check_entry_carries_span_without_words(self):
        item = {'start': 3.5, 'end': 5.0, 'owner_start': 3.0, 'owner_end': 6.0, 'language': 'no',
                'reader': {'label': 'NB', 'kind': 'whisper'}, 'probability': .9, 'vad_overlap': .5,
                'windows': [(3.2, 5.3)]}
        plan = {'audio_sha256': 'x'}
        job = {'id': 1, 'language_map': {'audio_sha256': 'x'}}

        def fake_check(worker, job, media, models, device, audio, rows, plan, folder, index, item, mode, measured,
                       guard=False):
            item['conflict_start'], item['conflict_end'] = 4.5, 4.81
            return 'unresolved', 'disagreement', {'specialist': 'Det er ikke bra.', 'witness': 'det er ikke bare'}

        class Worker:
            JobCancelled = type('JobCancelled', (Exception,), {})
            SourceQualityError = type('SourceQualityError', (Exception,), {})

            def release_cloud_gpu_memory(self):
                return True

        class Models:
            def release_whisper(self):
                pass

            def release_qwen(self):
                pass

        saved = weak_speech.candidates, weak_speech._check, weak_speech.budget, weak_speech._device_block
        weak_speech.candidates = lambda *a: [item]
        weak_speech._check = fake_check
        weak_speech.budget = lambda job, total: (8, None)
        weak_speech._device_block = lambda *a: None
        try:
            import hashlib, tempfile, os
            with tempfile.NamedTemporaryFile(delete=False) as handle:
                handle.write(b'audio')
            digest = hashlib.sha256(b'audio').hexdigest()
            plan['audio_sha256'] = job['language_map']['audio_sha256'] = digest
            rows = [{'start': 1.0, 'end': 2.0, 'source': 'Hei.'}]
            before = repr(rows)
            checks = weak_speech.recover(Worker(), job, None, Models(), 'cpu', handle.name, {}, rows, plan, '/tmp',
                                       10., mode='report', gap_guard=False)
            os.unlink(handle.name)
        finally:
            weak_speech.candidates, weak_speech._check, weak_speech.budget, weak_speech._device_block = saved
        self.assertEqual(repr(rows), before)
        self.assertEqual(len(checks), 1)
        entry = checks[0]
        self.assertEqual((entry['status'], entry['reason']), ('unresolved', 'disagreement'))
        self.assertEqual((entry['conflict_start'], entry['conflict_end']), (4.5, 4.81))
        self.assertTrue(3.0 <= entry['conflict_start'] < entry['conflict_end'] <= 6.0)
        self.assertFalse({'specialist', 'witness', 'text', 'words'} & set(entry))


if __name__ == '__main__':
    unittest.main()
