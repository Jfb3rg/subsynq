from contextlib import redirect_stderr
import copy
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parent), '/app', '/ai']
import weak_speech
from language_readers import reader_for
from test_weak_speech import WORDS, Fake


def gap_fake(folder, *, language='sv', reason='empty_transcript', strict=((3.5, 4.8),), mild=(),
             observations=None, **kwargs):
    fake = Fake(folder, language=language, observations=observations, **kwargs)
    fake.plan['readings'][0]['status'] = 'empty'
    weak_speech.record_empty(fake.plan, 2.5, 5.5, language, reader_for(language)['id'], reason)
    fake.routing['strict_speech'] = [{'start': a, 'end': b} for a, b in strict]
    fake.routing['speech'] = [{'start': a, 'end': b} for a, b in mild]
    return fake


def run(fake, mode='apply', guard=True, **kwargs):
    return weak_speech.recover(fake.worker, fake.job, Path('media'), fake.models, fake.device, fake.audio,
                             fake.routing, fake.rows, fake.plan, fake.folder, fake.total, mode=mode,
                             gap_guard=guard, **kwargs)


def piano(answer):
    calls = []

    def witness(worker, job, device, clip):
        calls.append((job['id'], device, Path(clip).name))
        return answer(clip) if callable(answer) else answer
    return SimpleNamespace(witness=witness), calls


class GapGuardTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = directory.name

    def test_guard_is_read_once_and_only_exact_one_turns_it_on(self):
        self.assertIsInstance(weak_speech.GAP_GUARD, bool)
        for value, expected, warns in ((None, False, False), ('', False, False), ('0', False, False),
                                       ('1', True, False), (' 1 ', True, False), ('yes', False, True),
                                       ('apply', False, True)):
            with self.subTest(value=value), redirect_stderr(io.StringIO()) as warning:
                self.assertIs(weak_speech.configured_guard(value), expected)
                self.assertEqual(bool(warning.getvalue()), warns)

    def test_record_empty_keeps_interval_and_cause(self):
        plan = {}
        for reason in weak_speech.EMPTY_REASONS:
            self.assertEqual(weak_speech.record_empty(plan, 1, 2.5, 'sv', 'kb-swedish', reason)['reason'], reason)
        self.assertEqual(weak_speech.record_empty(plan, 3, 4, 'sv', 'kb-swedish', 'odd')['reason'], 'unknown')
        for start, end in ((2, 2), (3, 1), (-1, 2), (None, 2), (True, 3)):
            self.assertIsNone(weak_speech.record_empty(plan, start, end, 'sv', 'kb-swedish', 'silence'))
        self.assertEqual(len(plan['empty_readings']), len(weak_speech.EMPTY_REASONS)+1)

    def test_rows_and_earlier_checks_are_subtracted_from_gaps(self):
        plan = {'short_gap_checks': [{'start': 4., 'end': 4.6}]}
        weak_speech.record_empty(plan, 0., 9., 'sv', 'kb-swedish', 'empty_transcript')
        rows = [{'start': 1., 'end': 2.}, {'start': 6., 'end': 7.}]
        parts = [(p['start'], p['end']) for p in weak_speech.uncovered(plan, rows, 8.5)]
        self.assertEqual(parts, [(0., .92), (2.08, 4.), (4.6, 5.92), (7.08, 8.5)])
        self.assertTrue(all(p['empty_reason'] == 'empty_transcript' for p in weak_speech.uncovered(plan, rows, 8.5)))

    def test_interrupted_or_failed_request_cannot_become_dialogue(self):
        for reason in ('interrupted','service_error','source_rejected','silence'):
            fake=gap_fake(self.folder,reason=reason)
            self.assertEqual(run(fake),[])
            self.assertEqual(fake.reads,[])

    def test_guard_off_ignores_empty_readings(self):
        fake = gap_fake(self.folder, vad_reads=lambda region: WORDS)
        rows = copy.deepcopy(fake.rows)
        self.assertEqual(run(fake, guard=False), [])
        self.assertEqual((fake.reads, fake.rows), ([], rows))
        self.assertNotIn('gap_warnings', fake.plan)
        self.assertNotIn('gap_guard', fake.plan['weak_speech'])

    def test_gap_without_text_row_is_recovered_with_two_stable_windows(self):
        for device in ('cpu', 'cloud-vast'):
            with self.subTest(device=device), tempfile.TemporaryDirectory() as folder:
                fake = gap_fake(folder, device=device, vad_reads=lambda region: WORDS)
                check, = run(fake)
                self.assertEqual((check['status'], check['reason'], check['origin'], check['empty_reason']),
                                 ('applied', 'independent_agreement', 'empty_reading', 'empty_transcript'))
                self.assertEqual([(r['start'], r['end'], bool(r.get('no_vad'))) for r in fake.reads],
                                 [(3.2, 5.1, False), (2.6, 5.5, False)])
                new = fake.rows[2]
                self.assertEqual((new['source'], new['start'], new['end']), ('Det här är inte vår kamp.', 3.6, 4.78))
                self.assertTrue(new['gap_recovered'] and new['weak_speech_recovered'])
                self.assertEqual(fake.plan['gap_warnings'], [])
                self.assertEqual((fake.plan['weak_speech']['gaps'], fake.plan['weak_speech']['gap_warnings']), (1, 0))

    def test_report_mode_lists_support_without_changing_rows(self):
        fake = gap_fake(self.folder, vad_reads=lambda region: WORDS)
        rows = copy.deepcopy(fake.rows)
        check, = run(fake, 'report')
        self.assertEqual((check['status'], check['reason']), ('supported_report', 'independent_agreement'))
        self.assertEqual(fake.rows, rows)
        warning, = fake.plan['gap_warnings']
        self.assertEqual((warning['start'], warning['end'], warning['reason']), (2.5, 5.5, 'independent_agreement'))

    def test_words_in_one_window_only_leave_a_timed_gap(self):
        fake = gap_fake(self.folder, reason='empty_transcript')
        rows = copy.deepcopy(fake.rows)
        check, = run(fake)
        self.assertEqual((check['status'], check['reason']), ('unresolved', 'placement_unverified'))
        self.assertEqual(fake.rows, rows)
        self.assertEqual(fake.witness_calls, [])
        warning, = fake.plan['gap_warnings']
        self.assertEqual(warning, {'start': 2.5, 'end': 5.5, 'language': 'sv', 'reader': 'kb-swedish',
                                   'empty_reason': 'empty_transcript', 'status': 'gap', 'reason': 'placement_unverified'})

    def test_gap_without_language_or_voice_reads_nothing(self):
        fake = gap_fake(self.folder, strict=(), observations=[
            {'start': 8.2, 'end': 9., 'language': 'sv', 'language_probability': .95}])
        check, = run(fake)
        self.assertEqual((check['status'], check['reason']), ('skipped', 'no_voice_support'))
        self.assertEqual(fake.reads, [])
        self.assertEqual(fake.plan['gap_warnings'][0]['reason'], 'no_voice_support')
        self.assertEqual(fake.job.get('_extra_checks', 0), 0)

    def test_mild_speech_proposes_the_window_when_strict_speech_is_empty(self):
        fake = gap_fake(self.folder, strict=(), mild=((3.5, 4.8),), observations=[
            {'start': 8.2, 'end': 9., 'language': 'sv', 'language_probability': .95}],
            vad_reads=lambda region: WORDS)
        check, = run(fake)
        self.assertTrue(check['mild_vad'])
        self.assertEqual((check['start'], check['end'], check['status']), (3.5, 4.8, 'applied'))

    def test_language_observation_alone_checks_but_never_creates_text(self):
        fake = gap_fake(self.folder, strict=(), vad_reads=lambda region: WORDS)
        rows = copy.deepcopy(fake.rows)
        check, = run(fake)
        self.assertEqual((check['status'], check['reason']), ('unresolved', 'no_speech_support'))
        self.assertTrue(fake.reads)
        self.assertEqual((fake.rows, fake.witness_calls), (rows, []))

    def test_guard_tightens_the_existing_observation_path(self):
        with tempfile.TemporaryDirectory() as folder:
            plain = Fake(folder)
            self.assertEqual(run(plain, guard=False)[0]['status'], 'applied')
        guarded = Fake(self.folder)
        self.assertEqual(run(guarded)[0]['reason'], 'no_speech_support')
        self.assertEqual(len(guarded.rows), 2)

    def test_disabled_piano_is_never_called_even_if_the_guard_is_enabled(self):
        import word_check
        module, calls = piano({})
        with patch.dict('os.environ', SUBSYNQ_PIANO='0'), patch.dict(sys.modules, {'pianissimo_reader': module}):
            for language in ('no', 'nn'):
                self.assertEqual(word_check.choose_witness(None, language), (None, 'witness_disabled'))
            fake = gap_fake(self.folder, language='no', vad_reads=lambda region: WORDS)
            self.assertEqual(run(fake)[0]['reason'], 'no_independent_reader')
        self.assertEqual(calls, [])

    def test_norwegian_uses_the_piano_witness_only_with_the_guard(self):
        text = ' '.join(t for t, _, _ in WORDS)
        module, calls = piano({'text': text, 'language': 'no'})
        with patch.dict('os.environ', SUBSYNQ_PIANO='1'), patch.dict(sys.modules, {'pianissimo_reader': module}):
            with tempfile.TemporaryDirectory() as folder:
                plain = gap_fake(folder, language='no', vad_reads=lambda region: WORDS)
                plain.plan['readings'][0]['status'] = 'timed'
                plain.plan.pop('empty_readings')
                self.assertEqual(run(plain, guard=False)[0]['reason'], 'no_independent_reader')
            self.assertEqual(calls, [])
            fake = gap_fake(self.folder, language='no', vad_reads=lambda region: WORDS)
            check, = run(fake)
        self.assertEqual((check['status'], check['reason']), ('applied', 'independent_agreement'))
        self.assertEqual(calls, [(7, 'cpu', 'weak-0-0.wav')])
        self.assertEqual(fake.witness_calls, [])
        self.assertEqual(fake.plan['weak_evidence'][0]['witness_reader'], 'pianissimo_reader')
        self.assertEqual((fake.rows[2]['start'], fake.rows[2]['end']), (3.6, 4.78))

    def test_piano_failures_stay_unresolved(self):
        text = ' '.join(t for t, _, _ in WORDS)
        cases = (({'reason': 'model_unavailable'}, 'witness_unavailable'),
                 ('not a dict', 'witness_unavailable'),
                 ({'text': text, 'language': 'sv'}, 'witness_language'),
                 ({'text': 'Det här är vår kamp nu.', 'language': 'nb'}, 'manual_check'),
                 ({'text': 'Det där är inte vår kamp.', 'language': 'nn'}, 'disagreement'))
        for answer, reason in cases:
            with self.subTest(answer=answer), tempfile.TemporaryDirectory() as folder:
                module, _ = piano(answer)
                with patch.dict('os.environ', SUBSYNQ_PIANO='1'), patch.dict(sys.modules, {'pianissimo_reader': module}):
                    fake = gap_fake(folder, language='no', vad_reads=lambda region: WORDS)
                    check, = run(fake)
                self.assertEqual((check['status'], check['reason']), ('unresolved', reason))
                self.assertEqual(len(fake.rows), 2)
                self.assertEqual(fake.plan['gap_warnings'][0]['reason'], reason)

    def test_missing_piano_module_is_a_visible_reason(self):
        with patch.dict('os.environ', SUBSYNQ_PIANO='1'), patch.dict(sys.modules, {'pianissimo_reader': None}):
            fake = gap_fake(self.folder, language='no', vad_reads=lambda region: WORDS)
            check, = run(fake)
        self.assertEqual((check['status'], check['reason']), ('unresolved', 'witness_unavailable'))

    def test_gap_beside_an_existing_candidate_is_not_checked_twice(self):
        fake = Fake(self.folder, vad_reads=lambda region: WORDS)
        fake.routing['strict_speech'] = [{'start': 3.5, 'end': 4.8}]
        weak_speech.record_empty(fake.plan, 2.5, 5.5, 'sv', 'kb-swedish', 'silence')
        checks = run(fake)
        self.assertEqual([c.get('origin') for c in checks], [None])
        self.assertEqual(checks[0]['status'], 'applied')
        self.assertEqual(fake.plan['gap_warnings'], [])


if __name__ == '__main__':
    unittest.main()
