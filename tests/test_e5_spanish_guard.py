import ast
import copy
import inspect
import unittest
from pathlib import Path

from language_readers import timed_rows
from spanish_reader import complete_uncovered


def read(reader, words, start=0.0, end=12.0):
    items = [dict(text=t, start=a, end=round(a + .25, 3)) for t, a in words]
    return timed_rows(dict(text=' '.join(t for t, _ in words), items=items),
                      dict(start=start, end=end, reader=dict(id=reader), language='es'))


def record(rows):
    return dict(language='es', owner_start=0.0, owner_end=12.0, status='timed', rows=list(rows))


def speech(*spans):
    return [dict(start=a, end=b) for a, b in spans]


def mrx(start, end, music=.95, dialogue_db=-45.):
    window = dict(music=music, dialogue_db=dialogue_db)
    return dict(model='MRX', checked=[dict(start=start, end=end, windows=[window, dict(window)])], recognized=1)


def run(rows, alternatives, **kw):
    plan = {}
    complete_uncovered([record(rows)], rows, alternatives, plan, **kw)
    return plan['complement_checks']


class ShiftedDuplicate(unittest.TestCase):
    # Primary: "Buenos días." at 0.2–0.75. Its CTC copy is shifted after the neighbour's words.
    def setUp(self):
        self.primary = read('whisper-spanish', [('Buenos', .2), ('días.', .5)])
        self.routing = dict(speech=speech((0., 6.)), strict_speech=speech((0., 6.)))

    def test_shifted_copy_after_neighbour_is_refused(self):
        shifted = read('ctc-spanish-mx', [('Buenos', .9), ('días.', 1.2)])
        rows = list(self.primary)
        checks = run(rows, shifted, routing=self.routing)
        self.assertEqual(rows, self.primary)
        self.assertEqual((checks[0]['status'], checks[0]['reason']), ('rejected', 'shifted_duplicate'))
        self.assertEqual(checks[0]['neighbour'], [.2, .75])

    def test_other_speaker_or_separate_utterance_keeps_repeated_words(self):
        for first, who in [(1., 'B'), (4., 'A')]:
            rows = [dict(self.primary[0], speaker='A')]
            alt = read('ctc-spanish-mx', [('Buenos', first), ('días.', first+.3)])
            alt[0]['speaker'] = who
            self.assertEqual(run(rows, alt, routing=self.routing)[0]['status'], 'recovered')

    def test_repetition_the_ctc_reader_heard_twice_is_kept(self):
        # The CTC reading has the first utterance at the neighbour's own time and a second one after it.
        twice = read('ctc-spanish-mx', [('Buenos', .2), ('días.', .5)]) + \
            read('ctc-spanish-mx', [('Buenos', .9), ('días.', 1.2)])
        rows = list(self.primary)
        checks = run(rows, twice, routing=self.routing)
        self.assertEqual([r['source'] for r in rows], ['Buenos días.', 'Buenos días.'])
        self.assertEqual([c['status'] for c in checks], ['covered', 'recovered'])

    def test_repetition_without_own_speech_support_is_refused(self):
        twice = read('ctc-spanish-mx', [('Buenos', .2), ('días.', .5)]) + \
            read('ctc-spanish-mx', [('Buenos', 3.0), ('días.', 3.3)])
        routing = dict(speech=speech((0., .8)), strict_speech=speech((0., .8)))
        rows = list(self.primary)
        checks = run(rows, twice, routing=routing)
        self.assertEqual(rows, self.primary)
        self.assertEqual(checks[1]['reason'], 'no_speech_support')

    def test_shifted_copy_before_next_neighbour_is_refused(self):
        primary = read('whisper-spanish', [('No', 3.0), ('vayas.', 3.3)])
        shifted = read('ctc-spanish-mx', [('No', 2.2), ('vayas.', 2.5)])
        rows = list(primary)
        checks = run(rows, shifted, routing=self.routing)
        self.assertEqual(rows, primary)
        self.assertEqual(checks[0]['reason'], 'shifted_duplicate')

    def test_seam_overlap_of_two_words_is_refused_one_shared_word_is_not(self):
        rows = list(self.primary)
        checks = run(rows, read('ctc-spanish-mx', [('Buenos', .9), ('días', 1.2), ('señor.', 1.5)]),
                     routing=self.routing)
        self.assertEqual((len(rows), checks[0]['reason']), (1, 'shifted_duplicate'))
        # "No." then "No sé.": one shared word at the seam is ordinary dialogue.
        primary = read('whisper-spanish', [('No.', .2)])
        rows = list(primary)
        checks = run(rows, read('ctc-spanish-mx', [('No', .9), ('sé.', 1.2)]), routing=self.routing)
        self.assertEqual([r['source'] for r in rows], ['No.', 'No sé.'])
        self.assertEqual(checks[0]['status'], 'recovered')

    def test_new_words_next_to_a_neighbour_are_kept_at_any_distance(self):
        # No veto from the distance to the neighbour or a cue length around 1.5 s.
        for gap in (.05, 1.49, 1.5, 1.51, 4.0):
            with self.subTest(gap=gap):
                first = round(.75 + gap, 3)
                alt = read('ctc-spanish-mx', [('No', first), ('vayas', first + .3), ('todavía.', first + 1.3)])
                rows = list(self.primary)
                checks = run(rows, alt, routing=dict(speech=speech((0., 8.)), strict_speech=[]))
                self.assertEqual(checks[0]['status'], 'recovered')
                self.assertEqual(rows[1]['source'], 'No vayas todavía.')


class SpeechSupport(unittest.TestCase):
    def setUp(self):
        self.primary = read('whisper-spanish', [('Hola.', .2)])
        self.sung = read('ctc-spanish-mx', [('Corazón', 4.0), ('mío.', 4.4)])

    def test_singing_without_speech_support_is_refused_spoken_line_is_kept(self):
        rows = list(self.primary)
        checks = run(rows, self.sung, routing=dict(speech=speech((0., 1.)), strict_speech=speech((0., 1.))))
        self.assertEqual((rows, checks[0]['reason']), (self.primary, 'no_speech_support'))
        rows = list(self.primary)
        checks = run(rows, self.sung, routing=dict(speech=speech((0., 1.), (3.9, 4.8)), strict_speech=[]))
        self.assertEqual(checks[0]['status'], 'recovered')
        self.assertEqual(len(rows), 2)

    def test_every_word_needs_its_own_support(self):
        rows = list(self.primary)
        checks = run(rows, self.sung, routing=dict(speech=speech((3.9, 4.3)), strict_speech=[]))
        self.assertEqual((len(rows), checks[0]['reason']), (1, 'no_speech_support'))
        # Touching the span is not overlap.
        rows = list(self.primary)
        checks = run(rows, self.sung, routing=dict(speech=speech((3.5, 4.0), (4.65, 5.)), strict_speech=[]))
        self.assertEqual(checks[0]['reason'], 'no_speech_support')

    def test_mrx_music_window_needs_strict_speech_dialogue_over_music_is_kept(self):
        mild_only = dict(speech=speech((0., 6.)), strict_speech=speech((0., 1.)), music_evidence=mrx(3.5, 6.))
        rows = list(self.primary)
        checks = run(rows, self.sung, routing=mild_only)
        self.assertEqual((rows, checks[0]['reason']), (self.primary, 'music_without_strict_speech'))
        over_music = dict(mild_only, strict_speech=speech((0., 1.), (3.95, 4.7)))
        rows = list(self.primary)
        checks = run(rows, self.sung, routing=over_music)
        self.assertEqual(checks[0]['status'], 'recovered')

    def test_music_marked_unit_shape_and_singing_flag(self):
        for unit in (dict(start=3.5, end=6., status='no_identified_speech', music_evidence=mrx(3.5, 6.)['checked'][0]),
                     dict(start=3.5, end=6., status='unresolved', singing_only=True)):
            with self.subTest(unit=sorted(unit)):
                routing = dict(speech=speech((0., 6.)), strict_speech=[], units=[unit])
                rows = list(self.primary)
                self.assertEqual(run(rows, self.sung, routing=routing)[0]['reason'], 'music_without_strict_speech')
                rows = list(self.primary)
                routing['strict_speech'] = speech((3.95, 4.7))
                self.assertEqual(run(rows, self.sung, routing=routing)[0]['status'], 'recovered')

    def test_music_elsewhere_or_below_threshold_is_no_veto(self):
        for evidence in (mrx(8., 10.), mrx(3.5, 6., music=.2)):
            rows = list(self.primary)
            routing = dict(speech=speech((0., 6.)), strict_speech=[], music_evidence=evidence)
            self.assertEqual(run(rows, self.sung, routing=routing)[0]['status'], 'recovered')

    def test_empty_or_missing_job_speech_map_fails_closed(self):

        for routing in (dict(strict_speech=[]), dict(speech=[], strict_speech=[]),
                        dict(strict_speech=[dict(start=None, end=4.)]), dict(speech=speech((5., 4.)))):
            rows = list(self.primary)
            self.assertEqual(run(rows, self.sung, routing=routing)[0]['reason'], 'no_speech_support')
            self.assertEqual(rows, self.primary)
        for routing in ({}, dict(units=[], method='direct')):
            rows = list(self.primary)
            check = run(rows, self.sung, routing=routing)[0]
            self.assertEqual((check['status'],check['reason']), ('rejected','no_speech_support'))
        # Supported words are reported as such.
        rows = list(self.primary)
        check = run(rows, self.sung, routing=dict(strict_speech=speech((3.9, 4.8))))[0]
        self.assertEqual((check['status'], check['speech_support']), ('recovered', 'timed'))

    def test_shifted_duplicate_is_refused_even_without_speech_map(self):
        primary = read('whisper-spanish', [('Buenos', .2), ('días.', .5)])
        for kw in ({},):
            rows = list(primary)
            check = run(rows, read('ctc-spanish-mx', [('Buenos', .9), ('días.', 1.2)]), **kw)[0]
            self.assertEqual((rows, check['reason']), (primary, 'shifted_duplicate'))

    def test_routing_is_keyword_only(self):
        parameter = inspect.signature(complete_uncovered).parameters['routing']
        self.assertIs(parameter.kind, parameter.KEYWORD_ONLY)
        self.assertIsNone(parameter.default)


class Preservation(unittest.TestCase):
    def test_words_speaker_and_times_are_unchanged(self):
        primary = read('whisper-spanish', [('Hola.', .2)])
        alt = read('ctc-spanish-mx', [('Corazón', 4.0), ('mío.', 4.4)])
        alt[0].update(speaker='SPEAKER_01', source_alignment='ctc:ctc-spanish-mx@fixture')
        before = copy.deepcopy(alt)
        rows = list(primary)
        run(rows, alt, routing=dict(speech=speech((3.9, 4.8)), strict_speech=speech((3.9, 4.8))))
        self.assertIs(rows[1], alt[0])
        self.assertEqual(alt, before)
        self.assertEqual(rows[1]['speaker'], 'SPEAKER_01')
        self.assertEqual((rows[1]['start'], rows[1]['end']), (4.0, 4.65))
        self.assertEqual(rows[1]['asr_words'], before[0]['asr_words'])

    def test_legacy_empty_partial_full_and_repeated_calls(self):
        # The earlier direct contract (no routing): a free cue is filled once, never twice.
        words = [('Buenos', .2), ('días.', .5), ('No', 3.0), ('vayas.', 3.3)]
        alternatives = read('ctc-spanish-mx', words, end=6.)
        for routing in (None, dict(speech=speech((0., 6.)), strict_speech=speech((0., 6.)))):
            for size in range(3):
                with self.subTest(size=size, routing=routing is not None):
                    rows = read('whisper-spanish', words, end=6.)[:size]
                    rec = record(rows)
                    for _ in range(2):
                        kw = {} if routing is None else dict(routing=routing)
                        complete_uncovered([rec], rows, alternatives, {}, **kw)
                    self.assertEqual([r['source'] for r in rows], ['Buenos días.', 'No vayas.'])
                    self.assertEqual(sum(r['source_reader'] == 'ctc-spanish-mx' for r in rows), 2 - size)


class InventoryCall(unittest.TestCase):
    def test_inventory_passes_routing(self):
        source = (Path(__file__).resolve().parents[1] / 'ai' / 'speech_inventory.py').read_text()
        calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
                 and getattr(node.func, 'id', None) == 'complete_uncovered']
        self.assertEqual(len(calls), 1)
        self.assertEqual([(k.arg, getattr(k.value, 'id', None)) for k in calls[0].keywords], [('routing', 'routing'), ('confirm','confirm')])


if __name__ == '__main__':
    unittest.main()
