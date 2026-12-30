import hashlib
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import standard_edges as edges
import generalist_reader as generalist
import reader_timing as timing
import unread_speech as unread
import residual_speech as recovery
from language_readers import timed_rows
from language_regions import unread_speech_regions
from speech_intervals import distribute


def w(text, a, b):
    return dict(text=text, start=a, end=b)


def reading(*items, **extra):
    return dict(text=' '.join(i[0] for i in items), items=[w(*i) for i in items], **extra)


def pcm(path, seconds):
    with wave.open(str(path), 'wb') as f:
        f.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        f.writeframes(bytes(round(seconds * 16000) * 2))


class UntimedWords(unittest.TestCase):
    REGION = dict(start=100., end=110., language='sv', reader={'id': 'kb-swedish'})
    GOOD = [('Vi', 1., 1.2), ('ses', 1.2, 1.5), ('i', 1.5, 1.6), ('morgon.', 1.6, 2.)]

    def rows(self, native, language='sv', align=None, routing=None, clip=None):
        worker, models, job = Mock(), Mock(), {'id': 1, 'language_routing': routing or {}}
        worker.JobCancelled = KeyboardInterrupt
        models.qwen.side_effect = align or AssertionError('no aligner for this language')
        region = dict(self.REGION, language=language)
        try:
            result = timing.align_result(worker, job, models, 'cpu', region, clip or Path('/nonexistent.wav'), native)
            return timed_rows(result, region), job, result, models
        except ValueError as error:
            result = timing.isolate_untimed(job, region, native, getattr(error, 'partial', None))
            if result is None:
                raise
            return timed_rows(result, region), job, result, models

    def test_start_middle_and_end_never_stop_the_neighbours(self):
        lost = lambda at: [('ja', at, at), ('nej', at, at)]
        cases = {'start': lost(.9) + self.GOOD, 'middle': self.GOOD + lost(3.) + [('Hej', 4., 4.4), ('då.', 4.4, 4.8)], 'end': self.GOOD + lost(3.)}
        for name, items in cases.items():
            with self.subTest(name):
                self.assertRaises(ValueError, timed_rows, reading(*items), self.REGION)
                rows, job, result, _ = self.rows(reading(*items))
                self.assertIn('Vi ses i morgon.', [r['source'] for r in rows])
                times = {x['text']: (round(x['start'] - 100, 3), round(x['end'] - 100, 3)) for r in rows for x in r['asr_words']}
                for text, a, b in items:
                    if b > a:
                        self.assertEqual(times[text], (a, b))
                    else:
                        self.assertNotIn(text, times)
                self.assertEqual([x['text'] for x in job['language_reader_plan']['untimed_words']], ['ja', 'nej'])
                self.assertEqual(result['text'], reading(*items)['text'])

    def test_the_cue_next_to_a_lost_word_is_marked_because_a_negation_may_be_missing(self):
        items = [('Jag', 1., 1.2), ('vill', 1.2, 1.4), ('inte', 1.4, 1.4), ('alls', 1.4, 1.4), ('åka', 1.4, 1.8), ('hem.', 1.8, 2.2)]
        rows, *_ = self.rows(reading(*items))
        self.assertEqual([r['source'] for r in rows], ['Jag vill', 'åka hem.'])
        self.assertTrue(all(r['source_unclear'] and r['untimed_neighbour'] for r in rows))

    def test_a_reading_that_is_mostly_untimed_is_still_a_failed_timing(self):
        native = reading(('Ja', 1., 1.), ('nej', 1., 1.), ('jo', 1., 1.4))
        self.assertRaises(ValueError, self.rows, native)

    def test_the_unread_pass_keeps_the_measured_words_and_marks_the_row(self):
        worker = Mock(SourceQualityError=ValueError)
        worker.read_language_region.side_effect = lambda job, media, models, device, region, clip, **k: reading(
            *((t, a - region['start'], b - region['start']) for t, a, b in self.GOOD + [('ja', 3., 3.), ('nej', 3., 3.)]))
        rows, plan, job = [], {'readings': []}, {'id': 1}
        units = [dict(start=1., end=6., language='sv', status='candidate', strict_vad_speech=True)]
        unread.read_unread_speech(worker, job, None, Mock(), 'cpu', None, units, rows, plan, '/tmp', 20.)
        self.assertEqual([(r['source'], r['source_unclear']) for r in rows], [('Vi ses i morgon.', True)])
        self.assertEqual([x['text'] for x in job['language_reader_plan']['untimed_words']], ['ja', 'nej'])

    def test_a_local_measurement_with_speech_support_keeps_every_word(self):
        items = [('We', 1., 1.2), ('can', 1.2, 1.2), ('not', 1.2, 1.2), ('go.', 1.9, 2.3)]
        texts = []

        def align(method, clip, text, device, language):
            texts.append(text)
            if len(texts) == 1:
                return {'items': [w('We', 1., 1.2), w('can', 1.2, 1.2), w('not', 1.2, 1.2), w('go', 1.9, 2.3)]}
            return {'items': [w('We', 0., .2), w('can', .25, .4), w('not', .45, .8), w('go', .9, 1.3)]}
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / 'clip.wav'
            pcm(clip, 10.)

            for spans, kept, calls in (([dict(start=100.9, end=102.4)], True, 2), ([dict(start=101.6, end=102.4)], False, 2),
                                       ([dict(start=105., end=106.)], False, 1)):
                texts.clear()
                rows, job, result, _ = self.rows(reading(*items), 'en', align, dict(strict_speech=spans, speech=[]), clip)
                self.assertEqual(texts, ['We can not go.'] * calls)
                self.assertEqual([r['source'] for r in rows], ['We can not go.'] if kept else ['We', 'go.'])
                self.assertEqual(bool(job['language_reader_plan'].get('untimed_words')), not kept)
                if kept:
                    self.assertEqual([(round(x['start'], 3), round(x['end'], 3)) for x in rows[0]['asr_words']],
                                     [(101., 101.2), (101.25, 101.4), (101.45, 101.8), (101.9, 102.3)])

    def test_the_local_measurements_are_bounded_per_job(self):
        self.assertLessEqual(timing.MAX_UNTIMED_WINDOWS, 4)


def row(source, *words, reader='kb-swedish', language='sv'):
    from language_readers import refresh_text_offsets
    return refresh_text_offsets(dict(source=source, start=words[0][1], end=words[-1][2], source_language=language, source_reader=reader,
                                     asr_words=[w(*x) for x in words]))


class GapAnchors(unittest.TestCase):
    KEPT = row('Kom hit', ('Kom', 1., 1.2), ('hit', 1.2, 1.5))

    def anchored(self, *words, source=None):
        return unread.anchored_rows([row(source or ' '.join(x[0] for x in words), *words)], [self.KEPT])

    def test_only_words_with_their_own_place_in_the_gap_are_added(self):
        rows, reasons = self.anchored(('hit', 1.21, 1.5), ('nu', 1.6, 1.9), ('genast.', 1.9, 2.4))
        self.assertEqual(([r['source'] for r in rows], reasons), (['nu genast.'], []))
        self.assertEqual((rows[0]['start'], rows[0]['end']), (1.6, 2.4))
        self.assertEqual(rows[0]['asr_source_sha256'], hashlib.sha256(b'nu genast.').hexdigest())

    def test_a_shifted_copy_of_the_neighbour_word_is_no_new_word(self):
        rows, _ = self.anchored(('Kom', 1.1, 1.35), ('hit', 1.501, 1.6), ('nu.', 1.7, 2.))
        self.assertEqual([r['source'] for r in rows], ['nu.'])

    def test_a_reading_that_contradicts_the_confirmed_row_adds_nothing(self):
        rows, reasons = self.anchored(('dit', 1.21, 1.5), ('nu.', 1.6, 1.9))
        self.assertEqual((rows, reasons), ([], ['neighbour_disagrees']))

    def test_words_inside_the_neighbour_or_without_length_are_not_anchored(self):
        rows, reasons = self.anchored(('hit', 1.21, 1.5), ('nu.', 1.6, 1.6))
        self.assertEqual((rows, reasons), ([], ['no_own_anchor']))

    def test_real_pass_adds_the_new_words_once_and_keeps_an_open_gap_with_its_reason(self):
        for first, expected, reason in (('hit', ['Kom hit', 'nu genast.'], None), ('dit', ['Kom hit'], 'neighbour_disagrees')):
            worker = Mock(SourceQualityError=ValueError)
            worker.read_language_region.side_effect = lambda job, media, models, device, region, clip, **k: reading(
                *((t, a - region['start'], b - region['start']) for t, a, b in (
                    (first, 1.21, 1.5), ('nu', 1.6, 1.9), ('genast.', 1.9, 2.4))))
            rows, plan = [dict(self.KEPT)], {'readings': []}
            units = [dict(start=1.21, end=6., language='sv', status='candidate', strict_vad_speech=True)]
            summary = unread.read_unread_speech(worker, {'id': 1}, None, Mock(), 'cpu', None, units, rows, plan, '/tmp', 20.)
            self.assertEqual([r['source'] for r in rows], expected)
            self.assertEqual([g.get('reason') for g in summary['specialist_unread']], [reason] if reason else [])


class Witnesses(unittest.TestCase):
    WORDS = [w('Nej', 11., 11.3), w('tack', 11.3, 11.6)]

    def check(self, *answers, owner=(10.9, 11.7)):
        worker = Mock()
        worker.review_paused.return_value = False
        region = dict(reader={'id': 'parakeet-en-v2'}, start=9., end=13., owner_start=owner[0], owner_end=owner[1], language='sv')
        rows = [dict(source='Nej tack', asr_words=self.WORDS, source_language='sv', source_reader='parakeet-en-v2')]
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / 'clip.wav'
            clip.write_bytes(b'proof')
            digest = hashlib.sha256(b'proof').hexdigest()

            def result(name, at):
                items = [w(t, start - 9., end - 9.) for x in at for t, start, end in (('Nej', x, x + .3), ('tack', x + .3, x + .6))]
                return dict(text=' '.join(i['text'] for i in items), items=items, name=name, language='sv', clip_sha256=digest,
                            validation=dict(status='valid', audio_sha256=digest))
            with patch.object(unread, 'boundary_words'), patch('specialist_reread._blocked', return_value=None), \
                    patch('specialist_reread.second_reading', return_value=result('whisper-large-v2', answers[0])), \
                    patch('specialist_reread.qwen_reading', return_value=result('qwen3-asr', answers[1]) if len(answers) > 1 else None):
                return unread.confirm_gap(worker, {'id': 1}, 'cpu', clip, region, rows)

    def test_the_same_text_outside_the_gap_never_confirms(self):
        self.assertEqual(self.check([9.5]), 'witness_outside_gap')
        self.assertEqual(self.check([9.5, 12.3]), 'witness_outside_gap')

    def test_the_occurrence_in_the_gap_is_found_among_several(self):
        self.assertIsNone(self.check([9.5, 11.]))
        self.assertIsNone(self.check([11., 12.3]))
        self.assertIsNone(self.check([9.5, 11.02, 12.3], [11.01]))

    def test_one_source_outside_blocks_the_other(self):
        self.assertEqual(self.check([11.], [9.5]), 'witness_outside_gap')

    def test_a_witness_over_the_edge_is_a_badly_placed_window_and_not_a_contradiction(self):
        self.assertEqual(self.check([10.85]), 'witness_window_edge')

    def test_residual_pass_retries_only_the_badly_placed_window_and_reports_both(self):
        for first, statuses, calls in (('witness_window_edge', {'inserted': 1}, 2), ('witness_outside_gap', {'witness_outside_gap': 1}, 1)):
            routing = dict(units=[dict(start=1., end=7., language='en', status='candidate')], strict_speech=[dict(start=1., end=1.5)])
            rows = [dict(row('Later.', ('Later.', 3.15, 6.9), language='en', reader='parakeet-en-v2'))]
            answers = iter([first, 'inserted'])
            with patch.object(recovery, 'unavailable', return_value=None), patch.object(recovery, 'read', side_effect=lambda *a: next(answers)) as read:
                report = recovery.recover(Mock(), {'id': 1}, None, Mock(), 'cpu', None, routing, rows, {}, '/tmp', 120.)
            self.assertEqual((report['statuses'], read.call_count), (statuses, calls))
            self.assertEqual(report['counters']['unverified'], int(first == 'witness_outside_gap'))


class TrackBudget(unittest.TestCase):

    def test_a_dense_opening_cannot_take_every_place(self):
        items = [dict(start=i * 2., end=i * 2. + 1.) for i in range(60)] + [dict(start=1500., end=1501.), dict(start=2800., end=2801.)]
        stats = {}
        chosen = distribute(items, 6, stats, total=3000.)
        self.assertTrue({1500., 2800.} <= {c['start'] for c in chosen})
        self.assertEqual(len(chosen), 6)
        self.assertEqual([p['selected'] for p in stats['parts']], [4, 1, 1])
        self.assertEqual([(p['remaining'], p['remaining_seconds']) for p in stats['parts']], [(56, 56.), (0, 0.), (0, 0.)])
        self.assertEqual(len(stats['skipped']) + len(chosen), len(items))

    def test_unread_regions_use_the_track_and_every_candidate_has_an_outcome(self):
        units = [dict(start=i * 2., end=i * 2. + 1., language='fr', status='candidate') for i in range(200)]
        units += [dict(start=6000., end=6001., language='fr', status='candidate')]
        stats = {}
        found = unread_speech_regions(units, [], 7000., stats=stats)
        self.assertEqual(found[-1]['owner_start'], 6000.)
        self.assertEqual(len(found) + len(stats['skipped']), 201)

    def test_shared_windows_are_earmarked_and_returned(self):
        job, total = {}, 600.
        early = sum(edges.reserve_window(job, total, at=float(i)) for i in range(20))
        self.assertEqual((edges.budget(total), early), (12, 4))
        self.assertTrue(edges.reserve_window(job, total, at=550.))
        self.assertEqual(sum(edges.reserve_window(job, total) for _ in range(20)), 7)
        self.assertFalse(edges.reserve_window(job, total, at=300.))
        short = {}
        self.assertEqual(sum(edges.reserve_window(short, 50., at=1.) for _ in range(5)), 2)

    def test_residual_pass_returns_places_and_gives_every_candidate_a_status(self):
        units = [dict(start=i * 10., end=i * 10. + 6., language='en', status='candidate') for i in range(12)]
        units.append(dict(start=590., end=596., language='en', status='candidate'))
        rows = [row('Later.', ('Later.', u['start'] + 2.15, u['start'] + 5.9), language='en', reader='parakeet-en-v2') for u in units]
        routing = dict(units=units, strict_speech=[dict(start=u['start'], end=u['start'] + .5 + .01 * i) for i, u in enumerate(units)])

        def refuse(worker, device, region, models=None):
            return 'reader_unavailable' if 60 <= region['owner_start'] < 500 else None
        plan, job = {}, {'id': 1}
        with patch.object(recovery, 'unavailable', side_effect=refuse), patch.object(recovery, 'read', return_value='empty') as read:
            report = recovery.recover(Mock(), job, None, Mock(), 'cpu', None, routing, rows, plan, '/tmp', 600.)
        self.assertEqual(report['limit'], 6)
        self.assertEqual(read.call_count, 6)
        self.assertIn(590., [c.args[9]['owner_start'] for c in read.call_args_list])
        self.assertEqual(sum(report['statuses'].values()), 13)
        self.assertNotIn('pending', report['statuses'])
        self.assertEqual([p['possible'] for p in report['parts']], [12, 0, 1])
        self.assertEqual(sum(p['remaining'] for p in report['parts']), 13 - 6)
        skipped = plan['budgets']['residual']['skipped']
        self.assertEqual(len(skipped), report['statuses'].get('budget_exhausted', 0))


class SingleCharacters(unittest.TestCase):

    def read(self, *words, language='ja', speech=((4., 6.),), no_speech=.05, logprob=-.2, allowed=None, routing=True):
        worker, models = Mock(), Mock()
        worker.native_whisper.DEVICE_ID = 'nvidia-cuda'
        segment = NS(language=language, language_probability=.95, start=8., end=9., text=''.join(x[0] for x in words), no_speech_prob=no_speech,
                     avg_logprob=logprob, words=[NS(word=t, start=a, end=b, probability=p) for t, a, b, p in words])
        models.create_whisper.return_value.transcribe.return_value = ([segment], None)
        region = dict(start=4., end=6., language=language, reader={'name': 'large-v3'}, allowed_languages=allowed or [language])
        job = {'id': 1}
        if routing:
            job['language_routing'] = dict(strict_speech=[dict(start=a, end=b) for a, b in speech], speech=[])
        from contextlib import nullcontext
        with patch.object(generalist, 'cut_window', return_value=0.), patch.object(generalist, 'capture_segment_languages', return_value=nullcontext()):
            return generalist.read(worker, job, None, models, 'cpu', region, Path('/tmp/none.wav'))

    def test_a_valid_single_character_is_kept(self):
        for text, language in ((' え', 'ja'), (' 是', 'zh'), (' 네', 'ko'), (' Å', 'sv'), (' I', 'en'), (' y', 'es'), (' 5', 'de'), (' Я', 'ru')):
            with self.subTest(text):
                result = self.read((text, 4.8, 5.2, .9), language=language)
                self.assertEqual((result['text'], len(result['items'])), (text.strip(), 1))
                self.assertEqual(result['single_character']['decision'], 'kept')

    def test_noise_marks_fragments_and_guesses_are_not_inserted(self):
        cases = {
            'punctuation': dict(words=[(' ?', 4.8, 5.2, .9)]),
            'not_a_word_in_the_script': dict(words=[(' x', 4.8, 5.2, .9)], language='sv'),
            'no_speech_support': dict(words=[(' え', 4.8, 5.2, .9)], speech=((8., 9.),)),
            'speech_support_unknown': dict(words=[(' え', 4.8, 5.2, .9)], routing=False),
            'uncertain_word': dict(words=[(' え', 4.8, 5.2, .3)]),
            'estimate_missing': dict(words=[(' え', 4.8, 5.2, .9)], no_speech=None),
            'no_measured_length': dict(words=[(' え', 4.8, 4.8, .9)]),
            'word_fragment': dict(words=[(' I', 5.6, 5.95, .9), ("'ll", 5.95, 6.4, .9)], language='en'),
        }
        for reason, case in cases.items():
            with self.subTest(reason):
                result = self.read(*case.pop('words'), **case)
                self.assertEqual((result['text'], result['items']), ('', []))
                if reason != 'punctuation':
                    self.assertEqual(result['single_character'], {**result['single_character'], 'decision': 'rejected', 'reason': reason})

    def test_two_letters_keep_the_earlier_rule(self):
        self.assertEqual(self.read((' Ja', 4.8, 5.2, .1), language='sv', routing=False)['text'], 'Ja')


if __name__ == '__main__':
    unittest.main()
