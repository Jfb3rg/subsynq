import copy
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import region_routing as routing
import language_regions as lr
import residual_speech as recovery
from language_inventory import METHOD as INVENTORY
from speech_intervals import quantized

RATE = 16000
S = 1 / RATE


def inventory(observations, total=20.):
    return {'status': 'complete', 'method': INVENTORY, 'generator_exhausted': True, 'transcribe_calls': 1,
            'input_scope': 'entire_selected_audio_track', 'duration_seconds': total, 'audio_sha256': 'a' * 64,
            'language_observations': observations}


def native(language, a, b, probability=.95, **extra):
    return dict(language=language, start=a, end=b, language_probability=probability, **extra)


def span(a, b):
    return dict(start=a, end=b)


class SampleBounds(unittest.TestCase):

    def test_rounding_rule(self):
        self.assertEqual(quantized(5.4, 5.4 + S), (5.4, 86401 / RATE))
        self.assertIsNone(quantized(5.4, 5.4 + .4 * S))
        self.assertEqual(quantized(1., 2. + .000009, 2.), (1., 2.))
        for bad in ((2., 1.), (5.4, 5.4 - 1e-12), (-.1, 1.), (float('nan'), 1.), (True, 2.), (0., 3.)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                quantized(*bad, 2.)

    def test_an_interval_that_is_empty_on_the_sample_grid_is_counted_and_never_becomes_a_unit(self):
        stats = {}
        sliver = [span(5.4, 5.4 + 1e-9), span(0., 5.4)]
        found = lr.units(inventory([native('en', 0., 5.4), native('fr', 5.4 + 1e-10, 9.)]), sliver, [span(12., 12. + 1e-7)], stats=stats)
        self.assertEqual(stats['empty_after_rounding'], {'speech': 1, 'strict_speech': 1})
        self.assertTrue(found)
        for unit in found:
            self.assertLess(round(unit['start'] * RATE), round(unit['end'] * RATE))
            self.assertEqual(unit['start'], round(unit['start'] * RATE) / RATE)

    def test_a_truly_reversed_bound_is_an_error(self):
        with self.assertRaises(ValueError):
            lr.units(inventory([]), [span(5.4, 5.3)], [])

    def test_one_sample_is_kept_and_no_sample_is_owned_twice(self):
        marks = [native('en', 0., 5.4), native('fr', 5.4, 5.4 + S), native('en', 5.4 + S, 5.4000001 + 14 / 3)]
        found = lr.units(inventory(marks), [], [])
        samples = [range(round(u['start'] * RATE), round(u['end'] * RATE)) for u in found]
        self.assertEqual(sum(map(len, samples)), round((5.4000001 + 14 / 3) * RATE))
        self.assertTrue(all(a.stop == b.start for a, b in zip(samples, samples[1:])))
        self.assertIn(1, map(len, samples))

    def test_gaps_between_decimal_neighbours(self):
        decided = [span(0., 5.4), span(5.4 + 1e-10, 9.)]
        self.assertEqual(lr.uncovered_intervals(decided, 9., minimum=0.), [])
        self.assertEqual(lr.uncovered_intervals(decided, 9.5), [(9., 9.5)])

    def test_real_route_never_asks_a_model_about_an_empty_clip(self):
        total, asked = 12., []
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / 'whole.wav'
            with wave.open(str(audio), 'wb') as f:
                f.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
                f.writeframes(bytes(round(total * RATE) * 2))
            worker, models = Mock(STANDARD_PIPELINE=False, LANGUAGE_UNIT_CACHE_DIR=None), Mock()
            worker.JobCancelled = KeyboardInterrupt
            speech = [span(4., 5.4000000001), span(6., 7.)]
            worker.routing_speech_spans.side_effect = lambda *a, **k: [dict(s) for s in speech]

            def label(paths):
                for path in paths:
                    with wave.open(str(path)) as f:
                        asked.append(f.getnframes())
                return [{'language': 'en', 'probability': .95} for _ in paths]
            worker.whisper_language_batch.side_effect = lambda models, device, paths, job_id=None: label(paths)
            models.qwen.side_effect = lambda method, paths, device: label(paths)
            primary = [dict(owner_start=0., owner_end=5.4, language='en', reader={'id': 'x'})]
            job = {'id': 1, 'language_routing': {'units': [dict(span(0., 5.4), status='candidate', language='en')]}}
            with patch.object(routing, 'selected_pcm', return_value=(audio, total, 'a' * 64)), \
                    patch.object(routing, 'guard'), patch.object(routing, 'cache_conditions', return_value={}), \
                    patch.object(routing, 'specialist_regions', side_effect=lambda w, d, u, t, **k: [i for i in u if i.get('language')]):
                routing.route(worker, job, None, models, 'cpu', inventory([], total), folder, primary=primary)
            self.assertTrue(asked)
            self.assertTrue(all(asked))
            self.assertGreaterEqual(job['language_routing']['empty_intervals'].get('outside_primary', 0), 1)


class InsideRoute(unittest.TestCase):

    def route(self, heard=('en', .95), failure=None, strict=((1., 2.), (4.5, 5.5), (7., 8.)), device='cpu'):
        total, asked = 12., []
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / 'whole.wav'
            with wave.open(str(audio), 'wb') as f:
                f.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
                f.writeframes(bytes(round(total * RATE) * 2))
            worker, models = Mock(STANDARD_PIPELINE=False, LANGUAGE_UNIT_CACHE_DIR=None, spec_set=None), Mock()
            worker.JobCancelled = type('JobCancelled', (RuntimeError,), {})
            del worker.cloud_label_identity
            worker.routing_speech_spans.side_effect = lambda *a, **k: [span(*s) for s in strict]

            def label(paths):
                asked.extend(paths)
                if failure:
                    raise worker.JobCancelled() if failure == 'cancel' else failure
                return [{'language': heard[0], 'probability': heard[1]} for _ in paths]
            worker.whisper_language_batch.side_effect = lambda models, device, paths, job_id=None: label(paths)
            models.qwen.side_effect = lambda method, paths, device: label(paths)
            region = dict(start=0., end=12., owner_start=0., owner_end=12., language='fr', reader={'id': 'x'})
            job = {'id': 1, 'language_routing': {'units': [dict(span(0., 4.), status='candidate', language='fr'),
                                                           dict(span(6., 12.), status='candidate', language='fr')]}}
            with patch.object(routing, 'selected_pcm', return_value=(audio, total, 'a' * 64)), \
                    patch.object(routing, 'guard'), patch.object(routing, 'cache_conditions', return_value={}), \
                    patch.object(routing, 'specialist_regions', return_value=[]):
                try:
                    routing.route(worker, job, None, models, device, inventory([], total), folder, primary=[region])
                except worker.JobCancelled:
                    return 'cancelled', asked
        return job['language_routing'], asked

    def test_the_pause_is_asked_about_on_its_own_sound_on_every_device(self):
        for device in ('cpu', 'nvidia-cuda', 'cloud-gpu'):
            state, asked = self.route(device=device)
            unit, = state['inside_check']['units']
            self.assertEqual((unit['start'], unit['end'], unit['status'], unit['language'], unit['forced_language']),
                             (4.5, 5.5, 'candidate', 'en', 'fr'))
            self.assertEqual(len(asked), 2)
            self.assertEqual(state['units'], [])

    def test_silence_costs_nothing(self):
        state, asked = self.route(strict=((1., 2.), (7., 8.)))
        self.assertEqual((asked, 'inside_check' in state), ([], False))

    def test_an_unavailable_model_is_a_visible_reason_and_a_cancellation_stops(self):
        state, _ = self.route(failure=RuntimeError('service'))
        self.assertEqual((state['status'], state['inside_check']['unavailable'], state['inside_check']['units']), ('complete', 'model_error', []))
        self.assertEqual(self.route(failure='cancel')[0], 'cancelled')


class ConflictSupport(unittest.TestCase):

    def conflict(self, *observations, end=12.):
        return lr.language_conflict(dict(start=10., end=end, native_observations=list(observations)), 'en')

    def test_two_adjacent_halves_are_judged_as_their_whole(self):
        self.assertTrue(self.conflict(native('fr', 10.5, 10.62), native('fr', 10.62, 10.74)))
        self.assertFalse(self.conflict(native('fr', 10.5, 10.62)))

    def test_a_double_observation_counts_once(self):
        self.assertFalse(self.conflict(native('fr', 10.5, 10.62), native('fr', 10.5, 10.62), native('fr', 10.51, 10.62)))

    def test_different_languages_speakers_and_separate_utterances_are_not_added(self):
        self.assertFalse(self.conflict(native('fr', 10.5, 10.62), native('de', 10.62, 10.74)))
        self.assertFalse(self.conflict(native('fr', 10.5, 10.62), native('fr', 11.5, 11.62)))
        self.assertFalse(self.conflict(native('fr', 10.5, 10.62, speaker=0), native('fr', 10.62, 10.74, speaker=1)))
        self.assertTrue(self.conflict(native('fr', 10.5, 10.62, speaker=0), native('fr', 10.62, 10.74, speaker=0)))
        self.assertTrue(lr.language_conflict(dict(start=10., end=12., native_observations=[
            native('nn', 10.5, 10.62), native('no', 10.62, 10.74)]), 'en'))

    def test_one_sample_around_the_limit(self):
        for delta, expected in ((-1, False), (0, True), (1, True)):
            self.assertEqual(self.conflict(native('fr', 10.5, 10.6), native('fr', 10.6, 10.68 + delta * S)), expected, delta)
        for delta, expected in ((-1, False), (0, True)):
            self.assertEqual(self.conflict(native('fr', 10., 10.1 + delta * S), end=10.1), expected, delta)


class LocalSupport(unittest.TestCase):
    UNIT = dict(start=5., end=6., context_start=4.5, context_end=6.5, vad_speech=True, strict_vad_speech=True, native_observations=[])

    def third(self, probability=.78, third=None, narrow=None, language='en'):
        unit = lr.decide(copy.deepcopy(self.UNIT), {'language': language}, {'language': language, 'probability': probability})
        self.assertEqual(unit['status'], 'unresolved')
        if narrow:
            unit['previous_evidence'] = {**self.UNIT, 'status': 'unresolved', 'qwen': {'language': narrow[0]},
                                         'whisper': {'language': narrow[1], 'probability': narrow[2]}}
        return lr.decide_third(unit, third)

    def test_a_weak_same_answer_is_an_abstention_and_never_an_independent_confirmation(self):
        for probability, basis in ((.2, 'two_agree_third_abstains'), (.4999, 'two_agree_third_abstains'),
                                   (.5, 'three_independent_language_agreement'), (.8, 'three_independent_language_agreement')):
            result = self.third(third={'language': 'en', 'probability': probability})
            self.assertEqual((result['status'], result['basis']), ('candidate', basis), probability)
            self.assertEqual(result['language_support']['third'], 'weak' if probability < .5 else 'confident')

    def test_a_missing_or_invalid_number_is_no_answer(self):
        for third in ({'language': 'en'}, {'language': 'en', 'probability': None}, {'language': 'en', 'probability': 1.5},
                      {'language': 'en', 'probability': True}, {'language': 'en', 'probability': float('nan')}, None):
            result = self.third(third=third)
            self.assertEqual((result['status'], result['language_support']['third']), ('unresolved', 'missing'), third)

    def test_two_language_strings_are_not_enough_when_whisper_has_no_support(self):
        for probability, status in ((.1, 'unresolved'), (.4999, 'unresolved'), (.5, 'candidate'), (.7999, 'candidate')):
            result = self.third(probability, {'language': 'cy', 'probability': .1})
            self.assertEqual(result['status'], status, probability)
        self.assertEqual(self.third(.1, {'language': 'cy', 'probability': .1})['language_support']['whisper'], 'weak')

    def test_a_confident_neighbour_never_settles_the_language_of_the_clip(self):
        for third in ({'language': 'en', 'probability': .99}, {'language': 'cy', 'probability': .1}):
            disputed = self.third(third=third, narrow=('fr', 'fr', .7))
            self.assertEqual((disputed['status'], disputed['language_support']['local']), ('unresolved', 'disputed'))
            silent = self.third(third=third, narrow=(None, 'cy', .1))
            self.assertEqual((silent['status'], silent['language_support']['local']), ('unresolved', 'missing'))
            heard = self.third(third=third, narrow=('en', 'cy', .1))
            self.assertEqual((heard['status'], heard['language_support']['local']), ('candidate', 'supported'))

    def test_the_wider_check_itself_cannot_overrule_the_clip(self):
        earlier = lr.decide(dict(self.UNIT), {'language': 'en'}, {'language': 'fr', 'probability': .9})
        wide = lr.decide(dict(self.UNIT, context_start=1., context_end=10.), {'language': 'en'}, {'language': 'en', 'probability': .97})
        self.assertEqual(wide['status'], 'candidate')
        settled = lr.settle_context(earlier, wide)
        self.assertEqual((settled['status'], settled['language'], settled['basis']), ('unresolved', None, 'local_language_disputed'))
        self.assertIs(settled['previous_evidence'], earlier)
        weak = lr.decide(dict(self.UNIT), {'language': None}, {'language': 'fr', 'probability': .3})
        self.assertEqual(lr.settle_context(weak, wide)['status'], 'candidate')


def forced_case(row_words, extra=()):
    units = [dict(span(0., 4.), status='candidate', language='fr'), dict(span(6., 10.), status='candidate', language='fr')]
    region = dict(start=0., end=10., owner_start=0., owner_end=10., language='fr', reader={'id': 'whisper-french', 'name': 'fr'})
    def row(source, words):
        return dict(source=source, start=words[0][1], end=words[-1][2], source_language='fr', source_reader='whisper-french',
                    asr_words=[dict(text=t, start=a, end=b) for t, a, b in words])
    rows = [row('Bonjour.', [('Bonjour.', 1., 2.)]), *(row(' '.join(w[0] for w in words), words) for words in row_words),
            row('Merci.', [('Merci.', 7., 8.)])]
    return units, region, rows


class InsideMergedWindow(unittest.TestCase):

    def test_only_speech_without_its_own_label_inside_a_forced_window_is_checked(self):
        units, region, _ = forced_case([])
        strict = [span(1., 2.), span(4.5, 5.5), span(7., 8.)]
        found = lr.inside_units(units, [region], strict, 20.)
        self.assertEqual([(u['start'], u['end'], u['forced_language']) for u in found], [(4.5, 5.5, 'fr')])
        self.assertGreaterEqual(found[0]['context_start'], 4.)
        self.assertLessEqual(found[0]['context_end'], 6.)
        self.assertEqual(lr.inside_units(units, [region], [], 20.), [])
        self.assertEqual(lr.inside_units(units, [region], [span(4.5, 4.7)], 20.), [])
        self.assertEqual(lr.inside_units(units, [dict(region, generalist=True)], strict, 20.), [])
        self.assertEqual(len(lr.inside_units(units, [dict(region, generalist=True, missing_pack='fr')], strict, 20.)), 1)
        self.assertEqual(lr.inside_units(units, [dict(region, alternative_only=True)], strict, 20.), [])

    def test_long_speech_is_asked_in_pieces_without_losing_a_sample(self):
        region = dict(owner_start=0., owner_end=60., language='fr', reader={})
        found = lr.inside_units([], [region], [span(1., 24.7)], 60.)
        self.assertEqual((found[0]['start'], found[-1]['end']), (1., 24.7))
        self.assertTrue(all(a['end'] == b['start'] for a, b in zip(found, found[1:])))
        self.assertTrue(all(u['end'] - u['start'] <= lr.RETRY_WINDOW_SECONDS + S for u in found))

    def run_recover(self, answer, row_words=([('Au', 4.6, 4.9), ('revoir.', 4.9, 5.4)],), available=None, result='inserted'):
        units, _, rows = forced_case(row_words)
        unit = dict(span(4.5, 5.5), forced_language='fr', context_start=4.2, context_end=5.8, **answer)
        state = dict(units=units, strict_speech=[span(1., 2.), span(4.5, 5.5), span(7., 8.)], inside_check={'units': [unit]})
        plan, job = {}, {'id': 3}
        worker = Mock()
        calls = []

        def read(worker, job, media, models, device, audio, rows, plan, folder, region, number):
            calls.append((region['language'], [r['source'] for r in rows]))
            if result == 'inserted':
                rows.append(dict(source='Get out.', start=4.6, end=5.4, source_language='en', source_reader='parakeet-en-v2', asr_words=[
                    dict(text='Get', start=4.6, end=4.9), dict(text='out.', start=4.9, end=5.4)]))
                rows.sort(key=lambda r: r['start'])
            return result
        with patch.object(recovery, 'unavailable', return_value=available), patch.object(recovery, 'read', side_effect=read), \
                patch.object(recovery, 'memory_ready', return_value=True):
            report = recovery.recover(worker, job, None, Mock(), 'cpu', None, state, rows, plan, '/nonexistent', 120.)
        return report, rows, plan, calls

    ENGLISH = dict(status='candidate', language='en', whisper={'language': 'en', 'probability': .95}, qwen={'language': 'en'})

    def test_a_verified_specialist_reading_replaces_only_the_forced_words(self):
        report, rows, plan, calls = self.run_recover(self.ENGLISH)
        self.assertEqual([r['source'] for r in rows], ['Bonjour.', 'Get out.', 'Merci.'])
        self.assertEqual(calls, [('en', ['Bonjour.', 'Merci.'])])
        self.assertEqual([r['source'] for r in plan['forced_language']['replaced']], ['Au revoir.'])
        self.assertEqual(report['statuses'], {'inserted': 1})

    def test_without_a_specialist_the_words_stay_and_the_conflict_is_visible(self):
        for available, result in (('reader_unavailable', None), (None, 'disagreement')):
            report, rows, plan, calls = self.run_recover(self.ENGLISH, available=available, result=result)
            self.assertEqual([r['source'] for r in rows], ['Bonjour.', 'Au revoir.', 'Merci.'])
            self.assertTrue(rows[1]['source_unclear'])
            self.assertEqual(rows[1]['local_language_conflict']['language'], 'en')
            self.assertFalse(rows[0].get('source_unclear') or rows[2].get('source_unclear'))
            self.assertEqual(plan['forced_language']['conflict'], 1)
            self.assertEqual(report['statuses'], {available or result: 1})

    def test_forced_words_never_confirm_their_own_language(self):
        weak = dict(status='unconfirmed_gap', language=None, whisper={'language': 'fr', 'probability': .4}, qwen={'language': 'fr'})
        _, rows, plan, calls = self.run_recover(weak)
        self.assertEqual((calls, plan['forced_language']['unconfirmed'], plan['forced_language']['confirmed']), ([], 1, 0))
        self.assertFalse(rows[1].get('source_unclear'))
        same = dict(self.ENGLISH, language='fr')
        _, rows, plan, calls = self.run_recover(same)
        self.assertEqual((calls, plan['forced_language']['confirmed']), ([], 1))

    def test_a_row_that_also_holds_words_outside_the_stretch_is_never_replaced(self):
        report, rows, plan, calls = self.run_recover(self.ENGLISH, row_words=([('Oui,', 3., 3.5), ('au', 4.6, 4.9), ('revoir.', 4.9, 5.4)],))
        self.assertEqual((calls, rows[1]['source'], rows[1]['source_unclear']), ([], 'Oui, au revoir.', True))
        self.assertEqual(report['statuses'], {'mixed_row': 1})


if __name__ == '__main__':
    unittest.main()
