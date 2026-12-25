import hashlib
import json
import sys
import tempfile
import unittest
import wave
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import region_routing
import language_evidence as le
import language_regions
import worker


def reading(specialist='', qwen='', v2='', **extra):
    return {'specialist': specialist, 'qwen': qwen, 'v2': v2, **extra}


def unit(**extra):
    return {'start': 1., 'end': 3., 'status': 'unresolved', 'strict_vad_speech': True, 'confirmed_source_words': False,
            'qwen': {'language': 'fr'}, 'whisper': {'language': 'fr', 'probability': .36},
            'third': {'language': 'nn', 'probability': .58}, 'native_observations': [], **extra}


class CandidateTests(TestCase):
    def test_local_switch_requires_independent_words_and_specialist_times(self):
        from reader_language_evidence import confirm_local_language
        sample = unit(start=3.14, end=4.74, context_start=0., context_end=7.,
                      qwen={'language': 'en'},
                      native_observations=[{'language': 'no', 'language_probability': .97}],
                      previous_evidence={'qwen': {'language': 'en'},
                                         'whisper': {'language': 'en', 'probability': .778}},
                      word_evidence={'witness': {'qwen': 'Let the children.', 'v2': 'Let the children.',
                                                 'v2_language': 'en', 'v2_language_probability': .699,
                                                 'v2_no_speech_prob': .08}})
        w, models = Mock(), Mock()
        w.QWEN_LANGUAGE_HINTS = {'en': 'English'}
        w.QWEN_TO_WHISPER = {'english': 'en'}
        w.JobCancelled = worker.JobCancelled
        w.SourceQualityError = worker.SourceQualityError
        w.read_language_region.return_value = {'text': 'Let the children go.', 'items': [
            {'text': word, 'start': start, 'end': end}
            for word, start, end in [('Let', .48, .72), ('the', .72, .8),
                                     ('children', .8, 1.12), ('go.', 1.12, 1.6)]]}
        models.qwen.return_value = {'language': 'English', 'text': 'Let the children go.'}
        args = (w, {'id': 1}, Path('media'), models, 'cpu', Path('pcm'), sample, Path('.'), 0)
        accepted = confirm_local_language(*args)
        self.assertEqual((accepted['status'], accepted['language']), ('candidate', 'en'))
        self.assertEqual(accepted['specialist_context'], (2.94, 4.94))
        models.qwen.return_value['text'] = 'Let the children know.'
        self.assertEqual(confirm_local_language(*args), sample)
        models.qwen.return_value['text'] = 'Let the children go.'
        w.read_language_region.return_value['items'][-1]['end'] = 1.96
        self.assertEqual(confirm_local_language(*args), sample)

    def test_short_english_word_survives_only_if_specialist_confirms_inside_owned_audio(self):
        from reader_language_evidence import confirm_short_context
        sample = unit(start=1., end=1.78, context_start=0., context_end=3.,
                      native_observations=[{'start': 1., 'end': 1.78, 'language': 'en',
                                            'language_probability': .808}],
                      word_evidence={'readings': {'en': reading('Food.', 'Food.', "Who'd that be?")}})
        w = Mock()
        w.SourceQualityError = worker.SourceQualityError
        args = (w, {'id': 1}, Path('media'), Mock(), 'cloud-vast', Path('pcm'), sample, Path('.'), 0)
        w.read_language_region.return_value = {'text': 'Food there.', 'items': [
            {'text': 'Food', 'start': .64, 'end': .88}, {'text': 'there.', 'start': 1.04, 'end': 1.2}]}
        accepted = confirm_short_context(*args)
        self.assertEqual((accepted['status'], accepted['language']), ('candidate', 'en'))
        self.assertEqual(accepted['short_context_reading'][0]['source'], 'Food')
        self.assertEqual(accepted['specialist_context'], (.7, 2.08))
        w.read_language_region.return_value = {'text': 'Foot.', 'items': [
            {'text': 'Foot.', 'start': .64, 'end': .88}]}
        self.assertEqual(confirm_short_context(*args)['status'], 'unresolved')

    def test_conflicting_candidates_are_excluded_for_every_language(self):
        item = unit(qwen={'language': 'fr'}, whisper={'language': 'en', 'probability': .3}, third={'language': 'de', 'probability': .6},
                    native_observations=[{'language': 'es', 'language_probability': .9}])
        self.assertEqual(le.candidate_languages(item, {'fr', 'en', 'de', 'es'}), ['es'])
        self.assertEqual(le.candidate_languages(item, {'en', 'es'}), ['es'])
        self.assertEqual(le.candidate_languages(unit(third={'language': 'nn', 'probability': .58}), {'fr'}), ['fr'])

    def test_detector_negative_english_guess_does_not_dispatch_parakeet(self):
        sample = unit(vad_speech=False, strict_vad_speech=False,
                      qwen={'language': 'en'}, whisper={'language': 'en', 'probability': .61})
        checked = language_regions.decide_third(sample, {'language': 'jw', 'probability': .25})
        self.assertEqual(checked['status'], 'unresolved')
        self.assertEqual(le.candidate_languages(checked, {'fr', 'en'}), [])
        stale = {'en': reading('Another day', 'Another day', 'Another day')}
        rejected = le.decide_evidence(checked, stale, {'qwen': 'Another day', 'v2': 'Encore un jour',
                    'v2_language': 'fr', 'v2_no_speech_prob': .2})
        self.assertEqual(rejected['status'], 'unresolved')  # disagreement about actual words is not silence
        self.assertEqual(le.no_speech_clips([rejected]), [])
        confirmed = le.decide_evidence(checked, {}, {'qwen': 'Are you coming?', 'v2': 'Are you coming?',
                    'v2_language': 'en', 'v2_language_probability': .95, 'v2_no_speech_prob': .15})
        self.assertEqual(language_regions.regions([confirmed], 5)[0]['reader']['kind'], 'parakeet')

    def test_specialist_regions_do_not_bridge_or_pad_into_unverified_dialogue(self):
        english = {'status': 'candidate', 'language': 'en'}
        withheld = {'start': 3., 'end': 4., 'status': 'no_identified_speech',
                    'basis': language_regions.UNVERIFIED_DIALOGUE}
        out = language_regions.regions([{**english, 'start': 1., 'end': 2.}, withheld,
                                        {**english, 'start': 5., 'end': 6.}], 8.)
        self.assertEqual([(r['start'], r['end']) for r in out], [(0., 3.), (4., 8.)])

    def test_cached_english_words_cannot_override_confident_french_map(self):
        sample = unit(native_observations=[{'language': 'fr', 'language_probability': .95}])
        cached = {'en': reading('Another day', 'Another day', 'Another day')}
        self.assertEqual(le.decide_evidence(sample, cached)['status'], 'unresolved')

    def test_a_weak_third_answer_or_a_weak_native_reading_names_no_candidate(self):
        item = unit(qwen={'language': None}, whisper={'language': 'fr', 'probability': .3}, third={'language': 'en', 'probability': .3},
                    native_observations=[{'language': 'en', 'language_probability': .5}])
        self.assertEqual(le.candidate_languages(item, {'fr', 'en'}), ['fr'])


class EvidenceTests(TestCase):
    def test_the_specialist_and_both_witnesses_hearing_the_same_words_is_evidence(self):
        self.assertTrue(le.evidenced(reading('Nous partons maintenant.', 'Nous partons maintenant.', 'Nous partons maintenant !')))

    def test_one_missing_or_differing_reader_is_not_evidence(self):
        self.assertFalse(le.evidenced(reading('Nous partons maintenant.', 'Nous partons maintenant.', '')))
        self.assertFalse(le.evidenced(reading('Nous partons maintenant.', '', 'Nous partons maintenant.')))
        self.assertFalse(le.evidenced(reading('', 'Nous partons', 'Nous partons')))
        self.assertFalse(le.evidenced(reading("Paris, ça, c'est un bon coup. Angers sera plus sécurisé.", 'Angie will be safer. Definitely take longer though.',
                                              "Paris, c'est une bonne idée. Angers sera plus sûr.")))

    def test_the_similarity_threshold_is_point_nine_and_tiny_texts_are_not_evidence(self):
        self.assertTrue(le.evidenced(reading('Quoi ?', 'quoi.', 'Quoi ?')))
        self.assertFalse(le.evidenced(reading('Oh', 'Oh', 'Oh')))
        self.assertFalse(le.evidenced(reading('Restez à l abri chez vous', 'Restez à labri chez nous mes amis', 'Restez à l abri chez vous')))

    def test_a_reader_that_failed_is_never_evidence(self):
        self.assertFalse(le.evidenced(reading('Quoi ?', 'Quoi ?', 'Quoi ?', error='RuntimeError: x')))


class DecisionTests(TestCase):
    GOOD = reading('Nous partons ensemble.', 'Nous partons ensemble.', 'Nous partons ensemble.')
    BAD = reading('Paris, ça, c est un bon coup.', 'Angie will be safer.', 'Paris, c est une bonne idée.')

    def test_exactly_one_language_with_evidence_decides_the_clip_over_a_confident_language_guess(self):
        result = le.decide_evidence(unit(), {'fr': self.GOOD, 'en': self.BAD})
        self.assertEqual((result['status'], result['language'], result['basis']), ('candidate', 'fr', 'word_evidence'))
        self.assertFalse(result['confirmed_source_words'])
        self.assertEqual(result['word_evidence']['readings']['fr']['specialist'], 'Nous partons ensemble.')

    def test_two_languages_with_different_words_stay_unresolved_but_the_same_words_decide_for_the_first_candidate(self):
        other = reading('Nous partons ensemble.', 'Nous partons ensemble.', 'Nous partons ensemble.')
        self.assertEqual(le.decide_evidence(unit(), {'fr': self.GOOD, 'en': other})['basis'], 'word_evidence_same_words')
        self.assertEqual(le.decide_evidence(unit(), {'fr': self.GOOD, 'en': other})['language'], 'fr')
        different = reading('We leave together.', 'We leave together.', 'We leave together.')
        result = le.decide_evidence(unit(), {'fr': self.GOOD, 'en': different})
        self.assertEqual(result['status'], 'unresolved')
        self.assertEqual(result['word_evidence']['conflict'], ['fr', 'en'])

    def test_no_evidence_for_a_clip_with_speech_keeps_it_unresolved(self):
        result = le.decide_evidence(unit(), {'fr': self.BAD}, witness={'qwen': '', 'v2': ''})
        self.assertEqual(result['status'], 'unresolved')

    def test_no_speech_needs_the_strict_detector_to_say_so_and_no_two_readers_to_hear_the_same_words(self):
        music = unit(strict_vad_speech=False, qwen={'language': None}, whisper={'language': 'nn', 'probability': .88})
        result = le.decide_evidence(music, {}, witness={'qwen': '', 'v2': 'Sous-titres réalisés para la communauté d Amara.org'})
        self.assertEqual((result['status'], result['basis']), ('no_identified_speech', 'strict_vad_negative_no_word_agreement'))
        words = le.decide_evidence(music, {}, witness={'qwen': 'a lad ma buhez', 'v2': 'A lad ma buhez.'})
        self.assertEqual(words['status'], 'unresolved')
        self.assertEqual(le.decide_evidence(unit(), {}, witness={'qwen': 'quelque chose', 'v2': 'autre chose'})['status'], 'unresolved')

    def test_a_failed_reader_or_a_missing_witness_never_leads_to_no_speech(self):
        music = unit(strict_vad_speech=False)
        self.assertEqual(le.decide_evidence(music, {'fr': reading('x', error='RuntimeError: y')}, witness={'qwen': '', 'v2': ''})['status'], 'unresolved')
        self.assertEqual(le.decide_evidence(music, {}, witness=None)['status'], 'unresolved')
        self.assertEqual(le.decide_evidence(music, {}, witness={'error': 'RuntimeError: z'})['status'], 'unresolved')

    def test_a_clip_with_word_evidence_beats_the_detector_too(self):
        quiet = unit(strict_vad_speech=False)
        self.assertEqual(le.decide_evidence(quiet, {'fr': self.GOOD}, witness={'qwen': '', 'v2': ''})['status'], 'candidate')

    def test_decided_clips_are_returned_untouched(self):
        done = unit(status='candidate', language='en')
        self.assertIs(le.decide_evidence(done, {'fr': self.GOOD}), done)

    def test_the_clips_without_speech_are_listed_with_time_and_what_was_heard(self):
        music = le.decide_evidence(unit(strict_vad_speech=False, start=1711.8, end=1714.6), {}, witness={'qwen': '', 'v2': 'Ciao.', 'v2_no_speech_prob': .81})
        other = {**unit(), 'status': 'no_identified_speech', 'basis': 'empty_qwen_weak_whisper_negative_strict_vad'}
        listed = le.no_speech_clips([music, other, unit()])
        self.assertEqual(len(listed), 1)
        self.assertEqual((listed[0]['start'], listed[0]['end'], listed[0]['heard']), (1711.8, 1714.6, {'qwen': '', 'v2': 'Ciao.'}))
        json.dumps(listed)


class WhisperAloneTests(TestCase):
    def decide(self, **extra):
        item = {'start': 1., 'end': 3., 'strict_vad_speech': True, **extra}
        return language_regions.decide(item, {'language': None}, {'language': 'nn', 'probability': .88})

    def test_whisper_alone_still_decides_a_language_qwen_cannot_name_on_a_clip_with_speech(self):
        result = self.decide()
        self.assertEqual((result['status'], result['basis']), ('candidate', 'whisper_language_not_supported_by_qwen'))

    def test_whisper_alone_no_longer_decides_a_clip_without_strict_speech(self):
        result = self.decide(strict_vad_speech=False)
        self.assertEqual((result['status'], result['language']), ('unresolved', None))
        self.assertEqual(result['basis'], 'whisper_alone_without_strict_speech')

    def test_two_models_agreeing_still_decide_a_clip_without_strict_speech(self):
        result = language_regions.decide({'start': 1., 'end': 3., 'strict_vad_speech': False}, {'language': 'fr'}, {'language': 'fr', 'probability': .9})
        self.assertEqual(result['status'], 'candidate')


def wav(path, seconds):
    with wave.open(str(path), 'wb') as handle:
        handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        handle.writeframes(b'\xe8\x03' * round(seconds * 16000))


from model_checks import RequiredCheckFailed


class RouteTests(TestCase):
    def run_route(self, *, spec=None, qwen=None, v2=None, strict=True, device='cpu', count=1, cache_dir=None, folder=None, calls=None, evidence=True,
                  third=('fr', .9), cpu_server=False, paused=None, whisper_language='en', whisper_probability=.78, whispers=None, raises=None, v2_unhinted='', qwen_unhinted='',
                  spans=None, splits=None, fallback=False, share=None, minimum=None, v2_nsp=None, v2_language=None, qwens=None, mapped_languages=None):
        calls = calls if calls is not None else {'spec': [], 'qwen': [], 'v2': []}
        total = count * 3. + 3
        audio = Path(folder) / 'whole-selected-track.wav'
        if not audio.exists():
            wav(audio, total)
        mapped = {'method': language_regions.__dict__.get('INVENTORY_METHOD') or __import__('language_inventory').METHOD, 'status': 'complete',
                  'generator_exhausted': True, 'transcribe_calls': 1, 'input_scope': 'entire_selected_audio_track', 'duration_seconds': total,
                  'audio_sha256': hashlib.sha256(audio.read_bytes()).hexdigest(), 'languages': ['en'],
                  'language_observations': [{'start': i * 3. + .2, 'end': i * 3. + .9, 'language': mapped_languages[i] if mapped_languages else 'en',
                                             'language_probability': .9} for i in range(count)]}
        loose = spans or [{'start': i * 3. + .2, 'end': i * 3. + .9} for i in range(count)]
        models = Mock()
        models.qwen.side_effect = lambda call, *args: call(*args)
        spec = spec or {}
        qwen = qwen or {}
        v2 = v2 or {}

        def pick(source, key, seconds, default=''):
            return source(key, seconds) if callable(source) else source.get(key, default)

        def seconds_of(path):
            with wave.open(str(path)) as handle:
                return round(handle.getnframes() / 16000, 1)

        def specialist(job, media, models_, device_, region, clip, pcm_source=None):
            calls['spec'].append(region['language'])
            if raises:
                raise raises
            self.assertTrue(Path(clip).exists())
            return {'text': pick(spec, region['language'], round(region['end'] - region['start'], 1))}

        def identify(clip, language=None, **kwargs):
            calls['qwen'].append(language)
            return {'text': pick(qwen, language, seconds_of(clip), qwen_unhinted if language is None else ''), 'language': language}

        class V2:
            def transcribe(self, clip, language=None, **options):
                calls['v2'].append(language)
                text = pick(v2, language, seconds_of(clip), v2_unhinted if language is None else '')
                return (iter([SimpleNamespace(text=text, no_speech_prob=v2_nsp)] if text else []),
                        SimpleNamespace(language=(v2_language if language is None and v2_language else language), language_probability=.9))
        def whisper_answers(models_, actual, paths, **kwargs):
            if whispers:
                chosen = whispers[(0 if 'initial' in Path(paths[0]).name else 1):][:len(paths)]
            else:
                chosen = [(whisper_language, whisper_probability)] * len(paths)
            return [{'language': language, 'probability': probability} for language, probability in chosen]
        job = {'id': -1}
        patches = [
            patch.object(worker, 'require_standard_device'),
            patch.object(worker, 'routing_speech_spans', side_effect=lambda *a, **k: loose if k.get('options') else (loose if strict else [])),
            patch.object(worker, 'qwen_language_batch', side_effect=lambda paths, actual: [{'language': l} for l in ((qwens[(0 if 'initial' in Path(paths[0]).name else 1):][:len(paths)]) if qwens else ['en'] * len(paths))]),
            patch.object(worker, 'whisper_language_batch', side_effect=whisper_answers),
            patch.object(worker, 'lid_language_batch', side_effect=lambda paths, actual: [{'language': third[0], 'probability': third[1], 'second': 'cy', 'second_probability': .3,
                                                                                           'source_sha256': 'x', 'device': 'cpu', 'model': 'voxlingua107-lid'} for _ in paths]),
            patch.object(worker, 'update_job'), patch.object(worker, 'check_cancelled'), patch.object(worker, 'save_asr_trace'),
            patch.object(worker, 'release_cloud_gpu_memory'), patch.object(worker, 'qwen_unload'), patch.object(worker, 'trim_cpu_allocator'),
            patch('language_unit_cache.reader_revisions', return_value={'fixture':'v1'}), \
                patch('language_unit_cache.primary_revision', return_value='synthetic-rev'), patch.object(worker, 'LANGUAGE_UNIT_CACHE_DIR', cache_dir, create=True), patch.object(worker, 'WORD_EVIDENCE_ENABLED', evidence, create=True),
            patch.object(worker, 'SECOND_READER_ENABLED', True, create=True),
            patch.object(worker, 'GENERALIST_FALLBACK_ENABLED', fallback, create=True),
            patch.object(language_regions, 'GENERALIST_MAXIMUM_SHARE', share if share is not None else language_regions.GENERALIST_MAXIMUM_SHARE),
            patch.object(language_regions, 'GENERALIST_MINIMUM_SECONDS', minimum if minimum is not None else language_regions.GENERALIST_MINIMUM_SECONDS),
            patch.object(worker, 'cloud_base_url', return_value='https://test.invalid' if device.startswith('cloud-') else None),
            patch.object(worker, 'is_cloud_cpu', return_value=cpu_server), patch.object(worker, 'read_language_region', side_effect=specialist),
            patch.object(worker, 'qwen_identify', side_effect=identify), patch.object(worker, 'reread_whisper', return_value=V2()),
            patch('reader_language_evidence.split_by_pauses', side_effect=lambda worker_, audio_, a, b: (splits or {}).get(round(b - a, 1), [])),
            patch('specialist_reread._paused', side_effect=lambda model_id: paused if (paused and model_id == 'whisper-large-v2') else None)]
        with ExitStack() as stack:
            for each in patches:
                stack.enter_context(each)
            regions, _ = region_routing.route(worker, job, Path('original'), models, device, mapped, folder)
        return regions, job, calls

    GOOD = {'fr': 'Nous partons ensemble.', 'en': 'Paris, ça, c est un bon coup.'}

    def test_cloud_request_failure_stops_and_checkpoints_before_other_paid_clips(self):
        from cloud_runtime import CloudRequestError
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)/'cache'
            calls = {'spec': [], 'qwen': [], 'v2': []}
            with self.assertRaisesRegex(CloudRequestError, 'server refused'):
                self.run_route(folder=folder, cache_dir=cache, count=2, calls=calls,
                               device='cloud-vast', raises=CloudRequestError('server refused'))
            self.assertEqual(len(calls['spec']), 1)
            self.assertTrue(any('request_failed' in p.read_text() for p in cache.glob('*.json')))
            self.assertFalse(any('server refused' in p.read_text() for p in cache.glob('*.json')))

    def test_the_specialist_and_both_witnesses_settle_a_clip_the_third_check_blocked(self):
        with tempfile.TemporaryDirectory() as folder:
            regions, job, calls = self.run_route(folder=folder, spec=self.GOOD, qwen={'French': 'Nous partons ensemble.', 'English': 'We leave.'},
                                                 v2={'fr': 'Nous partons ensemble.', 'en': 'We leave.'})
            self.assertEqual([r['language'] for r in regions], ['fr'])
            unit_ = job['language_routing']['units'][0]
            self.assertEqual((unit_['status'], unit_['basis']), ('candidate', 'word_evidence'))
            self.assertEqual(job['language_routing']['word_evidence']['resolved'], 1)

    def test_languages_that_cannot_be_settled_keep_the_stop_and_the_message(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, r'1 av 1 klipp.*Ingen specialist gissas'):
                self.run_route(folder=folder, spec=self.GOOD, qwen={'French': 'Quoi donc.'}, v2={'fr': 'Autre chose.'})

    def test_only_the_readers_that_could_confirm_are_asked_so_a_clip_costs_little(self):
        with tempfile.TemporaryDirectory() as folder:
            calls = {'spec': [], 'qwen': [], 'v2': []}
            with self.assertRaises(ValueError):
                self.run_route(folder=folder, spec={'fr': '', 'en': 'Hello there.'}, qwen={'English': 'Something else.'}, v2={'en': 'Hello there.'}, calls=calls)
            self.assertEqual(sorted(calls['spec']), ['en', 'fr'])
            self.assertEqual(calls['qwen'], ['English'])
            self.assertEqual(calls['v2'], [])

    def test_music_without_strict_speech_and_without_agreeing_words_is_no_speech_and_never_stops_the_job(self):
        with tempfile.TemporaryDirectory() as folder:
            regions, job, calls = self.run_route(folder=folder, strict=False, whispers=[('en', .95), ('nn', .88), ('nn', .88)], third=('nn', .9),
                                                 qwen_unhinted='', v2_unhinted='Sous-titres réalisés par la communauté.', count=3)
            self.assertEqual([r['language'] for r in regions], ['en'])
            units_ = job['language_routing']['units']
            self.assertEqual([u['status'] for u in units_], ['candidate', 'no_identified_speech', 'no_identified_speech'])
            self.assertEqual(job['language_routing']['word_evidence']['no_speech'], 2)
            self.assertEqual(len(le.no_speech_clips(units_)), 2)
            self.assertIn(None, calls['qwen'])

    def test_a_clip_with_strict_speech_and_words_that_disagree_is_never_called_no_speech(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                self.run_route(folder=folder, strict=True, third=('nn', .9), spec={'en': 'Hello there.', 'fr': 'Bonjour.'}, qwen={'English': 'Hi.', 'French': 'Salut.'},
                               qwen_unhinted='Allo', v2_unhinted='Hello')

    def test_words_two_readers_hear_without_a_language_keep_the_clip_unresolved(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                self.run_route(folder=folder, strict=False, whisper_language='nn', whisper_probability=.88, third=('nn', .9),
                               qwen_unhinted='a lad ma buhez', v2_unhinted='A lad ma buhez.')

    def test_a_reader_error_never_turns_a_clip_into_no_speech(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(RequiredCheckFailed):
                self.run_route(folder=folder, strict=False, whisper_language='nn', whisper_probability=.88, third=('nn', .9), raises=RuntimeError('model gone'))

    def test_a_cancelled_job_stops_instead_of_swallowing_the_cancellation(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(worker.JobCancelled):
                self.run_route(folder=folder, spec=self.GOOD, raises=worker.JobCancelled('Pausad.'))

    def test_the_switch_a_paused_witness_or_another_device_blocks_a_required_check(self):
        for options in ({'evidence': False}, {'paused': 'pausad'}, {'device': 'cloud-cpu-vast', 'cpu_server': True}, {'device': 'local-cuda'}):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(RequiredCheckFailed):
                    _, _, calls = self.run_route(folder=folder, spec=self.GOOD, qwen={'French': 'Nous partons ensemble.'}, v2={'fr': 'Nous partons ensemble.'}, **options)

    def test_a_rented_gpu_uses_the_same_readers(self):
        with tempfile.TemporaryDirectory() as folder:
            regions, job, calls = self.run_route(folder=folder, device='cloud-vast', spec=self.GOOD, qwen={'French': 'Nous partons ensemble.'},
                                                 v2={'fr': 'Nous partons ensemble.'})
            self.assertEqual([r['language'] for r in regions], ['fr'])
            self.assertTrue(calls['spec'] and calls['qwen'] and calls['v2'])

    def test_a_second_run_reuses_every_saved_reading_and_runs_no_reader(self):
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as saved:
            first = self.run_route(folder=folder, cache_dir=saved, spec=self.GOOD, qwen={'French': 'Nous partons ensemble.'}, v2={'fr': 'Nous partons ensemble.'})[2]
            self.assertTrue(first['spec'] and first['qwen'] and first['v2'])
            again = {'spec': [], 'qwen': [], 'v2': []}
            regions, _, second = self.run_route(folder=folder, cache_dir=saved, calls=again, spec=self.GOOD, qwen={'French': 'Nous partons ensemble.'},
                                                v2={'fr': 'Nous partons ensemble.'})
            self.assertEqual(second, {'spec': [], 'qwen': [], 'v2': []})
            self.assertEqual([r['language'] for r in regions], ['fr'])

    def test_nothing_is_asked_when_every_clip_is_already_decided(self):
        with tempfile.TemporaryDirectory() as folder:
            _, _, calls = self.run_route(folder=folder, whisper_language='en', whisper_probability=.95)
            self.assertEqual(calls, {'spec': [], 'qwen': [], 'v2': []})


class GeneralistRouteTests(TestCase):
    run_route = RouteTests.run_route
    WORDS = dict(spec={'en': 'Hello there.', 'fr': 'Bonjour.'}, qwen={'English': 'Hi.', 'French': 'Salut.'})

    def test_a_clip_nothing_could_settle_becomes_a_generalist_region_instead_of_stopping_the_job(self):
        with tempfile.TemporaryDirectory() as folder:
            regions, job, _ = self.run_route(folder=folder, whispers=[('en', .95), ('en', .78)], count=2, third=('fr', .9), fallback=True, share=.9, **self.WORDS)
            self.assertEqual([bool(r.get('generalist')) for r in regions], [False, True])
            self.assertEqual(regions[1]['reader']['id'], 'whisper-large-v3-generalist')
            units_ = job['language_routing']['units']
            self.assertEqual([(u['status'], u.get('basis')) for u in units_], [('candidate', 'independent_language_agreement'), ('generalist', 'generalist_fallback')])
            self.assertEqual(units_[1]['language'], 'en')
            self.assertEqual(job['language_routing']['generalist']['clips'], 1)

    def test_without_the_switch_the_job_stops_as_before(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, r'Ingen specialist gissas'):
                self.run_route(folder=folder, whispers=[('en', .95), ('en', .78)], count=2, third=('fr', .9), fallback=False, share=.9, **self.WORDS)

    def test_the_job_still_stops_when_the_unresolved_clips_are_too_large_a_part_of_the_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, r'Ingen specialist gissas'):
                self.run_route(folder=folder, whispers=[('en', .95), ('en', .78)], count=2, third=('fr', .9), fallback=True, share=.05, minimum=0., **self.WORDS)

    def test_the_fallback_needs_the_evidence_to_have_run_so_a_paused_witness_blocks_the_check(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(RequiredCheckFailed):
                self.run_route(folder=folder, whispers=[('en', .95), ('en', .78)], count=2, third=('fr', .9), fallback=True, share=.9, paused='pausad', **self.WORDS)

    def test_a_file_where_nothing_is_decided_is_never_read_by_the_generalist_alone(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                self.run_route(folder=folder, count=1, third=('fr', .9), fallback=True, share=.9, **self.WORDS)

    def test_what_the_evidence_settles_never_reaches_the_generalist(self):
        with tempfile.TemporaryDirectory() as folder:
            regions, job, _ = self.run_route(folder=folder, whispers=[('en', .95), ('en', .78)], count=2, third=('fr', .9), fallback=True, share=.9,
                                             spec={'fr': 'Nous partons ensemble.'}, qwen={'French': 'Nous partons ensemble.'}, v2={'fr': 'Nous partons ensemble.'})
            self.assertEqual([bool(r.get('generalist')) for r in regions], [False, False])
            self.assertNotIn('generalist', job['language_routing'])


class SpeechHeardTests(TestCase):
    def test_whisper_large_v2_saying_speech_is_speech_whatever_qwen_writes(self):
        self.assertTrue(le.speech_heard({'qwen': "Riza, you can't believe it.", 'v2': 'Ryza, du kommer ikke til å tro det!', 'v2_no_speech_prob': .05}))
        self.assertTrue(le.speech_heard({'qwen': 'Where are we?', 'v2': 'Hvor er det det her?', 'v2_no_speech_prob': .04}))
        self.assertTrue(le.speech_heard({'qwen': '', 'v2': 'Velkommen til Glemseløsa!', 'v2_no_speech_prob': .07}))

    def test_what_whisper_itself_calls_no_speech_and_empty_readings_are_not_speech(self):
        self.assertFalse(le.speech_heard({'qwen': '', 'v2': 'You', 'v2_no_speech_prob': .67}))
        self.assertFalse(le.speech_heard({'qwen': '', 'v2': 'Thank you for watching!', 'v2_no_speech_prob': .81}))
        self.assertFalse(le.speech_heard({'qwen': '', 'v2': ''}))
        self.assertFalse(le.speech_heard({}))
        self.assertFalse(le.speech_heard(None))
        self.assertFalse(le.speech_heard({'qwen': '', 'v2': 'Thank you. ' * 12, 'v2_no_speech_prob': .1}))

    def test_without_an_estimate_a_usable_text_counts_as_speech_so_nothing_is_dropped_on_old_saved_readings(self):
        self.assertTrue(le.speech_heard({'qwen': '', 'v2': 'Hvor er det det her?'}))

    def test_a_usable_qwen_text_alone_is_enough_to_keep_a_clip_out_of_no_speech(self):
        self.assertTrue(le.speech_heard({'qwen': 'Quelque chose.', 'v2': '', 'v2_no_speech_prob': None}))
        self.assertTrue(le.speech_heard({'qwen': 'Quelque chose.', 'v2': 'You', 'v2_no_speech_prob': .67}))

    def test_the_limit_is_whispers_own_point_six(self):
        self.assertEqual(le.NO_SPEECH_LIMIT, .6)


class NorwegianDecisionTests(TestCase):
    NORWEGIAN = dict(strict_vad_speech=False, qwen={'language': 'en'}, whisper={'language': 'no', 'probability': .97}, third={'language': 'no', 'probability': .93})
    SPEECH = {'qwen': "Riza, you can't believe it.", 'v2': 'Ryza, du kommer ikke til å tro det!', 'v2_no_speech_prob': .05, 'v2_language': 'no'}
    QWENLESS = frozenset({'no', 'nn', 'da'})

    def test_two_language_models_and_whisper_hearing_speech_in_that_language_settle_a_clip_the_detector_missed(self):
        result = le.decide_evidence(unit(**self.NORWEGIAN), {}, witness=self.SPEECH, qwenless=self.QWENLESS)
        self.assertEqual((result['status'], result['language'], result['basis']), ('candidate', 'no', 'language_agreement_with_speech'))
        self.assertFalse(result['confirmed_source_words'])

    def test_music_the_detector_missed_is_still_no_speech(self):
        music = unit(strict_vad_speech=False, qwen={'language': None}, whisper={'language': 'nn', 'probability': .88}, third={'language': 'nn', 'probability': .6})
        result = le.decide_evidence(music, {}, witness={'qwen': '', 'v2': 'You', 'v2_no_speech_prob': .67, 'v2_language': 'en'}, qwenless=self.QWENLESS)
        self.assertEqual((result['status'], result['basis']), ('no_identified_speech', le.NO_SPEECH_BASIS))

    def test_every_condition_is_needed(self):
        cases = {'the third model disagrees': dict(third={'language': 'sv', 'probability': .9}),
                 'the third model is missing': dict(third=None),
                 'whisper is unsure': dict(whisper={'language': 'no', 'probability': .7}),
                 'whisper names another language': dict(whisper={'language': 'sv', 'probability': .97})}
        for name, change in cases.items():
            with self.subTest(name=name):
                result = le.decide_evidence(unit(**{**self.NORWEGIAN, **change}), {}, witness=self.SPEECH, qwenless=self.QWENLESS)
                self.assertEqual(result['status'], 'unresolved')
        for name, witness in {'v2 heard another language': {**self.SPEECH, 'v2_language': 'sv'}, 'v2 has no language': {k: v for k, v in self.SPEECH.items() if k != 'v2_language'},
                              'v2 says no speech': {**self.SPEECH, 'v2_no_speech_prob': .8}}.items():
            with self.subTest(name=name):
                self.assertNotEqual(le.decide_evidence(unit(**self.NORWEGIAN), {}, witness=witness, qwenless=self.QWENLESS)['status'], 'candidate')

    def test_a_language_qwen_can_be_told_is_not_settled_this_way(self):
        french = dict(strict_vad_speech=False, qwen={'language': 'en'}, whisper={'language': 'fr', 'probability': .97}, third={'language': 'fr', 'probability': .93})
        result = le.decide_evidence(unit(**french), {}, witness={**self.SPEECH, 'v2_language': 'fr'}, qwenless=self.QWENLESS)
        self.assertEqual(result['status'], 'unresolved')

    def test_speech_with_no_language_path_stays_unresolved_and_is_never_no_speech(self):
        result = le.decide_evidence(unit(strict_vad_speech=False, whisper={'language': 'ko', 'probability': .3}, third={'language': 'ja', 'probability': .2}),
                                    {}, witness={'qwen': '', 'v2': '아 깜짝아 깜짝아', 'v2_no_speech_prob': .14, 'v2_language': 'ko'}, qwenless=self.QWENLESS)
        self.assertEqual(result['status'], 'unresolved')


class NorwegianRouteTests(TestCase):
    run_route = RouteTests.run_route

    def test_the_norwegian_clips_the_detector_missed_are_read_by_the_norwegian_specialist_not_dropped(self):
        with tempfile.TemporaryDirectory() as folder:
            regions, job, calls = self.run_route(folder=folder, strict=False, whispers=[('en', .95), ('no', .97)], count=2, third=('no', .93), mapped_languages=['en','no'],
                                                 v2_unhinted='Ryza, du kommer ikke til å tro det!', v2_nsp=.05, v2_language='no', qwen_unhinted="Riza, you can't believe it.")
            self.assertEqual([r['language'] for r in regions], ['en', 'no'])
            self.assertEqual(regions[1]['reader']['id'], 'nb-norwegian')
            unit_ = job['language_routing']['units'][1]
            self.assertEqual((unit_['status'], unit_['basis']), ('candidate', 'language_agreement_with_speech'))

    def test_music_with_the_same_language_guess_is_no_speech(self):
        with tempfile.TemporaryDirectory() as folder:
            regions, job, calls = self.run_route(folder=folder, strict=False, whispers=[('en', .95), ('no', .97)], count=2, third=('no', .93),
                                                 v2_unhinted='You', v2_nsp=.67, v2_language='en', qwen_unhinted='')
            self.assertEqual([r['language'] for r in regions], ['en'])
            self.assertEqual(job['language_routing']['units'][1]['status'], 'no_identified_speech')

    def test_an_old_saved_witness_without_the_estimate_is_read_again(self):
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as saved:
            kwargs = dict(folder=folder, cache_dir=saved, strict=False, whispers=[('en', .95), ('no', .97)], count=2, third=('no', .93), v2_unhinted='You', v2_nsp=.67, v2_language='en')
            self.run_route(**kwargs)
            import glob
            path = glob.glob(f'{saved}/*.json')[0]
            data = json.loads(Path(path).read_text())
            for entry in (e for part in data['partitions'].values() for e in part['entries'].values()):   # A07 v2 layout
                witness = ((entry.get('evidence') or {}).get('witness'))
                if witness:
                    for key in ('v2_no_speech_prob', 'v2_language', 'v2_language_probability'):
                        witness.pop(key, None)
            Path(path).write_text(json.dumps(data))
            again = {'spec': [], 'qwen': [], 'v2': []}
            self.run_route(calls=again, **kwargs)
            self.assertEqual(again['v2'], [None])


class WeakNoSpeechTests(TestCase):
    run_route = RouteTests.run_route
    SPEECH = dict(strict=False, whispers=[('en', .95), ('en', .63)], qwens=['en', None], count=2, third=('en', .3))

    def test_three_weak_signals_no_longer_decide_no_speech_on_their_own(self):
        import language_regions
        unit_ = {'start': 1., 'end': 1.7, 'strict_vad_speech': False}
        result = language_regions.decide(unit_, {'language': None}, {'language': 'en', 'probability': .63})
        self.assertEqual((result['status'], result['basis']), ('unresolved', 'empty_qwen_weak_whisper_negative_strict_vad'))

    def test_a_short_real_utterance_all_readers_agree_on_is_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            regions, job, _ = self.run_route(folder=folder, spec={'en': 'Yeah.'}, qwen={'English': 'Yeah.'}, v2={'en': 'Yeah.'}, **self.SPEECH)
            unit_ = job['language_routing']['units'][1]
            self.assertEqual((unit_['status'], unit_['language'], unit_['basis']), ('candidate', 'en', 'word_evidence'))

    def test_noise_with_whispers_own_no_speech_estimate_is_still_no_speech(self):
        with tempfile.TemporaryDirectory() as folder:
            regions, job, _ = self.run_route(folder=folder, v2_unhinted='You', v2_nsp=.8, v2_language='en', qwen_unhinted='', **self.SPEECH)
            unit_ = job['language_routing']['units'][1]
            self.assertEqual((unit_['status'], unit_['basis']), ('no_identified_speech', 'strict_vad_negative_no_word_agreement'))

    def test_speech_nobody_can_confirm_goes_to_the_generalist_instead_of_being_dropped(self):
        with tempfile.TemporaryDirectory() as folder:
            regions, job, _ = self.run_route(folder=folder, fallback=True, share=.9, v2_unhinted='Yeah', v2_nsp=.28, v2_language='en', qwen_unhinted='',
                                             spec={'en': 'Yeah.'}, qwen={'English': 'Right.'}, **self.SPEECH)
            self.assertEqual(job['language_routing']['units'][1]['status'], 'generalist')
            self.assertEqual([bool(r.get('generalist')) for r in regions], [False, True])

    def test_a_paused_witness_does_not_make_possible_dialogue_disappear(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(RequiredCheckFailed) as stop:
                self.run_route(folder=folder, paused='pausad', **self.SPEECH)
            self.assertEqual(stop.exception.reason, 'paused')
            self.assertEqual(stop.exception.model_id, 'whisper-large-v2')

    def test_the_weak_clip_is_read_by_the_witnesses_even_though_the_detector_heard_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            _, _, calls = self.run_route(folder=folder, v2_unhinted='You', v2_nsp=.8, v2_language='en', **self.SPEECH)
            self.assertIn(None, calls['qwen'])
            self.assertIn(None, calls['v2'])


class NormalizationTests(TestCase):
    def test_accents_and_ligatures_do_not_separate_the_same_words(self):
        self.assertEqual(le.normalized('Soeur Adèle, soeur Elodie.'), le.normalized('Sœur Adèle, sœur Élodie.'))
        self.assertEqual(le.normalized('Straße'), le.normalized('Strasse'))
        self.assertEqual(le.normalized('Où ça ?'), le.normalized('Ou ca'))

    def test_scripts_whose_marks_are_part_of_the_letters_are_left_alone(self):
        for text in ('हिंदी भाषा', 'நன்றி', '日本語です', 'здравствуйте', 'Ελληνικά'):
            with self.subTest(text=text):
                self.assertEqual(le.fold(text), text)
        self.assertEqual(le.fold('Élodie Sœur Straße ﬁn'), 'Elodie Soeur Strasse fin')
        self.assertEqual(le.fold('e\u0301cole'), 'ecole')

    def test_numbers_are_compared_as_words_in_english_and_french_only(self):
        self.assertEqual(le.normalized('19 months at sea.', 'en'), le.normalized('Nineteen months at sea.', 'en'))
        self.assertEqual(le.normalized('Room 101, twenty-one men', 'en'), le.normalized('Room one hundred one, twenty one men', 'en'))
        self.assertEqual(le.normalized('Il a 21 ans.', 'fr'), le.normalized('Il a vingt et un ans.', 'fr'))
        self.assertEqual(le.normalized('Les 80 et les 99', 'fr'), le.normalized('Les quatre-vingts et les quatre-vingt-dix-neuf', 'fr'))
        self.assertEqual(le.normalized('Il y a 8 chiens', 'fr'), le.normalized('Il y a huit chiens', 'fr'))
        self.assertNotEqual(le.normalized('19 Monate', 'de'), le.normalized('neunzehn Monate', 'de'))
        self.assertNotEqual(le.normalized('19 months', None), le.normalized('nineteen months', None))
        self.assertEqual(le.normalized('3D and 1,000 and 3.5 and 12:30', 'en'), le.normalized('3D and 1,000 and 3.5 and 12:30', None))

    def test_the_replay_near_misses_become_evidence_but_the_wrong_language_translation_still_does_not(self):
        self.assertTrue(le.evidenced(reading('19 months at sea.', 'Nineteen months at sea.', 'Nineteen months at sea.'), 'en'))
        self.assertTrue(le.evidenced(reading('Soeur Adèle, soeur Élodie.', 'Sœur Adèle, sœur Élodie.', 'Sœur Adèle, sœur Élodie.'), 'fr'))
        self.assertFalse(le.evidenced(reading('Soeur Adèle, soeur Elodie.', 'Sœur Adèle, sœur Élodie.', 'Sœur Adèle, sœur Élodie.'), 'fr'))
        self.assertFalse(le.evidenced(reading("Paris, ça, c'est un bon coup. Angers sera plus sécurisé.", 'Angie will be safer. Definitely take longer though.',
                                              "Paris, c'est une bonne idée. Angers sera plus sûr."), 'fr'))
        self.assertFalse(le.evidenced(reading('You can help us.', 'Lucas, pass.', 'You can help us.'), 'en'))

    def test_a_repeated_phrase_is_a_decoder_loop_not_words_but_a_short_repeat_is_speech(self):
        self.assertFalse(le.usable('Thank you. ' * 27))
        self.assertFalse(le.usable('no ' * 6))
        self.assertTrue(le.usable('No, no, no!'))
        self.assertTrue(le.usable('Thank you. Thank you.'))
        self.assertTrue(le.usable('Time for poetry. Time for poetry. Perjean waits.'))

    def test_boilerplate_credits_are_no_words(self):
        credit = 'Sous-titrage Société Radio-Canada'
        self.assertFalse(le.usable(credit))
        self.assertFalse(le.evidenced(reading(credit, credit, credit), 'fr'))


class UnreadableTests(TestCase):
    def test_no_word_from_any_reader_is_unreadable_not_unresolved(self):
        result = le.decide_evidence(unit(), {'fr': reading('', '', '')}, witness={'qwen': '', 'v2': ''})
        self.assertEqual((result['status'], result['basis']), ('no_identified_speech', 'no_reader_produced_words'))
        credit = le.decide_evidence(unit(), {'fr': reading('Sous-titrage Société Radio-Canada')}, witness={'qwen': '', 'v2': 'Sous-titres réalisés par la communauté.'})
        self.assertEqual(credit['basis'], 'no_reader_produced_words')
        self.assertEqual(le.decide_evidence(unit(), {}, witness={'qwen': '', 'v2': ''})['basis'], 'no_reader_produced_words')

    def test_one_reader_producing_words_keeps_the_clip_unresolved(self):
        self.assertEqual(le.decide_evidence(unit(), {'fr': reading('Laurent, viens là.')}, witness={'qwen': '', 'v2': ''})['status'], 'unresolved')
        self.assertEqual(le.decide_evidence(unit(), {'fr': reading('')}, witness={'qwen': 'Bill.', 'v2': ''})['status'], 'unresolved')
        self.assertEqual(le.decide_evidence(unit(), {'fr': reading('')}, witness={'qwen': '', 'v2': 'Salut.'})['status'], 'unresolved')

    def test_a_failed_reader_never_makes_a_clip_unreadable(self):
        self.assertEqual(le.decide_evidence(unit(), {'fr': reading('', error='RuntimeError: x')}, witness={'qwen': '', 'v2': ''})['status'], 'unresolved')
        self.assertEqual(le.decide_evidence(unit(), {'fr': reading('')}, witness={'error': 'RuntimeError: y'})['status'], 'unresolved')
        self.assertEqual(le.decide_evidence(unit(), {'fr': reading('')}, witness=None)['status'], 'unresolved')

    def test_the_report_list_tells_the_two_kinds_apart(self):
        quiet = le.decide_evidence(unit(strict_vad_speech=False, start=10., end=12.), {}, witness={'qwen': '', 'v2': ''})
        unreadable = le.decide_evidence(unit(start=20., end=25.), {}, witness={'qwen': '', 'v2': ''})
        listed = le.no_speech_clips([quiet, unreadable])
        self.assertEqual([(c['start'], c['kind']) for c in listed], [(10., 'no_speech'), (20., 'unreadable')])
        json.dumps(listed)


class SplitRouteTests(TestCase):
    run_route = RouteTests.run_route
    SPANS = [{'start': .2, 'end': 5.2}]
    SPLITS = {5.0: [(.2, 2.0), (2.4, 5.2)]}
    WORDS = {('en', 5.0): 'You lied.', ('fr', 5.0): "On peut pas le laisser comme ça.", ('en', 1.8): 'You lied.', ('fr', 2.8): "On peut pas le laisser comme ça."}
    WHOLE_QWEN = {('English', 5.0): 'You lied. We cannot leave him like this.', ('French', 5.0): 'You lied. On peut pas le laisser.'}

    def readers(self, spec=None, qwen=None, v2=None):
        words, whole = dict(self.WORDS), dict(self.WHOLE_QWEN)
        names = {'English': 'en', 'French': 'fr'}
        return (lambda language, seconds: (spec or words).get((language, seconds), ''),
                lambda hint, seconds: (qwen or {**whole, ('English', 1.8): 'You lied.', ('French', 2.8): "On peut pas le laisser comme ça."}).get((hint, seconds), ''),
                lambda language, seconds: (v2 or {**{(k[0], k[1]): v for k, v in words.items()}}).get((language, seconds), ''))

    def test_a_clip_that_fails_as_a_whole_is_settled_piece_by_piece(self):
        spec, qwen, v2 = self.readers()
        with tempfile.TemporaryDirectory() as folder:
            regions, job, calls = self.run_route(folder=folder, spans=self.SPANS, splits=self.SPLITS, spec=spec, qwen=qwen, v2=v2, count=1)
            self.assertEqual([r['language'] for r in regions], ['en', 'fr'])
            units_ = job['language_routing']['units']
            self.assertEqual([(u['status'], u['language'], u['basis']) for u in units_], [('candidate', 'en', 'word_evidence'), ('candidate', 'fr', 'word_evidence')])
            self.assertEqual([(round(u['start'], 1), round(u['end'], 1)) for u in units_], [(.2, 2.0), (2.4, 5.2)])
            self.assertEqual(job['language_routing']['word_evidence']['split'], 1)

    def test_one_piece_that_cannot_be_settled_keeps_the_whole_clip_unresolved(self):
        spec, _, v2 = self.readers()
        qwen = lambda hint, seconds: {('English', 1.8): 'You lied.', ('French', 2.8): 'Autre chose.'}.get((hint, seconds), '')
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, r'1 av 1 klipp.*Ingen specialist gissas'):
                self.run_route(folder=folder, spans=self.SPANS, splits=self.SPLITS, spec=spec, qwen=qwen, v2=v2, count=1)

    def test_a_short_clip_or_a_clip_without_a_pause_is_not_cut(self):
        spec, qwen, v2 = self.readers()
        for splits in ({5.0: [(.2, 5.2)]}, {}):
            with self.subTest(splits=splits), tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(ValueError):
                    self.run_route(folder=folder, spans=self.SPANS, splits=splits, spec=spec, qwen=qwen, v2=v2, count=1)
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            self.run_route(folder=folder, splits={.7: [(.2, .4), (.5, .9)]}, spec={'en': 'Hello there.'}, qwen={'English': 'Hi.'}, count=1)

    def test_a_second_run_reads_nothing_again_not_even_the_pieces(self):
        spec, qwen, v2 = self.readers()
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as saved:
            self.run_route(folder=folder, cache_dir=saved, spans=self.SPANS, splits=self.SPLITS, spec=spec, qwen=qwen, v2=v2, count=1)
            again = {'spec': [], 'qwen': [], 'v2': []}
            regions, _, second = self.run_route(folder=folder, cache_dir=saved, calls=again, spans=self.SPANS, splits=self.SPLITS, spec=spec, qwen=qwen, v2=v2, count=1)
            self.assertEqual(second, {'spec': [], 'qwen': [], 'v2': []})
            self.assertEqual([r['language'] for r in regions], ['en', 'fr'])

    def test_speech_nobody_can_read_lets_the_job_go_on_and_is_listed_as_unreadable(self):
        with tempfile.TemporaryDirectory() as folder:
            regions, job, _ = self.run_route(folder=folder, whispers=[('en', .95), ('en', .78)], count=2, third=('fr', .9))
            self.assertEqual([r['language'] for r in regions], ['en'])
            units_ = job['language_routing']['units']
            self.assertEqual([u['status'] for u in units_], ['candidate', 'no_identified_speech'])
            self.assertEqual(le.no_speech_clips(units_)[0]['kind'], 'unreadable')
            self.assertEqual(job['language_routing']['word_evidence']['unreadable'], 1)


class NynorskTests(TestCase):
    def test_nynorsk_is_read_by_the_norwegian_specialist(self):
        from language_readers import reader_for
        nynorsk, bokmal = reader_for('nn'), reader_for('no')
        self.assertEqual((nynorsk['id'], nynorsk['name'], nynorsk['kind']), (bokmal['id'], bokmal['name'], 'whisper'))
        self.assertEqual((nynorsk['language'], bokmal['language']), ('nn', 'no'))

    def test_a_clip_decided_as_nynorsk_gets_a_region_for_the_norwegian_reader(self):
        decided = {'start': 1., 'end': 3., 'status': 'candidate', 'language': 'nn'}
        result = language_regions.regions([decided], 10.)
        self.assertEqual((result[0]['language'], result[0]['reader']['id']), ('nn', 'nb-norwegian'))

    def test_a_file_with_nynorsk_and_bokmal_selects_the_one_norwegian_reader_once(self):
        import language_inventory
        inventory = {'status': 'complete', 'method': language_inventory.METHOD, 'generator_exhausted': True, 'transcribe_calls': 1, 'languages': ['nn', 'no']}
        self.assertEqual([reader['id'] for reader in language_inventory.readers(inventory)], ['nb-norwegian'])


class ReportTests(TestCase):
    def test_only_accepted_music_decisions_remove_dialogue_warnings(self):
        from doubtful_report import job_message, load_report, render_report_content, reviewed_dialogue_gaps
        from language_regions import UNVERIFIED_DIALOGUE

        song = {'kind': 'unverified_dialogue', 'start': 0., 'end': 6., 'heard': {'qwen': 'Sjungna ord'}}
        measured_only = {**song, 'start': 7., 'end': 10., 'heard': {'qwen': 'Möjligt tal'}}
        different_span = {**song, 'start': 6., 'end': 7., 'heard': {'qwen': 'Annat ljud'}}
        specialist_gap = {'kind': 'specialist_unread', 'start': 14., 'end': 17.}
        clips = [song, measured_only, different_span, specialist_gap]
        decision = {'status': 'no_identified_speech', 'basis': UNVERIFIED_DIALOGUE}
        song_evidence = {'start': 0., 'end': 6.}
        other_evidence = {'start': 7., 'end': 10.}
        units = [
            {**decision, **song_evidence, 'music_evidence': song_evidence},
            {**decision, **other_evidence},
            {**decision, 'start': 6., 'end': 7., 'music_evidence': song_evidence},
        ]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'doubtful-lines').mkdir()
            (root / 'source-transcripts').mkdir()
            report_path = root / 'doubtful-lines' / 'job-7.json'
            report_path.write_text(json.dumps({'rows': [], 'no_speech_clips': clips}), encoding='utf-8')
            trace_path = root / 'source-transcripts' / 'job-7.asr-trace.json'
            for device in ('cpu', 'cloud-vast'):
                with self.subTest(device=device):
                    routing = {'status': 'complete', 'whole_track_exhausted': True, 'speech': [],
                               'strict_speech': [], 'units': units, 'execution_device': device,
                               'music_evidence': {'checked': [song_evidence, other_evidence]}}
                    self.assertEqual(reviewed_dialogue_gaps(clips, routing), clips[1:])
                    trace_path.write_text(json.dumps({'job_id': 7, 'language_routing': routing}), encoding='utf-8')
                    report = load_report(root, 7)
                    self.assertEqual(report['no_speech_clips'], clips[1:])
                    html = render_report_content(report, 'sv')
                    self.assertIn('Möjligt tal', html)
                    self.assertNotIn('Sjungna ord', html)
                    job = {'id': 7, 'message': 'Klar · 3 ljudpartier där dialog inte kunde bekräftas (se rapporten)'}
                    self.assertEqual(job_message(root, job),
                                     'Klar · 2 ljudpartier där dialog inte kunde bekräftas (se rapporten)')

    def test_gap_without_speech_is_not_counted_when_complete_probes_agree(self):
        from doubtful_report import reviewed_dialogue_gaps

        clip = {'kind': 'unverified_dialogue', 'start': 2., 'end': 3., 'heard': {'qwen': '', 'v2': 'you'}}
        unit = {'start': 2., 'end': 3., 'basis': 'no_verified_dialogue_language',
                'whisper': {'probability': .3}, 'qwen': {'language': None, 'source_sha256': 'checked'},
                'word_evidence': {'witness': {'qwen': '', 'v2_no_speech_prob': .93}}}
        routing = {'status': 'complete', 'whole_track_exhausted': True, 'speech': [],
                   'strict_speech': [], 'units': [unit]}
        self.assertEqual(reviewed_dialogue_gaps([clip], routing), [])
        self.assertEqual(reviewed_dialogue_gaps([clip], {**routing, 'status': 'incomplete'}), [clip])
        self.assertEqual(reviewed_dialogue_gaps([clip], {**routing, 'speech': [{'start': 2.4, 'end': 2.5}]}), [clip])
        self.assertEqual(reviewed_dialogue_gaps([clip], {**routing, 'units': [
            {**unit, 'native_observations': [{'language_probability': .97}]}]}), [clip])
        self.assertEqual(reviewed_dialogue_gaps([clip], {**routing, 'units': [
            {**unit, 'word_evidence': {'witness': {'qwen': '', 'v2_no_speech_prob': .08}}}]}), [clip])

    def test_the_report_lists_clips_without_speech_with_time_and_exists_without_doubtful_lines(self):
        import doubtful_report
        with tempfile.TemporaryDirectory() as config:
            folder = Path(config) / 'doubtful-lines'
            folder.mkdir()
            with patch.object(worker, 'DOUBTFUL_REPORTS', folder):
                worker.save_doubtful_report({'id': 7}, '/media/x.mkv', [], no_speech=[{'start': 1711.8, 'end': 1714.6, 'kind': 'no_speech', 'heard': {'qwen': '', 'v2': 'Ciao.'}},
                                                                                       {'start': 3000., 'end': 3005., 'kind': 'unreadable', 'heard': {'qwen': '', 'v2': ''}}])
            report = doubtful_report.load_report(config, 7)
            self.assertEqual(report['rows'], [])
            html = doubtful_report.render_report_content(report, 'sv')
            self.assertIn('28:31', html)
            self.assertIn('Ciao.', html)
            self.assertIn('50:00', html)
            self.assertIn(doubtful_report.t('doubtful_unreadable_heading', 'sv'), html)
            self.assertIn(doubtful_report.t('doubtful_no_speech_heading', 'sv'), html)
            self.assertNotIn('0 repliker', html)

    def test_a_report_without_no_speech_clips_renders_as_before(self):
        import doubtful_report
        html = doubtful_report.render_report_content({'rows': [{'id': 3, 'start': 61, 'end': 63, 'source': 'a', 'sv': 'b', 'reason': 'c'}], 'media_name': 'm'}, 'sv')
        self.assertIn('01:01', html)
        self.assertNotIn(doubtful_report.t('doubtful_no_speech_heading', 'sv'), html)


if __name__ == '__main__':
    unittest.main()
