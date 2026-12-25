import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import short_gaps
import language_switch_report as switches
import language_regions as lr
from language_readers import GENERALIST, READERS
from language_switch_words import route_continuous
from model_pause import ModelPaused

LANGUAGES = ('en', 'de', 'fr', 'sv', 'no', 'nn', 'ta')        # with and without Qwen support


def native(language, start, end, probability=.95):
    return {'language': language, 'start': start, 'end': end, 'language_probability': probability}


def unit(start=10., end=12., **kw):
    return {'start': start, 'end': end, 'status': 'unresolved', 'vad_speech': True, 'strict_vad_speech': True,
            'native_observations': [], **kw}


class CommonConflictRule(unittest.TestCase):
    def decide(self, language, observations):
        return lr.decide(unit(native_observations=observations), {'language': language}, {'language': language, 'probability': .95})

    def test_confident_contrary_reading_over_the_audio_limit_blocks_every_language_alike(self):
        for language in LANGUAGES:
            other = 'pt' if language != 'pt' else 'it'
            with self.subTest(language=language):
                result = self.decide(language, [native(other, 9.5, 10.5)])
                self.assertEqual((result['status'], result['basis']), ('unresolved', 'native_language_conflict'))

    def test_below_the_risk_or_the_audio_limit_no_language_is_blocked(self):
        for language in LANGUAGES:
            for observations in ([native('pt', 9., 10.1)],                    # 0.10 s of the clip: no audio of it here
                                 [native('pt', 10., 12., probability=.79)],   # under the common certainty limit
                                 [native(language, 10., 12.)]):               # the same language
                with self.subTest(language=language, observations=observations):
                    self.assertEqual(self.decide(language, observations)['status'], 'candidate')

    def test_the_outcome_is_the_same_whichever_language_is_named(self):
        outcomes = {self.decide(language, [native('pt', 11., 11.5)])['status'] for language in LANGUAGES}
        self.assertEqual(outcomes, {'unresolved'})

    def test_a_clip_shorter_than_the_limit_is_blocked_when_fully_covered(self):
        u = unit(10., 10.1, native_observations=[native('pt', 9., 11.)])
        self.assertTrue(lr.language_conflict(u, 'en'))
        self.assertFalse(lr.language_conflict(u, 'pt'))

    def test_norwegian_aliases_are_the_same_language_and_missing_times_fail_closed(self):
        self.assertFalse(lr.language_conflict(unit(native_observations=[native('nb', 10., 12.)]), 'no'))

        self.assertFalse(lr.language_conflict(unit(native_observations=[native('nn', 10., 12.)]), 'no'))
        self.assertFalse(lr.language_conflict(unit(native_observations=[native('no', 10., 12.)]), 'nn'))
        for other in ('da', 'sv', 'xx'):
            self.assertTrue(lr.language_conflict(unit(native_observations=[native(other, 10., 12.)]), 'no'), other)
        self.assertTrue(lr.language_conflict(unit(native_observations=[{'language': 'pt', 'language_probability': .9}]), 'sv'))

    def test_third_model_uses_the_same_rule(self):
        for language in ('en', 'de', 'no'):
            with self.subTest(language=language):
                blocked = unit(qwen={'language': language}, whisper={'language': language, 'probability': .95},
                               native_observations=[native('pt', 10., 11.)])
                self.assertEqual(lr.decide_third(blocked, {'language': language, 'probability': .9})['status'], 'unresolved')
                edge = {**blocked, 'native_observations': [native('pt', 9., 10.05)]}
                self.assertEqual(lr.decide_third(edge, {'language': language, 'probability': .9})['status'], 'candidate')

    def test_switch_routing_uses_the_common_rule_on_each_side(self):
        u = {'start': 4., 'end': 12., 'status': 'generalist', 'native_observations': [native('de', 7.9, 8.05)]}
        check = Mock(side_effect=lambda requests, label: [{**r, 'status': 'candidate', 'language': lang, 'whisper': {'probability': .95}}
                                                         for r, lang in zip(requests, ('en', 'fr'))])
        candidate = {}
        result = switches.route_verified_splits([u], [(0, 8., candidate, [(4., 8.), (8., 12.)], ['en', 'fr'])], check, 'basis')
        self.assertEqual(len(result), 2)        # 0.10 s of German on the English side is under the audio limit
        u['native_observations'] = [native('de', 7., 8.)]
        candidate = {}
        self.assertEqual(switches.route_verified_splits([u], [(0, 8., candidate, [(4., 8.), (8., 12.)], ['en', 'fr'])], check, 'basis'), [u])
        self.assertEqual(candidate['switch_rejected'], 'native_language_conflict')


class CommonLongerAttempt(unittest.TestCase):
    def test_every_specialist_language_gets_the_same_longer_attempt(self):
        for language in LANGUAGES:
            with self.subTest(language=language):
                units = [{'start': 8., 'end': 10., 'language': 'it', 'status': 'candidate'},
                         {'start': 11., 'end': 12., 'language': language, 'status': 'candidate'},
                         {'start': 20., 'end': 21., 'status': 'unresolved'}]
                region = [r for r in lr.unread_speech_regions(units, [], 25.) if r['language'] == language][0]
                self.assertEqual(region['long_context'], [10., 19.])
                self.assertEqual((region['owner_start'], region['owner_end']), (11., 12.))

    def test_no_longer_attempt_without_room_for_a_generalist_or_for_a_fallback(self):
        tight = [{'start': 9., 'end': 9.9, 'language': 'fr', 'status': 'candidate'},
                 {'start': 10., 'end': 11., 'language': 'no', 'status': 'candidate'},
                 {'start': 11.1, 'end': 12., 'language': 'fr', 'status': 'candidate'}]
        self.assertNotIn('long_context', lr.unread_speech_regions(tight, [], 20.)[1])
        generalist = lr.unread_speech_regions([{'start': 10., 'end': 11., 'language': 'fr', 'status': 'generalist'}], [], 30.)[0]
        self.assertNotIn('long_context', generalist)
        fallback = lr.unread_speech_regions([{'start': 10., 'end': 11., 'language': 'ta', 'status': 'candidate'}], [], 30.,
                                            {'ta': {'reader': dict(GENERALIST), 'generalist': True, 'missing_pack': 'ta'}})[0]
        self.assertNotIn('long_context', fallback)
        self.assertEqual(lr.ENGLISH_RETRY_WINDOW_SECONDS, lr.RETRY_WINDOW_SECONDS)


class OneWordSwitch(unittest.TestCase):
    def confirm(self, language, witness=None, error=None):
        worker = Mock()
        worker.JobCancelled = type('JobCancelled', (Exception,), {})
        models = Mock()
        models.qwen.return_value = witness or {}
        if error:
            models.qwen.side_effect = error
        record = {}
        row = {'source': 'Taxi', 'source_language': language}
        with tempfile.TemporaryDirectory() as folder, patch('region_routing.pcm_clip') as clip:
            result = short_gaps.confirm_single_word_switch(worker, {'id': 1}, models, Path('a.wav'), folder, record, row, 1., 2.)
        return result, record['single_word_checks'][-1], models, clip, worker

    def test_with_qwen_support_the_same_word_and_language_confirm(self):
        for language, name in (('en', 'English'), ('de', 'German'), ('sv', 'Swedish')):
            with self.subTest(language=language):
                result, check, models, clip, worker = self.confirm(language, {'language': name, 'text': 'Taxi.'})
                self.assertEqual((result, check['status']), (True, 'confirmed'))
                models.qwen.assert_called_once()
                clip.assert_called_once()
                worker.check_cancelled.assert_called()

    def test_with_qwen_support_another_language_or_word_is_refused(self):
        for witness in ({'language': 'French', 'text': 'Taxi'}, {'language': 'German', 'text': 'Taxis'}, {}):
            with self.subTest(witness=witness):
                result, check, *_ = self.confirm('de', witness)
                self.assertEqual((result, check['status']), (False, 'disagreement'))

    def test_without_qwen_support_no_model_is_called_and_the_missing_check_is_reported(self):
        for language in ('no', 'nn', 'ta'):
            with self.subTest(language=language):
                result, check, models, clip, worker = self.confirm(language, {'language': 'Norwegian', 'text': 'Taxi'})
                self.assertFalse(result)
                self.assertEqual((check['status'], check['reasons'], check['language']),
                                 ('equivalent_check_missing', ['qwen_cannot_name_language'], language))
                models.qwen.assert_not_called()
                clip.assert_not_called()
                worker.check_cancelled.assert_called()

    def test_paused_and_failing_witness_are_kept_apart(self):
        result, check, *_ = self.confirm('de', error=ModelPaused('Qwen är pausad'))
        self.assertEqual((result, check['status']), (False, 'model_unavailable'))
        result, check, *_ = self.confirm('de', error=OSError('tappad anslutning'))
        self.assertEqual((result, check['status'], check['error']), (False, 'check_failed', 'OSError'))

    def test_cloud_failure_and_cancellation_are_never_swallowed(self):
        from cloud_runtime import CloudRequestError
        with self.assertRaises(CloudRequestError):
            self.confirm('de', error=CloudRequestError('tappad molnanslutning'))

    def test_witness_choice_depends_only_on_qwen_support(self):
        self.assertEqual({lang: short_gaps.single_word_witness(lang) for lang in LANGUAGES},
                         {'en': 'qwen', 'de': 'qwen', 'fr': 'qwen', 'sv': 'qwen', 'no': None, 'nn': None, 'ta': None})


class ShortGapReports(unittest.TestCase):
    def local_unit(self, language, qwen=None):
        evidence = {'whisper': {'language': language, 'probability': .9}, 'qwen': {'language': qwen}}
        return {'start': 3., 'end': 4.5, 'status': 'generalist', 'strict_vad_speech': True, 'qwen': {'language': qwen},
                'previous_evidence': evidence, 'native_observations': []}

    def test_local_gap_without_an_independent_checker_is_reported_with_its_reasons(self):
        for language, reasons in (('no', ['qwen_cannot_name_language', 'no_word_time_aligner']),
                                  ('ta', ['qwen_cannot_name_language', 'no_word_time_aligner']),
                                  ('sv', ['no_word_time_aligner'])):
            with self.subTest(language=language):
                qwen = language if language == 'sv' else None
                routing = {'units': [self.local_unit(language, qwen)], 'strict_speech': [{'start': 3., 'end': 4.}]}
                unavailable = []
                self.assertEqual(list(short_gaps.locally_supported_gaps(routing, [], unavailable)), [])
                self.assertEqual([(u['language'], u['status'], u['reasons']) for u in unavailable],
                                 [(language, 'witness_unavailable', reasons)])

    def test_qwen_language_with_a_disagreeing_qwen_is_neither_checked_nor_reported(self):
        routing = {'units': [self.local_unit('de', 'fr')], 'strict_speech': [{'start': 3., 'end': 4.}]}
        unavailable = []
        self.assertEqual(list(short_gaps.locally_supported_gaps(routing, [], unavailable)), [])
        self.assertEqual(unavailable, [])

    def test_reports_reach_the_plan_without_any_model_call(self):
        worker, models = Mock(), Mock()
        routing = {'units': [self.local_unit('no')], 'strict_speech': [{'start': 3., 'end': 4.}], 'speech': []}
        plan = {}
        with tempfile.TemporaryDirectory() as folder:
            short_gaps.recover_short_gaps(worker, {'id': 1}, Path('m'), models, 'cpu', Path('a.wav'), routing, [], plan, folder)
        self.assertEqual([(c['language'], c['status']) for c in plan['short_gap_checks']], [('no', 'witness_unavailable')])
        models.qwen.assert_not_called()
        worker.read_language_region.assert_not_called()

    def test_short_gap_without_qwen_support_records_the_reason(self):
        gap = {'start': 1., 'end': 2., 'language': 'nn'}
        with patch.object(short_gaps, 'short_gaps', return_value=[gap]), \
                patch.object(short_gaps, 'recover_locally_supported_gaps'):
            plan = {}
            short_gaps.recover_short_gaps(Mock(), {'id': 1}, None, Mock(), 'cpu', None, {}, [], plan, None)
        self.assertEqual(plan['short_gap_checks'], [{**gap, 'status': 'witness_unavailable', 'reasons': ['qwen_cannot_name_language']}])


class SwitchWordReader(unittest.TestCase):
    def test_a_paused_specialist_is_reported_not_called_unclear(self):
        u = {'start': 4., 'end': 12., 'language': 'en', 'status': 'generalist'}
        scope = {'start': 0., 'end': 16., 'center': 8., 'current_boundary': None}
        admitted = lambda language: {'status': 'candidate', 'language': language, 'whisper': {'probability': .95}}
        proposal = switches.choose_boundary(scope, 'overlapping_windows', [7.75, 8.25], [admitted('en'), admitted('no')] * 2)

        def read(start, end, language):
            if language == 'no':
                read.unavailable.append({'language': 'no', 'reason': 'model_paused'})
            return []
        read.unavailable = []
        check = Mock()
        self.assertEqual(route_continuous([u], {'checks': [proposal]}, [{'start': 5., 'end': 11.}], read, check), [u])
        self.assertEqual(proposal['word_check_result'], 'reader_unavailable')
        self.assertEqual({item['reason'] for item in proposal['unavailable']}, {'model_paused'})
        check.assert_not_called()

    def test_word_reader_records_pause_and_missing_specialist(self):
        from language_switch_words import word_reader
        worker, models = Mock(), Mock()
        with tempfile.TemporaryDirectory() as folder, \
                patch('model_pause.require', side_effect=ModelPaused('NB-Whisper är pausad')):
            read = word_reader(worker, {'id': 1}, Path('m'), models, 'cpu', Path('a.wav'), folder)
            self.assertEqual(read(1., 2., 'no'), [])
            self.assertEqual(read(1., 2., 'xx'), [])
        self.assertEqual([item['reason'] for item in read.unavailable], ['model_paused', 'no_specialist'])
        worker.read_language_region.assert_not_called()


class TimingLanguageRecheck(unittest.TestCase):
    def recheck(self, language, probability):
        import speech_inventory
        worker, models = Mock(), Mock()
        worker.SourceQualityError = type('SourceQualityError', (Exception,), {})
        worker.whisper_language_batch.return_value = [{'language': language, 'probability': probability}]
        region = {'start': 1., 'end': 3., 'owner_start': 1., 'owner_end': 3., 'language': 'en', 'reader': dict(READERS['en'])}
        job = {'id': 1, 'language_routing': {'speech': [{'start': 1., 'end': 3.}], 'strict_speech': [{'start': 1., 'end': 3.}]}}
        record = {}
        result = speech_inventory.recheck_timing_language(worker, job, None, models, 'cpu', None, region, Path('c.wav'), record, [], 50)
        return result, record['language_recheck'], models

    def test_every_refusal_keeps_its_reason_and_qwenless_languages_call_no_qwen(self):
        for language, probability, reason in (('no', .95, 'equivalent_check_missing'), ('nn', .95, 'equivalent_check_missing'),
                                              ('ta', .95, 'equivalent_check_missing'), ('de', .5, 'weak_language'),
                                              ('en', .95, 'same_specialist'), ('xx', .95, 'no_specialist')):
            with self.subTest(language=language):
                result, recheck, models = self.recheck(language, probability)
                self.assertIsNone(result)
                self.assertEqual((recheck['status'], recheck['reason']), ('unconfirmed', reason))
                models.qwen.assert_not_called()


if __name__ == '__main__':
    unittest.main()
