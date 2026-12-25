from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

import short_gaps as gaps
from chinese_reader import observed_switches
from language_readers import GENERALIST, reader_for, timed_rows
from unread_speech import read_unread_speech
from language_regions import regions, unread_speech_regions
from speech_coverage import audit, for_target
from test_e5_coverage import span, cue


class LanguageCoverage(TestCase):
    def test_only_the_routed_reader_can_override_a_hint(self):
        for hint, actual, fallback in [('sv', 'en', True), ('zh', 'yue', False), ('yue', 'zh', False)]:
            unit = span(10, 14, language=hint, status='generalist' if fallback else 'candidate')
            reading = dict(text='hello', items=[span(0, 4, language=actual, text='hello')],
                           native_language_items=not fallback, generalist_language_items=fallback)
            region = dict(unit, reader=GENERALIST if fallback else reader_for(hint))
            rows = timed_rows(reading, region)
            routing = dict(strict_speech=[span(10, 14)], units=[unit])
            self.assertEqual(rows[0]['source_language'], actual)
            self.assertFalse(unread_speech_regions([unit], rows, 20))
            self.assertFalse(audit(routing, {}, rows)['gaps'])
            legacy = dict(rows[0])
            del legacy['routed_language']
            self.assertTrue(audit(routing, {}, [legacy])['gaps'])
            wrong = [dict(rows[0], source_reader='different')]
            self.assertTrue(unread_speech_regions([unit], wrong, 20))
            self.assertTrue(audit(routing, {}, wrong)['gaps'])
            if fallback:
                self.assertTrue(audit(dict(strict_speech=[dict(unit, status='candidate')]), {}, rows)['gaps'])

    def test_known_speaker_survives_empty_and_successful_retry(self):
        unit = span(1, 2, language='fr', speaker_id='A', status='candidate')
        other = dict(unit, speaker_id='B', start=3, end=4)
        self.assertEqual([r['speaker'] for r in regions([unit, other], 5)], ['A', 'B'])
        for empty in (True, False):
            plan, rows = dict(readings=[]), []
            w = Mock(SourceQualityError=ValueError)
            w.read_language_region.return_value = (dict(text='', items=[]) if empty else
                dict(text='Bonjour.', items=[span(.5, 1.5, text='Bonjour.')]))
            read_unread_speech(w, {'id': 1}, None, Mock(), 'cpu', None, [unit], rows, plan, Path('/tmp'), 5)
            result = audit(dict(strict_speech=[unit]), plan, rows)
            self.assertTrue(result['intervals'][0]['attempts'])
            if empty:
                self.assertEqual(result['gaps'][0]['reason'], 'empty')
            else:
                self.assertEqual(rows[0]['speaker'], 'A')
                self.assertFalse(result['gaps'])

    def test_switch_does_not_replace_other_speakers(self):
        a = span(1, 2, language='fr', speaker='A')
        b = span(1, 2, language='zh', speaker='B')
        rec = dict(b, owner_start=1, owner_end=2, reader=reader_for('zh'),
                   reading=dict(language_observations=[span(0, 1, language='en')]))
        routing = dict(units=[a, b], strict_speech=[span(1, 2)], observed_switches=list(observed_switches([rec])))
        for voice in ('B', None):
            routing['observed_switches'][0]['speaker'] = voice
            missing = audit(routing, {}, [cue(1, 2, 'en', speaker='B')])['gaps']
            self.assertIn(('A', 'fr'), {(r['speaker'], r['language']) for r in missing})

    def test_only_short_spaces_straddling_retained_words_are_margins(self):
        rows = [cue(0, 1, 'en'), cue(1.1, 2, 'fr')]
        routing = dict(strict_speech=[span(0, 2)], units=[span(0, 1, language='en'), span(1.1, 2, language='fr')])
        result = audit(routing, {}, rows)
        self.assertFalse(result['gaps'])
        self.assertEqual(result['intervals'][1]['between_words'], [(1., 1.1)])
        self.assertTrue(audit(routing, {}, rows[0:1])['gaps'])
        self.assertTrue(audit(routing, {}, [rows[0], dict(rows[1], speaker='B')])['gaps'])

    def test_interior_switch_has_room_without_changing_original_words(self):
        for device in ('cpu', 'nvidia-cuda', 'cloud-vast'):
            for agrees in (True, False):
                reading = dict(text='你好 世界', items=[span(0, .7, text='你好', language='zh'),
                               span(1.3, 2, text='世界', language='zh')], native_language_items=True,
                               alignment='qwen3-forced-aligner', preserve_word_boundaries=True,
                               language_observations=[span(.7, 1.3, language='en')])
                region = span(10, 12, language='zh', speaker='A', reader=reader_for('zh'),
                              owner_start=10, owner_end=12)
                rows = timed_rows(reading, region)
                self.assertEqual([r['source'] for r in rows], ['你好', '世界'])
                original = [dict(w) for r in rows for w in r['asr_words']]
                switches = list(observed_switches([dict(region, reading=reading)]))
                routing = dict(units=[region], strict_speech=[span(10, 12)], observed_switches=switches)
                plan = {}
                models, worker = Mock(), Mock(STANDARD_PIPELINE=False)
                models.qwen.return_value = dict(language='English', text='Hey!' if agrees else 'Bye!')
                decoded = dict(text='Hey!', items=[span(0, .6, text='Hey!')])
                with patch.object(gaps, 'read_window', return_value=decoded) as read:
                    gaps.recover_short_gaps(worker, dict(id=1), None, models, device, None, routing, rows, plan, '/tmp')
                    self.assertEqual(read.call_count, 1)
                self.assertEqual([w for r in rows if r['source_language']=='zh' for w in r['asr_words']], original)
                self.assertEqual(len(rows), 3 if agrees else 2)
                self.assertEqual(bool(audit(routing, plan, rows)['gaps']), not agrees)
                if agrees:
                    job = dict(language_routing=routing, language_reader_plan=plan)
                    for_target(job, 'sv', [dict(r, sv='text') for r in rows])
                    self.assertFalse(job['speech_coverage']['sv']['gaps'])


class BudgetReporting(TestCase):
    def test_specific_complement_failure_survives_reporting(self):
        from doubtful_report import coverage_section
        for reason in ('no_speech_support', 'music_without_strict_speech', 'shifted_duplicate', 'invalid_evidence'):
            unit = span(1, 2, language='es')
            plan = dict(complement_checks=[dict(unit, status='rejected', reason=reason)])
            result = audit(dict(speech=[unit]), plan, [])
            self.assertEqual(result['gaps'][0]['reason'], reason)
            self.assertNotIn('Unknown reason', coverage_section(dict(speech_coverage=dict(sv=result)), 'en'))

    def test_existing_words_are_reported_as_overlap(self):
        from doubtful_report import coverage_section
        obs = span(1, 2, language='en', previous_language='zh', origin='sensevoice-chinese')
        routing = dict(observed_switches=[obs], strict_speech=[span(1, 2)])
        rows, plan = [cue(1, 2, 'zh')], {}
        gaps.recover_short_gaps(Mock(), dict(id=1), None, Mock(), 'cpu', None, routing, rows, plan, '/tmp')
        report = audit(routing, plan, rows)
        self.assertEqual(report['gaps'][0]['reason'], 'overlap')
        html = coverage_section(dict(speech_coverage=dict(sv=report)), 'sv')
        self.assertIn('Befintlig replik överlappar', html)
        self.assertNotIn('Modellstöd saknas', html)

    def test_second_overlapping_candidate_does_not_count_as_selected(self):
        model = Mock()
        model.qwen.return_value = dict(language='English', text='Hey!')
        candidates = [span(1, 2, language='en', reader=reader_for('en')) for _ in range(2)]
        with patch.object(gaps, 'short_gaps', return_value=candidates), patch.object(
            gaps, 'read_window', return_value=dict(text='Hey!', items=[span(.1, .9, text='Hey!')])
        ) as read:
            plan = {}
            gaps.recover_short_gaps(Mock(STANDARD_PIPELINE=False), dict(id=1), None, model, 'cpu', None, {}, [], plan, '/tmp')
        stats = plan['budgets']['short']
        self.assertEqual(read.call_count, 1)
        self.assertEqual([stats[k] for k in ('possible','selected','performed','recovered')], [2,1,1,1])
        self.assertEqual(stats['skipped'][0]['reason'], 'already_recovered')

    def test_qwen_health_failure_preserves_every_skipped_interval(self):
        import cue_tails as tails
        worker = Mock(QWEN_TO_WHISPER={'french': 'fr'})
        worker.qwen_health.return_value = None
        jobs = [(None, span(i, i+1, asr_words=[]), None, None, dict(language='fr', reader=reader_for('fr')))
                for i in range(8)]
        job = {}
        with (patch.object(tails, 'plans', return_value=jobs), patch.object(tails, '_paused', return_value=False),
              patch.object(tails, 'witness_allowed', return_value=None)):
            self.assertEqual(tails.verify(worker, job, [], 'cpu'), [])
        stats = job['language_reader_plan']['budgets']['cue_tails']
        self.assertEqual((stats['selected'], stats['performed']), (0, 0))
        self.assertEqual({i['start'] for i in stats['skipped']}, set(range(8)))
        self.assertEqual(sum(r['reason']=='unavailable' for r in stats['skipped']), 6)
        worker.read_language_region.assert_not_called()
