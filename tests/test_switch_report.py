import copy
import hashlib
import wave
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']

import language_switch_report as switches
from region_routing import route
from language_inventory import METHOD
from doubtful_report import load_report, render_report_content
import worker


def admitted(language, probability=.95):
    return {'status': 'candidate', 'language': language, 'whisper': {'probability': probability}}


class SwitchReportTests(unittest.TestCase):
    def test_continuous_switch_needs_stable_word_edges_and_independent_languages(self):
        from language_switch_words import route_continuous
        from language_regions import regions

        unit = {'start': 4., 'end': 12., 'language': 'en', 'status': 'generalist'}
        speech = [{'start': 5., 'end': 7.94}, {'start': 8.06, 'end': 11.}]
        scope = {'start': 0., 'end': 16., 'center': 8., 'current_boundary': None}

        def replay(*, overlap=False, wrong_language=False, conflicting_word=False):
            proposal = switches.choose_boundary(scope, 'overlapping_windows', [7.75, 8.25],
                                                [admitted('en'), admitted('fr')]*2)
            report = {'status': 'complete', 'available_scopes': 1, 'elapsed_seconds': 0., 'checks': [proposal]}

            def word(text, start, end):
                return {'text': text, 'start': start, 'end': end}

            def read(start, end, language):
                if language == 'en':
                    return [{'asr_words': [word('Who', 7.3, 7.5), word('knows?', 7.5, 8.1 if overlap else 7.94)]}]
                first = 'Oui' if conflicting_word and start < 7.2 else 'Bien'
                return [{'asr_words': [word(first, 8.06, 8.2), word('sûr.', 8.2, 8.4)]}]

            def verify(requests, label):
                self.assertEqual(label, 'switch-routing')
                self.assertEqual([(r['start'], r['end']) for r in requests], [(4., 8.), (8., 12.)])
                languages = ('en', 'en') if wrong_language else ('en', 'fr')
                return [{**req, **admitted(lang)} for req,lang in zip(requests,languages)]

            report['budget'] = dict(recovered=0)
            source = switches.route_confirmed_pauses([unit], report, speech, verify)
            return route_continuous(source, report, speech, read, verify), report

        split, report = replay()
        self.assertEqual((report['budget']['recovered'], report['word_budget']['recovered']), (0, 1))
        self.assertEqual([(r['reader']['id'],r['start'],r['end']) for r in regions(split,16.)],
                         [('parakeet-en-v2',4.,8.), ('whisper-french',8.,12.)])
        self.assertTrue(all('text' not in unit for unit in split))
        self.assertIn('specialisternas ordtider', render_report_content({'rows': [], 'switch_report': report}))
        for option in ('overlap', 'wrong_language', 'conflicting_word'):
            with self.subTest(option=option):
                result, rejected = replay(**{option:True})
                self.assertEqual(result,[unit])
                self.assertNotIn('used_for_routing',rejected['checks'][0])

    def test_same_language_proposal_does_not_call_specialists(self):
        from language_switch_words import route_continuous

        unit = {'start': 4., 'end': 12., 'status': 'generalist', 'language': 'en'}
        scope = {'start': 0., 'end': 16., 'center': 8., 'current_boundary': None}
        proposal = switches.choose_boundary(scope, 'overlapping_windows', [7.75,8.25], [admitted('en')]*4)
        read, check = Mock(), Mock()
        self.assertEqual(route_continuous([unit],{'checks':[proposal]},[{'start':5.,'end':11.}],read,check),[unit])
        read.assert_not_called()
        check.assert_not_called()

    def test_exact_paired_readings_split_only_an_unconfirmed_speech_interval(self):
        from language_regions import regions

        unit = {'start': 4., 'end': 12., 'language': 'en', 'status': 'generalist'}
        scope = {'start': 0., 'end': 16., 'center': 8., 'current_boundary': None}
        proposed = switches.choose_boundary(scope, 'pause', [8.], [admitted('en'), admitted('fr')])
        report = {'status': 'complete', 'available_scopes': 1, 'elapsed_seconds': 0., 'checks': [proposed]}
        speech = [{'start': 5., 'end': 7.6}, {'start': 8.4, 'end': 11.}]

        def verify(requests, label):
            self.assertEqual(label, 'switch-routing')
            self.assertEqual([(r['context_start'], r['context_end']) for r in requests], [(4., 8.), (8., 12.)])
            return [{**request, **admitted(lang), 'vad_missed': True} for request, lang in zip(requests, ('en', 'fr'))]

        report['budget'] = dict(recovered=0)
        result = switches.route_confirmed_pauses([unit], report, speech, verify)
        self.assertEqual(report['budget']['recovered'], 1)
        planned = regions(result, 16.)
        self.assertEqual([(r['reader']['id'], r['owner_start'], r['owner_end']) for r in planned],
                         [('parakeet-en-v2', 4., 8.), ('whisper-french', 8., 12.)])
        self.assertEqual((planned[0]['end'], planned[1]['start']), (8., 8.))
        self.assertTrue(all(not r.get('no_vad') for r in planned))
        self.assertEqual(unit['status'], 'generalist')
        self.assertIn('Bekräftad gräns användes', render_report_content({'rows': [], 'switch_report': report}))

    def test_report_only_when_cut_crosses_speech_or_previous_language_is_confirmed(self):
        unit = {'start': 4., 'end': 12., 'language': 'en', 'status': 'generalist'}
        scope = {'start': 0., 'end': 16., 'center': 8., 'current_boundary': None}
        proposed = switches.choose_boundary(scope, 'pause', [8.], [admitted('en'), admitted('fr')])
        report = {'checks': [proposed]}
        speech = [{'start': 5., 'end': 7.6}, {'start': 8.4, 'end': 11.}]
        verify = Mock()
        for checked, spans, method in (
                (unit, [{'start': 5., 'end': 11.}], 'pause'),
                ({**unit, 'status': 'candidate'}, speech, 'pause'),
                (unit, speech, 'overlapping_windows'),
                ({**unit, 'native_observations': [{'start':8.4,'end':11.,'language':'es','language_probability':.9}]},
                 speech, 'pause')):
            with self.subTest(checked=checked, spans=spans, method=method):
                proposed['method'] = method
                self.assertEqual(switches.route_confirmed_pauses([checked], report, spans, verify), [checked])
        verify.assert_not_called()
        proposed['method'] = 'pause'
        verify.side_effect = lambda requests, _: [{**request, **admitted('en')} for request in requests]
        self.assertEqual(switches.route_confirmed_pauses([unit], report, speech, verify), [unit])
        self.assertNotIn('used_for_routing', proposed)

    def test_known_language_switch_can_span_a_pause_but_stays_bounded(self):
        left = {'start': 29.912, 'end': 34.632, 'language': 'es', 'status': 'candidate'}
        right = {'start': 40.58, 'end': 52.58, 'language': 'en', 'status': 'candidate'}
        scope, = switches.switch_scopes([left, right], 129.07975)
        self.assertAlmostEqual(scope['center'], 37.606)
        self.assertEqual(scope['end'] - scope['start'], 16.)
        self.assertFalse(switches.switch_scopes([left, {**right, 'start': 43.}], 129.07975))
        self.assertFalse(switches.switch_scopes([left, {**right, 'language': 'es'}], 129.07975))

    def test_report_does_not_present_unread_english_as_confirmed_dialogue(self):
        report = {'rows': [], 'no_speech_clips': [{'kind': 'english_unread', 'start': 112.98, 'end': 113.56}]}
        html = render_report_content(report)
        self.assertIn('Möjligt engelskt tal utan undertext', html)
        self.assertIn('Parakeets omläsning inte gav någon användbar replik', html)

    def test_legacy_report_and_queue_use_speech_inside_each_gap(self):
        import json
        from doubtful_report import job_message

        unsupported = {'kind': 'english_unread', 'start': 112.98, 'end': 113.56}
        supported = {'kind': 'english_unread', 'start': 115.06, 'end': 115.52}
        preserved = {'kind': 'unverified_dialogue', 'start': 118., 'end': 119.}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'doubtful-lines').mkdir()
            (root/'source-transcripts').mkdir()
            (root/'doubtful-lines'/'job-7107.json').write_text(json.dumps({
                'rows': [], 'no_speech_clips': [unsupported, supported, preserved]}))
            (root/'source-transcripts'/'job-7107.asr-trace.json').write_text(json.dumps({
                'language_routing': {'strict_speech': [{'start': 113.5, 'end': 114.2},
                                                        {'start': 115.08, 'end': 115.48}]}}))
            saved = load_report(root, 7107)
            self.assertEqual(saved['no_speech_clips'], [preserved, {**supported, 'speech_evidence': 'strict_vad'}])
            message = job_message(root, {'id': 7107, 'message': (
                'Klar · 2 ljudpartier med möjlig engelska gav ingen användbar replik vid omläsning (se rapporten)')})
        self.assertIn('1 engelskt ljudparti med möjligt tal', message)
        self.assertNotIn('2 ljudpartier', message)

    def test_silence_is_not_a_switch_when_both_sides_agree(self):
        scope = {'start': 0., 'end': 16., 'center': 8., 'current_boundary': None}
        mode, points = switches.probe_points(scope, [(2., 6.), (10., 14.)])
        self.assertEqual((mode, points), ('pause', [8.]))
        result = switches.choose_boundary(scope, mode, points, [admitted('es'), admitted('es')])
        self.assertEqual(result['status'], 'unclear')

    def test_continuous_speech_reports_a_unique_confirmed_change(self):
        units = [
            {'start': 0., 'end': 8., 'language': 'en', 'status': 'candidate'},
            {'start': 8., 'end': 16., 'language': 'de', 'status': 'candidate'},
        ]
        original = copy.deepcopy(units)

        def check(flanks, label):
            self.assertEqual(label, 'switch-report')
            self.assertEqual(len(flanks), 10)
            return [admitted('en' if i % 2 == 0 or x['start'] < 8. else 'de')
                    for i, x in enumerate(flanks)]

        with patch.object(switches, 'short_speech', return_value=[(1., 15.)]):
            report = switches.collect(worker, {'id': 42}, Path('pcm'), units, 16., check)
        self.assertEqual(units, original)
        result, = report['checks']
        self.assertEqual((result['method'], result['time']), ('overlapping_windows', 8.))
        self.assertEqual([side['language'] for side in result['sides']], ['en', 'de'])

    def test_conflicting_direction_leaves_the_boundary_unclear(self):
        scope = {'start': 0., 'end': 16., 'center': 8., 'current_boundary': 8.}
        answers = [admitted('en'), admitted('fr'), admitted('fr'), admitted('en')]
        result = switches.choose_boundary(scope, 'overlapping_windows', [7.5, 8.5], answers)
        self.assertEqual(result['status'], 'unclear')
        self.assertNotIn('sides', result)

    def test_diagnostic_failure_keeps_completed_specialist_plan(self):
        facade = Mock()
        facade.STANDARD_PIPELINE = True
        facade.CONFIG = "/config"
        facade.JobCancelled = worker.JobCancelled
        models = Mock()
        models.qwen.return_value = [{'language': 'en'}]
        facade.whisper_language_batch.return_value = [{'language': 'en', 'probability': .99}]
        facade.routing_speech_spans.return_value = [{'start': 0., 'end': 6.}]
        job = {'id': 42}
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / 'whole-selected-track.wav'
            with wave.open(str(audio), 'wb') as track:
                track.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                track.writeframes(b'\0' * 2 * 16000 * 6)
            mapped = {'method': METHOD, 'status': 'complete', 'generator_exhausted': True,
                      'transcribe_calls': 1, 'input_scope': 'entire_selected_audio_track', 'duration_seconds': 6.,
                      'audio_sha256': hashlib.sha256(audio.read_bytes()).hexdigest(),
                      'language_observations': []}
            with patch.object(switches, 'collect', side_effect=RuntimeError('report only')) as collect:
                # The ordinary recovery path supplies primary, even when it is empty.
                route(facade, job, 'test.mkv', models, 'cpu', mapped, folder, primary=[])
                collect.assert_not_called()
                regions, _ = route(facade, job, 'test.mkv', models, 'cpu', mapped, folder)
                collect.assert_called_once()
        self.assertEqual([x['reader']['id'] for x in regions], ['parakeet-en-v2'])
        self.assertEqual(job['language_routing']['status'], 'complete')
        self.assertEqual(job['language_routing']['switch_report']['status'], 'unavailable')

    def test_report_saves_crossing_lines_once_and_escapes_source_text(self):
        scope = {'start': 0., 'end': 16., 'center': 8., 'current_boundary': 8.25}
        proposed = switches.choose_boundary(scope, 'pause', [8.], [admitted('en'), admitted('fr')])
        report = {'status': 'complete', 'available_scopes': 1, 'elapsed_seconds': 2.5, 'checks': [proposed]}
        job = {'id': 42, 'language_routing': {'switch_report': report}}
        existing = [
            {'id': 1, 'start': 3., 'end': 4., 'source': 'Before'},
            {'id': 2, 'start': 7., 'end': 9., 'source': '<crossing>'},
            {'id': 3, 'start': 10., 'end': 11., 'source': 'Après'},
        ]
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(worker, 'DOUBTFUL_REPORTS', Path(folder) / 'doubtful-lines'):
                worker.save_doubtful_report(job, 'test.mkv', [], source_rows=existing)
            stored = load_report(folder, 42)
        self.assertEqual(stored['rows'], [])
        rendered = render_report_content(stored)
        self.assertIn('Extra körtid 2.50 s.', rendered)
        self.assertIn('Jobbets språkindelning omkring 00:08.250', rendered)
        self.assertIn('Repliker över gränsen', rendered)
        self.assertEqual(rendered.count('&lt;crossing&gt;'), 1)
        self.assertNotIn('<crossing>', rendered)
        self.assertNotIn('rows', proposed['sides'][0])
