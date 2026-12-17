import json
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import dev1_gap_words
from dev1_readers import READERS
from doubtful_report import gap_words_for_report, job_message, load_report, render_report_content
import worker


class GapWordReportTests(unittest.TestCase):
    def neighbor_evidence(self):
        gap = {'start': 10., 'end': 11., 'language': 'fr', 'reader': 'Franska specialisten',
               'words': [{'text': 'ce', 'start': 10.2, 'end': 10.35}],
               'qwen': {'start': 8., 'end': 13., 'language': 'French', 'text': 'Tout ce théâtre.',
                        'items': [{'text': 'ce', 'start': 3.18, 'end': 3.25}]}}
        row = {'start': 11.05, 'end': 12., 'source_language': 'fr', 'source': 'Tout ce théâtre.',
               'asr_words': [{'text': 'ce', 'start': 11.17, 'end': 11.25}]}
        return gap, row, {'status': 'complete', 'speech': [], 'strict_speech': []}

    def test_only_one_candidate_is_dropped_when_other_words_lack_neighbor_evidence(self):
        gap, row, routing = self.neighbor_evidence()
        other = {'text': 'non', 'start': 10.6, 'end': 10.77}
        gap['words'].append(other)
        original = deepcopy(gap)
        self.assertEqual(gap_words_for_report([gap], routing, [row]), [{**gap, 'words': [other]}])
        self.assertEqual(gap, original)

    def test_incomplete_or_conflicting_evidence_keeps_the_candidate(self):
        gap, row, routing = self.neighbor_evidence()
        inside = {'text': 'ce', 'start': 2.2, 'end': 2.32}
        for check, cue, speech in (
            (gap, row, {}),
            (gap, row, {**routing, 'speech': [{'start': 10.2, 'end': 10.3}]}),
            ({**gap, 'qwen': {**gap['qwen'], 'items': [inside, *gap['qwen']['items']]}}, row, routing),
            ({**gap, 'qwen': {**gap['qwen'], 'language': 'English'}}, row, routing),
            (gap, {**row, 'source': 'Tout le théâtre.'}, routing),
            (gap, {**row, 'asr_words': []}, routing),
        ):
            with self.subTest(check=check, cue=cue, speech=speech):
                self.assertEqual(gap_words_for_report([check], speech, [cue]), [check])

    def test_historical_report_and_queue_use_the_same_filtered_candidates(self):
        gap, row, routing = self.neighbor_evidence()
        quiet = {'kind': 'unverified_dialogue', 'start': 10., 'end': 11.}
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder)
            (config/'doubtful-lines').mkdir()
            (config/'source-transcripts').mkdir()
            saved = config/'doubtful-lines'/'job-7110.json'
            saved.write_text(json.dumps({'rows': [], 'gap_word_checks': [gap], 'no_speech_clips': [quiet]}))
            trace = config/'source-transcripts'/'job-7110.asr-trace.json'
            trace.write_text(json.dumps({'job_id': 7110, 'language_routing': routing, 'final': [row]}))
            original = saved.read_bytes()
            report = load_report(config, 7110)
            self.assertEqual(report['gap_word_checks'], [])
            self.assertEqual(report['no_speech_clips'], [quiet])
            self.assertEqual(job_message(config, {'id': 7110, 'message': 'Klar · 1 möjliga ord i luckor (se rapporten) · ljudpartiet förblir obekräftat'}),
                             'Klar · ljudpartiet förblir obekräftat')
            self.assertEqual(saved.read_bytes(), original)

    def test_gap_windows_cover_all_registered_primary_specialists(self):
        gap = {'start': 10., 'end': 11., 'status': 'unconfirmed_gap'}
        for language, reader in READERS.items():
            with self.subTest(language=language):
                left = {'start': 8., 'end': 10., 'owner_start': 8., 'owner_end': 10.,
                        'language': language, 'reader': reader}
                right = {**left, 'start': 11., 'end': 14., 'owner_start': 11., 'owner_end': 14.}
                only, = dev1_gap_words.gap_windows([gap], [left, right])
                self.assertEqual([window['reader'] for window in only[1]], [reader, reader])
                self.assertEqual((only[1][0]['owner_end'], only[1][1]['owner_start']), (10., 11.))
        shared = {**left, 'language': 'zh', 'reader': READERS['zh']}
        cantonese = {**right, 'language': 'yue', 'reader': READERS['yue']}
        self.assertEqual(list(dev1_gap_words.gap_windows([gap], [shared, cantonese])), [])

    def test_tamil_word_times_use_the_existing_aligner_on_the_jobs_device(self):
        gap = {'start': 10., 'end': 11., 'status': 'unconfirmed_gap'}
        left = {'start': 8., 'end': 10., 'owner_start': 8., 'owner_end': 10.,
                'language': 'ta', 'reader': READERS['ta']}
        right = {**left, 'start': 11., 'end': 14., 'owner_start': 11., 'owner_end': 14.}
        plan = {'regions': [left, right]}
        facade, models = Mock(), Mock()
        facade.JobCancelled = worker.JobCancelled
        facade.read_language_region.return_value = {'text': 'வணக்கம்', 'items': []}
        timed = {'text': 'வணக்கம்', 'items': [{'text': 'வணக்கம்', 'start': 2.2, 'end': 2.6}]}
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(dev1_gap_words, 'require') as require,
            patch.object(dev1_gap_words, 'align_result', return_value=timed) as align,
        ):
            dev1_gap_words.check_gap_words(facade, {'id': 42}, Path('m'), models, 'cloud-vast',
                                           Path('audio'), [gap], plan, folder)
        self.assertEqual([w['text'] for w in plan['gap_word_checks'][0]['words']], ['வணக்கம்'])
        self.assertEqual([call.args[3] for call in align.call_args_list], ['cloud-vast', 'cloud-vast'])
        self.assertEqual([call.kwargs['model_id'] for call in require.call_args_list], ['ctc-tamil-aligner']*2)
        models.qwen.assert_not_called()

    def test_single_character_candidate_requires_matching_detected_language(self):
        gap = {'start': 10., 'end': 11.}
        window = {'start': 8., 'end': 13., 'language': 'zh', 'reader': READERS['zh']}
        aligned = {'text': '你', 'alignment': 'qwen3-forced-aligner', 'native_language_items': True,
                   'preserve_word_boundaries': True}
        for code in ('zh', 'yue'):
            with self.subTest(code=code):
                reading = {**aligned, 'items': [{'text': '你', 'start': 2.2, 'end': 2.5, 'language': code}]}
                expected = ['你'] if code == 'zh' else []
                self.assertEqual([w['text'] for w in dev1_gap_words.gap_words(reading, window, gap)], expected)

    def test_only_agreeing_in_gap_words_are_reported_with_qwen_and_no_subtitle_rows(self):
        gap = {'start': 10., 'end': 11., 'status': 'unconfirmed_gap'}
        left = {'start': 8., 'end': 10., 'owner_start': 8., 'owner_end': 10.,
                'language': 'en', 'reader': READERS['en']}
        right = {**left, 'start': 11., 'end': 14., 'owner_start': 11., 'owner_end': 14.}
        job = {'id': 42}
        plan = job['language_reader_plan'] = {'regions': [left, right]}
        facade = Mock()
        facade.JobCancelled = worker.JobCancelled
        models = Mock()
        models.qwen.return_value = {'text': '<Now>', 'language': 'English', 'items': []}
        first = {'text': 'Earlier. Now.', 'items': [
            {'text': 'Earlier.', 'start': 1., 'end': 1.5},
            {'text': 'Now.', 'start': 2.2, 'end': 2.5}]}
        second = {'text': 'Now. Later.', 'items': [
            {'text': 'Now.', 'start': 2.25, 'end': 2.5},
            {'text': 'Later.', 'start': 3.2, 'end': 3.5}]}
        facade.read_language_region.side_effect = [first, second]
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(dev1_gap_words, 'require'),
            patch.object(dev1_gap_words, 'pcm_clip', return_value=(8., 13.)),
            patch.object(worker, 'DOUBTFUL_REPORTS', Path(folder) / 'doubtful-lines'),
        ):
            dev1_gap_words.check_gap_words(facade, job, Path('m'), models, 'cloud-vast',
                                           Path('audio'), [gap], plan, folder)
            worker.save_doubtful_report(job, 'm', [])
            result = load_report(folder, 42)
        self.assertEqual(result['rows'], [])
        self.assertEqual([word['text'] for word in result['gap_word_checks'][0]['words']], ['Now.'])
        self.assertTrue(all(call.args[3] == 'cloud-vast' for call in facade.read_language_region.call_args_list))
        page = render_report_content(json.loads(json.dumps(result)))
        self.assertIn('00:10.200', page)
        self.assertIn('&lt;Now&gt;', page)
        self.assertNotIn('Earlier.', page)

    def test_identical_words_with_nonoverlapping_times_give_no_candidate(self):
        self.assertEqual(dev1_gap_words.matching_words(
            [{'text': 'Now.', 'start': 10., 'end': 10.1}],
            [{'text': 'now', 'start': 10.2, 'end': 10.3}]), [])
