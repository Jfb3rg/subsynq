import json
import sys
import tempfile
import unittest
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import worker
import language_readers
import specialist_reread
import doubtful_report
import i18n
import models_card


class FakeModel:
    def __init__(self, text='Otra palabra.', probability=.9):
        self.text, self.probability, self.calls = text, probability, []

    def transcribe(self, clip, **options):
        self.calls.append((clip, options))
        words = [SimpleNamespace(word=w, start=i * .3, end=i * .3 + .25, probability=self.probability) for i, w in enumerate(self.text.split())]
        return iter([SimpleNamespace(text=self.text, avg_logprob=-.2, words=words)]), SimpleNamespace(language='es', language_probability=.95)


class SecondReaderTests(unittest.TestCase):
    def row(self):
        return {'id': 1, 'start': 3., 'end': 4., 'source': 'Palabra.', 'source_language': 'es', 'source_reader': 'whisper-spanish'}

    def job(self, media):
        return {'id': -740, 'media_path': str(media), 'language_reader_plan': {'status': 'complete', 'windows': [
            {'start': 0., 'end': 1., 'reader': None, 'skip_nonspeech': True},
            {'start': 1., 'end': 8., 'language': 'es', 'reader': dict(language_readers.READERS['es'])}]}}

    def run_reread(self, *, device='cpu', enabled=True, paused=False, model=None, load_error=None, rows=None):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            media = Path(temp) / 'media'
            media.touch()
            job, rows = self.job(media), rows or [self.row()]
            before = deepcopy(rows)
            stack.enter_context(patch.object(worker, 'STANDARD_PIPELINE', True))
            stack.enter_context(patch.object(worker, 'REREAD_ENABLED', True))
            stack.enter_context(patch.object(worker, 'SECOND_READER_ENABLED', enabled, create=True))
            stack.enter_context(patch.object(worker, 'SOURCE_VOTE_ENABLED', False, create=True))
            stack.enter_context(patch.object(worker.MODEL_JOB, 'device', device, create=True))
            for name in ('release_language_model_before_asr', 'release_cloud_gpu_memory', 'check_cancelled', 'update_job', 'trim_cpu_allocator', 'require_standard_device'):
                stack.enter_context(patch.object(worker, name))
            stack.enter_context(patch.object(worker, 'audio_map', return_value='0:a:0'))
            loader = stack.enter_context(patch.object(worker, 'reread_whisper', side_effect=load_error, return_value=model or FakeModel()))
            stack.enter_context(patch.object(worker, 'SequentialASRModels', return_value=Mock()))
            stack.enter_context(patch.object(worker, 'read_language_region', return_value={'text': 'Palabra.', 'items': [{'text': 'Palabra.', 'start': 2.1, 'end': 2.8}]}))
            def extract(command, **kwargs):
                Path(command[-1]).write_bytes(b'synthetic clip')
                return SimpleNamespace(returncode=0)
            stack.enter_context(patch('specialist_reread.subprocess.run', side_effect=extract))
            from model_pause import ModelPaused

            def require(config, *, model_id=None, name=None):
                if paused and model_id == 'whisper-large-v2':
                    raise ModelPaused('Whisper large-v2 är pausad.')
            stack.enter_context(patch('model_pause.require', side_effect=require))
            changed = worker.reread_flagged_rows(job, rows, [1])
            return job, rows, before, changed, loader

    def test_the_second_reading_is_recorded_and_changes_nothing_else(self):
        job, rows, before, changed, loader = self.run_reread(model=FakeModel('Otra palabra.'))
        self.assertEqual((changed, rows), ([], before))
        record = job['reread_rows'][0]
        self.assertEqual(len(record['readings']), 1)
        self.assertFalse(record['independent_confirmation'])
        second = record['second_reader']
        self.assertEqual((second['name'], second['text'], second['agrees']), ('whisper-large-v2', 'Otra palabra.', False))
        self.assertAlmostEqual(second['min_probability'], .9)
        loader.assert_called_once_with('large-v2')

    def test_it_is_read_with_the_rows_own_language_and_a_tight_clip(self):
        model = FakeModel('Palabra.')
        job, *_ = self.run_reread(model=model)
        options = model.calls[0][1]
        self.assertEqual((options['language'], options['temperature'], options['beam_size']), ('es', 0, 5))
        self.assertTrue(job['reread_rows'][0]['second_reader']['agrees'])

    def test_even_when_it_agrees_the_row_stays_unresolved_for_the_existing_rules(self):
        job, rows, *_ = self.run_reread(model=FakeModel('Palabra.'))
        self.assertEqual(specialist_reread.unresolved_specialist_rows(rows, job['reread_rows'], [1]), set())
        job2, rows2, *_ = self.run_reread(model=FakeModel('Otra.'))
        self.assertEqual(specialist_reread.unresolved_specialist_rows(rows2, job2['reread_rows'], [1]), set())

    def test_a_paused_model_a_rented_cpu_server_a_local_gpu_and_the_switch_all_skip_it(self):
        cases = {'paused': dict(paused=True), 'rented cpu server': dict(device='cloud-cpu-vast'), 'other device': dict(device='local-cuda'), 'switch off': dict(enabled=False)}
        for name, options in cases.items():
            with self.subTest(case=name):
                job, rows, before, changed, loader = self.run_reread(**options)
                loader.assert_not_called()
                second = job['reread_rows'][0].get('second_reader')
                if name == 'switch off':
                    self.assertIsNone(second)
                else:
                    self.assertTrue(second['skipped'])
                self.assertEqual(rows, before)

    def test_a_model_that_cannot_load_or_read_never_fails_the_job(self):
        job, rows, before, changed, _ = self.run_reread(load_error=RuntimeError('model saknas'))
        self.assertIn('model saknas', job['reread_rows'][0]['second_reader']['error'])
        self.assertEqual((changed, rows), ([], before))
        broken = Mock()
        broken.transcribe.side_effect = ValueError('trasigt klipp')
        job, *_ = self.run_reread(model=broken)
        self.assertIn('trasigt klipp', job['reread_rows'][0]['second_reader']['error'])

    def test_a_cancelled_job_is_never_swallowed(self):
        with self.assertRaises(worker.JobCancelled):
            self.run_reread(load_error=worker.JobCancelled('Jobbet avbröts.'))


class ReportTests(unittest.TestCase):
    ROW = {'id': 10, 'start': 38.1, 'end': 41.06, 'source': 'Most filmots, they lead.', 'sv': 'De flesta filmots.', 'reason': 'Osäker.'}
    SECOND = {'name': 'whisper-large-v2', 'text': 'Most flameouts, they leave <b>the</b> city.', 'agrees': False, 'min_probability': .54}

    def saved(self, job):
        with tempfile.TemporaryDirectory() as folder, patch.object(worker, 'DOUBTFUL_REPORTS', Path(folder)):
            worker.save_doubtful_report(job, '/extra/film.mp4', [dict(self.ROW)])
            return json.loads((Path(folder) / f"job-{job['id']}.json").read_text(encoding='utf-8'))

    def test_the_second_reading_is_added_to_the_report_from_either_place_the_job_keeps_it(self):
        for job in ({'id': 1, 'reread_rows': [{'id': 10, 'second_reader': self.SECOND}]},
                    {'id': 2, 'source_reread': {'readings': [{'id': 10, 'second_reader': self.SECOND}]}}):
            with self.subTest(job=job['id']):
                self.assertEqual(self.saved(job)['rows'][0]['second_reading'], self.SECOND)

    def test_a_skipped_or_failed_second_reading_and_other_rows_add_nothing(self):
        for job in ({'id': 3, 'reread_rows': [{'id': 10, 'second_reader': {'skipped': 'pausad'}}]},
                    {'id': 4, 'reread_rows': [{'id': 10, 'second_reader': {'error': 'x'}}]},
                    {'id': 5, 'reread_rows': [{'id': 11, 'second_reader': self.SECOND}]}, {'id': 6}):
            with self.subTest(job=job['id']):
                self.assertNotIn('second_reading', self.saved(job)['rows'][0])

    def test_the_report_shows_it_in_both_languages_as_help_only_and_escapes_the_text(self):
        report = {'media_name': 'film.mp4', 'rows': [{**self.ROW, 'second_reading': self.SECOND}]}
        for lang in ('sv', 'en'):
            html = doubtful_report.render_report_content(report, lang)
            self.assertIn(i18n.t('doubtful_second_reading', lang), html)
            self.assertIn(i18n.t('doubtful_second_note', lang), html)
            self.assertIn('flameouts', html)
            self.assertNotIn('<b>the</b>', html)
        self.assertNotIn(i18n.t('doubtful_second_reading', 'sv'), doubtful_report.render_report_content({'media_name': 'f', 'rows': [dict(self.ROW)]}, 'sv'))


class ModelsPageTests(unittest.TestCase):
    def test_large_v2_is_listed_as_the_second_reader_under_review_and_rereading(self):
        model = {'id': 'whisper-large-v2', 'kind': 'faster-whisper', 'name': 'large-v2', 'label': 'Whisper large-v2 (andra läsare)', 'size_gb': 2.9, 'state': 'present'}
        self.assertEqual(models_card._standard_function(model)[0], 4)
        for lang in ('sv', 'en'):
            self.assertNotEqual(i18n.t('models_function_second_reader', lang), 'models_function_second_reader')
        with patch.dict('os.environ', {'SUBSYNQ_PIPELINE': 'standard'}):
            html = models_card.render_model_groups([model], 'sv')
        self.assertIn(i18n.t('models_group_review', 'sv'), html)
        self.assertNotIn(i18n.t('models_group_inactive', 'sv'), html)


if __name__ == '__main__':
    unittest.main()
