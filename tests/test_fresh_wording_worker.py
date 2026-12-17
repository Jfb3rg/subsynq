from pipeline_profiles import classic_pipeline
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai', '/app/tools']
import i18n
import model_manager
import model_pause
import models_card
import worker
from specialist_translation import TranslationRejected, FRESH_ATTEMPTS
from test_cloud_models import build, bootstrap_of


def stop(text):
    return {'response': text, 'done_reason': 'stop'}


class RetryTranslationTests(unittest.TestCase):
    ROWS = [{'id': 7, 'start': 1.1, 'end': 2.3, 'source': 'Thank you.'}]

    def run_retry(self, other, *, name='gemma3:12b', paused=False):
        requests = []

        def model(request):
            requests.append(request)
            if request['model'] == 'gemma4:12b':
                return stop('{"language":"en"}')
            if request['model'] == name:
                return other(request)
            return stop('Tack.')

        def pause(config, *, model_id=None, name=None):
            if paused and name == 'gemma3:12b':
                raise model_pause.ModelPaused('Gemma 3 är pausad.')
        with patch.object(worker, 'MODEL_NAME', 'gemma4:12b'), patch.object(worker, 'ALTERNATIVE_MODEL_NAME', name), \
                patch.object(worker, 'call_ollama', side_effect=model), patch.object(worker, 'check_cancelled'), \
                patch.object(model_pause, 'require', side_effect=pause):
            try:
                return worker.translate_specialist({'id': -9}, self.ROWS, refused={7: ['Tack.']}), requests
            except Exception as error:
                error.requests = requests
                raise

    @classic_pipeline
    def test_a_repeated_text_goes_on_to_the_second_translator_after_the_first_ran_out(self):
        rows, requests = self.run_retry(lambda request: stop('Tack, tack.'))
        self.assertEqual(rows[0]['sv'], 'Tack, tack.')
        self.assertEqual(rows[0]['translation_context']['fresh_wording'], {'model': 'gemma3:12b', 'attempts': 1})
        asked = [request['model'] for request in requests]
        self.assertEqual(asked.count('translategemma:12b'), 1 + FRESH_ATTEMPTS)
        self.assertEqual(asked.count('gemma3:12b'), 1)

    @classic_pipeline
    def test_the_second_translator_is_only_asked_for_a_wording_never_for_a_judgment(self):
        _, requests = self.run_retry(lambda request: stop('Tack, tack.'))
        asked = next(request for request in requests if request['model'] == 'gemma3:12b')
        self.assertNotIn('format', asked)
        self.assertNotIn('system', asked)
        self.assertIn('Please translate the following English text into Swedish', asked['prompt'])

    @classic_pipeline
    def test_a_paused_second_translator_is_skipped_and_never_cancels_the_job(self):
        rows, requests = self.run_retry(lambda request: stop('Tack, tack.'), paused=True)
        self.assertNotIn('gemma3:12b', [request['model'] for request in requests])
        self.assertTrue(rows[0]['translation_context']['fresh_wording']['exhausted'])

    @classic_pipeline
    def test_a_second_translator_that_is_not_installed_is_skipped(self):
        def missing(request):
            raise RuntimeError('Översättningsmotorn svarade HTTP 404: model not found')
        rows, requests = self.run_retry(missing)
        self.assertEqual([request['model'] for request in requests].count('gemma3:12b'), 1)
        self.assertTrue(rows[0]['translation_context']['fresh_wording']['exhausted'])

    @classic_pipeline
    def test_a_cancelled_job_is_never_swallowed_by_the_second_translator(self):
        def cancelled(request):
            raise worker.JobCancelled('Jobbet avbröts.')
        with self.assertRaises(worker.JobCancelled):
            self.run_retry(cancelled)

    @classic_pipeline
    def test_the_translator_itself_is_never_listed_twice(self):
        rows, requests = self.run_retry(lambda request: stop('Tack.'), name='translategemma:12b')
        self.assertEqual([request['model'] for request in requests].count('translategemma:12b'), 1 + FRESH_ATTEMPTS)
        self.assertTrue(rows[0]['translation_context']['fresh_wording']['exhausted'])


OLD = 'Du får se den lilla hamnen.'
NEW = 'Du ska få se den lilla hamnen.'
ROWS = [{'id': n, 'start': n * 3.0, 'end': n * 3.0 + 2.5, 'source': f'This is sentence number {n}.', 'sv': f'Det här är mening nummer {n}.'}
        for n in range(20)]
ROWS[5] = dict(ROWS[5], source='You will get to see the little harbour.', sv=OLD)


class CandidateWordingsInStandardTests(unittest.TestCase):
    def run_rows(self, answers, job=None, *, ids=(5,), rows=None):
        records, requests = [], []

        def call(request):
            requests.append(request)
            answer = answers(request) if callable(answers) else answers
            if isinstance(answer, Exception):
                raise answer
            return stop(answer)
        job = job if job is not None else {'id': 1, 'audio_choice': {'language': 'en'}, '_refused_wordings': {'sv:5': [OLD]}}
        with patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'ALTERNATIVE_MODEL_NAME', 'gemma3:12b'), \
                patch.object(worker, 'SPECIALIST_TRANSLATION_MODEL', 'translategemma:12b'), \
                patch.object(worker, 'check_cancelled'), patch.object(worker, 'call_ollama', side_effect=call), \
                patch.object(model_pause, 'require'):
            result = worker.candidate_wordings(job, [dict(row) for row in (rows or ROWS)], set(ids), record=records.append)
        return result, requests, records, job

    def test_the_first_candidate_round_asks_the_other_model_family_with_sampling(self):
        result, requests, records, _ = self.run_rows(NEW)
        self.assertEqual(result[5]['sv'], NEW)
        self.assertEqual([row['sv'] for row in result if row['id'] != 5], [row['sv'] for row in ROWS if row['id'] != 5])
        self.assertEqual(requests[0]['model'], 'gemma3:12b')
        self.assertEqual((requests[0]['options']['temperature'], requests[0]['options']['top_p']), (0.8, 0.95))
        self.assertTrue(requests[0]['prompt'].endswith(ROWS[5]['source']))
        self.assertEqual(records[0]['changes'], [{'id': 5, 'before': OLD, 'after': NEW}])
        self.assertEqual(records[0]['models'], {5: 'gemma3:12b'})

    def test_the_next_round_for_the_same_row_starts_with_the_other_translator_and_new_seeds(self):
        job = {'id': 1, 'audio_choice': {'language': 'en'}, '_refused_wordings': {'sv:5': [OLD]}}
        _, first, _, job = self.run_rows(NEW, job)
        job['_refused_wordings']['sv:5'].append(NEW)
        _, second, records, _ = self.run_rows('En tredje formulering.', job)
        self.assertEqual(second[0]['model'], 'translategemma:12b')
        self.assertNotEqual(first[0]['options']['seed'], second[0]['options']['seed'])
        self.assertEqual(records[0]['models'], {5: 'translategemma:12b'})

    def test_a_wording_already_refused_for_the_row_is_never_taken_back(self):
        result, requests, records, _ = self.run_rows(OLD.upper())
        self.assertEqual(result[5]['sv'], OLD)
        self.assertEqual(records[0]['changes'], [])
        self.assertEqual(len(requests), 2 * FRESH_ATTEMPTS)

    def test_a_missing_second_translator_falls_back_to_the_first_and_keeps_asking_later(self):
        def answers(request):
            return RuntimeError('model not found') if request['model'] == 'gemma3:12b' else NEW
        result, requests, records, job = self.run_rows(answers)
        self.assertEqual(result[5]['sv'], NEW)
        self.assertEqual([request['model'] for request in requests], ['gemma3:12b', 'translategemma:12b'])
        self.assertNotIn('_candidate_unavailable', job)

    def test_the_language_of_the_row_comes_from_the_verified_language_of_the_file(self):
        import hashlib
        rows = [dict(row) for row in ROWS]
        rows[5] = dict(rows[5], source='Tu verras le petit port.')
        job = {'id': 1, 'audio_choice': {'language': 'en'}, '_refused_wordings': {'sv:5': [OLD]},
               '_standard_translation_languages': {5: {'source_sha256': hashlib.sha256(rows[5]['source'].encode()).hexdigest(), 'language': 'fr'}}}
        _, requests, _, _ = self.run_rows(NEW, job, rows=rows)
        self.assertIn('French (fr) to Swedish (sv)', requests[0]['prompt'])

    def test_the_reviews_remark_about_the_row_reaches_the_helper(self):
        records, requests = [], []
        job = {'id': 1, 'audio_choice': {'language': 'en'}, '_refused_wordings': {'sv:5': [OLD]}}

        def call(request):
            requests.append(request)
            return stop(NEW)
        with patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'ALTERNATIVE_MODEL_NAME', 'gemma3:12b'), \
                patch.object(worker, 'SPECIALIST_TRANSLATION_MODEL', 'translategemma:12b'), patch.object(worker, 'check_cancelled'), \
                patch.object(worker, 'call_ollama', side_effect=call), patch.object(model_pause, 'require'):
            worker.candidate_wordings(job, [dict(row) for row in ROWS], {5}, record=records.append, reasons={5: 'Ordet "lilla" är fel.', 6: 'Annan rad.'})
        self.assertIn('Ordet "lilla" är fel.', requests[0]['prompt'])
        self.assertNotIn('Annan rad.', requests[0]['prompt'])

    def test_standard_runs_the_step_although_the_old_candidate_switch_is_off(self):
        with patch.object(worker, 'CANDIDATE_ENABLED', False):
            result, requests, records, _ = self.run_rows(NEW)
        self.assertEqual(result[5]['sv'], NEW)
        self.assertEqual(requests[0]['model'], 'gemma3:12b')
        self.assertEqual(records[0]['stage'], 'candidate_wording')

    def test_ordinary_pipeline_still_obeys_the_switch(self):
        with patch.object(worker, 'STANDARD_PIPELINE', False), patch.object(worker, 'CANDIDATE_ENABLED', False), \
                patch.object(worker, 'check_cancelled'), patch.object(worker, 'call_ollama') as model:
            result = worker.candidate_wordings({'id': 1, 'audio_choice': {'language': 'en'}}, [dict(row) for row in ROWS], {5})
        model.assert_not_called()
        self.assertEqual(result, ROWS)

    def test_a_language_nobody_lists_leaves_the_row_alone_and_says_so(self):
        job = {'id': 1, 'audio_choice': {'language': 'xx'}, '_refused_wordings': {'sv:5': [OLD]}}
        result, requests, records, _ = self.run_rows(NEW, job)
        self.assertEqual((result, requests, records[0]['stage']), (ROWS, [], 'candidate_skipped'))

    def test_a_wording_with_a_verified_defect_keeps_the_old_text(self):
        result, _, records, _ = self.run_rows('Du får se den Привет hamnen.')
        self.assertEqual(result[5]['sv'], OLD)
        self.assertEqual(records[0]['reverted'], [5])


class CloudAndCatalogueTests(unittest.TestCase):
    def test_a_rented_server_fetches_the_second_translator_in_the_background(self):
        with patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'ALTERNATIVE_MODEL_NAME', 'gemma3:12b'):
            optional = worker.cloud_optional_models()
        self.assertIn('gemma3:12b', optional)
        script = bootstrap_of(build(['translategemma:12b', 'gemma4:12b'], optional_models=optional))
        self.assertIn('nohup ollama pull gemma3:12b', script)
        self.assertIn('SUBSYNQ_CLOUD_OLLAMA_MODELS=translategemma:12b,gemma4:12b ', script)

    def test_ordinary_pipeline_asks_for_no_extra_model(self):
        with patch.object(worker, 'STANDARD_PIPELINE', False), patch.object(worker, 'ALTERNATIVE_MODEL_NAME', 'gemma3:12b'):
            self.assertNotIn('gemma3:12b', worker.cloud_optional_models())

    def test_it_is_on_the_models_page_under_translation_with_text_in_both_languages(self):
        model = {'id': 'gemma3-alternative', 'kind': 'ollama', 'role': 'alternative', 'name': 'gemma3:12b',
                 'label': 'Gemma 3 12B (alternativa översättningar)', 'size_gb': 8.2, 'state': 'present'}
        translate = {'id': 'some-translator', 'kind': 'ollama', 'role': 'translation', 'name': 'some-translator:12b',
                     'label': 'Some translator 12B', 'size_gb': 8.1, 'state': 'present'}
        self.assertEqual(models_card._standard_function(model)[:2], (3, 1))
        self.assertGreater(models_card._standard_function(model)[:2], models_card._standard_function(translate)[:2])
        for lang in ('sv', 'en'):
            self.assertNotEqual(i18n.t('models_function_alternative', lang), 'models_function_alternative')
        with patch.dict('os.environ', {'SUBSYNQ_PIPELINE': 'standard'}):
            html = models_card.render_model_groups([translate, model], 'sv')
        self.assertEqual(html.count('<h3>'), 1)
        self.assertIn(f'<h3>{i18n.t("models_group_translation_review", "sv")}</h3>', html)
        self.assertEqual(html.count("class='mcard'"), 2)
        self.assertIn('/models/pause', html)

    def test_the_catalogue_names_it_for_its_role(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'models.json').write_text(json.dumps({'models': [
                {'id': 'gemma3-alternative', 'kind': 'ollama', 'role': 'alternative', 'name': 'gemma3:12b', 'label': 'Gemma 3', 'size_gb': 8.2}]}))
            self.assertEqual(model_manager.configured_name('alternative', 'x:1', folder), 'gemma3:12b')
        self.assertEqual(model_manager.configured_name('alternative', 'gemma3:12b', '/nonexistent'), 'gemma3:12b')

    def test_the_standard_preparation_no_longer_adds_a_second_translator_and_leaves_other_choices_alone(self):
        found = None
        for candidate in (Path('/tools/prepare_catalogue.py'), Path('/app/tools/prepare_catalogue.py'), Path(__file__).resolve().parents[1] / 'tools' / 'prepare_catalogue.py'):
            if candidate.is_file():
                found = candidate
        if found is None:
            self.skipTest('tools/ is not mounted in this test environment')
        import importlib.util
        spec = importlib.util.spec_from_file_location('prepare_catalogue', found)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'app').mkdir()
            (root / 'app' / 'models.json').write_text((found.parents[1] / 'app' / 'models.json').read_text())
            module.prepare(root)
            target = root / 'data' / 'standard' / 'config' / 'models.json'
            stored = json.loads(target.read_text())
            for m in stored['models']:
                if m['id'] == 'translategemma-translation':
                    m['label'] = 'Mitt eget namn'
            target.write_text(json.dumps(stored))
            module.prepare(root)
            models = json.loads(target.read_text())['models']
        self.assertEqual([m['id'] for m in models if m.get('role') == 'alternative'], [])
        self.assertEqual([m['label'] for m in models if m['id'] == 'translategemma-translation'], ['Mitt eget namn'])
        self.assertEqual([m['role'] for m in models if m.get('role') == 'translation'], ['translation'])

    def test_there_is_no_second_translator_unless_the_catalogue_lists_one(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'models.json').write_text(json.dumps({'models': [
                {'id': 'a', 'kind': 'ollama', 'role': 'translation', 'name': 'translategemma:12b', 'label': 'TG', 'size_gb': 8.1}]}))
            self.assertEqual(model_manager.configured_name('alternative', '', folder), '')
        with patch.object(worker, 'ALTERNATIVE_MODEL_NAME', ''), patch.object(worker, 'STANDARD_PIPELINE', True):
            self.assertEqual(worker.alternative_translators({'id': 1}), [])
            self.assertEqual(worker.cloud_optional_models(), [worker.CANDIDATE_MODEL_NAME] if worker.CANDIDATE_ENABLED else [])


if __name__ == '__main__':
    unittest.main()
