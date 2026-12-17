import sys
import unittest
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
import specialist_translation as st
from specialist_translation import MAX_PROMPT_BYTES, TranslationRejected, build_request, complete_answer, translate_rows

GEMMA4 = 'gemma4:12b'


class RequestShapeTests(unittest.TestCase):
    def test_without_background_it_is_the_plain_request_every_model_gets(self):
        plain = build_request(GEMMA4, 'Go fuck yourself.', 'en', 'sv')
        self.assertEqual(plain['prompt'], build_request('translategemma:12b', 'Go fuck yourself.', 'en', 'sv')['prompt'])
        self.assertNotIn('raw', plain)
        self.assertEqual(plain['model'], GEMMA4)

    def test_background_is_plain_text_before_the_task_and_never_turn_markers(self):
        request = build_request(GEMMA4, 'He went home.', 'en', 'sv', context='She opened the door.\nHe went home.', rejected=['Han gick hem.'], hint='Fel ord.')
        self.assertNotIn('raw', request)
        prompt = request['prompt']
        for marker in ('<start_of_turn>', '<end_of_turn>', '<|channel>', '<channel|>', '<|turn>'):
            self.assertNotIn(marker, prompt)
        background, _, task = prompt.partition('TASK:\n')
        self.assertIn('She opened the door.', background)
        self.assertIn('Han gick hem.', background)
        self.assertIn('Fel ord.', background)
        self.assertIn('do not translate', background.lower())
        self.assertTrue(task.endswith('\n\n\nHe went home.'))
        self.assertIn(st.FIDELITY_CLAUSE, task)
        self.assertLessEqual(len(prompt.encode()), MAX_PROMPT_BYTES)

    def test_the_other_models_keep_their_raw_background_turns(self):
        for model in ('translategemma:12b', 'gemma3:12b'):
            with self.subTest(model=model):
                request = build_request(model, 'He went home.', 'en', 'sv', context='She opened the door.\nHe went home.')
                self.assertTrue(request['raw'])
                self.assertIn('<start_of_turn>user', request['prompt'])

    def test_protocol_markers_of_either_template_are_refused_in_every_input(self):
        for marker in ('<start_of_turn>x', '<end_of_turn>', '<|channel>thought', '<channel|>', '<|turn>x'):
            with self.subTest(marker=marker):
                for kwargs in ({}, {'context': marker}, {'hint': marker}):
                    text = marker if not kwargs else 'Hello.'
                    if 'hint' in kwargs:
                        self.assertEqual(build_request(GEMMA4, text, 'en', 'sv', **kwargs), build_request(GEMMA4, text, 'en', 'sv'))
                    else:
                        with self.assertRaises(TranslationRejected):
                            build_request(GEMMA4, text, 'en', 'sv', **kwargs)

    def test_an_answer_with_thinking_channel_markers_is_never_a_translation(self):
        for text in ('<|channel>thought <channel|>Sex under jord.', 'Hej <|turn>', 'Hej <end_of_turn>'):
            self.assertIsNone(complete_answer({'response': text, 'done_reason': 'stop'}, 'Six underground.'))
        self.assertEqual(complete_answer({'response': 'Sex under jord.', 'done_reason': 'stop'}, 'Six underground.'), 'Sex under jord.')


class TranslatorTests(unittest.TestCase):
    ROWS = [{'id': 0, 'start': 0.0, 'end': 1.0, 'source': 'She opened the door.'}, {'id': 1, 'start': 1.0, 'end': 2.0, 'source': 'He went home.'}]

    def test_a_row_is_translated_with_its_neighbours_as_plain_background(self):
        seen = []

        def call(request):
            seen.append(request)
            return {'response': 'Han gick hem.', 'done_reason': 'stop'}
        out = translate_rows([self.ROWS[1]], model=GEMMA4, target_key='sv', target_language='Swedish', identify_language=lambda r: 'en', call=call,
                             cancelled=lambda: None, context_rows=self.ROWS, context_languages={0: 'en', 1: 'en'})
        self.assertEqual(out[0]['sv'], 'Han gick hem.')
        self.assertEqual(out[0]['translation_context']['mode'], 'full')
        self.assertNotIn('<start_of_turn>', seen[0]['prompt'])
        self.assertIn('She opened the door.', seen[0]['prompt'])
        self.assertTrue(seen[0]['prompt'].endswith('He went home.'))

    def test_a_refused_text_is_asked_for_again_with_sampling_from_the_same_model(self):
        calls = []

        def call(request):
            calls.append(request)
            return {'response': 'Han gick hem.' if len(calls) < 3 else 'Han begav sig hem.', 'done_reason': 'stop'}
        out = translate_rows([self.ROWS[1]], model=GEMMA4, target_key='sv', target_language='Swedish', identify_language=lambda r: 'en', call=call,
                             cancelled=lambda: None, refused={1: ['Han gick hem.']})
        self.assertEqual(out[0]['sv'], 'Han begav sig hem.')
        self.assertEqual([c['options']['temperature'] for c in calls], [0, 0.8, 0.8])
        self.assertTrue(all('raw' not in c for c in calls))


class WorkerTests(unittest.TestCase):
    def test_with_gemma4_as_translator_only_gemma4_is_asked(self):
        import worker
        models = []

        def call(request):
            models.append(request['model'])
            return ({'done_reason': 'stop', 'response': '{"language":"en"}'} if 'format' in request else {'done_reason': 'stop', 'response': 'Hej.'})
        rows = [{'id': 0, 'start': 0.0, 'end': 1.0, 'source': 'Hello.'}]
        with patch.object(worker, 'MODEL_NAME', GEMMA4), patch.object(worker, 'REVIEW_MODEL_NAME', GEMMA4), patch.object(worker, 'SPECIALIST_TRANSLATION_MODEL', GEMMA4), \
                patch.object(worker, 'call_ollama', side_effect=call), patch.object(worker, 'check_cancelled'), patch.object(worker, 'STANDARD_PIPELINE', True):
            result = worker.translate_specialist({'id': -3}, rows)
        self.assertEqual(result[0]['sv'], 'Hej.')
        self.assertEqual(set(models), {GEMMA4})

    def test_on_a_rented_gpu_the_translator_runs_as_the_reviewers_large_model_and_is_pulled_once(self):
        import worker
        for vram, big, minimum in ((24, 'gemma4:26b', 22), (40, 'gemma4:31b', 30)):
            with self.subTest(vram=vram), patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'MODEL_NAME', GEMMA4), \
                    patch.object(worker, 'REVIEW_MODEL_NAME', GEMMA4), patch.object(worker, 'SPECIALIST_TRANSLATION_MODEL', GEMMA4), \
                    patch.object(worker, 'CLOUD_TRANSLATION_MODEL', ''), patch.object(worker, 'CLOUD_REVIEW_MODEL', 'auto'):
                models, aliases, floor = worker.cloud_model_plan('cuda', vram)
                self.assertEqual(models, [big, big])
                self.assertEqual(aliases, {GEMMA4: big})
                self.assertEqual(floor, minimum)
                with patch.object(worker.MODEL_JOB, 'cloud_models', tuple(models), create=True):
                    self.assertEqual(worker.shown_model_name(GEMMA4), big)
                import cloud_gpu
                script = cloud_gpu.build_chain_onstart_script('T' * 24, models, device='cuda', tls_cert='-----BEGIN CERTIFICATE-----\nabc\n-----END CERTIFICATE-----',
                                                              tls_key='-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----', gateway_source='# g', qwen_source='# q',
                                                              qwen_constraints='torch==2.9.1+cpu', whisper_constraints='av==18', model_aliases=aliases, min_vram_gib=floor)
                from test_cloud_cpu import bootstrap_of
                self.assertEqual(bootstrap_of(script).count(f'ollama pull {big}'), 1)


class ModelsPageTests(unittest.TestCase):
    def test_translategemma_is_listed_as_inactive_and_gemma4_as_translator_and_reviewer(self):
        import i18n
        import models_card
        self.assertEqual(models_card._standard_function({'id': 'translategemma-translation', 'role': 'translation'})[0], 6)
        for lang in ('sv', 'en'):
            text = i18n.t('models_function_judge', lang).lower()
            self.assertTrue(any(word in text for word in ('översätt', 'translat')))


if __name__ == '__main__':
    unittest.main()
