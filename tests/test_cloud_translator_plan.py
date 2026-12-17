import sys
import unittest
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
import worker

HOME = 'hf.co/bartowski/mlabonne_gemma-3-12b-it-abliterated-GGUF:Q4_K_M'
CLOUD = 'hf.co/mlabonne/gemma-3-27b-it-abliterated-GGUF:Q4_K_M'


class CloudTranslatorPlanTests(unittest.TestCase):
    def plan(self, vram, *, home='translategemma:12b', cloud='', review='auto'):
        with patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'MODEL_NAME', 'gemma4:12b'), \
                patch.object(worker, 'REVIEW_MODEL_NAME', 'gemma4:12b'), patch.object(worker, 'SPECIALIST_TRANSLATION_MODEL', home), \
                patch.object(worker, 'CLOUD_TRANSLATION_MODEL', cloud), patch.object(worker, 'CLOUD_REVIEW_MODEL', review):
            return worker.cloud_model_plan('cuda', vram)

    def test_with_no_larger_translator_the_plan_is_what_it_was(self):
        models, aliases, minimum = self.plan(24)
        self.assertEqual(models, ['translategemma:12b', 'gemma4:26b'])
        self.assertEqual(aliases, {'gemma4:12b': 'gemma4:26b'})
        self.assertEqual(minimum, 22)
        self.assertEqual(self.plan(24, cloud='translategemma:12b'), (models, aliases, minimum))

    def test_a_larger_translator_is_pulled_there_and_answers_to_the_home_name(self):
        models, aliases, minimum = self.plan(24, home=HOME, cloud=CLOUD)
        self.assertEqual(models, [CLOUD, 'gemma4:26b'])
        self.assertEqual(aliases, {'gemma4:12b': 'gemma4:26b', HOME: CLOUD})
        self.assertEqual(minimum, 22)

    def test_a_32_gb_class_reviewer_needs_the_bigger_card(self):
        _, _, minimum = self.plan(40, home=HOME, cloud=CLOUD)
        self.assertEqual(minimum, 30)

    def test_reports_name_the_model_that_really_ran(self):
        with patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'MODEL_NAME', 'gemma4:12b'), \
                patch.object(worker, 'REVIEW_MODEL_NAME', 'gemma4:12b'), patch.object(worker, 'SPECIALIST_TRANSLATION_MODEL', HOME), \
                patch.object(worker.MODEL_JOB, 'cloud_models', [CLOUD, 'gemma4:26b'], create=True):
            self.assertEqual(worker.shown_model_name(HOME), CLOUD)
            self.assertEqual(worker.shown_model_name('gemma4:12b'), 'gemma4:26b')
        with patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'SPECIALIST_TRANSLATION_MODEL', HOME), \
                patch.object(worker.MODEL_JOB, 'cloud_models', None, create=True):
            self.assertEqual(worker.shown_model_name(HOME), HOME)

    def test_the_card_size_is_read_from_hugging_face_style_names_too(self):
        for names, expected in ((['gemma3:27b'], 22), ([CLOUD], 22), ([HOME], 22), (['hf.co/x/some-70b-model-GGUF:Q4_K_M'], 30),
                                (['hf.co/x/gemma-4-31B-it-GGUF:Q4_K_M'], 30), (['gemma4:31b'], 30), (['translategemma:27b', 'gemma4:26b'], 22)):
            with self.subTest(names=names):
                self.assertEqual(worker.cloud_min_vram_gib(names), expected)

    def test_the_names_pass_the_rented_servers_name_check(self):
        import cloud_gpu
        for name in (HOME, CLOUD):
            self.assertRegex(name, cloud_gpu._SAFE_MODEL.pattern + '$')
            self.assertTrue(cloud_gpu._SAFE_MODEL.fullmatch(name))


if __name__ == '__main__':
    unittest.main()
