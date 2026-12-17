import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai', '/app/tools']
import cloud_cost
import cloud_market
import i18n
import models_card

GEMMA4 = {'id': 'gemma-review', 'kind': 'ollama', 'role': 'review', 'name': 'gemma4:12b', 'label': 'Gemma 4 12B (översättning och granskning)', 'size_gb': 8.0,
          'state': 'present', 'used_by': 'translate-engine'}
TG = {'id': 'translategemma-translation', 'kind': 'ollama', 'role': 'translation', 'name': 'translategemma:12b', 'label': 'TranslateGemma 12B (SubSynq översättning)',
      'size_gb': 8.1, 'state': 'present', 'paused': True, 'used_by': 'translate-engine'}


class ModelsPageTests(unittest.TestCase):
    def headings(self, html):
        import re
        return re.findall(r'<h3>([^<]+)</h3>', html)

    def test_standard_groups_gemma4_under_translation_and_review_with_a_label_that_says_both(self):
        for lang in ('sv', 'en'):
            with self.subTest(lang=lang), patch.dict('os.environ', {'SUBSYNQ_PIPELINE': 'standard'}):
                html = models_card.render_model_groups([GEMMA4, TG], lang)
                headings = self.headings(html)
                self.assertIn(i18n.t('models_group_translation_review', lang), headings)
                self.assertNotIn(i18n.t('models_group_review', lang), headings)
                self.assertNotIn(i18n.t('models_group_translation', lang), headings)
                self.assertIn(i18n.t('models_group_inactive', lang), headings)
                self.assertIn('översättning och granskning' if lang == 'sv' else 'Gemma 4 12B', html)

    def test_the_heading_and_the_function_text_exist_in_both_languages(self):
        self.assertEqual(i18n.t('models_group_translation_review', 'sv'), 'Översättning och granskning')
        self.assertEqual(i18n.t('models_group_translation_review', 'en'), 'Translation and review')
        for lang in ('sv', 'en'):
            text = i18n.t('models_function_judge', lang).lower()
            self.assertTrue(any(word in text for word in ('översätt', 'translat')) and any(word in text for word in ('granskning', 'review')))

    def test_the_table_view_uses_the_same_heading(self):
        with patch.dict('os.environ', {'SUBSYNQ_PIPELINE': 'standard'}):
            html = models_card.render_models_page({'models': [GEMMA4, TG]}, 'token')
        self.assertIn('Översättning och granskning', html)
        self.assertNotIn('Granskning och kontrolläsning', html)

    def test_ordinary_pipeline_keeps_its_separate_translation_and_review_groups(self):
        translate = {'name': 'gemma3:12b', 'label': 'Gemma 3', 'kind': 'ollama', 'role': 'translation', 'size_gb': 8.1, 'id': 'gemma-translation', 'state': 'present'}
        review = {'name': 'gemma4:12b', 'label': 'Gemma 4', 'kind': 'ollama', 'role': 'review', 'size_gb': 8.0, 'id': 'gemma-review', 'state': 'present'}
        html = models_card.render_model_groups([translate, review], 'sv', standard=False)
        self.assertEqual(self.headings(html), ['Översättning', 'Granskning och kontrolläsning'])


class CatalogueTests(unittest.TestCase):
    def test_the_standard_catalogue_builder_labels_gemma4_as_translator_and_reviewer(self):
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
            models = json.loads((root / 'data' / 'standard' / 'config' / 'models.json').read_text())['models']
        label = next(m['label'] for m in models if m['id'] == 'gemma-review')
        self.assertIn('översättning', label.lower())
        self.assertIn('granskning', label.lower())


class CloudTextTests(unittest.TestCase):
    def test_standard_says_the_large_model_is_both_translator_and_reviewer(self):
        with patch.dict('os.environ', {'SUBSYNQ_PIPELINE': 'standard'}):
            self.assertEqual(cloud_market.review_model_label(31.8), 'översättare och granskare 31B')
            self.assertEqual(cloud_market.review_model_label(24), 'översättare och granskare 26B')
            self.assertEqual(cloud_market.review_model_label(16), '')
            for vram, model in ((32, 'gemma4:31b'), (24, 'gemma4:26b')):
                note = cloud_cost.cloud_models_note(vram)
                self.assertIn('översättaren och granskaren', note)
                self.assertIn(model, note)

    def test_ordinary_pipeline_texts_are_unchanged(self):
        with patch.dict('os.environ', {'SUBSYNQ_PIPELINE': ''}):
            self.assertEqual(cloud_market.review_model_label(31.8), 'granskare 31B')
            self.assertIn('granskaren gemma4:31b', cloud_cost.cloud_models_note(32))
            self.assertNotIn('översättaren och granskaren', cloud_cost.cloud_models_note(24))
            self.assertEqual(cloud_cost.cloud_models_note(0), '')


if __name__ == '__main__':
    unittest.main()
