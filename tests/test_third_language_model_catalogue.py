import json
from pathlib import Path
import sys
import tempfile
from unittest import TestCase
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai', '/app/tools']
import models_card
import i18n

class ModelsPageTests(TestCase):
    MODEL = {'id': 'voxlingua107-lid', 'kind': 'hf-files', 'name': 'speechbrain/lang-id-voxlingua107-ecapa',
             'label': 'VoxLingua107 (tredje språkkontrollen)', 'size_gb': .085, 'state': 'present', 'used_by': 'qwen-asr'}

    def test_it_sits_in_the_audio_analysis_group_next_to_the_other_language_check(self):
        qwen = {'id': 'qwen3-asr', 'kind': 'hf', 'name': 'Qwen/Qwen3-ASR-1.7B', 'label': 'Qwen3-ASR', 'size_gb': 4.4, 'state': 'present'}
        with patch.dict('os.environ', {'SUBSYNQ_PIPELINE': 'standard'}):
            html = models_card.render_model_groups([qwen, self.MODEL], 'sv')
        audio = i18n.t('models_group_audio', 'sv')
        self.assertIn(f'<h3>{audio}</h3>', html)
        self.assertEqual(html.count("class='mcard'"), 2)
        self.assertEqual(html.count('<h3>'), 1)
        self.assertIn('VoxLingua107', html)

    def test_it_has_a_function_text_in_both_languages(self):
        for lang in ('sv', 'en'):
            self.assertIn('språk' if lang == 'sv' else 'language', i18n.t('models_function_third_language_check', lang).lower())
        with patch.dict('os.environ', {'SUBSYNQ_PIPELINE': 'standard'}):
            self.assertEqual(models_card._standard_function(self.MODEL)[:2], (0, 3))


class ProvisioningTests(TestCase):
    def test_the_standard_preparation_adds_the_model_with_its_five_pinned_files_once(self):
        found = None
        for candidate in (Path('/tools/prepare_catalogue.py'), Path('/app/tools/prepare_catalogue.py'), Path(__file__).resolve().parents[1]/'tools'/'prepare_catalogue.py'):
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
            (root/'app').mkdir()
            (root/'app'/'models.json').write_text((found.parents[1]/'app'/'models.json').read_text())
            module.prepare(root)
            module.prepare(root)
            models = json.loads((root/'data'/'standard'/'config'/'models.json').read_text())['models']
        ours = [m for m in models if m['id'] == 'voxlingua107-lid']
        self.assertEqual(len(ours), 1)
        self.assertEqual((ours[0]['kind'], ours[0]['name'], ours[0]['used_by']), ('hf-files', 'speechbrain/lang-id-voxlingua107-ecapa', 'qwen-asr'))
        self.assertEqual(set(ours[0]['files']), {'classifier.ckpt', 'embedding_model.ckpt', 'hyperparams.yaml', 'label_encoder.txt', 'normalizer.ckpt'})


class RentedServerTests(TestCase):
    def test_the_runtime_package_that_reaches_a_rented_server_carries_the_third_model_code(self):
        import cloud_runtime
        files = json.loads(cloud_runtime.package()['payload'])
        source = files['qwen_languages.py']
        self.assertIn("'voxlingua'", source)
        self.assertIn('VOXLINGUA_REVISION', source)
        self.assertIn('voxlingua_provision', source)

    def test_the_cloud_boot_script_needs_no_extra_characters_for_the_third_model(self):
        source = Path('/ai/qwen_asr_service.py').read_text()
        self.assertIn('"/languages"', source)
        self.assertNotIn('voxlingua', source.lower())
