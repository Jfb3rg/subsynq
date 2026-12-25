import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))

import language_packs  # noqa: E402
import model_availability as availability  # noqa: E402
import model_pause  # noqa: E402
from model_manager import ModelSpec, PacksFileBroken, enabled_packs, migrate_packs, set_pack  # noqa: E402

CATALOGUE = {'models': [
    {'id': 'whisper-large-v3', 'name': 'large-v3'},
    {'id': 'whisper-italian', 'name': 'it-model', 'optional': True, 'language': 'it', 'paused': True},
    {'id': 'whisper-spanish', 'name': 'es-main', 'optional': True, 'language': 'es'},
    {'id': 'ctc-spanish-mx', 'name': 'es-mx', 'optional': True, 'language': 'es'},
    {'id': 'whisper-french', 'name': 'fr-model', 'optional': True, 'language': 'fr'},
    {'id': 'mrx-dialogue-check', 'name': 'mrx'},
]}


def status(**states):
    models = [{'id': 'whisper-large-v3', 'name': 'large-v3', 'state': 'present'}]
    for model in CATALOGUE['models'][1:5]:
        models.append({'id': model['id'], 'name': model['name'], 'optional': True, 'language': model['language'], 'enabled': True,
                       'state': states.get(model['id'], 'present')})
    models.append({'id': 'mrx-dialogue-check', 'name': 'mrx', 'state': 'present'})
    return {'models': models}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = Path(self.tmp.name)
        (self.config / 'models.json').write_text(json.dumps(CATALOGUE))
        (self.config / 'language-packs.json').write_text(json.dumps({'enabled': ['whisper-italian', 'whisper-spanish', 'ctc-spanish-mx', 'whisper-french'],
                                                                     'known': []}))

    def tearDown(self):
        self.tmp.cleanup()

    def write_status(self, data):
        (self.config / 'models-status.json').write_text(json.dumps(data))


class BrokenStatus(Base):
    def test_broken_status_blocks_packs_but_not_generalist(self):
        (self.config / 'models-status.json').write_text('{not json')
        loaded = language_packs.load(self.config)
        self.assertTrue(loaded['status_error'])
        self.assertFalse(language_packs.ready('fr', loaded, 'cpu'))
        self.assertEqual(language_packs.reader_state({'name': 'fr-model'}, loaded, 'cpu'), 'unknown')
        self.assertIsNone(language_packs.reader_ready({'name': 'large-v3', 'kind': 'generalist'}, loaded, 'cpu'))

    def test_broken_switches_are_unknown_everywhere(self):
        self.write_status(status())
        (self.config / 'language-packs.json').write_text('[]')
        self.assertTrue(language_packs.load(self.config)['status_error'])
        self.assertTrue(language_packs.with_switches(status(), self.config)['packs_error'])
        self.assertEqual(language_packs.state('fr', {**status(), 'packs_error': True}, 'cpu'), 'unknown')

    def test_broken_switches_never_reenable_or_rewrite(self):
        path = self.config / 'language-packs.json'
        path.write_text('{"enabled": "oops"}')
        specs = [ModelSpec('whisper-french', 'hf-files', 'fr-model', 'fr', 1.0, 'worker', optional=True, language='fr')]
        self.assertEqual(migrate_packs(self.config, specs, {specs[0].key}), set())
        self.assertEqual(enabled_packs(self.config), set())
        self.assertEqual(path.read_text(), '{"enabled": "oops"}')
        with self.assertRaises(PacksFileBroken):
            set_pack(self.config, 'whisper-french', True, specs)
        self.assertEqual(path.read_text(), '{"enabled": "oops"}')


class Pauses(Base):
    def test_italian_without_pause_field_follows_catalogue_default_everywhere(self):
        self.write_status(status())
        loaded = language_packs.load(self.config)
        self.assertEqual(language_packs.state('it', loaded, 'cpu'), 'paused')
        self.assertFalse(language_packs.reader_ready({'name': 'it-model'}, loaded, 'cpu'))
        self.assertEqual(model_pause.state(self.config, model_id='whisper-italian'), 'paused')
        model_pause.set_paused(self.config, 'whisper-italian', False)
        loaded = language_packs.load(self.config)
        self.assertTrue(language_packs.reader_ready({'name': 'it-model'}, loaded, 'cpu'))
        model_pause.require(self.config, name='it-model')

    def test_a_stale_snapshot_of_a_different_reader_is_not_authority(self):
        old = status()
        old['models'][1]['name'] = 'old-italian'
        self.write_status(old)
        loaded = language_packs.load(self.config)
        for device in ('cpu', 'nvidia-cuda', 'cloud-test'):
            self.assertEqual(language_packs.state('it', loaded, device), 'unknown')
            self.assertEqual(language_packs.state('fr', loaded, device), 'ready')

    def test_paused_mrx_is_model_pause_not_cancel_and_only_blocks_itself(self):
        model_pause.set_paused(self.config, 'mrx-dialogue-check', True)
        with self.assertRaises(model_pause.ModelPaused) as caught:
            model_pause.require(self.config, model_id='mrx-dialogue-check')
        self.assertEqual(caught.exception.model_id, 'mrx-dialogue-check')
        model_pause.require(self.config, name='fr-model')
        self.write_status(status())
        self.assertTrue(language_packs.ready('fr', language_packs.load(self.config), 'cpu'))

    def test_broken_pause_file_is_unknown_not_allowed(self):
        (self.config / 'model-pauses.json').write_text('{"whisper-french": "yes"}')
        self.assertEqual(model_pause.state(self.config, name='fr-model'), 'unknown')
        with self.assertRaises(model_pause.ModelStatusUnknown):
            model_pause.require(self.config, name='fr-model')
        self.assertFalse(issubclass(model_pause.ModelStatusUnknown, model_pause.ModelPaused))

    def test_strict_unknown_model(self):
        model_pause.require(self.config, name='not-listed')
        with self.assertRaises(model_pause.ModelStatusUnknown):
            model_pause.require(self.config, name='not-listed', strict=True)

    def test_pause_read_again_each_call(self):
        self.assertEqual(model_pause.state(self.config, name='fr-model'), 'active')
        model_pause.set_paused(self.config, 'whisper-french', True)
        self.assertEqual(model_pause.state(self.config, name='fr-model'), 'paused')


class Spanish(Base):
    def test_main_model_ready_while_addon_installs(self):
        self.write_status(status(**{'ctc-spanish-mx': 'pending'}))
        loaded = language_packs.load(self.config)
        self.assertTrue(language_packs.ready('es', loaded, 'cpu'))
        self.assertTrue(language_packs.reader_ready({'name': 'es-main'}, loaded, 'cpu'))
        self.assertEqual(language_packs.reader_state({'name': 'es-mx'}, loaded, 'cpu'), 'installing')

    def test_main_model_installing_blocks_language(self):
        self.write_status(status(**{'whisper-spanish': 'downloading'}))
        loaded = language_packs.load(self.config)
        self.assertEqual(language_packs.state('es', loaded, 'cpu'), 'installing')

        self.assertEqual(language_packs.state('es', loaded, 'cloud-vast'), 'installing')
        copied = availability.with_cloud_copies(loaded, {'whisper-spanish'})
        self.assertTrue(language_packs.ready('es', copied, 'cloud-vast'))

    def test_switched_off_pack_is_disabled(self):
        self.write_status(status())
        (self.config / 'language-packs.json').write_text(json.dumps({'enabled': ['whisper-spanish'], 'known': []}))
        loaded = language_packs.load(self.config)
        self.assertEqual(language_packs.state('fr', loaded, 'cpu'), 'disabled')
        self.assertTrue(language_packs.ready('es', loaded, 'cpu'))


class Gui(Base):
    def test_models_card_marks_unknown_instead_of_crashing(self):
        import models_card
        self.write_status(status())
        (self.config / 'model-pauses.json').write_text('[1]')
        old = os.environ.get('SUBSYNQ_PIPELINE')
        os.environ['SUBSYNQ_PIPELINE'] = 'standard'
        try:
            data = models_card.load_status(self.config)
        finally:
            if old is None:
                os.environ.pop('SUBSYNQ_PIPELINE', None)
            else:
                os.environ['SUBSYNQ_PIPELINE'] = old
        self.assertTrue(data['pause_error'])
        self.assertTrue(all(m['status_unknown'] for m in data['models']))
        self.assertEqual(models_card._state_text(data['models'][1], 'sv'), 'Okänd status')


if __name__ == '__main__':
    unittest.main()
