import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import language_packs
import model_availability as availability
import models_card


class Status(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, SUBSYNQ_MODEL_AUTODOWNLOAD='0', SUBSYNQ_PIPELINE='standard'))
        self.source = 'Shared SubSynq inventory snapshot plus SubSynq specialist files'
        self.model = dict(id='reader', name='example', kind='faster-whisper', paused=True)

    def put(self, name, obj):
        (self.root / (name+'.json')).write_text(json.dumps(obj))

    def prepare(self, **fields):
        self.put('models', {'models': [self.model]})
        self.put('model-pauses', {self.model['id']: False})
        self.put('models-status', dict(source=self.source, models=[dict(self.model, state='present', enabled=False, **fields)]))

    def check(self, expected):
        for loader in (language_packs.load, models_card.load_status):
            status = loader(self.root)
            for device in ('cpu', 'nvidia-cuda', 'cloud-vast'):
                for key in ('id', 'name'):
                    arg = {'model_id' if key == 'id' else key: self.model[key]}
                    with self.subTest(loader=loader.__module__, device=device, key=key):
                        self.assertEqual(availability.model_state(status, device, **arg), expected)

    def test_explicit_resume_only_removes_inventory_pause(self):
        for mid, name in [('reader', 'example'), ('whisper-large-v2', 'large-v2')]:
            self.model.update(id=mid, name=name)
            self.prepare()
            self.check('ready')
            self.put('model-pauses', {mid: True})
            self.check('paused')
            self.prepare(inactive=True)
            self.check('disabled')
            self.prepare()
            with patch.dict(os.environ, SUBSYNQ_MODEL_AUTODOWNLOAD='1'):
                self.check('disabled')
            self.source = 'unrelated'
            self.prepare()
            self.check('disabled')
            self.source = 'Shared SubSynq inventory snapshot plus SubSynq specialist files'

    def test_disabled_for_other_reason_stays_disabled(self):
        self.model['paused'] = False
        self.prepare()
        self.check('disabled')
        self.model.update(optional=True, language='fr', paused=True)
        self.prepare()
        self.put('language-packs', {'enabled': []})
        self.check('disabled')

    def test_inventory_identity_version_and_read_races(self):
        self.prepare()
        with patch('model_status._stamp', side_effect=[1, 2, 2, 2]):
            self.assertTrue(language_packs.load(self.root)['ready'])
        for stamps in ([1, 2, 3, 4], PermissionError()):
            with patch('model_status._stamp', side_effect=stamps):
                self.assertTrue(language_packs.load(self.root)['status_error'])
        for attr in ('role', 'kind', 'name'):
            self.put('models', {'models': [dict(self.model, **{attr: 'changed'})]})
            self.put('models-status', dict(source=self.source, models=[
                dict(self.model, role='original', state='present', enabled=False)]))
            self.check('unknown')
        self.prepare()
        self.put('models-status', dict(source=self.source, inventory_version=2, models=[
            dict(self.model, state='present', enabled=False)]))
        self.check('disabled')

    def test_identity_collision_and_missing_core(self):
        self.prepare()
        other = dict(self.model, id='second', paused=False)
        self.put('models', {'models': [self.model, other]})
        incomplete = language_packs.load(self.root)
        self.assertFalse(availability.required_local_ready(incomplete))
        self.put('models-status', dict(models=[dict(m, state='present') for m in [self.model, other]]))
        status = language_packs.load(self.root)
        self.assertEqual(availability.model_state(status, 'cpu', name='example'), 'unknown')
        self.assertEqual(availability.model_state(status, 'cpu', model_id='second'), 'ready')
        self.put('models', {'models': [self.model, dict(other, name='large-v2', id='whisper-large-v2')]})
        self.put('models-status', dict(models=[dict(self.model, state='present')]))
        status = language_packs.load(self.root)
        self.assertTrue(availability.required_local_ready(status))
        self.assertEqual(availability.model_state(status, 'cpu', model_id='whisper-large-v2'), 'unknown')

    def test_role_override_reads_the_catalogue_once(self):
        import model_pause
        self.put('models', {'models': [
            dict(id='gemma-review', name='default', kind='ollama', role='review', label='Default', size_gb=1)]})
        path = self.root / 'models.json'
        with patch.dict(os.environ, SUBSYNQ_TRANSLATION_MODEL='translator', SUBSYNQ_REVIEW_MODEL='judge'), \
                patch.object(Path, 'read_text', autospec=True, side_effect=Path.read_text) as read:
            models = model_pause.catalogue(self.root)
        self.assertEqual([call.args[0] for call in read.call_args_list], [path])
        self.assertEqual({m['role']: m['name'] for m in models}, {'translation': 'translator', 'review': 'judge'})

    def test_existing_model_selected_for_two_roles_keeps_distinct_pause_choices(self):
        import model_pause
        import model_status
        rows = [dict(id='first', kind='ollama', role='review', name='shared', label='A', size_gb=1),
                dict(id='second', kind='ollama', role='translation', name='other', label='B', size_gb=2)]
        self.put('models', {'models': rows})
        self.put('models-status', {'models': [dict(m, state='present') for m in rows]})
        self.put('model-pauses', {'second': True})
        expected = model_status.load(self.root)
        with patch.dict(os.environ, SUBSYNQ_TRANSLATION_MODEL='shared', SUBSYNQ_REVIEW_MODEL='shared'):
            self.assertEqual(model_status.load(self.root), expected)
            for device in ('cpu', 'nvidia-cuda', 'cloud-vast'):
                model_status.require(self.root, device, name='shared')
                with self.assertRaises(model_pause.ModelPaused):
                    model_status.require(self.root, device, name='other')
                with self.assertRaises(model_pause.ModelPaused):
                    model_status.require(self.root, device, model_id='second')
            self.put('model-pauses', {'first': True, 'second': False})
            with self.assertRaises(model_pause.ModelPaused):
                model_status.require(self.root, 'cpu', name='shared')
