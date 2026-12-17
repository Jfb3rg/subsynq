import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
import model_manager
from model_manager import Catalogue, ModelManager, ModelSpec


class FormerlyRequiredLanguageModelsTests(unittest.TestCase):
    def catalogue(self):
        return json.loads(Path(model_manager.__file__).with_name('models.json').read_text())

    def test_standard_no_longer_forces_swedish_and_norwegian_on(self):
        with patch.dict(os.environ, {'SUBSYNQ_PIPELINE': 'standard'}):
            specs = {spec.id: spec for spec in model_manager.parse_catalogue(self.catalogue())}
            self.assertTrue(specs['whisper-kb-swedish'].optional)
            self.assertTrue(specs['whisper-nb-norwegian'].optional)
            with tempfile.TemporaryDirectory() as folder:
                self.assertEqual(model_manager.enabled_packs(folder), set())

    def test_an_installation_that_had_them_keeps_them_on(self):
        class Backend:
            def is_present(self, spec):
                return True

        def spec(identifier, optional):
            return ModelSpec(identifier, 'fake', identifier, identifier, 1.0, 'worker', optional=optional, language='sv' if optional else '')
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'SUBSYNQ_PIPELINE': 'standard'}):
            for optional in (False, True):
                ModelManager(lambda optional=optional: Catalogue([spec('whisper-kb-swedish', optional)], Path(folder) / 'models.json', []), {'fake': Backend()},
                             folder, folder, free_bytes=lambda: 10 ** 12, sleep=lambda s: None, log=lambda m: None).run_once()
            self.assertEqual(model_manager.enabled_packs(folder), {'whisper-kb-swedish'})


if __name__ == '__main__':
    unittest.main()
