"""Small offline fixtures for the pinned German Whisper conversion."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import model_manager as mm
import reader_download


class GermanDownloadTests(unittest.TestCase):
    def setUp(self):
        specs = mm.parse_catalogue(json.loads(Path(mm.__file__).with_name('models.json').read_text()))
        self.spec = next(s for s in specs if s.id == 'whisper-german')
        self.source, record = reader_download.export_for(self.spec)
        self.assertEqual({'ctranslate2/' + f for f in record['files']}, set(self.spec.files))
        self.assertEqual(len(record['files']), 5)
        self.data = {f: f.encode() for f in record['files']}
        self.record = dict(record, files={f: {'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()}
                                          for f, b in self.data.items()})
        self.backend = mm.FilesBackend(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = self.backend._dir(self.spec)
        self.marker = self.folder / mm.REVISION_MARKER
        self.hub = Mock()
        self.enterContext(patch.dict(sys.modules, {'huggingface_hub': self.hub}))
        self.enterContext(patch.object(mm, '_Watcher'))

    def download(self):
        def snapshot(repo, *, revision, local_dir, allow_patterns):
            self.assertEqual((repo, revision), self.source)
            self.assertRegex(revision, '^[0-9a-f]{40}$')
            self.assertEqual(set(allow_patterns), set(self.record['files']))
            for name, body in self.data.items():
                (Path(local_dir) / name).write_bytes(body)

        self.hub.snapshot_download.side_effect = snapshot
        with patch.object(reader_download, 'export_for', return_value=(self.source, self.record)):
            self.backend.download(self.spec, Mock())

    def test_existing_four_file_catalogue_and_broken_marker_are_repaired(self):
        self.spec = replace(self.spec, files=tuple(f for f in self.spec.files if 'vocabulary' not in f))
        self.folder.mkdir(parents=True)
        self.marker.write_text(self.record['revision'])
        self.assertFalse(self.backend.is_present(self.spec))
        self.download()
        self.assertEqual(self.backend.latest_version(self.spec), self.backend.installed_version(self.spec))
        with patch.object(reader_download, 'export_for', return_value=(self.source, self.record)):
            self.assertTrue(self.backend.is_present(self.spec))
            (self.folder / 'ctranslate2/vocabulary.json').unlink()
            self.assertFalse(self.backend.is_present(self.spec))

    def test_missing_and_truncated_files_never_marked_installed(self):
        del self.data['model.bin']
        for missing in (True, False):
            if not missing:
                self.data['model.bin'] = b'123'
            with self.assertRaisesRegex(RuntimeError, 'model.bin'):
                self.download()
            self.assertFalse(self.marker.exists())
            self.assertFalse(list(self.folder.iterdir()))

    def test_bad_checksum_keeps_previous_installation(self):
        self.download()
        self.data['model.bin'] = b'x' * len(self.data['model.bin'])
        with self.assertRaisesRegex(RuntimeError, 'kontrollsumma'):
            self.download()
        self.assertEqual((self.folder / 'ctranslate2/model.bin').read_bytes(), b'model.bin')
        self.assertEqual(self.marker.read_text().strip(), self.record['revision'])
        self.assertFalse(list(self.folder.glob('.install-*')))

    def test_linked_directory_is_rejected_before_fetch(self):
        self.folder.mkdir(parents=True)
        (self.folder / 'ctranslate2').symlink_to(self.folder.parent)
        with self.assertRaises(ValueError):
            self.download()
        self.hub.snapshot_download.assert_not_called()

    def test_custom_source_is_not_overridden(self):
        self.assertIsNone(reader_download.export_for(replace(self.spec, name='example/other')))
        self.assertIsNone(reader_download.export_for(replace(self.spec, id='other')))
