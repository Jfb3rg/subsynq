import copy
import os
from pathlib import Path
import unittest

import file_generation
import test_573_defer as fixture


class InventoryIdentity(unittest.TestCase):
    setUp = fixture.WorkerDeferredScanTests.setUp
    tearDown = fixture.WorkerDeferredScanTests.tearDown
    scan = fixture.WorkerDeferredScanTests.scan

    def request(self, data, **kw):
        return self.scan(dict(id=9, audio_choice={'index': 1}, language_map=copy.deepcopy(data), **kw), env='0')

    def test_p24_missing_generation_is_not_proof(self):
        old = fixture.saved({k:v for k,v in self.source.items() if k != 'generation'})
        self.request(old)[2].assert_called_once()

    def test_p24_between_samples(self):
        self.media.write_bytes(b'0' * 2**21)
        before = fixture.saved(fixture.fingerprint(self.media))
        self.request(before)[2].assert_not_called()
        sample = file_generation.content_proof(self.media)
        stat = self.media.stat()
        with self.media.open('r+b') as f:
            f.seek(131072)
            f.write(b'1')
        os.utime(self.media, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertEqual(file_generation.content_proof(self.media), sample)
        self.request(before)[2].assert_called_once()

    def test_p24_stream_or_predecoded_audio_changed(self):
        saved = fixture.saved(self.source)
        self.request(saved, audio_stream=3)[2].assert_called_once()
        (Path(self.folder.name) / 'whole-selected-track.wav').write_bytes(b'different pcm')
        self.request(saved)[2].assert_called_once()
