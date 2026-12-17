"""Catch binary audio-package incompatibilities in the built worker image."""

import io
import subprocess
import unittest
import wave

import numpy as np
from faster_whisper.audio import decode_audio


class AudioDecodeDependencyTests(unittest.TestCase):
    def test_faster_whisper_can_open_pcm_wav(self):
        data = io.BytesIO()
        with wave.open(data, 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b'\x00\x00' * 1600)
        data.seek(0)
        samples = decode_audio(data, sampling_rate=16000)
        self.assertEqual(len(samples), 1600)

    def test_stereo_resampling_and_compressed_formats(self):
        for codec, container in [('pcm_s16le', 'wav'), ('flac', 'flac'), ('aac', 'adts'), ('libopus', 'ogg')]:
            with self.subTest(codec=codec):
                sound = subprocess.run(
                    ['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=44100:duration=1',
                     '-ac', '2', '-c:a', codec, '-f', container, 'pipe:1'],
                    check=True, timeout=15, capture_output=True)
                samples = decode_audio(io.BytesIO(sound.stdout), sampling_rate=16000)
                # AAC contains encoder priming and end padding.
                self.assertAlmostEqual(len(samples), 16000, delta=900 if codec == 'aac' else 1)
                self.assertTrue(np.isfinite(samples).all())
                self.assertGreater(float(np.max(np.abs(samples))), 0.02)


if __name__ == '__main__':
    unittest.main()
