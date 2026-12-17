"""Run in either ASR environment, with no model weights, media mounts or GPU."""
import gc
import io
import unittest
import wave
from importlib.metadata import version

import av


def pcm(channels, rate):
    out = io.BytesIO()
    with wave.open(out, 'wb') as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes((b'\x10\x10' * channels) * (rate // 10))
    out.seek(0)
    return out


class AudioRuntimeTests(unittest.TestCase):
    def test_import_and_package_agree(self):
        self.assertEqual(version('av'), '18.1.1')
        self.assertEqual(av.__version__, version('av'))

    def test_custom_layout_preserves_channel_order_across_copies(self):
        # Never exercise this lifetime case with a recalled build.
        self.assertEqual(av.__version__, '18.1.1')
        for _ in range(10):
            frame = av.AudioFrame(format='s16', layout='FR+FL', samples=64)
            layout = av.AudioLayout(frame.layout)
            del frame
            gc.collect()
            self.assertEqual([channel.name for channel in layout.channels], ['FR', 'FL'])

    def test_pcm_downmix_and_resample_with_whisper_open_options(self):
        for channels, rate in ((1, 16000), (2, 44100), (6, 48000)):
            with self.subTest(channels=channels, rate=rate):
                converter = av.AudioResampler(format='s16', layout='mono', rate=16000)
                with av.open(pcm(channels, rate), mode='r', metadata_errors='ignore') as source:
                    frames = [result for frame in source.decode(audio=0) for result in converter.resample(frame)]
                    frames.extend(converter.resample(None))
                self.assertEqual(sum(f.samples for f in frames), 1600)
                self.assertTrue(all(f.layout.name == 'mono' for f in frames))


if __name__ == '__main__':
    unittest.main()
