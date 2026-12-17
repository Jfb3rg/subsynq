import tempfile
from pathlib import Path
import struct
import sys
import unittest
import wave

sys.path[:0] = ['/app']
from selected_audio import pcm_timeline


class SelectedAudioTests(unittest.TestCase):
    def write(self,path,frames=16000,channels=1,rate=16000,width=2):
        with wave.open(str(path),'wb') as wav:
            wav.setparams((channels,width,rate,0,'NONE','not compressed'))
            wav.writeframes(b'\0'*(frames*channels*width))

    def test_sample_count_defines_duration_without_any_other_media_stream(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'synthetic.wav';self.write(path,frames=2065276)
            result=pcm_timeline(path)
        self.assertEqual(result,{'profile':'selected-track-pcm-v1','frames':2065276,
                                'sample_rate':16000,'duration_seconds':129.07975})

    def test_wrong_format_and_empty_pcm_cannot_define_whole_track(self):
        for kwargs in ({'channels':2},{'rate':8000},{'width':1},{'frames':0}):
            with self.subTest(kwargs=kwargs),tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/'synthetic.wav';self.write(path,**kwargs)
                with self.assertRaises(ValueError):pcm_timeline(path)

    def test_truncated_data_cannot_be_accepted_from_its_header(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'synthetic.wav';self.write(path)
            raw=path.read_bytes();path.write_bytes(raw[:-100])
            with self.assertRaisesRegex(ValueError,'avbruten'):pcm_timeline(path)
