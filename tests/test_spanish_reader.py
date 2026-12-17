from contextlib import ExitStack
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import language_readers
import language_map
import models_card
import worker


def mapped():
    data = language_map.summarize(38., [
        {'start':2.,'end':15.,'text':'Map words only.','language':'en','language_probability':.95,
         'no_speech_prob':.01,'avg_logprob':-.1},
        {'start':20.,'end':35.,'text':'Mapa sin traducir.','language':'es','language_probability':.95,
         'no_speech_prob':.01,'avg_logprob':-.1}])
    data['generator_exhausted'] = True
    return data


class SpanishReaderTests(unittest.TestCase):
    def region(self):
        return {'start':0.,'end':20.,'language':'es','status':'candidate',
                'reader':dict(language_readers.READERS['es'])}

    def test_spanish_selects_pinned_specialist_without_generic_whisper_fallback(self):
        data={'status':'complete','duration_seconds':38.,'regions':[
            {'start':0.,'end':20.,'language':'en','status':'candidate'},
            {'start':20.,'end':38.,'language':'es','status':'candidate'}]}
        plan=language_readers.plan(data)
        self.assertEqual([r['reader']['id'] for r in plan],['parakeet-en-v2','whisper-spanish'])
        self.assertEqual(plan[1]['reader']['name'],'HiTZ/whisper-large-v3-es')
        self.assertEqual(plan[1]['reader']['revision'],'e26ad7fbe88fd92db14f093394d2c51815123a87')
        self.assertTrue(plan[1]['reader']['cloud_reader'])

    def test_local_cpu_and_native_gpu_use_same_files_and_requested_device(self):
        for device,backend,compute in [('cpu','cpu','int8'),(worker.native_whisper.DEVICE_ID,'cuda','float16')]:
            with self.subTest(device=device),tempfile.TemporaryDirectory() as root:
                models=Mock();word=SimpleNamespace(word='Hola.',start=1.,end=2.)
                models.create_whisper.return_value.transcribe.return_value=([SimpleNamespace(text='Hola.',words=[word])],None)
                with patch.object(worker.subprocess,'run') as extract:
                    result=worker.read_language_region({'audio_stream':2},Path('original'),models,device,
                                                       self.region(),Path(root)/'clip.wav')
                self.assertEqual(models.create_whisper.call_args.args,
                                 ('/models/hf-files/HiTZ--whisper-large-v3-es/ctranslate2',))
                self.assertEqual(models.create_whisper.call_args.kwargs['device'],backend)
                self.assertEqual(models.create_whisper.call_args.kwargs['compute_type'],compute)
                self.assertTrue(models.create_whisper.call_args.kwargs['local_files_only'])
                self.assertEqual(models.create_whisper.return_value.transcribe.call_args.kwargs['language'],'es')
                self.assertIn('0:2',extract.call_args.args[0])
                self.assertEqual(language_readers.timed_rows(result,self.region())[0]['source_reader'],'whisper-spanish')

    def test_cloud_selects_remote_spanish_model_without_local_cpu_arguments(self):
        models=Mock();word=SimpleNamespace(word='Hola.',start=1.,end=2.)
        models.create_whisper.return_value.transcribe.return_value=([SimpleNamespace(text='Hola.',words=[word])],None)
        with tempfile.TemporaryDirectory() as root,patch.object(worker.subprocess,'run'):
            result=worker.read_language_region({},Path('original'),models,'cloud-vast',self.region(),Path(root)/'clip.wav')
        models.create_whisper.assert_called_once_with('HiTZ/whisper-large-v3-es')
        self.assertEqual(result['text'],'Hola.')

    def test_normal_job_finishes_whole_scan_before_english_and_spanish_primaries(self):
        data=mapped();original=copy.deepcopy(data);events=[];job={'id':-920,'audio_stream':2};models=Mock()
        def scan(*args, **kwargs):events.append('EOF');job['language_map']=data;return data
        def speech(*args):
            self.assertEqual(events[0],'EOF')
            return [{'start':2.,'end':15.},{'start':20.,'end':35.}]
        def identify(job,media,models,device,unit,clip):
            self.assertEqual(events[0],'EOF')
            return {'language':'English' if unit['start']<20 else 'Spanish','text':'Language evidence only.'}
        def primary(job,media,models,device,region,clip):
            self.assertEqual(events[0],'EOF');self.assertEqual(job['language_routing']['status'],'complete')
            events.append(region['reader']['id'])
            text='Primary English.' if region['language']=='en' else 'Hola.'
            return {'text':text,'items':[{'text':text,'start':2.,'end':3.}]}
        with ExitStack() as stack:
            for name in ('select_audio_track','update_job','check_cancelled','release_cloud_gpu_memory','save_asr_trace'):
                stack.enter_context(patch.object(worker,name))
            stack.enter_context(patch.object(worker,'scan_full_language_map',side_effect=scan))
            stack.enter_context(patch.object(worker,'routing_speech_spans',side_effect=speech))
            stack.enter_context(patch.object(worker,'identify_routing_unit',side_effect=identify))
            stack.enter_context(patch.object(worker,'read_language_region',side_effect=primary))
            rows=worker.transcribe_language_regions(job,Path('original'),None,models,'cpu',38.)
        self.assertEqual(events,['EOF','parakeet-en-v2','whisper-spanish'])
        self.assertEqual(data,original)
        self.assertEqual([r['source'] for r in rows],['Primary English.','Hola.'])
        self.assertEqual([r['source_language'] for r in rows],['en','es'])
        self.assertEqual(job['language_reader_plan']['status'],'complete')
        self.assertFalse(any('confirmed_source_words' in r for r in rows))

    def test_spanish_zero_duration_word_is_still_rejected(self):
        with self.assertRaises(ValueError):
            language_readers.timed_rows({'text':'Hola.','items':[{'text':'Hola.','start':1.,'end':1.}]},self.region())

    def test_spanish_model_renders_with_language_readers_and_no_optional_toggle(self):
        status={'models':[{'id':'whisper-spanish','name':'HiTZ/whisper-large-v3-es',
                          'label':'HiTZ Whisper large-v3 (spanska)','state':'present','enabled':True}]}
        with patch.dict(os.environ,{'SUBSYNQ_PIPELINE':'standard'}):
            html=models_card.render_models_page(status,'test-token')
        self.assertIn('Avskrift per språk',html)
        self.assertIn('Spansk primäravskrift',html)
        self.assertNotIn('/models/pack',html)
        self.assertNotIn('Övriga modeller',html)
