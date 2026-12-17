import copy
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import Mock,patch
import language_inventory
import speech_inventory
import reader_timing
import worker
import test_language_map


class InventoryTests(TestCase):
    def test_gui_inventory_validation_failure_is_job_quality_not_server_failure(self):
        models=Mock();job={'id':-1009}
        with patch.object(worker,'require_standard_device'),patch.object(worker,'select_audio_track'), \
                patch.object(worker,'scan_full_language_map',return_value=self.inventory(('en',))), \
                patch.object(speech_inventory,'read_inventory',side_effect=ValueError('invalid word times')), \
                patch.object(worker,'save_asr_trace') as saved:
            with self.assertRaisesRegex(worker.SourceQualityError,'invalid word times'):
                worker.transcribe_language_regions(job,Path('original'),None,models,'cloud-vast',38.)
        self.assertEqual(job['language_reader_plan']['status'],'incomplete')
        saved.assert_called_once()

    def inventory(self,languages=('en','fr')):
        return {'method':language_inventory.METHOD,'status':'complete','generator_exhausted':True,
                'transcribe_calls':1,'input_scope':'entire_selected_audio_track',
                'duration_seconds':38.,'languages':list(languages),'audio_sha256':'0'*64}

    def test_generic_v3_retains_only_language_intervals_never_source_words(self):
        fixture=test_language_map.WorkerLanguageMapTests()
        with tempfile.TemporaryDirectory() as folder:
            source,models,reader=fixture.setup_reader(folder)
            with patch.object(worker,'STANDARD_PIPELINE',True):
                result,_=fixture.run_map(source,folder,{'id':-1000},models)
            saved=json.loads((Path(folder)/'reports/job--1000.json').read_text())
            self.assertEqual(result,saved)
            self.assertEqual(saved['languages'],['en','fr'])
            for key in ('readings','regions','words','text','prompt_history_resets'):
                self.assertNotIn(key,saved)
            self.assertNotIn('Hello there',json.dumps(saved))
            self.assertTrue(saved['language_observations'])
            self.assertTrue(all(set(r)=={'start','end','language','language_probability'} for r in saved['language_observations']))

    def test_selected_specialists_receive_routed_original_audio_and_supply_their_own_times(self):
        from test_language_regions import fixture_region
        inventory=self.inventory();original=copy.deepcopy(inventory);job={'id':-1001};models=Mock()
        french={'text':'Bonjour.','items':[{'text':'Bonjour.','start':3.,'end':4.}],
                'language_observations':[{'start':0.,'end':19.,'language':'en'},
                                         {'start':19.,'end':38.,'language':'fr'}]}
        english={'text':'Hello.','items':[{'text':'Hello.','start':2.,'end':3.}]}
        def read(job,media,models,device,region,clip,**kwargs):
            clip.write_bytes(b'original PCM')
            self.assertEqual(str(media),'original')
            self.assertEqual((region['start'],region['end']),(18.,38.) if region['language']=='fr' else (0.,18.))
            return french if region['language']=='fr' else english
        regions=[fixture_region('en',0.,18.),fixture_region('fr',18.,38.)]
        with tempfile.TemporaryDirectory() as folder,patch.object(speech_inventory,'route',return_value=(regions,Path('pcm'))),patch.object(worker,'check_cancelled'), \
                patch.object(worker,'update_job'),patch.object(worker,'save_asr_trace'), \
                patch.object(worker,'release_cloud_gpu_memory'), \
                patch.object(reader_timing,'align_result',side_effect=lambda *args:args[-1]), \
                patch.object(worker,'read_language_region',side_effect=read):
            rows=speech_inventory.read_inventory(worker,job,Path('original'),models,'cpu',inventory,folder)
        self.assertEqual(inventory,original)
        self.assertEqual([(r['source'],r['start'],r['source_language']) for r in rows],
                         [('Hello.',2.,'en'),('Bonjour.',21.,'fr')])
        self.assertEqual(job['language_reader_plan']['status'],'complete')
        self.assertEqual([(r['start'],r['end']) for r in job['language_reader_plan']['regions']],[(0.,18.),(18.,38.)])

    def test_inventory_readers_do_not_receive_v3_source_or_time_regions(self):
        selected=language_inventory.readers(self.inventory())
        self.assertEqual([r['language'] for r in selected],['en','fr'])
        self.assertTrue(all('start' not in r and 'text' not in r for r in selected))

    def test_incomplete_or_missing_language_cannot_choose_an_unrelated_model(self):
        for change in ({'generator_exhausted':False},{'languages':[]},{'languages':['ar']}):
            with self.subTest(change=change),self.assertRaises(ValueError):
                language_inventory.readers({**self.inventory(),**change})

    def test_language_codes_only_and_probability_boundary_is_unchanged(self):
        languages=[]
        for code,p in [('en',.8),('fr',.79),('en',.95),('zz',.99),('es',float('nan'))]:
            language_inventory.add_language(languages,code,p)
        self.assertEqual(languages,['en'])

    def test_multilingual_specialist_uses_its_own_native_language_and_times(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        import full_track_whisper
        from language_readers import READERS
        def segment(language,text,start):
            return SimpleNamespace(language=language,language_probability=.95,text=text,
                                   start=start,end=start+1,
                                   words=[SimpleNamespace(word=text,start=start,end=start+1)])
        models=Mock();models.create_whisper.return_value.transcribe.return_value=(
            [segment('en','Hello.',1.),segment('fr','Bonjour.',3.)],None)
        region={'start':0.,'end':10.,'language':'fr','reader':READERS['fr'],'independent_languages':True}
        with patch.object(worker.subprocess,'run'),patch.object(full_track_whisper,'capture_segment_languages',return_value=nullcontext()):
            result=worker.read_language_region({},Path('original'),models,'cpu',region,Path('clip'))
        self.assertEqual(result['text'],'Bonjour.')
        self.assertEqual(result['items'],[{'text':'Bonjour.','start':3.,'end':4.}])
        self.assertEqual([r['language'] for r in result['language_observations']],['en','fr'])
        self.assertIsNone(models.create_whisper.return_value.transcribe.call_args.kwargs['language'])
        self.assertTrue(models.create_whisper.return_value.transcribe.call_args.kwargs['multilingual'])

    def test_unresolved_routing_never_uses_v3_word_times_as_a_fallback(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(speech_inventory,'route',side_effect=ValueError('Språket är olöst')), \
                patch.object(worker,'read_language_region') as read:
            with self.assertRaisesRegex(ValueError,'olöst'):
                speech_inventory.read_inventory(worker,{'id':-1002},Path('original'),Mock(),'cpu',self.inventory(),folder)
        read.assert_not_called()
