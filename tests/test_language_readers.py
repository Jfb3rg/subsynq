from pipeline_profiles import separate_translator
import copy
import base64
import hashlib
import io
import json
import secrets
import tarfile
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import language_readers
import worker
import cloud_gpu


def language_map():
    return {'status': 'complete', 'duration_seconds': 38., 'regions': [
        {'start': 0., 'end': 20., 'language': 'en', 'status': 'candidate'},
        {'start': 20., 'end': 38., 'language': 'sv', 'status': 'candidate'}]}


class ReaderPlanTests(unittest.TestCase):
    def test_diagnostic_plan_keeps_unresolved_coverage_without_choosing_a_reader(self):
        data=language_map();data['regions'][0].update(language=None,status='uncertain')
        with self.assertRaises(ValueError):language_readers.plan(data)
        result=language_readers.plan(data,collect_unresolved=True)
        self.assertIsNone(result[0]['reader'])
        self.assertTrue(result[0]['unresolved'])
        self.assertEqual((result[0]['start'],result[0]['end']),(0.,20.))
        self.assertEqual(result[1]['reader']['id'],'kb-swedish')
        windows=language_readers.reading_windows(result)
        self.assertEqual(windows[0]['start'],0.)
        self.assertEqual(windows[0]['end'],20.)

    def test_native_contraction_pieces_use_original_spelling_and_measured_combined_span(self):
        region={**language_readers.plan(language_map())[0], 'language':'fr'}
        result=language_readers.timed_rows({'text':"Qu'est-ce qu'il se passe ?",'items':[
            {'text':'Qu','start':1.,'end':1.2},{'text':"'est",'start':1.2,'end':1.3},
            {'text':'-ce','start':1.3,'end':1.4},{'text':'qu','start':1.4,'end':1.4},
            {'text':"'il",'start':1.4,'end':1.5},{'text':'se','start':1.5,'end':1.6},
            {'text':'passe','start':1.6,'end':1.8},{'text':'?','start':1.8,'end':1.9}]},region)
        self.assertEqual(result[0]['source'],"Qu'est-ce qu'il se passe?")
        word=result[0]['asr_words'][1]
        self.assertEqual((word['text'],word['start'],word['end']),("qu'il",1.4,1.5))
        self.assertEqual(len(word['native_pieces']),2)
        self.assertEqual(word['native_pieces'][0]['start'],word['native_pieces'][0]['end'])

    def test_zero_duration_whole_word_cannot_be_absorbed_across_original_whitespace(self):
        with self.assertRaises(ValueError):
            language_readers.timed_rows({'text':'Close the door.', 'items':[
                {'text':'Close','start':1.,'end':1.2},{'text':'the','start':1.2,'end':1.2},
                {'text':'door.','start':1.2,'end':1.6}]},language_readers.plan(language_map())[0])

    def _owned_region(self):
        return {'start':90.92,'end':108.184,'owner_start':92.592,'owner_end':108.184,'language':'fr','status':'candidate','reader':{'id':'whisper-french'}}

    def _french_reading(self):
        text="C'est pas la matière des icônes... Elles sont faites de 2 bouts !"
        return {'text':text,'items':[
            {'text':'C','start':0.,'end':0.},{'text':"'est",'start':0.,'end':0.},{'text':'pas','start':0.,'end':0.},{'text':'la','start':0.,'end':0.},
            {'text':'matière','start':0.,'end':.26},{'text':'des','start':.26,'end':.4},{'text':'icônes...','start':.4,'end':.96},
            {'text':'Elles','start':2.,'end':2.3},{'text':'sont','start':2.3,'end':2.34},{'text':'faites','start':2.34,'end':2.56},
            {'text':'de','start':2.56,'end':2.76},{'text':'2','start':2.76,'end':2.88},{'text':'bouts','start':2.88,'end':3.26},{'text':'!','start':3.26,'end':3.62}]}

    def test_words_without_duration_outside_the_owned_interval_do_not_reject_the_region(self):
        rows=language_readers.timed_rows(self._french_reading(),self._owned_region())
        text=' '.join(w['text'] for r in rows for w in r['asr_words'])
        self.assertIn('Elles',text);self.assertNotIn("C'est",text)
        self.assertTrue(all(w['end']>w['start'] for r in rows for w in r['asr_words']))

    def test_a_word_without_duration_inside_the_owned_interval_keeps_its_instant_when_it_is_one_in_five_or_fewer(self):
        reading=self._french_reading();reading['items'][9]={'text':'faites','start':2.34,'end':2.34}
        reading['items'][8]={'text':'sont','start':2.3,'end':2.34}
        region=self._owned_region()
        owned=[i for i in reading['items'] if region['owner_start']<=region['start']+(i['start']+i['end'])/2<region['owner_end']]
        zero=[i for i in owned if i['end']<=i['start']]
        if len(zero)*5<=len(owned):
            rows=language_readers.timed_rows(reading,region)
            self.assertIn('faites',' '.join(w['text'] for r in rows for w in r['asr_words']))
        else:
            with self.assertRaises(ValueError):language_readers.timed_rows(reading,region)
        many={**reading,'items':[{**i,'end':i['start']} if k%2 else i for k,i in enumerate(reading['items'])]}
        with self.assertRaises(ValueError):language_readers.timed_rows(many,region)

    def test_the_native_reading_is_kept_when_only_context_words_have_no_duration(self):
        import reader_timing
        worker=Mock();job={'id':1}
        reading=self._french_reading()
        result=reader_timing.align_result(worker,job,Mock(),'cpu',self._owned_region(),Path('/tmp/none.wav'),reading)
        self.assertIs(result,reading)
        worker.qwen_forced_align.assert_not_called()

    def test_french_and_german_select_their_provisioned_language_specialists(self):
        data=language_map()
        data['regions'][0]['language']='fr'
        data['regions'][1]['language']='de'
        result=language_readers.plan(data)
        self.assertEqual([r['reader']['name'] for r in result],
                         ['bofenghuang/whisper-large-v3-french','primeline/whisper-large-v3-german'])
        for region in result:
            self.assertTrue(region['reader']['cloud_reader'])
            self.assertTrue(region['reader']['local_path'].startswith('/models/hf-files/'))
            self.assertTrue(region['reader']['local_path'].endswith('/ctranslate2'))

    def test_each_language_selects_its_own_primary_reader(self):
        result = language_readers.plan(language_map())
        self.assertEqual([r['reader']['id'] for r in result], ['parakeet-en-v2', 'kb-swedish'])
        self.assertFalse(any(r['reader']['name'] in ('large-v3', 'large-v2') for r in result))

    def test_unknown_conflicting_unsupported_and_incomplete_map_do_not_choose_default(self):
        for edit in [{'status': 'conflict'}, {'language': None}, {'language': 'xx'}]:
            data=language_map();data['regions'][0].update(edit)
            with self.assertRaises(ValueError):language_readers.plan(data)
        data=language_map();data['status']='incomplete'
        with self.assertRaises(ValueError):language_readers.plan(data)
        data=language_map();data['regions'][1]['start']=21.
        with self.assertRaises(ValueError):language_readers.plan(data)

    def test_timed_words_preserve_all_text_native_times_and_model_identity(self):
        region=language_readers.plan(language_map())[0]
        result=language_readers.timed_rows({'text':'Close the door.', 'items':[
            {'text':'Close','start':1.,'end':1.3}, {'text':'the','start':1.3,'end':1.5},
            {'text':'door.','start':1.5,'end':2.}]},region)
        self.assertEqual(result[0]['source'],'Close the door.')
        self.assertEqual(result[0]['source_reader'],'parakeet-en-v2')
        self.assertEqual(result[0]['asr_source_sha256'],hashlib.sha256(b'Close the door.').hexdigest())
        self.assertEqual(result[0]['start'],1.)
        self.assertNotIn('confidence',result[0])
        self.assertNotIn('confirmed_source_words',result[0])

    def test_spanish_opening_punctuation_alone_is_not_a_cue(self):
        region = {'language': 'es', 'reader': language_readers.READERS['es'], 'start': 0., 'end': 8.}
        reading = {'text': '¡ ¿No?', 'items': [
            {'text': '¡', 'start': 1., 'end': 1.4},
            {'text': '¿No?', 'start': 2.8, 'end': 3.2},
        ]}
        rows = language_readers.timed_rows(reading, region)
        self.assertEqual([(row['source'], row['start'], row['end']) for row in rows], [('¿No?', 2.8, 3.2)])

    def test_missing_words_and_invalid_timestamps_stop_instead_of_changing_text(self):
        region=language_readers.plan(language_map())[0]
        for reading in [
            {'text':'Close the door.','items':[{'text':'Close','start':1.,'end':2.}]},
            {'text':'Hello.','items':[]},
            {'text':'Hello.','items':[{'text':'Hello.','start':3.,'end':2.}]},
            {'text':'Hello.','items':[{'text':'Hello.','start':0.,'end':float('nan')}]},
        ]:
            with self.assertRaises(ValueError):language_readers.timed_rows(reading,region)

    def test_only_short_uncertain_tail_can_be_empty_speech_probe(self):
        data=language_map();data['regions'][1].update(language=None,status='uncertain')
        tail=language_readers.plan(data)[-1]
        self.assertTrue(tail['probe_only'])
        self.assertIsNone(tail['language'])
        self.assertEqual(tail['reader']['id'], 'qwen3-asr')
        data['regions'][1]['status']='conflict'
        with self.assertRaises(ValueError):language_readers.plan(data)

    def test_long_region_has_bounded_audio_windows_and_unique_owner_coverage(self):
        region={**language_readers.plan(language_map())[0],'end':7200.}
        windows=language_readers.reading_windows([region])
        self.assertEqual(windows[0]['owner_start'],0.)
        self.assertEqual(windows[-1]['owner_end'],7200.)
        self.assertTrue(all(a['owner_end']==b['owner_start'] for a,b in zip(windows,windows[1:])))
        self.assertTrue(all(w['end']-w['start']<=94 for w in windows))
        self.assertTrue(all(0<=w['start']<w['end']<=7200 for w in windows))


class BoundaryEvidenceTests(unittest.TestCase):
    def region(self):
        return {'start': 10., 'end': 20., 'owner_start': 10., 'owner_end': 20.,
                'language': 'fr', 'reader': language_readers.READERS['fr']}

    def test_context_crosses_coarse_boundary_but_preserves_original_ownership_and_film_bounds(self):
        region=self.region();region['boundary_probes']=[];before=copy.deepcopy(region)
        windows=language_readers.boundary_windows(region,22.)
        self.assertEqual([(r['start'],r['end']) for r in windows],[(8.,22.),(6.,22.)])
        self.assertTrue(all((r['owner_start'],r['owner_end'])==(10.,20.) for r in windows))
        self.assertTrue(all('boundary_probes' not in r for r in windows))
        self.assertEqual(region,before)
        self.assertEqual(language_readers.boundary_windows({**region,'start':0.,'end':22.},22.),[])

    def test_unbounded_and_invalid_audio_windows_are_rejected(self):
        for edit,total in [({'start':True},22.),({'end':float('nan')},22.),({'end':23.},22.),
                           ({'end':200.},300.),({},float('inf'))]:
            with self.assertRaises(ValueError):language_readers.boundary_windows({**self.region(),**edit},total)

    def test_context_only_words_cannot_silently_become_an_empty_primary_region(self):
        window=language_readers.boundary_windows(self.region(),30.)[0]
        reading={'text':'Bonjour.', 'items':[{'text':'Bonjour.','start':.5,'end':1.}]}
        with self.assertRaisesRegex(ValueError,'utanför eget ljudområde'):
            language_readers.timed_rows(reading,window)
        evidence=language_readers.boundary_evidence(reading,window)
        self.assertEqual(evidence['candidate_rows'][0]['source'],'Bonjour.')
        self.assertEqual((evidence['outside_owner_words'][0]['start'],evidence['outside_owner_words'][0]['end']),(8.5,9.))
        self.assertFalse(evidence['can_replace_source'])
        self.assertEqual(evidence['native_validation'],'valid')

    def test_word_crossing_coarse_boundary_keeps_its_full_native_time(self):
        window=language_readers.boundary_windows(self.region(),30.)[0]
        reading={'text':'Bonjour.', 'items':[{'text':'Bonjour.','start':11.8,'end':12.5}]}
        evidence=language_readers.boundary_evidence(reading,window)
        word=evidence['outside_owner_words'][0]
        self.assertAlmostEqual(word['start'],19.8)
        self.assertEqual(word['end'],20.5)
        self.assertNotIn('confirmed_source_words',evidence['candidate_rows'][0])

    def test_agreement_is_only_described_and_any_rejected_or_contradicting_variant_counts(self):
        windows=language_readers.boundary_windows(self.region(),30.)
        probes=[language_readers.boundary_evidence({'text':'Bonjour.', 'items':[
            {'text':'Bonjour.','start':12.-w['start'],'end':13.-w['start']}]},w) for w in windows]
        summary=language_readers.boundary_comparison(probes)
        self.assertTrue(summary['wordings_agree']);self.assertFalse(summary['can_replace_source'])
        self.assertEqual(summary['max_word_time_difference_seconds'],0.)
        for second in [language_readers.boundary_evidence({'text':'Bonsoir.', 'items':[
                {'text':'Bonsoir.','start':6.,'end':7.}]},windows[1]),
                language_readers.boundary_evidence({'text':'','items':[]},windows[1])]:
            summary=language_readers.boundary_comparison([probes[0],second])
            self.assertFalse(summary['wordings_agree'])
            self.assertIsNone(summary['max_word_time_difference_seconds'])
            self.assertFalse(summary['can_replace_source'])

    def test_audio_errors_propagate_and_already_collected_probes_remain_serializable(self):
        record=self.region();pending=[{'reason':'unresolved'}]
        plan={'readings':[record],'pending_regions':pending}
        job={'id':-880,'language_reader_plan':plan}
        response={'text':'Bonjour.', 'items':[{'text':'Bonjour.','start':4.,'end':5.}]}
        saved=[]
        with tempfile.TemporaryDirectory() as root, patch.object(worker,'check_cancelled'), \
                patch.object(worker,'save_asr_trace',side_effect=lambda j,p:saved.append(json.dumps(p))), \
                patch.object(worker,'read_language_region',side_effect=[response,RuntimeError('model unavailable')]) as read:
            with self.assertRaisesRegex(RuntimeError,'model unavailable'):
                worker.collect_language_boundary_probes(job,Path('original'),Mock(),'cpu',30.,root,record)
        self.assertEqual(read.call_count,2)
        self.assertEqual(len(record['boundary_probes']),1)
        self.assertEqual(len(saved),2)
        self.assertEqual(pending,[{'reason':'unresolved'}])
        json.dumps(job)

    def test_cloud_diagnostic_never_starts_a_local_reader(self):
        with patch.object(worker,'read_language_region') as read:
            with self.assertRaisesRegex(RuntimeError,'ingen CPU-reserv'):
                worker.collect_language_boundary_probes({},Path('original'),Mock(),'cloud-vast',30.,'.',self.region())
        read.assert_not_called()


class PipelineHandoffTests(unittest.TestCase):
    def test_french_cloud_route_loads_only_remote_specialist_without_local_cpu_arguments(self):
        region=language_readers.plan({**language_map(),'regions':[
            {'start':0.,'end':38.,'language':'fr','status':'candidate'}]})[0]
        models=Mock();word=SimpleNamespace(word='Bonjour.',start=1.,end=2.)
        models.create_whisper.return_value.transcribe.return_value=([SimpleNamespace(text='Bonjour.',words=[word])],None)
        with tempfile.TemporaryDirectory() as root,patch.object(worker.subprocess,'run'), \
                patch.object(worker,'cloud_base_url',return_value='https://rental.invalid'):
            result=worker.read_language_region({'audio_stream':2},Path('original'),models,'cloud-vast',region,Path(root)/'audio.wav')
        models.create_whisper.assert_called_once_with('bofenghuang/whisper-large-v3-french')
        self.assertEqual(result['text'],'Bonjour.')

    def run_pipeline(self, root, response, mapped=None, speech=None, collect_unresolved=False):
        media=Path(root)/'film.wav';media.write_bytes(b'original audio fixture')
        models=Mock();models.remote=None
        models.qwen.side_effect=lambda method,*args:method(*args)
        word=SimpleNamespace(word='Tack.',start=1.,end=2.)
        models.create_whisper.return_value.transcribe.return_value=([SimpleNamespace(text='Tack.',words=[word])],None)
        def ffmpeg(command,**kwargs):
            self.assertIn('0:2',command)
            Path(command[-1]).write_bytes(b'original audio fixture')
        data=mapped or language_map();data['readings']=[{'text':'MAP WORDS MUST NEVER BE TRANSLATED'}]
        replies=iter(response) if isinstance(response,list) else None
        job={'id':-888,'audio_stream':2,'audio_choice':{'index':2}}
        with patch.object(worker,'select_audio_track'), patch.object(worker,'scan_full_language_map',return_value=data), \
                patch.object(worker,'resolve_language_routing',return_value=data), \
                patch.object(worker,'QWEN_ASR_URL','http://qwen-asr:8091'), \
                patch.object(worker,'decode_audio',return_value=b'wave'), \
                patch.object(worker,'get_speech_timestamps',return_value=speech or []), \
                patch.object(worker,'update_job'),patch.object(worker,'check_cancelled'), \
                patch.object(worker,'save_asr_trace'),patch.object(worker.subprocess,'run',side_effect=ffmpeg), \
                patch.object(worker,'qwen_request_json',side_effect=lambda *a,**k: next(replies) if replies else response) as request:
            rows=worker.transcribe_language_regions(job,media,Mock(),models,'cpu',38.,
                                                    collect_unresolved=collect_unresolved)
        self.assertEqual(request.call_args.args[0].data,b'original audio fixture')
        return job,rows,models

    def test_partial_collection_reads_known_later_audio_but_cannot_return_a_complete_transcript(self):
        data=language_map();data['regions'][0].update(language=None,status='uncertain')
        data['regions'][1]['language']='en'
        response={'status':'ok','device':'cpu','reader':'parakeet-en-v2','text':'Hello.',
                  'items':[{'text':'Hello.','start':1.,'end':2.}]}
        with tempfile.TemporaryDirectory() as root,self.assertRaises(language_readers.IncompleteLanguageEvidence) as caught:
            self.run_pipeline(root,response,data,collect_unresolved=True)
        error=caught.exception
        self.assertEqual(len(error.partial_rows),1)
        self.assertEqual(error.partial_rows[0]['source'],'Hello.')
        self.assertEqual(error.partial_rows[0]['start'],21.)
        self.assertNotIn('confirmed_source_words',error.partial_rows[0])
        self.assertEqual(error.pending_regions[0]['reason'],'unresolved_language')

    def test_invalid_native_words_are_saved_as_pending_and_never_enter_partial_transcript(self):
        data=language_map();data['regions'][0].update(language=None,status='uncertain')
        data['regions'][1]['language']='en'
        response={'status':'ok','device':'cpu','reader':'parakeet-en-v2','text':'Hello.',
                  'items':[{'text':'Hello.','start':1.,'end':1.}]}
        with tempfile.TemporaryDirectory() as root,self.assertRaises(language_readers.IncompleteLanguageEvidence) as caught:
            self.run_pipeline(root,response,data,collect_unresolved=True)
        self.assertEqual(caught.exception.partial_rows,[])
        self.assertEqual(len(caught.exception.pending_regions),2)

    def test_empty_primary_region_cannot_disappear_when_another_region_has_text(self):
        empty={'status':'ok','device':'cpu','reader':'parakeet-en-v2','text':'','items':[]}
        with tempfile.TemporaryDirectory() as root,self.assertRaisesRegex(ValueError,'ytterligare ljudkontroll'):
            self.run_pipeline(root,empty)
        with tempfile.TemporaryDirectory() as root,self.assertRaises(language_readers.IncompleteLanguageEvidence) as caught:
            self.run_pipeline(root,empty,collect_unresolved=True)
        self.assertEqual([r['source'] for r in caught.exception.partial_rows],['Tack.'])
        self.assertEqual(caught.exception.pending_regions[0]['start'],0.)
        self.assertIn('ytterligare ljudkontroll',caught.exception.pending_regions[0]['reason'])

    def test_diagnostic_collection_rejects_cloud_before_any_model_load(self):
        models=Mock()
        with patch.object(worker,'cloud_base_url',return_value='https://rental.invalid'):
            with self.assertRaisesRegex(RuntimeError,'CPU-prov'):
                worker.transcribe_language_regions({'id':-882},Path('video'),None,models,'cloud-vast',38.,
                                                  collect_unresolved=True)
        models.create_whisper.assert_not_called()
        models.qwen.assert_not_called()

    def test_only_explicit_diagnostic_collection_rereads_failed_primary_boundaries(self):
        empty={'status':'ok','device':'cpu','reader':'parakeet-en-v2','text':'','items':[]}
        with tempfile.TemporaryDirectory() as root,patch.object(worker,'collect_language_boundary_probes') as probe:
            with self.assertRaises(ValueError):self.run_pipeline(root,empty)
            probe.assert_not_called()
            with self.assertRaises(language_readers.IncompleteLanguageEvidence):
                self.run_pipeline(root,empty,collect_unresolved=True)
            self.assertEqual(probe.call_count,1)
            self.assertEqual(probe.call_args.args[-1]['outcome'],'rejected_native_timing_or_text')

    @separate_translator
    def test_actual_specialist_words_flow_to_translation_not_whisper_map_words(self):
        response={'status':'ok','device':'cpu','reader':'parakeet-en-v2','text':'Please stop.',
                  'items':[{'text':'Please','start':1.,'end':1.4},{'text':'stop.','start':1.4,'end':2.}]}
        with tempfile.TemporaryDirectory() as root:
            job,rows,models=self.run_pipeline(root,response)
        calls=[]
        def llm(request):
            calls.append(request)
            if request['model']=='gemma4:12b':
                source=json.loads(request['prompt'])['source']
                return {'done_reason':'stop','response':json.dumps({'language':'en' if 'Please' in source else 'sv'})}
            self.assertIn('Please stop.',request['prompt'])
            self.assertNotIn('MAP WORDS',request['prompt'])
            return {'done_reason':'stop','response':'Sluta, tack.'}
        with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'MODEL_NAME','gemma4:12b'), \
                patch.object(worker,'call_ollama',side_effect=llm),patch.object(worker,'check_cancelled'):
            translated=worker.translate(job,rows)
        self.assertEqual(translated[0]['source'],'Please stop.')
        self.assertEqual(translated[0]['sv'],'Sluta, tack.')
        self.assertEqual(translated[1]['sv'],'Tack.')
        self.assertEqual(job['language_reader_plan']['status'],'complete')
        models.create_whisper.assert_called_once()
        self.assertEqual(models.create_whisper.call_args.args[0],'KBLab/kb-whisper-large')

    def test_wrong_execution_device_is_not_accepted_as_cpu_result(self):
        with tempfile.TemporaryDirectory() as root,self.assertRaisesRegex(RuntimeError,'hårdvara'):
            self.run_pipeline(root,{'status':'ok','device':'cuda','reader':'parakeet-en-v2','text':'Hello.','items':[]})

    def test_uncertain_tail_is_cleared_only_when_asr_and_vad_both_find_nothing(self):
        data=language_map();data['regions'][1].update(language=None,status='uncertain')
        first={'status':'ok','device':'cpu','reader':'parakeet-en-v2','text':'Hello.',
               'items':[{'text':'Hello.','start':1.,'end':2.}]}
        empty={**first,'text':'','items':[]}
        with tempfile.TemporaryDirectory() as root:
            job,rows,_=self.run_pipeline(root,[first,empty],data)
        self.assertEqual(len(rows),1)
        self.assertEqual(job['language_reader_plan']['readings'][-1]['outcome'],'no_decoded_speech')

    def test_any_words_or_vad_speech_in_uncertain_tail_prevent_automatic_clearance(self):
        data=language_map();data['regions'][1].update(language=None,status='uncertain')
        first={'status':'ok','device':'cpu','reader':'parakeet-en-v2','text':'Hello.',
               'items':[{'text':'Hello.','start':1.,'end':2.}]}
        for tail,speech in [(first,[]),({**first,'text':'','items':[]},[{'start':0,'end':16000}])]:
            with tempfile.TemporaryDirectory() as root,self.assertRaisesRegex(ValueError,'möjlig taltext'):
                self.run_pipeline(root,[first,tail],copy.deepcopy(data),speech)


class BootCompactionTests(unittest.TestCase):
    def evaluate(self, source, expression):
        original, compacted = {}, {}
        exec(source,original)
        compact=cloud_gpu.compact_python(source, rename_locals=True)
        exec(compact,compacted)
        self.assertEqual(eval(expression,original),eval(expression,compacted))
        return compact

    def test_keyword_parameters_globals_import_aliases_and_comprehensions(self):
        source='''a = 9
def compute(value, *, factor=2):
    global a
    a += 1
    long_result = value * factor
    import math as b
    return [item + long_result + a for item in range(3)], b.sqrt(4)
'''
        compact=self.evaluate(source,'compute(value=3, factor=4)')
        self.assertIn('factor=2',compact)

    def test_nested_scopes_introspection_and_shadowed_iterator_keep_bindings(self):
        source='''def compute(values):
    original = list(values)
    first = [original for original in original]
    closure = lambda: original
    return first, closure(), locals()['original']
'''
        self.evaluate(source,'compute([2,3])')

    def test_unused_import_and_exception_names_cannot_capture_renamed_variable(self):
        source='''def compute():
    long_result = 7
    import math as a
    try:
        1/0
    except Exception as b:
        pass
    return long_result
'''
        self.evaluate(source,'compute()')

    def test_real_specialist_boot_has_runtime_complete_sources_and_150_character_reserve(self):
        sources={name:Path('/ai',name).read_text() for name in
                 ['cloud_cpu_service.py','qwen_asr_service.py','constraints-qwen.txt','constraints-worker.txt']}
        for _ in range(4):
            cert,key=worker.make_chain_certificate()
            script=cloud_gpu.build_chain_onstart_script(secrets.token_urlsafe(24),
                ['translategemma:12b','gemma4:26b'],device='cuda',tls_cert=cert,tls_key=key,
                gateway_source=sources['cloud_cpu_service.py'],qwen_source=sources['qwen_asr_service.py'],
                qwen_constraints=sources['constraints-qwen.txt'],whisper_constraints=sources['constraints-worker.txt'],
                specialist_runtime=True)
            self.assertLessEqual(len(script),cloud_gpu.MAX_ONSTART_CHARS-150)
            encoded=script.split("<<'SUBSYNQ_BUNDLE_EOF'\n",1)[1].split('SUBSYNQ_BUNDLE_EOF',1)[0]
            with tarfile.open(fileobj=io.BytesIO(base64.b85decode(encoded.strip())),mode='r:xz') as bundle:
                files={member.name:bundle.extractfile(member).read().decode() for member in bundle.getmembers()}
            self.assertIn('nemo_toolkit[asr]==2.7.0',files['bootstrap.sh'])
            self.assertIn('/specialist/parakeet-en-v2',files['qwen_asr_service.py'])
            compile(files['qwen_asr_service.py'],'<transported-service>','exec')


if __name__=='__main__':unittest.main()
