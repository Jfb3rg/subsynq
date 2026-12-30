import base64
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock,patch
import wave
import language_inventory
import language_regions as routing
import speech_inventory
import region_routing
import reader_timing
import worker


def inventory(total=50.):
    return {'method':language_inventory.METHOD,'status':'complete','generator_exhausted':True,
            'transcribe_calls':1,'duration_seconds':total,'input_scope':'entire_selected_audio_track',
            'languages':['es','en'],'language_observations':[],'audio_sha256':'x'}


def decision(start,end,code):
    return routing.decide({'start':start,'end':end,'context_start':start,'context_end':end,
                           'vad_speech':True,'strict_vad_speech':True},
                          {'language':code},{'language':code,'probability':.95})


def fixture_region(code,start,end,reader_id=None,**extra):
    from language_readers import reader_for
    return {'start':start,'end':end,'owner_start':start,'owner_end':end,
            'language':code,'reader':reader_for(code,reader_id),'allow_empty_specialist':True,
            'align_language':True,'independent_languages':False,**extra}


class RoutingTests(TestCase):
    def test_gap_recovery_uses_matching_language_and_independent_speech_detection(self):
        original = [decision(2., 4., 'en'), decision(15., 20., 'fr')]
        gaps = routing.uncovered_intervals(original, 25.)
        self.assertEqual(gaps, [(0., 2.), (4., 15.), (20., 25.)])
        self.assertEqual(routing.gap_units(gaps, []), [])
        units = routing.gap_units(gaps, [{'start': 5., 'end': 6.},
                                         {'start': 6.4, 'end': 8.},
                                         {'start': 21., 'end': 22.}])
        self.assertEqual(len(units), 2)
        moderately_certain = {**units[0], 'whisper': {'language': 'fr', 'probability': .71},
                              'qwen': {'language': 'fr'}}
        self.assertEqual(routing.admit_gap(moderately_certain)['status'], 'unconfirmed_gap')
        self.assertEqual(routing.admit_gap({**moderately_certain, 'third': {'language': 'mk', 'probability': .36}})['status'], 'candidate')
        self.assertEqual(routing.admit_gap({**moderately_certain, 'third': {'language': 'en', 'probability': .7}})['status'], 'unconfirmed_gap')
        french = routing.admit_gap({**moderately_certain, 'third': {'language': 'fr', 'probability': .8}})
        mismatch = routing.admit_gap({**units[1], 'whisper': {'language': 'en', 'probability': .9},
                                       'qwen': {'language': 'fr'}})
        out = routing.regions(sorted([*original, french, mismatch], key=lambda x:x['start']), 25.)
        recovered = next(region for region in out if region.get('gap_speech_candidate'))
        self.assertEqual(recovered['reader']['id'], 'whisper-french')
        self.assertEqual((recovered['start'], recovered['owner_start'], recovered['owner_end']), (4., 4.35, 8.65))
        self.assertTrue(recovered['no_vad'])
        self.assertEqual(mismatch['status'], 'unconfirmed_gap')

    def test_partial_whole_track_never_starts_any_following_model(self):
        fake=Mock()
        for changed in ({'generator_exhausted':False},{'transcribe_calls':2},{'status':'running'}):
            with self.subTest(changed=changed),self.assertRaises(ValueError):
                region_routing.route(fake,{},Path('media'),Mock(),'cpu',{**inventory(),**changed},Path('/unused'))
        fake.routing_speech_spans.assert_not_called()
        fake.qwen_language_batch.assert_not_called()

    def test_faint_native_intervals_survive_negative_vad_and_windows_are_bounded(self):
        mapped=inventory();mapped['language_observations']=[{'start':30.,'end':35.,'language':'fr','language_probability':.4}]
        data=routing.units(mapped,[{'start':0.,'end':25.}],[])
        self.assertTrue(any(r['start']<=30 and r['end']>=35 for r in data))
        self.assertTrue(all(r['end']-r['start']<=12 for r in data))
        self.assertTrue(any(not r['vad_speech'] for r in data))

    def test_agreement_does_not_remove_probability_or_unknown_language_requirements(self):
        unit={'start':1.,'end':3.,'context_start':0.,'context_end':4.,'strict_vad_speech':True}
        self.assertEqual(routing.decide(unit,{'language':'es'},{'language':'es','probability':.79})['status'],'unresolved')
        self.assertEqual(routing.decide(unit,{'language':'fr'},{'language':'es','probability':.99})['status'],'unresolved')
        self.assertEqual(routing.decide(unit,{'language':'es'},{'language':'es','probability':.8})['language'],'es')
        with self.assertRaises(ValueError):routing.decide(unit,{}, {'language':'es','probability':float('nan')})

    def test_empty_answer_with_detected_speech_remains_unresolved(self):
        unit={'start':1.,'end':3.,'strict_vad_speech':True}
        answer={'language':'en','probability':.3}
        self.assertEqual(routing.decide(unit,{'language':None},answer)['status'],'unresolved')
        weak=routing.decide({**unit,'strict_vad_speech':False},{'language':None},answer)
        self.assertEqual((weak['status'],weak['basis']),('unresolved',routing.WEAK_NO_SPEECH_BASIS))

    def test_qwen_cannot_veto_a_language_it_does_not_support(self):
        unit={'start':1.,'end':3.,'strict_vad_speech':True}
        result=routing.decide(unit,{'language':'en'},{'language':'no','probability':.95})
        self.assertEqual(result['language'],'no')
        self.assertEqual(result['basis'],'whisper_language_not_supported_by_qwen')
        self.assertFalse(result['confirmed_source_words'])

    def test_context_cannot_expand_across_a_known_other_language(self):
        before=decision(0.,5.,'en');after=decision(9.,15.,'fr')
        weak={'start':6.,'end':8.,'qwen':{'language':'es'},'whisper':{}}
        result=routing.expanded(weak,[before,after],20.)
        self.assertEqual((result['context_start'],result['context_end']),(5.,9.))

    def test_routed_models_padding_and_timeline_never_use_mapper_words(self):
        source=[decision(1.,10.,'es'),decision(15.,25.,'en')]
        actual=routing.regions(source,30.)
        self.assertEqual([r['reader']['id'] for r in actual],['whisper-spanish','ctc-spanish-mx','parakeet-en-v2'])
        self.assertEqual([(r['start'],r['end']) for r in actual],[(0.,12.),(0.,12.),(13.,27.)])
        self.assertTrue(all(not r['independent_languages'] and not r['source_words_approved'] for r in actual))
        self.assertTrue(all('text' not in r and 'items' not in r for r in actual))

    def test_unknown_or_unsupported_language_never_selects_an_english_fallback(self):
        with self.assertRaises(ValueError):routing.regions([{'start':0.,'end':5.,'status':'unresolved'}],10.)
        with self.assertRaisesRegex(ValueError,'saknas'):routing.regions([{'start':0.,'end':5.,'status':'candidate','language':'xx'}],10.)

        region,=routing.regions([decision(0.,5.,'th')],10.)
        self.assertEqual((region['language'],region['reader']['id'],region['missing_specialist'],region['allowed_languages']),
                         ('th','whisper-large-v3-generalist','th',['th']))
        self.assertEqual((region['owner_start'],region['owner_end']),(0.,5.))

    def test_pcm_cropping_preserves_samples_exactly(self):
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'source.wav';target=Path(folder)/'clip.wav'
            payload=b'\x01\x00'*16000+b'\x02\x00'*16000
            with wave.open(str(source),'wb') as wav:
                wav.setparams((1,2,16000,0,'NONE','not compressed'));wav.writeframes(payload)
            self.assertEqual(region_routing.pcm_clip(source,target,.5,1.5),(.5,1.5))
            with wave.open(str(target)) as wav:self.assertEqual(wav.readframes(16000),payload[16000:48000])
            with self.assertRaises(ValueError):region_routing.pcm_clip(source,target,0.,3.)


class ThirdCheckTests(TestCase):
    UNIT={'start':45.7,'end':47.8,'context_start':45.2,'context_end':48.3,'vad_speech':True,'strict_vad_speech':True,
          'native_observations':[{'start':45.7,'end':46.9,'language':'en','language_probability':.94}]}

    def unresolved(self,qwen='en',whisper='en',probability=.78,**extra):
        return routing.decide({**self.UNIT,**extra},{'language':qwen},{'language':whisper,'probability':probability})

    def test_three_models_naming_the_same_language_confirm_a_unit_below_the_whisper_bar(self):
        unit=self.unresolved();self.assertEqual(unit['status'],'unresolved')
        result=routing.decide_third(unit,{'language':'en','probability':.5})
        self.assertEqual((result['status'],result['language'],result['basis']),('candidate','en','three_independent_language_agreement'))
        self.assertEqual(result['third']['language'],'en');self.assertFalse(result['confirmed_source_words'])

    def test_a_missing_different_or_unknown_third_answer_leaves_the_unit_unresolved_but_keeps_the_evidence(self):
        unit=self.unresolved()
        for third in (None,{},{'language':None,'probability':.9},{'language':'cy','probability':.9},{'language':'xx','probability':.9},{'language':'cy','probability':.5}):
            with self.subTest(third=third):
                result=routing.decide_third(unit,third)
                self.assertEqual((result['status'],result['language']),('unresolved',None))
                self.assertEqual(result['third'],third)

    def test_a_weak_third_answer_in_another_language_abstains_when_qwen_and_whisper_agree(self):
        unit=self.unresolved()
        for third in ({'language':'br','probability':.06},{'language':'cy','probability':.33},{'language':'no','probability':.499},{'language':None,'probability':.2},
                      {'language':'xx','probability':.1}):
            with self.subTest(third=third):
                result=routing.decide_third(unit,third)
                self.assertEqual((result['status'],result['language'],result['basis']),('candidate','en','two_agree_third_abstains'))
                self.assertEqual(result['third'],third);self.assertFalse(result['confirmed_source_words'])

    def test_the_abstention_needs_a_third_answer_with_a_number_and_two_models_that_agree(self):
        self.assertEqual(routing.decide_third(self.unresolved(),{'language':'br'})['status'],'unresolved')
        self.assertEqual(routing.decide_third(self.unresolved(),{'language':'br','probability':None})['status'],'unresolved')
        self.assertEqual(routing.decide_third(self.unresolved(),{'language':'br','probability':True})['status'],'unresolved')
        weak={'language':'br','probability':.06}
        self.assertEqual(routing.decide_third(self.unresolved(qwen=None),weak)['status'],'unresolved')
        self.assertEqual(routing.decide_third(self.unresolved(qwen='fr',whisper='en'),weak)['status'],'unresolved')
        self.assertEqual(routing.decide_third(self.unresolved(qwen='en',whisper='fr'),weak)['status'],'unresolved')

    def test_weak_language_without_a_specialist_goes_to_word_evidence(self):
        unit = self.unresolved(qwen='th', whisper='th', probability=.366,
                               native_observations=[{'language': 'en', 'language_probability': .771}])
        for third in ({'language': 'no', 'probability': .191}, {'language': 'th', 'probability': .3}):
            with self.subTest(third=third):
                result = routing.decide_third(unit, third)
                self.assertEqual((result['status'], result['language']), ('unresolved', None))
                self.assertEqual(result['third'], third)
                self.assertFalse(result['confirmed_source_words'])

    def test_confident_third_agreement_can_report_a_genuinely_missing_specialist(self):
        unit = self.unresolved(qwen='th', whisper='th', probability=.75, native_observations=[])
        result = routing.decide_third(unit, {'language': 'th', 'probability': .9})
        self.assertEqual((result['status'], result['language']), ('candidate', 'th'))
        region, = routing.regions([result], 50.)
        self.assertEqual((region['language'], region['missing_specialist'], region['generalist']), ('th', 'th', True))
        self.assertFalse(region['source_words_approved'])

    def test_a_confident_native_reading_of_another_language_blocks_the_abstention_too(self):
        contradicting={'native_observations':[{'start':45.7,'end':46.9,'language':'fr','language_probability':.9}]}
        self.assertEqual(routing.decide_third(self.unresolved(**contradicting),{'language':'br','probability':.06})['status'],'unresolved')
        faint={'native_observations':[{'start':45.7,'end':46.9,'language':'fr','language_probability':.5}]}
        self.assertEqual(routing.decide_third(self.unresolved(**faint),{'language':'br','probability':.06})['status'],'candidate')

    def test_a_weak_third_answer_naming_the_same_language_abstains_like_any_other_weak_answer(self):

        result=routing.decide_third(self.unresolved(),{'language':'en','probability':.2})
        self.assertEqual((result['status'],result['basis']),('candidate','two_agree_third_abstains'))

    def test_every_model_must_name_the_language_so_silent_or_disagreeing_qwen_or_whisper_blocks_it(self):
        self.assertEqual(routing.decide_third(self.unresolved(qwen=None),{'language':'en'})['status'],'unresolved')
        self.assertEqual(routing.decide_third(self.unresolved(qwen='fr',whisper='en'),{'language':'en'})['status'],'unresolved')
        self.assertEqual(routing.decide_third(self.unresolved(qwen='en',whisper='fr'),{'language':'en'})['status'],'unresolved')

    def test_a_confident_native_reading_of_another_language_blocks_the_confirmation(self):
        contradicting={'native_observations':[{'start':45.7,'end':46.9,'language':'fr','language_probability':.9}]}
        self.assertEqual(routing.decide_third(self.unresolved(**contradicting),{'language':'en'})['status'],'unresolved')
        faint={'native_observations':[{'start':45.7,'end':46.9,'language':'fr','language_probability':.5}]}
        self.assertEqual(routing.decide_third(self.unresolved(**faint),{'language':'en','probability':.5})['status'],'candidate')
        self.assertEqual(routing.decide_third(self.unresolved(**faint),{'language':'en'})['status'],'unresolved')

    def test_units_that_are_already_decided_are_never_touched(self):
        decided=self.unresolved(probability=.95);self.assertEqual(decided['status'],'candidate')
        self.assertIs(routing.decide_third(decided,{'language':'fr'}),decided)
        silent={**self.UNIT,'status':'no_identified_speech','basis':routing.WEAK_NO_SPEECH_BASIS}
        self.assertIs(routing.decide_third(silent,{'language':'en'}),silent)

    def test_the_stop_message_counts_the_clips_and_says_checks_are_kept(self):
        decisions=[self.unresolved(start=float(i)) for i in range(7)]+[decision(20.,30.,'en')]
        for item in decisions[:7]:item['start']=item['start']
        with self.assertRaisesRegex(ValueError,r'7 av 8 klipp.*sparas.*Ingen specialist gissas'):routing.regions(decisions,40.)


class ThirdCheckTransportTests(TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup)
        self.audio=Path(self.folder.name)/'audio.wav'
        with wave.open(str(self.audio),'wb') as wav:
            wav.setparams((1,2,16000,0,'NONE','not compressed'));wav.writeframes(bytes(32000))
        self.digest=hashlib.sha256(self.audio.read_bytes()).hexdigest()

    def answer(self,device='cpu',**changes):
        label={'language':'en','probability':.46,'second':'cy','second_probability':.33,'source_sha256':self.digest,
               'source_bytes':self.audio.stat().st_size,'samples':16000}
        return {'status':'ok','device':device,'model':'speechbrain/lang-id-voxlingua107-ecapa',
                'languages':[{**label,**changes}]}

    def call(self,result,device='cpu'):
        with patch.object(worker,'QWEN_ASR_URL','http://qwen.invalid'),patch.object(worker,'require_active_model') as active, \
                patch.object(worker,'qwen_request_json',return_value=result) as request:
            answers=worker.lid_language_batch([self.audio],device)
        return answers,request,active

    def test_the_request_uses_the_languages_endpoint_in_third_model_mode_and_returns_only_labels(self):
        answers,request,active=self.call(self.answer())
        self.assertEqual((answers[0]['language'],answers[0]['probability'],answers[0]['device']),('en',.46,'cpu'))
        sent=request.call_args.args[0]
        self.assertTrue(sent.full_url.endswith('/languages'))
        body=json.loads(sent.data);self.assertEqual(body['mode'],'voxlingua');self.assertEqual(set(body['clips'][0]),{'audio','sha256'})
        active.assert_called_once_with(model_id='voxlingua107-lid')

    def test_a_cloud_device_needs_the_cuda_answer_and_a_cpu_answer_is_refused(self):
        self.assertEqual(self.call(self.answer('cuda'),'cloud-vast')[0][0]['device'],'cuda')
        with self.assertRaises(RuntimeError):self.call(self.answer('cpu'),'cloud-vast')

    def test_wrong_model_hash_extra_fields_or_probability_are_refused(self):
        for bad in (self.answer(),):
            pass
        for result in ({**self.answer(),'model':'Qwen/Qwen3-ASR-1.7B'},self.answer(source_sha256='0'*64),self.answer(probability=1.5),
                       self.answer(probability=float('nan')),self.answer(text='must never leak'),{**self.answer(),'text':'leak'},
                       {**self.answer(),'status':'error'},{**self.answer(),'languages':[]}):
            with self.subTest(result=str(result)[:60]),self.assertRaises(RuntimeError):self.call(result)

    def test_hebrew_is_mapped_and_unknown_labels_stay_unknown(self):
        self.assertEqual(self.call(self.answer(language='iw'))[0][0]['language'],'he')
        self.assertIsNone(self.call(self.answer(language='zz-unknown'))[0][0]['language'])

    def test_no_service_or_a_bad_batch_size_is_an_error_before_any_request(self):
        with patch.object(worker,'QWEN_ASR_URL',''),patch.object(worker,'require_active_model'),self.assertRaises(RuntimeError):
            worker.lid_language_batch([self.audio],'cpu')
        with patch.object(worker,'QWEN_ASR_URL','http://qwen.invalid'),patch.object(worker,'require_active_model'),self.assertRaises(ValueError):
            worker.lid_language_batch([self.audio]*9,'cpu')


class ThirdCheckRoutingTests(TestCase):
    def run_route(self,*,whisper_probability=.78,third='en',third_probability=.46,device='cpu',count=1,cache_dir=None,folder=None,counts=None):
        counts=counts if counts is not None else {'qwen':0,'whisper':0,'lid':0,'lid_batches':[],'devices':[]}
        total=count*3.+3
        audio=Path(folder)/'whole-selected-track.wav'
        if not audio.exists():
            with wave.open(str(audio),'wb') as wav:
                wav.setparams((1,2,16000,0,'NONE','not compressed'));wav.writeframes(b'\xe8\x03'*round(total*16000))
        mapped=inventory(total);mapped.update(languages=['en'],audio_sha256=hashlib.sha256(audio.read_bytes()).hexdigest(),
            language_observations=[{'start':i*3.+.2,'end':i*3.+.9,'language':'en','language_probability':.9} for i in range(count)])
        speech=[{'start':i*3.+.2,'end':i*3.+.9} for i in range(count)]
        models=Mock();models.qwen.side_effect=lambda call,*args:call(*args)
        def receipt(path):
            return dict(source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                        validation={'status':'valid'})
        def qwen(paths,actual):
            counts['qwen']+=len(paths)
            return [dict(language='en', **receipt(path)) for path in paths]
        def whisper(models,actual,paths,**kwargs):
            counts['whisper']+=len(paths)
            return [dict(language='en', probability=whisper_probability, **receipt(path)) for path in paths]
        def lid(paths,actual):
            counts['lid']+=len(paths);counts['lid_batches'].append(len(paths));counts['devices'].append(actual)
            return [{'language':third,'probability':third_probability,'second':'cy','second_probability':.33,**receipt(path),'device':actual,'model':'voxlingua107-lid'} for path in paths]
        job={'id':-1}
        with patch.object(worker,'require_standard_device'),patch.object(worker,'routing_speech_spans',return_value=speech), \
                patch.object(worker,'qwen_language_batch',side_effect=qwen),patch.object(worker,'whisper_language_batch',side_effect=whisper), \
                patch.object(worker,'lid_language_batch',side_effect=lid),patch.object(worker,'update_job'),patch.object(worker,'check_cancelled'), \
                patch.object(worker,'save_asr_trace'),patch.object(worker,'release_cloud_gpu_memory'),patch.object(worker,'qwen_unload'), \
                patch('language_unit_cache.reader_revisions', return_value={'fixture':'v1'}), \
                patch('language_unit_cache.primary_revision',return_value='synthetic-rev'),patch.object(worker,'LANGUAGE_UNIT_CACHE_DIR',cache_dir,create=True),patch.object(worker,'WORD_EVIDENCE_ENABLED',False,create=True):
            regions,_=region_routing.route(worker,job,Path('original'),models,device,mapped,folder)
        return regions,job,counts

    def test_three_models_naming_one_language_let_a_job_past_a_weak_clip(self):
        with tempfile.TemporaryDirectory() as folder:
            regions,job,counts=self.run_route(folder=folder,third_probability=.5)
            self.assertEqual([r['language'] for r in regions],['en'])
            unit=job['language_routing']['units'][0]
            self.assertEqual((unit['status'],unit['basis']),('candidate','three_independent_language_agreement'))
            self.assertEqual(unit['third']['language'],'en')
            self.assertEqual(counts['lid'],1)

    def test_a_weak_third_answer_in_another_language_lets_the_job_past_a_clip_the_two_models_agree_on(self):
        with tempfile.TemporaryDirectory() as folder:
            regions,job,counts=self.run_route(folder=folder,third='br',third_probability=.06)
            self.assertEqual([r['language'] for r in regions],['en'])
            self.assertEqual(counts['lid'],1)

    def test_a_third_model_that_disagrees_needs_the_disabled_check(self):
        from model_checks import RequiredCheckFailed
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RequiredCheckFailed, 'avstängd'):
                self.run_route(folder=folder,third='fr',third_probability=.9)

    def test_the_third_model_is_never_asked_when_nothing_is_unresolved(self):
        with tempfile.TemporaryDirectory() as folder:
            _,_,counts=self.run_route(folder=folder,whisper_probability=.95)
            self.assertEqual(counts['lid'],0)

    def test_the_third_model_follows_the_chosen_device_and_works_in_batches_of_eight(self):
        with tempfile.TemporaryDirectory() as folder:
            regions,_,counts=self.run_route(folder=folder,device='cloud-vast',count=9)
            self.assertEqual(counts['lid_batches'],[8,1])
            self.assertEqual(set(counts['devices']),{'cloud-vast'})

    def test_a_second_run_reuses_every_saved_answer_and_runs_no_model(self):
        with tempfile.TemporaryDirectory() as folder,tempfile.TemporaryDirectory() as saved:
            first=self.run_route(folder=folder,cache_dir=saved)[2]
            self.assertEqual((first['qwen'],first['whisper'],first['lid']),(2,2,1))
            counts={'qwen':0,'whisper':0,'lid':0,'lid_batches':[],'devices':[]}
            regions,_,second=self.run_route(folder=folder,cache_dir=saved,counts=counts)
            self.assertEqual((second['qwen'],second['whisper'],second['lid']),(0,0,0))
            self.assertEqual([r['language'] for r in regions],['en'])

    def test_a_stopped_job_keeps_its_work_so_the_rerun_only_repeats_the_missing_third_check(self):
        from model_checks import RequiredCheckFailed
        with tempfile.TemporaryDirectory() as folder,tempfile.TemporaryDirectory() as saved:
            with self.assertRaises(RequiredCheckFailed):self.run_route(folder=folder,cache_dir=saved,third='fr',third_probability=.9)
            counts={'qwen':0,'whisper':0,'lid':0,'lid_batches':[],'devices':[]}
            # the saved third answer ('fr') is reused: the rerun still stops, and asks no model at all
            with self.assertRaises(RequiredCheckFailed):self.run_route(folder=folder,cache_dir=saved,counts=counts,third='en')
            self.assertEqual((counts['qwen'],counts['whisper'],counts['lid']),(0,0,0))


class SpecialistCollectionTests(TestCase):
    def region(self,code,reader,start,end,**extra):
        from language_readers import reader_for
        return {'start':start,'end':end,'owner_start':start,'owner_end':end,'language':code,
                'reader':reader_for(code,reader),'allow_empty_specialist':True,**extra}

    def test_all_primary_reads_finish_before_first_timing_failure(self):
        regions=[self.region('es','whisper-spanish',0.,10.),self.region('en','parakeet-en-v2',12.,22.)]
        calls=[];job={'id':-1040};models=Mock()
        def read(job,media,models,device,region,clip,**kwargs):
            calls.append('read-'+region['language']);clip.write_bytes(b'original PCM')
            return {'text':'Word.','items':[{'text':'Word.','start':1.,'end':2.}]}
        def timing(*args):
            calls.append('time-'+args[4]['language'])
            if args[4]['language']=='es':raise ValueError('bad native/aligner time')
            return args[-1]
        with tempfile.TemporaryDirectory() as folder,patch.object(speech_inventory,'route',return_value=(regions,Path('pcm'))), \
                patch.object(worker,'read_language_region',side_effect=read),patch.object(worker,'update_job'), \
                patch.object(worker,'save_asr_trace'),patch.object(worker,'check_cancelled'),patch.object(worker,'release_cloud_gpu_memory'), \
                patch.object(reader_timing,'align_result',side_effect=timing):
            with self.assertRaisesRegex(ValueError,'bad native/aligner time'):
                speech_inventory.read_inventory(worker,job,Path('media'),models,'cpu',inventory(),folder)
        self.assertEqual(calls,['read-es','read-en','time-es','time-en'])
        self.assertEqual(len(job['language_reader_plan']['readings']),2)

    def test_valid_native_times_are_returned_unchanged_without_an_aligner(self):
        reading={'text':'Hello.','items':[{'text':'Hello.','start':1.,'end':2.,'probability':.9}]}
        region=self.region('en','parakeet-en-v2',0.,10.)
        models=Mock()
        with patch.object(worker,'qwen_forced_align') as align:
            self.assertIs(reader_timing.align_result(worker,{},models,'cloud-vast',region,Path('clip'),reading),reading)
        models.qwen.assert_not_called();align.assert_not_called()

    def test_native_timing_skips_remote_release_but_alignment_still_releases(self):
        regions = [self.region('en', 'parakeet-en-v2', 0., 10.),
                   self.region('en', 'parakeet-en-v2', 12., 22.)]
        job = {'id': -1042}
        reading = {'text': 'Hello.', 'items': [{'text': 'Hello.', 'start': 1., 'end': 2.}]}

        def read(job, media, models, device, region, clip, **kwargs):
            clip.write_bytes(b'original PCM')
            return reading

        def align(worker, job, models, device, region, clip, result):
            if region['start'] == 12.:
                job['language_reader_plan']['alignments'] = [{'status': 'aligned'}]
            return result

        with tempfile.TemporaryDirectory() as folder, patch.object(speech_inventory, 'route', return_value=(regions, Path('pcm'))), \
                patch.object(worker, 'read_language_region', side_effect=read), patch.object(worker, 'update_job'), \
                patch.object(worker, 'save_asr_trace'), patch.object(worker, 'check_cancelled'), \
                patch.object(worker, 'release_cloud_gpu_memory') as release, \
                patch.object(reader_timing, 'align_result', side_effect=align):
            rows = speech_inventory.read_inventory(worker, job, Path('media'), Mock(), 'cloud-vast', inventory(), folder)
        self.assertEqual([row['start'] for row in rows], [1., 13.])
        self.assertEqual(release.call_count, 2)

    def test_interleaved_languages_read_one_model_group_at_a_time(self):
        for device in ('cpu', 'cloud-vast'):
            with self.subTest(device=device), tempfile.TemporaryDirectory() as folder:
                regions = [self.region('en','parakeet-en-v2',0.,10.),
                           self.region('fr','whisper-french',12.,22.),
                           self.region('en','parakeet-en-v2',24.,34.)]
                events = []

                def read(job,media,models,actual_device,region,clip,**kwargs):
                    self.assertEqual(actual_device,device)
                    events.append((region['language'],region['start']))
                    clip.write_bytes(b'original PCM')
                    return {'text':'Ord.','items':[{'text':'Ord.','start':1.,'end':2.}]}

                with patch.object(speech_inventory,'route',return_value=(regions,Path('pcm'))), \
                        patch.object(worker,'read_language_region',side_effect=read), patch.object(worker,'update_job'), \
                        patch.object(worker,'save_asr_trace'), patch.object(worker,'check_cancelled'), \
                        patch.object(worker,'release_cloud_gpu_memory',side_effect=lambda:events.append('release')):
                    rows=speech_inventory.read_inventory(worker,{'id':-1040},Path('media'),Mock(),device,inventory(),folder)
                self.assertEqual(events,[('en',0.),('en',24.),'release',('fr',12.),'release'])
                self.assertEqual([(row['start'],row['source_language']) for row in rows],[(1.,'en'),(13.,'fr'),(25.,'en')])

    def test_paid_job_does_not_read_more_clips_after_a_primary_timing_failure(self):
        regions = [self.region('en', 'parakeet-en-v2', 0., 10.),
                   self.region('fr', 'whisper-french', 12., 22.)]
        job = {'id': -1043}

        def read(job, media, models, device, region, clip, **kwargs):
            clip.write_bytes(b'original PCM')
            return {'text': 'Hello.', 'items': [{'text': 'Hello.', 'start': 1., 'end': 1.}]}

        with tempfile.TemporaryDirectory() as folder, patch.object(speech_inventory, 'route', return_value=(regions, Path('pcm'))), \
                patch.object(worker, 'read_language_region', side_effect=read) as specialist, patch.object(worker, 'update_job'), \
                patch.object(worker, 'save_asr_trace'), patch.object(worker, 'check_cancelled'), \
                patch.object(worker, 'release_cloud_gpu_memory'), \
                patch.object(reader_timing, 'align_result', side_effect=ValueError('bad timing after alignment')):
            with self.assertRaisesRegex(ValueError, 'Parakeet.*bad timing after alignment'):
                speech_inventory.read_inventory(worker, job, Path('media'), Mock(), 'cloud-vast', inventory(), folder)
        specialist.assert_called_once()
        plan = job['language_reader_plan']
        self.assertEqual(plan['unread_regions_after_failure'], 1)
        self.assertEqual(plan['readings'][0]['status'], 'timing_rejected')

    def test_short_timing_failure_rechecks_exact_language_after_the_model_group(self):
        regions = [self.region('en','parakeet-en-v2',0.,3.),
                   self.region('en','parakeet-en-v2',4.,10.)]
        speech = [{'start': .5, 'end': 2.5}]
        for language, probability, witness, valid, expected in (
                ('fr', .9, 'fr', True, 'recovered'), ('fr', .9, 'en', True, 'unconfirmed'),
                ('fr', .9, 'fr', False, 'rejected'), ('fr', .7, 'fr', True, 'unconfirmed')):
            with self.subTest(language=language, probability=probability, witness=witness, valid=valid):
                job = {'id': -1044, 'language_routing': {'speech': speech, 'strict_speech': speech}}
                models = Mock()
                models.qwen.return_value = [{'language': witness}]

                def read(job,media,models,device,region,clip,**kwargs):
                    clip.write_bytes(b'original PCM')
                    if region['language']=='fr':
                        return {'text':'Bonjour.','items':[{'text':'Bonjour.','start':1.,'end':2. if valid else 1.}]}
                    end = 1. if region['start']==0. else 2.
                    return {'text':'Hello.','items':[{'text':'Hello.','start':1.,'end':end}]}

                with tempfile.TemporaryDirectory() as folder, patch.object(speech_inventory,'route',return_value=(regions,Path('pcm'))), \
                        patch.object(worker,'read_language_region',side_effect=read) as specialist, patch.object(worker,'update_job'), \
                        patch.object(worker,'check_cancelled'), patch.object(worker,'save_asr_trace'), \
                        patch.object(worker,'release_cloud_gpu_memory'), \
                        patch.object(worker,'whisper_language_batch',return_value=[{'language':language,'probability':probability}]) as lid, \
                        patch.object(reader_timing,'align_result',side_effect=lambda *args: args[-1]):
                    if expected=='recovered':
                        rows = speech_inventory.read_inventory(worker,job,Path('media'),models,'cloud-vast',inventory(),folder)
                        self.assertEqual([row['source_language'] for row in rows],['fr','en'])
                    else:
                        with self.assertRaisesRegex(ValueError,'Parakeet.*otidsatta'):
                            speech_inventory.read_inventory(worker,job,Path('media'),models,'cloud-vast',inventory(),folder)
                plan = job['language_reader_plan']
                self.assertEqual(plan['readings'][0]['language_recheck']['status'],expected)
                self.assertEqual(plan['regions'][0]['language'],'en')
                self.assertEqual(plan['windows'][0]['language'],'fr' if expected=='recovered' else 'en')
                self.assertEqual(specialist.call_count,3 if witness=='fr' and probability>=.8 else 2)
                self.assertEqual([call.args[4]['start'] for call in specialist.call_args_list[:2]],[0.,4.])
                lid.assert_called_once()
                self.assertEqual(models.qwen.call_count,int(probability>=.8))

    def test_unusable_alternative_cannot_fail_a_valid_primary(self):
        regions=[self.region('es','whisper-spanish',0.,10.),self.region('es','ctc-spanish-mx',0.,10.,alternative_only=True)]
        job={'id':-1041};models=Mock()
        def read(job,media,models,device,region,clip,**kwargs):
            clip.write_bytes(b'original PCM')
            return {'text':'Hola.','items':[{'text':'Hola.','start':1.,'end':2.}]}
        def timing(*args):
            if args[4].get('alternative_only'):raise ValueError('bad alternative timing')
            return args[-1]
        with tempfile.TemporaryDirectory() as folder,patch.object(speech_inventory,'route',return_value=(regions,Path('pcm'))), \
                patch.object(worker,'read_language_region',side_effect=read),patch.object(worker,'update_job'), \
                patch.object(worker,'save_asr_trace'),patch.object(worker,'check_cancelled'),patch.object(worker,'release_cloud_gpu_memory'), \
                patch.object(reader_timing,'align_result',side_effect=timing):
            rows=speech_inventory.read_inventory(worker,job,Path('media'),models,'cpu',inventory(),folder)
        self.assertEqual(rows[0]['source'],'Hola.')
        self.assertEqual(job['language_reader_plan']['readings'][1]['status'],'timing_rejected')

    def test_real_routing_dispatch_uses_pcm_clips_and_both_languages_on_every_device(self):
        for device in ('cpu',worker.native_whisper.DEVICE_ID,'cloud-vast','cloud-runpod'):
            with self.subTest(device=device),tempfile.TemporaryDirectory() as folder:
                audio=Path(folder)/'whole-selected-track.wav'
                pcm=b'\xe8\x03'*(20*16000)+bytes(5*32000)+b'\xd0\x07'*(15*16000)+bytes(10*32000)
                with wave.open(str(audio),'wb') as wav:
                    wav.setparams((1,2,16000,0,'NONE','not compressed'));wav.writeframes(pcm)
                mapped=inventory(50.);mapped.update(languages=['fr','en'],audio_sha256=hashlib.sha256(audio.read_bytes()).hexdigest(),
                    language_observations=[{'start':0.,'end':16.,'language':'fr','language_probability':.95},
                                           {'start':25.,'end':40.,'language':'en','language_probability':.95}])
                speech=[{'start':0.,'end':16.},{'start':25.,'end':40.}]
                events=[];job={'id':-1042};models=Mock();models.qwen.side_effect=lambda call,*args:call(*args)
                def language(path):
                    with wave.open(str(path)) as wav:data=wav.readframes(wav.getnframes())
                    return 'en' if data.count(b'\xd0\x07')>data.count(b'\xe8\x03') else 'fr'
                def qwen(paths,actual_device):
                    self.assertEqual(actual_device,device);events.append('Qwen')
                    return [{'language':language(p)} for p in paths]
                def whisper(models,actual_device,paths,**kwargs):
                    self.assertEqual(actual_device,device);events.append('Whisper-LID')
                    return [{'language':language(p),'probability':.95} for p in paths]
                def read(job,media,models,actual_device,region,clip,**kwargs):
                    self.assertEqual(actual_device,device)
                    region_routing.pcm_clip(kwargs['pcm_source'],clip,region['start'],region['end'])
                    self.assertEqual(language(clip),region['language'])
                    self.assertLess(region['end']-region['start'],50.)
                    events.append('read-'+region['language'])
                    word='Bonjour.' if region['language']=='fr' else 'Hello.'
                    return {'text':word,'items':[{'text':word,'start':2.5,'end':3.5}]}
                with patch.object(worker,'require_standard_device'),patch.object(worker,'UNREAD_SPEECH_ENABLED',False),patch.object(worker,'routing_speech_spans',return_value=speech), \
                        patch.object(worker,'qwen_language_batch',side_effect=qwen),patch.object(worker,'whisper_language_batch',side_effect=whisper), \
                        patch.object(worker,'read_language_region',side_effect=read),patch.object(worker,'update_job'),patch.object(worker,'check_cancelled'), \
                        patch.object(worker,'save_asr_trace'),patch.object(worker,'release_cloud_gpu_memory'),patch.object(worker,'qwen_unload'):
                    rows=speech_inventory.read_inventory(worker,job,Path('original'),models,device,mapped,folder)
                self.assertEqual(events,['read-fr','read-en'])
                self.assertEqual([r['source'] for r in rows],['Bonjour.','Hello.'])
                self.assertEqual([r['start'] for r in rows],[2.5,25.5])
                self.assertNotIn('Bonjour',json.dumps(job['language_routing']))
                self.assertNotIn('Hello',json.dumps(job['language_routing']))

    def test_uncovered_english_gets_a_specialist_retry_and_french_keeps_its_generalist(self):
        for device in ('cpu','cloud-vast'):
            with self.subTest(device=device),tempfile.TemporaryDirectory() as folder:
                audio=Path(folder)/'whole-selected-track.wav'
                pcm=b'\xe8\x03'*(20*16000)+bytes(5*32000)+b'\xd0\x07'*(15*16000)+bytes(10*32000)
                with wave.open(str(audio),'wb') as wav:
                    wav.setparams((1,2,16000,0,'NONE','not compressed'));wav.writeframes(pcm)
                mapped=inventory(50.);mapped.update(languages=['fr','en'],audio_sha256=hashlib.sha256(audio.read_bytes()).hexdigest(),
                    language_observations=[{'start':0.,'end':16.,'language':'fr','language_probability':.95},
                                           {'start':25.,'end':40.,'language':'en','language_probability':.95}])
                speech=[{'start':0.,'end':16.},{'start':25.,'end':40.}]
                events=[];job={'id':-1043};models=Mock();models.qwen.side_effect=lambda call,*args:call(*args)
                def language(path):
                    with wave.open(str(path)) as wav:data=wav.readframes(wav.getnframes())
                    return 'en' if data.count(b'\xd0\x07')>data.count(b'\xe8\x03') else 'fr'
                def read(job,media,models,actual_device,region,clip,**kwargs):
                    region_routing.pcm_clip(kwargs['pcm_source'],clip,region['start'],region['end'])
                    if region['reader']['kind']=='generalist':
                        events.append('generalist-'+region['language'])
                        word={'fr':'Encore.','en':'Again.'}[region['language']]
                        return {'text':word,'items':[{'text':word,'start':5.0,'end':5.6,'language':region['language']}],'generalist_language_items':True}
                    if region['language_basis']=='second_reading_of_unread_speech':
                        events.append('retry-'+region['language'])
                        language = region['language']
                        self.assertEqual(region['reader']['kind'], 'parakeet' if language == 'en' else 'whisper')
                        self.assertEqual(actual_device,device)
                        word, start = ('Again.', 30.) if language == 'en' else ('Encore.', 5.)
                        return {'text':word,'items':[{'text':word,'start':start-region['start'],'end':start+.6-region['start']}]}
                    events.append('read-'+region['language'])
                    word='Bonjour.' if region['language']=='fr' else 'Hello.'
                    return {'text':word,'items':[{'text':word,'start':2.5,'end':3.5}]}
                with patch.object(worker,'require_standard_device'),patch.object(worker,'routing_speech_spans',return_value=speech), \
                        patch.object(worker,'qwen_language_batch',side_effect=lambda paths,d:[{'language':language(p)} for p in paths]), \
                        patch.object(worker,'whisper_language_batch',side_effect=lambda models,d,paths,**k:[{'language':language(p),'probability':.95} for p in paths]), \
                        patch.object(worker,'read_language_region',side_effect=read),patch.object(worker,'update_job'),patch.object(worker,'check_cancelled'), \
                        patch.object(worker,'save_asr_trace'),patch.object(worker,'release_cloud_gpu_memory'),patch.object(worker,'qwen_unload'):
                    rows=speech_inventory.read_inventory(worker,job,Path('original'),models,device,mapped,folder)
                self.assertEqual(events,['read-fr','read-en','retry-fr','retry-en'])
                self.assertEqual([r['source'] for r in rows],['Bonjour.','Encore.','Hello.','Again.'])
                self.assertEqual([r['start'] for r in rows],[2.5,5.0,25.5,30.0])
                self.assertEqual([r['source_reader'] for r in rows][1::2],['whisper-french','parakeet-en-v2'])
                self.assertEqual([r['id'] for r in rows],[0,1,2,3])
                self.assertEqual(job['language_reader_plan']['second_reading']['rows'],2)

    def test_cached_map_audio_mismatch_stops_before_any_model(self):
        with tempfile.TemporaryDirectory() as folder:
            audio=Path(folder)/'whole-selected-track.wav'
            with wave.open(str(audio),'wb') as wav:
                wav.setparams((1,2,16000,0,'NONE','not compressed'));wav.writeframes(bytes(32000))
            models=Mock()
            with patch.object(worker,'require_standard_device'),patch.object(worker,'routing_speech_spans') as speech:
                with self.assertRaisesRegex(ValueError,'ljudhash'):
                    region_routing.route(worker,{},Path('original'),models,'cpu',inventory(1.),folder)
            speech.assert_not_called();models.qwen.assert_not_called()

    def test_primary_specialists_run_before_any_unmapped_speech_checks(self):
        for device in ('cpu', 'cloud-vast'):
            with self.subTest(device=device), tempfile.TemporaryDirectory() as folder:
                audio = Path(folder)/'whole-selected-track.wav'
                with wave.open(str(audio), 'wb') as wav:
                    wav.setparams((1,2,16000,0,'NONE','not compressed'))
                    wav.writeframes(bytes(30*32000))
                mapped = inventory(30.)
                mapped.update(audio_sha256=hashlib.sha256(audio.read_bytes()).hexdigest(), language_observations=[
                    {'start':2.,'end':5.,'language':'en','language_probability':.98},
                    {'start':21.,'end':25.,'language':'fr','language_probability':.97}])
                events = []
                models = Mock()
                models.qwen.side_effect = lambda call, *args: call(*args)

                def read(job, media, models, actual_device, region, clip, *, pcm_source):
                    events.append(region['reader']['id'])
                    self.assertEqual(pcm_source, audio)
                    self.assertEqual(actual_device, device)
                    region_routing.pcm_clip(pcm_source, clip, region['start'], region['end'])
                    return {'text':'Ord.','items':[{'text':'Ord.','start':2.5,'end':3.5}]}

                def speech(*args, **kwargs):
                    events.append('vad')
                    return [{'start':12.,'end':15.}]

                def language(paths, actual_device):
                    events.append('qwen')
                    self.assertEqual(actual_device, device)
                    for path in paths:
                        with wave.open(str(path)) as clip:
                            self.assertLessEqual(clip.getnframes()/16000, 5.)
                    return [{'language':'sv'} for _ in paths]

                with patch.object(worker,'require_standard_device'), patch.object(worker,'update_job'), \
                        patch.object(worker,'check_cancelled'), patch.object(worker,'save_asr_trace'), \
                        patch.object(worker,'UNREAD_SPEECH_ENABLED',True), patch.object(worker,'LANGUAGE_UNIT_CACHE_DIR',None), \
                        patch.object(worker,'release_cloud_gpu_memory'), patch.object(worker,'routing_speech_spans',side_effect=speech), \
                        patch.object(worker,'qwen_language_batch',side_effect=language), \
                        patch.object(worker,'whisper_language_batch',side_effect=lambda m,d,p,**k:[{'language':'sv','probability':.99} for _ in p]), \
                        patch.object(worker,'read_language_region',side_effect=read):
                    job = {'id':-1044}
                    rows = speech_inventory.read_inventory(worker, job, Path('original'), models, device, mapped, folder)
                self.assertEqual(events[:2], ['parakeet-en-v2','whisper-french'])
                self.assertLess(events.index('qwen'), events.index('kb-swedish'))
                self.assertEqual([row['source_language'] for row in rows], ['en','sv','fr'])


class LanguageTransportTests(TestCase):
    def test_language_batch_has_no_hint_or_text_and_rejects_cpu_on_cloud(self):
        with tempfile.TemporaryDirectory() as folder:
            audio=Path(folder)/'audio.wav'
            with wave.open(str(audio),'wb') as wav:
                wav.setparams((1,2,16000,0,'NONE','not compressed'));wav.writeframes(bytes(32000))
            digest=hashlib.sha256(audio.read_bytes()).hexdigest()
            result={'status':'ok','device':'cpu','model':'Qwen/Qwen3-ASR-1.7B',
                    'languages':[{'language':'English','source_sha256':digest,
                                  'source_bytes':audio.stat().st_size,'samples':16000}]}
            with patch.object(worker,'QWEN_ASR_URL','http://qwen.invalid'),patch.object(worker,'require_active_model'),patch.object(worker,'qwen_request_json',return_value=result) as request:
                answer=worker.qwen_language_batch([audio],'cpu')
                self.assertEqual(answer[0]['language'],'en')
                body=json.loads(request.call_args.args[0].data)
                self.assertEqual(set(body['clips'][0]),{'audio','sha256'})
                self.assertNotIn('X-subsynq-language',request.call_args.args[0].headers)
                with self.assertRaises(RuntimeError):worker.qwen_language_batch([audio],'cloud-vast')
                result['languages'][0]['text']='must never leak'
                with self.assertRaises(RuntimeError):worker.qwen_language_batch([audio],'cpu')

    def test_qwen_child_serializes_only_labels_and_loads_once_for_a_batch(self):
        from test_qwen_language_models import load_service
        service=load_service(Mock(),Mock())
        active=SimpleNamespace(model=SimpleNamespace(device='cpu',parameters=lambda:[]),
                               transcribe=Mock(side_effect=[[SimpleNamespace(language='English',text='DO_NOT_SAVE_ME')],
                                                            [SimpleNamespace(language='French',text='DO_NOT_SAVE_ME')]]))
        with tempfile.TemporaryDirectory() as folder:
            audio=Path(folder)/'audio.wav';request=Path(folder)/'request.json';output=Path(folder)/'result.json'
            with wave.open(str(audio),'wb') as wav:
                wav.setparams((1,2,16000,0,'NONE','not compressed'));wav.writeframes(bytes(32000))
            raw=audio.read_bytes();clip={'audio':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest()}
            request.write_text(json.dumps({'clips':[clip,clip]}))
            with patch.object(service,'load_model',return_value=active) as load:
                self.assertEqual(service.child_main(['/languages',str(request),'',str(output)]),0)
            self.assertNotIn('DO_NOT_SAVE_ME',output.read_text())
            result=json.loads(output.read_text())
            self.assertEqual([r['language'] for r in result['languages']],['English','French'])
            load.assert_called_once_with(with_alignment=False)
            self.assertTrue(all(c.kwargs['language'] is None and not c.kwargs['return_time_stamps']
                                for c in active.transcribe.call_args_list))
            active.transcribe.reset_mock();request.write_text(json.dumps({'clips':[{**clip,'sha256':'wrong'}]}))
            self.assertEqual(service.child_main(['/languages',str(request),'',str(output)]),1)
            active.transcribe.assert_not_called()
