from pipeline_profiles import classic_pipeline
import copy
from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import language_map
import full_track_whisper
import worker


def reading(start=0., end=3., language='en', probability=.95, text='Hello there.'):
    return {'start':start,'end':end,'language':language,'language_probability':probability,
            'text':text,'no_speech_prob':.02,'avg_logprob':-.1,'words':[]}


class LanguageMapTests(unittest.TestCase):
    def test_native_replies_define_boundaries_without_a_fixed_grid(self):
        result=language_map.summarize(59.7,[reading(1.37,27.91),reading(28.03,52.49,'fr')])
        self.assertEqual(result['method'],'whole-track-native-v1')
        self.assertEqual(result['transcribe_calls'],1)
        self.assertTrue(result['condition_on_previous_text'])
        self.assertEqual(result['candidate_languages'],['en','fr'])
        self.assertEqual([(r['start'],r['end']) for r in result['regions']],
                         [(0.,1.37),(1.37,27.91),(27.91,28.03),(28.03,52.49),(52.49,59.7)])
        self.assertEqual(result['covered_seconds'],59.7)
        self.assertFalse(result['confirmed'])

    def test_actual_overlaps_preserve_conflict_and_unassigned_audio_is_not_silence(self):
        result=language_map.summarize(40.,[reading(0.,25.),reading(24.,38.,'fr')])
        self.assertEqual(result['regions'][1]['status'],'conflict')
        self.assertEqual((result['regions'][1]['start'],result['regions'][1]['end']),(24.,25.))
        self.assertEqual(result['regions'][-1]['reason'],'no_native_segment')
        self.assertIsNone(result['regions'][-1]['language'])

    def test_uncertain_native_probability_is_not_replaced_by_initial_language_or_neighbor(self):
        rows=[reading(0.,20.),reading(20.,40.,'uk',.4)]
        observed=[language_map.observation(r,40.) for r in rows]
        result=language_map.summarize(40.,observed)
        self.assertEqual(result['readings'][1]['detected_language'],'uk')
        self.assertIsNone(result['readings'][1]['language'])
        self.assertIsNone(result['regions'][-1]['language'])

    def test_invalid_scores_and_silent_text_do_not_acquire_a_language(self):
        for probability in [None,float('nan'),float('inf'),True,1.1,-.1]:
            row=language_map.observation(reading(probability=probability),40.)
            self.assertIsNone(row['language']);json.dumps(row,allow_nan=False)
        self.assertIsNone(language_map.observation(reading(text=''),40.)['language'])

    def test_invalid_native_times_and_duration_are_rejected(self):
        for duration in [0.,-1.,float('nan'),float('inf'),True]:
            with self.assertRaises(ValueError):language_map.summarize(duration,[])
        for row in [reading(-1.,3.),reading(5.,2.),reading(0.,41.),reading(True,3.)]:
            with self.assertRaises(ValueError):language_map.summarize(40.,[row])


class NativeLanguageCaptureTests(unittest.TestCase):
    def model(self, mismatch=False, fail=False):
        core=Mock();core.detect_language.side_effect=[[[('<|en|>',.96)]],[[('<|fr|>',.91)]]]
        tokenizer=SimpleNamespace(language_code=None)
        model=SimpleNamespace(model=core)
        @dataclass
        class Word:
            word:str
            start:float
            end:float
            probability:float
        @dataclass
        class Segment:
            start:float
            end:float
            text:str
            words:list
        def generate(features, tokenizer, options, *args, **kwargs):
            for i,code in enumerate(['en','fr']):
                model.model.detect_language(object())
                tokenizer.language_code='sv' if mismatch else code
                if fail:raise RuntimeError('native decoder failed')
                yield Segment(float(i),float(i+1),code,[Word(code,float(i),float(i+1),.9)])
        model.generate_segments=generate
        return model,tokenizer,core,generate

    def test_each_native_segment_gets_its_own_real_language_probability_and_core_is_restored(self):
        model,tok,core,original=self.model()
        with full_track_whisper.capture_segment_languages(model):
            rows=list(model.generate_segments(None,tok,SimpleNamespace(multilingual=True)))
        self.assertEqual([(r.language,r.language_probability,r.text) for r in rows],
                         [('en',.96,'en'),('fr',.91,'fr')])
        self.assertIs(model.model,core);self.assertIs(model.generate_segments,original)
        self.assertEqual(rows[1].words[0].word,'fr')
        self.assertEqual(rows[1].words[0].probability,.9)
        self.assertEqual(core.detect_language.call_count,2)

    def test_native_errors_and_missing_language_do_not_get_a_global_language_fallback(self):
        for kwargs in [{'mismatch':True},{'fail':True}]:
            model,tok,core,original=self.model(**kwargs)
            with self.assertRaises(RuntimeError):
                with full_track_whisper.capture_segment_languages(model):
                    list(model.generate_segments(None,tok,SimpleNamespace(multilingual=True)))
            self.assertIs(model.model,core);self.assertIs(model.generate_segments,original)

    def test_disabling_native_language_detection_is_refused(self):
        model,tok,core,original=self.model()
        with self.assertRaises(RuntimeError):
            with full_track_whisper.capture_segment_languages(model):
                list(model.generate_segments(None,tok,SimpleNamespace(multilingual=False)))
        core.detect_language.assert_not_called()


class WorkerLanguageMapTests(unittest.TestCase):
    def write_pcm(self, command, *, seconds=38., **kwargs):
        import wave
        with wave.open(str(command[-1]), 'wb') as wav:
            wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            wav.writeframes(b'\0'*(round(seconds*16000)*2))

    def run_map(self, source, folder, job, models, device='cpu', *, container_seconds=38., pcm_seconds=38.):
        with patch.object(worker.subprocess,'run',side_effect=lambda cmd,**kw:self.write_pcm(cmd,seconds=pcm_seconds)) as ffmpeg,patch.object(worker,'update_job'), \
                patch.object(worker,'check_cancelled'), \
                patch.object(full_track_whisper,'capture_segment_languages',return_value=nullcontext()), \
                patch.object(worker,'Path',wraps=Path) as paths:
            paths.side_effect=lambda p:Path(folder)/'reports' if p=='/config/language-maps' else Path(p)
            result=worker.scan_full_language_map(job,source,models,device,container_seconds,folder)
        return result,ffmpeg

    def setup_reader(self, folder):
        source=Path(folder)/'source.mkv';source.write_bytes(b'original media')
        reader=Mock();models=Mock();models.remote=None;models.create_whisper.return_value=reader
        segments=[SimpleNamespace(**{**reading(0.,18.),'all_language_probs':[['<|en|>',.95]]}),
                  SimpleNamespace(**{**reading(18.,38.,'fr'),'all_language_probs':[['<|fr|>',.95]]})]
        reader.transcribe.return_value=(iter(segments),SimpleNamespace(duration=38.,language='en',language_probability=.99))
        return source,models,reader

    def test_deferred_map_identity_on_disk_and_in_memory(self):
        import language_unit_cache as cache
        with tempfile.TemporaryDirectory() as folder, patch.object(worker, 'STANDARD_PIPELINE', True), \
                patch.object(worker, 'defer_primary_model', return_value=True), \
                patch.object(worker, 'LANGUAGE_MAP_DIR', Path(folder)/'reports'), \
                patch.object(cache, 'primary_revision', return_value='a'*40) as revision, \
                patch.object(worker, 'routing_speech_spans', return_value=[]) as vad:
            source, models, reader = self.setup_reader(folder)
            job = {'id': -991}
            first, _ = self.run_map(source, folder, job, models)
            for next_job in (job, {'id': -992}):
                saved, extract = self.run_map(source, folder, next_job, models)
                self.assertEqual(saved, first)
                extract.assert_not_called()
            self.assertEqual(vad.call_count, 1)
            reader.transcribe.assert_called_once()
            for field, corrupt in [('pause_map', {}), ('audio_timeline', ['x']), ('languages', []),
                                   ('primary_revision', None), ('inventory_digest', '')]:
                bad = dict(first, **{field:corrupt})
                self.assertFalse(cache.matches_primary(bad, 'a'*40, True))
            self.assertFalse(cache.matches_primary(first, None, True))
            revision.return_value = 'b'*40
            # Refresh only the reader to keep the media fingerprint unchanged.
            reader.reset_mock()
            reader.transcribe.return_value = (iter([]), SimpleNamespace(duration=38.,language='en',language_probability=.99))
            changed, extract = self.run_map(source, folder, job, models)
            self.assertEqual(changed['primary_revision'], 'b'*40)
            extract.assert_called_once()
            reader.transcribe.assert_called_once()
            job['audio_choice'] = dict(index=2)
            models.create_whisper.side_effect = worker.JobCancelled('stop')
            with self.assertRaises(worker.JobCancelled):
                self.run_map(source, folder, job, models)
            self.assertEqual(job['language_map']['status'], 'incomplete')
            from model_pause import ModelPaused
            with patch.object(worker, 'MODEL_JOB', SimpleNamespace()), patch('model_pause.require', side_effect=ModelPaused('paused')):
                with self.assertRaises(ModelPaused):
                    self.run_map(source, folder, {'id':-993}, models)

    def test_pipeline_pause_map_survives_whole_track_scan_and_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            source, models, reader = self.setup_reader(folder)
            job = {'id': -991}
            def measure(*args, mapping_pauses):
                self.assertTrue(mapping_pauses)
                reader.transcribe.assert_called_once()
                saved = json.loads((Path(folder)/'reports/job--991.json').read_text())
                self.assertTrue(saved['generator_exhausted'])
                self.assertEqual(saved['status'], 'awaiting_vad')
                self.assertEqual(saved['languages'], ['en', 'fr'])
                return [{'start': 2., 'end': 8.}]
            with patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'routing_speech_spans', side_effect=measure) as vad:
                result, _ = self.run_map(source, folder, job, models)
                cached, _ = self.run_map(source, folder, job, models)
            self.assertEqual(cached, result)
            vad.assert_called_once()
            self.assertEqual(result['pause_map']['no_speech_detected'], [{'start': 0., 'end': 2.}, {'start': 8., 'end': 38.}])
            self.assertEqual(result['pause_map']['audio_sha256'], result['audio_sha256'])
            self.assertFalse(reader.transcribe.call_args.kwargs['vad_filter'])

    @classic_pipeline
    def test_entire_selected_track_is_extracted_once_and_transcribed_once_before_complete(self):
        with tempfile.TemporaryDirectory() as folder:
            source,models,reader=self.setup_reader(folder);job={'id':-991,'audio_choice':{'index':2},'audio_stream':2}
            result,ffmpeg=self.run_map(source,folder,job,models)
            again,again_ffmpeg=self.run_map(source,folder,job,models)
            self.assertEqual(result,again);again_ffmpeg.assert_not_called()
            ffmpeg.assert_called_once()
            command=ffmpeg.call_args.args[0]
            self.assertIn('0:2',command);self.assertNotIn('-ss',command);self.assertNotIn('-t',command)
            reader.transcribe.assert_called_once()
            options=reader.transcribe.call_args.kwargs
            self.assertIsNone(options['language']);self.assertTrue(options['multilingual'])
            self.assertTrue(options['condition_on_previous_text']);self.assertTrue(options['word_timestamps'])
            self.assertTrue(result['condition_on_previous_text'])
            self.assertEqual(result['decoder_profile'],full_track_whisper.DECODER_PROFILE)
            self.assertFalse(options['vad_filter'])
            self.assertNotIn('temperature',options)
            self.assertNotIn('beam_size',options)
            self.assertTrue(result['generator_exhausted'])
            self.assertEqual(result['candidate_languages'],['en','fr'])
            self.assertEqual(result['native_duration_seconds'],38.)
            self.assertEqual(json.loads((Path(folder)/'reports/job--991.json').read_text())['status'],'complete')

    @classic_pipeline
    def test_old_clipped_map_is_invalidated_even_with_same_media_fingerprint(self):
        with tempfile.TemporaryDirectory() as folder:
            source,models,reader=self.setup_reader(folder);job={'id':-992,'audio_choice':{'index':1}}
            result,_=self.run_map(source,folder,job,models)
            job['language_map']={**copy.deepcopy(result),'method':'legacy-clipped','window_seconds':20.}
            reader.transcribe.return_value=(iter([SimpleNamespace(**r) for r in result['readings']]),
                                            SimpleNamespace(duration=38.))
            self.run_map(source,folder,job,models)
            self.assertEqual(reader.transcribe.call_count,2)

    @classic_pipeline
    def test_previous_prompt_profile_is_not_reused_for_the_same_complete_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            source,models,reader=self.setup_reader(folder);job={'id':-990}
            result,_=self.run_map(source,folder,job,models)
            job['language_map']={**copy.deepcopy(result),'decoder_profile':'previous-text-v1',
                                 'condition_on_previous_text':True}
            reader.transcribe.return_value=(iter([SimpleNamespace(**r) for r in result['readings']]),
                                            SimpleNamespace(duration=38.))
            again,_=self.run_map(source,folder,job,models)
            self.assertEqual(reader.transcribe.call_count,2)
            self.assertTrue(again['condition_on_previous_text'])

    @classic_pipeline
    def test_failure_after_partial_native_output_remains_incomplete_and_saves_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            source,models,reader=self.setup_reader(folder);job={'id':-993}
            def fail():
                yield SimpleNamespace(**{**reading(),'all_language_probs':[['<|en|>',.95]]})
                self.assertEqual(job['language_map']['status'],'running')
                raise RuntimeError('native interrupted')
            reader.transcribe.return_value=(fail(),SimpleNamespace(duration=38.))
            with self.assertRaisesRegex(RuntimeError,'native interrupted'):
                self.run_map(source,folder,job,models)
            saved=json.loads((Path(folder)/'reports/job--993.json').read_text())
            self.assertEqual(saved['status'],'incomplete');self.assertEqual(len(saved['readings']),1)
            self.assertFalse(saved['generator_exhausted'])

    def test_shortened_audio_cannot_be_reported_as_a_whole_track(self):
        with tempfile.TemporaryDirectory() as folder:
            source,models,reader=self.setup_reader(folder);reader.transcribe.return_value=([],SimpleNamespace(duration=20.))
            with self.assertRaisesRegex(ValueError,'hela det valda ljudspårets längd'):
                self.run_map(source,folder,{'id':-994},models)

    @classic_pipeline
    def test_selected_pcm_not_longer_container_defines_entire_track_duration(self):
        for container_seconds in (129.173, 150.):
            with self.subTest(container=container_seconds), tempfile.TemporaryDirectory() as folder:
                source,models,reader=self.setup_reader(folder)
                reader.transcribe.return_value=([],SimpleNamespace(duration=129.07975))
                result,ffmpeg=self.run_map(source,folder,{'id':-980,'audio_stream':0},models,
                                          container_seconds=container_seconds,pcm_seconds=129.07975)
                self.assertEqual(result['duration_seconds'],129.07975)
                self.assertEqual(result['container_duration_seconds'],container_seconds)
                self.assertEqual(result['audio_timeline']['frames'],2065276)
                self.assertEqual(result['regions'][-1]['end'],129.07975)
                self.assertTrue(result['generator_exhausted'])
                self.assertEqual(result['transcribe_calls'],1)
                self.assertNotIn('-t',ffmpeg.call_args.args[0])
                self.assertNotIn('-ss',ffmpeg.call_args.args[0])

    def test_old_container_timeline_cache_cannot_bypass_selected_track_measurement(self):
        with tempfile.TemporaryDirectory() as folder:
            source,models,reader=self.setup_reader(folder);job={'id':-981}
            result,_=self.run_map(source,folder,job,models)
            job['language_map']={k:v for k,v in result.items() if k!='audio_timeline'}
            reader.transcribe.return_value=([],SimpleNamespace(duration=38.))
            again,ffmpeg=self.run_map(source,folder,job,models)
            self.assertEqual(reader.transcribe.call_count,2)
            ffmpeg.assert_called_once()
            self.assertEqual(again['audio_timeline']['duration_seconds'],38.)

    def test_no_specialist_reads_audio_until_whole_track_generator_is_exhausted(self):
        with tempfile.TemporaryDirectory() as folder:
            source,models,reader=self.setup_reader(folder)
            job={'id':-997,'audio_choice':{'index':1}};finished=[];specialists=[]
            native=reader.transcribe.return_value[0]
            def full_track():
                yield from native
                finished.append(True)
            reader.transcribe.return_value=(full_track(),SimpleNamespace(duration=38.))
            def specialist(job,media,models,device,region,clip,**kwargs):
                clip.write_bytes(b'original PCM')
                self.assertEqual(finished,[True])
                self.assertTrue(job['language_map']['generator_exhausted'])
                specialists.append(region['language'])
                text='Hello.' if region['language']=='en' else 'Bonjour.'
                position = 1. if region['language']=='en' else 3.
                return {'text':text,'items':[{'text':text,'start':position,'end':position+1}],
                        'language_observations':[{'start':0.,'end':18.,'language':'en'},
                                                 {'start':18.,'end':38.,'language':'fr'}]}
            def routing(worker_module,job,media,models,device,mapped,folder):
                from test_language_regions import fixture_region
                self.assertEqual(finished,[True])
                return [fixture_region('fr',18.,38.),fixture_region('en',0.,18.)],Path(folder)/'whole-selected-track.wav'
            with patch.object(worker.subprocess,'run',side_effect=self.write_pcm),patch.object(worker,'update_job'), \
                    patch.object(worker,'check_cancelled'),patch.object(worker,'select_audio_track'), \
                    patch.object(worker,'release_cloud_gpu_memory'),patch.object(worker,'save_asr_trace'), \
                    patch('reader_timing.align_result',side_effect=lambda *args:args[-1]), \
                    patch.object(worker,'read_language_region',side_effect=specialist), \
                    patch('speech_inventory.route',side_effect=routing), \
                    patch.object(full_track_whisper,'capture_segment_languages',return_value=nullcontext()), \
                    patch.object(worker,'Path',wraps=Path) as paths:
                paths.side_effect=lambda p:Path(folder)/'reports' if p=='/config/language-maps' else Path(p)
                rows=worker.transcribe_language_regions(job,source,None,models,'cpu',38.)
            self.assertEqual(specialists,['fr','en'])
            self.assertEqual([r['source'] for r in rows],['Hello.','Bonjour.'])
            reader.transcribe.assert_called_once()

    @classic_pipeline
    def test_cloud_execution_sends_the_whole_track_only_to_remote_whisper(self):
        with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'LANGUAGE_READERS',True), \
                patch.object(worker,'gpu_health') as probe:
            self.assertEqual(worker.select_job_hardware({},'cloud-vast'),(None,False))
            self.assertEqual(worker.select_job_hardware({},'cpu'),(None,False))
        probe.assert_not_called()
        with tempfile.TemporaryDirectory() as folder:
            source,models,reader=self.setup_reader(folder);models.remote=object()
            reader.transcribe_full_track.return_value=reader.transcribe.return_value
            result,ffmpeg=self.run_map(source,folder,{'id':-998,'audio_stream':2,'audio_choice':{'index':2}},models,'cloud-vast')
            reader.transcribe.assert_not_called()
            reader.transcribe_full_track.assert_called_once()
            models.create_whisper.assert_called_once_with('large-v3')
            self.assertEqual(result['execution_device'],'cloud-vast')
            self.assertTrue(result['generator_exhausted'])
            self.assertNotIn('-ss',ffmpeg.call_args.args[0]);self.assertNotIn('-t',ffmpeg.call_args.args[0])

    def test_local_nvidia_whole_track_uses_native_cuda_without_cloud_transport(self):
        with tempfile.TemporaryDirectory() as folder:
            source,models,reader=self.setup_reader(folder)
            result,_=self.run_map(source,folder,{'id':-999,'audio_stream':2},models,'nvidia-cuda')
            options=models.create_whisper.call_args.kwargs
            self.assertEqual(options['device'],'cuda')
            self.assertEqual(options['compute_type'],'float16')
            reader.transcribe.assert_called_once()
            reader.transcribe_full_track.assert_not_called()
            self.assertEqual(result['execution_device'],'nvidia-cuda')
            self.assertTrue(result['generator_exhausted'])

    def test_cloud_or_mixed_connection_stops_before_local_reads(self):
        models=Mock();models.remote=None
        for device in ['auto','cloud-cpu-vast','cloud-vast']:
            with self.assertRaises(RuntimeError):
                worker.scan_full_language_map({'id':-995},Path('/not/read'),models,device,38.,'/tmp')
        models.remote=object()
        with self.assertRaisesRegex(RuntimeError,'anslutning stämmer inte'):
            worker.scan_full_language_map({'id':-996},Path('/not/read'),models,'cpu',38.,'/tmp')
        models.create_whisper.assert_not_called()


if __name__=='__main__':unittest.main()
