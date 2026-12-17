import copy
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

sys.path[:0] = ['/app', '/ai']
import language_readers
import language_map
import language_routing as routing
import worker


def native(start=4., end=8., language='en', probability=.95, text='Hello.'):
    return {'start': start, 'end': end, 'detected_language': language,
            'language_probability': probability, 'text': text,
            'no_speech_prob': .01, 'avg_logprob': -.1}


def mapped(readings=None, total=40.):
    return {**language_map.summarize(total, readings if readings is not None else [native()]),
            'generator_exhausted': True}


class RoutingTests(unittest.TestCase):
    def test_gap_requires_whole_track_eof_and_actual_negative_acoustic_evidence(self):
        data = mapped()
        units = routing.speech_units(data, [{'start': 4., 'end': 8.}])
        result = routing.routed_map(data, units, [{'start': 4., 'end': 8.}])
        plan = language_readers.plan(result)
        self.assertEqual([(r['start'], r['end']) for r in plan], [(0., 4.), (4., 8.), (8., 40.)])
        self.assertTrue(plan[0]['skip_nonspeech'])
        self.assertEqual(plan[1]['reader']['id'], 'parakeet-en-v2')
        self.assertIsNone(plan[-1]['language'])
        self.assertFalse(plan[1]['confirmed'])
        result['speech'].append({'start': 0., 'end': 1.})
        with self.assertRaisesRegex(ValueError, 'oberoende kontroll'):
            language_readers.plan(result)
        for field, value in [('generator_exhausted', False), ('transcribe_calls', 2),
                             ('input_scope', 'clips'), ('status', 'running')]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                routing.speech_units({**data, field: value}, [])

    def test_missing_native_segment_with_speech_needs_unhinted_audio_answer(self):
        data = mapped([], 40.)
        speech = [{'start': 3., 'end': 7.}]
        units = routing.speech_units(data, speech)
        self.assertIsNone(units[0]['language'])
        routing.apply_identification(units[0], {'language': 'French', 'text': 'Bonjour.'})
        plan = language_readers.plan(routing.routed_map(data, units, speech))
        self.assertEqual(plan[1]['reader']['id'], 'whisper-french')
        self.assertFalse(plan[1]['confirmed'])
        self.assertNotIn('language_probability', plan[1])

    def test_empty_answer_cannot_clear_positive_speech_or_unknown_language(self):
        for answer in [{'language': 'English', 'text': ''}, {'language': 'Unknown', 'text': 'Hello.'}]:
            with self.subTest(answer=answer):
                data = mapped([], 40.); speech = [{'start': 3., 'end': 7.}]
                units = routing.speech_units(data, speech)
                routing.apply_identification(units[0], answer)
                with self.assertRaisesRegex(ValueError, 'Specialistval'):
                    language_readers.plan(routing.routed_map(data, units, speech))

    def test_faint_native_text_is_not_discarded_by_vad(self):
        data = mapped([native(probability=.6)])
        units = routing.speech_units(data, [])
        self.assertEqual((units[0]['start'], units[0]['end']), (4., 8.))
        self.assertEqual(units[0]['basis'], 'needs_audio_identification')
        routing.apply_identification(units[0], {'language': 'English', 'text': 'Hello.'})
        plan = language_readers.plan(routing.routed_map(data, units, []))
        self.assertEqual(plan[1]['language'], 'en')
        self.assertIsNone(data['readings'][0]['language'])
        self.assertEqual(data['readings'][0]['language_probability'], .6)

    def test_native_text_requires_two_independent_negatives_before_skipping(self):
        data = mapped(); units = routing.speech_units(data, [])
        with self.assertRaises(ValueError):
            language_readers.plan(routing.routed_map(data, units, []))
        routing.apply_identification(units[0], {'language': '', 'text': ''})
        result = routing.routed_map(data, units, [])
        self.assertTrue(all(r.get('skip_nonspeech') for r in language_readers.plan(result)))
        result['regions'][1]['identification']['text'] = 'Possible speech'
        with self.assertRaises(ValueError): language_readers.plan(result)

    def test_native_language_conflicts_remain_unresolved_not_voted_away(self):
        data = mapped([native(4., 9.), native(5., 10., 'fr')])
        speech = [{'start': 4., 'end': 10.}]
        units = routing.speech_units(data, speech)
        routing.apply_identification(units[0], {'language': 'French', 'text': 'Bonjour.'})
        with self.assertRaises(ValueError): language_readers.plan(routing.routed_map(data, units, speech))

    def test_language_switch_context_never_contains_neighbor_speech(self):
        data = mapped([native(4., 8.), native(10., 12., 'fr')])
        units = routing.speech_units(data, [{'start': 4., 'end': 8.}, {'start': 10., 'end': 12.}])
        self.assertEqual(routing.boundary_indices(units), [0, 1])
        self.assertLessEqual(units[0]['context_end'], units[1]['start'])
        self.assertGreaterEqual(units[1]['context_start'], units[0]['end'])
        plan = language_readers.plan(routing.routed_map(data, units, []))
        windows = [r for r in language_readers.reading_windows(plan) if r.get('reader')]
        self.assertEqual((windows[0]['start'], windows[0]['end']), (2., 10.))
        self.assertEqual((windows[1]['start'], windows[1]['end']), (8., 14.))
        self.assertEqual([r['reader']['id'] for r in windows], ['parakeet-en-v2', 'whisper-french'])

    def test_long_possible_speech_is_memory_bounded_after_whole_track_read(self):
        data = mapped([native(0., 195.)], 200.)
        units = routing.speech_units(data, [{'start': 0., 'end': 195.}])
        self.assertEqual([(u['start'], u['end']) for u in units], [(0., 90.), (90., 180.), (180., 195.)])
        self.assertEqual(data['transcribe_calls'], 1)

    def test_same_language_turns_share_primary_window_with_explicit_gap_evidence(self):
        data = mapped([native(4., 8.), native(12., 15.)])
        speech = [{'start': 4., 'end': 8.}, {'start': 12., 'end': 15.}]
        result = routing.routed_map(data, routing.speech_units(data, speech), speech)
        plan = language_readers.plan(result)
        readers = [r for r in plan if r.get('reader')]
        self.assertEqual(len(readers), 1)
        self.assertEqual(readers[0]['speech_spans'], speech)
        self.assertEqual((readers[0]['start'], readers[0]['end']), (4., 15.))

    def test_new_routing_never_assigns_a_previous_reader_to_unresolved_tail(self):
        data = mapped([native(4., 8.), native(30., 35., probability=.6)])
        speech = [{'start': 4., 'end': 8.}, {'start': 30., 'end': 35.}]
        units = routing.speech_units(data, speech)
        routing.apply_identification(units[-1], {'language': 'Unknown', 'text': 'Unresolved.'})
        with self.assertRaises(ValueError): language_readers.plan(routing.routed_map(data, units, speech))

    def test_invented_words_in_checked_gap_do_not_enter_source(self):
        region = {'start': 0., 'end': 10., 'language': 'en', 'reader': language_readers.READERS['en'],
                  'speech_spans': [{'start': 0., 'end': 3.}, {'start': 7., 'end': 10.}]}
        with self.assertRaisesRegex(ValueError, 'negativt talkontrollerat'):
            language_readers.timed_rows({'text': 'Invented.', 'items': [{'text': 'Invented.', 'start': 4., 'end': 5.}]}, region)


class RuntimeRoutingTests(unittest.TestCase):
    def test_gui_continuation_uses_selected_audio_duration_from_completed_map(self):
        data = mapped();data['duration_seconds'] = 129.07975
        job={'id':-708};models=Mock();models.remote=None
        def resolve(job,media,models,device,total,folder,mapped):
            self.assertEqual(total,129.07975)
            speech=[{'start':4.,'end':8.}]
            return routing.routed_map(mapped,routing.speech_units(mapped,speech),speech)
        with ExitStack() as stack:
            for name in ('select_audio_track','update_job','check_cancelled','save_asr_trace','release_cloud_gpu_memory'):
                stack.enter_context(patch.object(worker,name))
            stack.enter_context(patch.object(worker,'scan_full_language_map',return_value=data))
            stack.enter_context(patch.object(worker,'resolve_language_routing',side_effect=resolve))
            stack.enter_context(patch.object(worker,'read_language_region',return_value={
                'text':'Hello.','items':[{'text':'Hello.','start':2.,'end':3.}]}))
            rows=worker.transcribe_language_regions(job,Path('synthetic'),None,models,'cpu',129.173)
        self.assertEqual(rows[0]['source'],'Hello.')
        self.assertEqual(job['reading_context']['duration'],129.07975)
        self.assertEqual(job['language_reader_plan']['regions'][-1]['end'],129.07975)

    def test_checked_gaps_do_not_break_gui_worker_handoff_to_translation(self):
        job = {'id': -700, 'media_path': 'fixture'}
        rows = [{'id': 0, 'start': 4., 'end': 5., 'source': 'Primary English.', 'source_language': 'en'}]
        job['language_reader_plan'] = {'regions': [{'reader': None}, {'reader': language_readers.READERS['en']}]}
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            media = Path(folder)/'fixture'; media.write_bytes(b'synthetic fixture')
            stack.enter_context(patch.object(worker, 'safe_media', return_value=media))
            stack.enter_context(patch.object(worker, 'subtitle_candidates', return_value=[]))
            for name in ['set_hardware', 'update_job', 'save_source_transcript', 'release_cloud_gpu_memory',
                         'prepare_source_for_review']:
                stack.enter_context(patch.object(worker, name, return_value=None))
            stack.enter_context(patch.object(worker, 'transcribe_and_release', return_value=rows))
            stack.enter_context(patch.object(worker, 'choose_between_readings', return_value=(rows, [])))
            stack.enter_context(patch.object(worker, 'apply_verified_source_edits', return_value=(rows, [])))
            stack.enter_context(patch.object(worker, 'assess_source_with_reread', return_value=set()))
            translate = stack.enter_context(patch.object(worker, 'translate_and_review', side_effect=RuntimeError('translation boundary')))
            write = stack.enter_context(patch.object(worker, 'write_srt'))
            with self.assertRaisesRegex(RuntimeError, 'translation boundary'):
                worker.work(job, None, 'cpu', None)
        self.assertEqual(translate.call_args.args[1], rows)
        write.assert_not_called()

    def test_normal_pipeline_uses_primary_words_after_eof_and_keeps_map_exact(self):
        data = mapped([native(), native(20., 24., 'fr')])
        original = copy.deepcopy(data); job = {'id': -701, 'audio_stream': 2}
        events = []; models = Mock(); models.remote = None
        def scan(*args, **kwargs):
            events.append('EOF'); job['language_map'] = data; return data
        def speech(*args):
            self.assertEqual(events[0], 'EOF')
            return [{'start': 4., 'end': 8.}, {'start': 20., 'end': 24.}]
        def identify(job, media, models, device, unit, clip):
            self.assertEqual(events[0], 'EOF'); events.append('identify')
            return {'text': 'IDENTIFICATION ONLY', 'language': 'French' if unit['start'] == 20 else 'English'}
        def primary(job, media, models, device, region, clip):
            self.assertEqual(job['language_routing']['status'], 'complete')
            events.append('primary')
            text = 'Primary English.' if region['language'] == 'en' else 'Bonjour.'
            return {'text': text, 'items': [{'text': text, 'start': 2., 'end': 3.}]}
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            for name in ['select_audio_track', 'check_cancelled', 'update_job', 'save_asr_trace', 'release_cloud_gpu_memory']:
                stack.enter_context(patch.object(worker, name))
            stack.enter_context(patch.object(worker, 'scan_full_language_map', side_effect=scan))
            stack.enter_context(patch.object(worker, 'routing_speech_spans', side_effect=speech))
            identify_mock = stack.enter_context(patch.object(worker, 'identify_routing_unit', side_effect=identify))
            stack.enter_context(patch.object(worker, 'read_language_region', side_effect=primary))
            rows = worker.transcribe_language_regions(job, Path(folder)/'fixture.wav', None, models, 'cpu', 40.)
        self.assertEqual([r['source'] for r in rows], ['Primary English.', 'Bonjour.'])
        self.assertEqual(data, original)
        identify_mock.assert_not_called()
        self.assertEqual(job['language_reader_plan']['status'], 'complete')
        models.release_qwen.assert_called()
        self.assertEqual([r['source_language'] for r in rows], ['en', 'fr'])
        self.assertFalse(any('confirmed_source_words' in r for r in rows))

    def test_invalid_whole_scan_stops_before_acoustic_or_primary_invocation(self):
        data = mapped(); data['generator_exhausted'] = False
        with patch.object(worker, 'routing_speech_spans') as vad, self.assertRaises(ValueError):
            worker.resolve_language_routing({'id': -702}, Path('fixture'), Mock(), 'cpu', 40., '/tmp', data)
        vad.assert_not_called()

    def test_failed_whisper_only_routing_saves_error_without_other_model(self):
        job = {'id': -703}; models = Mock(); data = mapped([], 40.)
        with patch.object(worker, 'routing_speech_spans') as vad, \
                patch.object(worker, 'identify_routing_unit') as identify, \
                patch.object(worker, 'save_asr_trace') as save:
            with self.assertRaisesRegex(ValueError, 'identifierade inget språk'):
                worker.resolve_language_routing(job, Path('fixture'), models, 'cpu', 40., '/tmp', data)
        self.assertEqual(job['language_routing']['status'], 'failed')
        self.assertEqual(save.call_args.args[1]['language_routing']['status'], 'failed')
        vad.assert_not_called(); identify.assert_not_called(); models.qwen.assert_not_called()

    def test_cloud_identification_rejects_cpu_service_before_audio_or_model_request(self):
        with patch.object(worker, 'qwen_health', return_value={'device': 'cpu'}), \
                patch.object(worker.subprocess, 'run') as ffmpeg:
            models = Mock()
            with self.assertRaisesRegex(RuntimeError, 'valda enhet'):
                worker.identify_routing_unit({'id': -704}, Path('fixture'), models, 'cloud-vast', {}, Path('clip'))
        ffmpeg.assert_not_called(); models.qwen.assert_not_called()

    def test_identification_uses_selected_track_without_language_hint(self):
        models = Mock(); models.qwen.return_value = {'language': 'English', 'text': 'Hello.'}
        unit = {'context_start': 3., 'context_end': 9.}
        with patch.object(worker, 'qwen_health', return_value={'device': 'cpu'}), \
                patch.object(worker.subprocess, 'run') as ffmpeg:
            answer = worker.identify_routing_unit({'audio_stream': 2}, Path('fixture'), models, 'cpu', unit, Path('clip'))
        models.qwen.assert_called_once_with(worker.qwen_identify, Path('clip'))
        self.assertIn('0:2', ffmpeg.call_args.args[0])
        self.assertIsNone(answer['language_hint']); self.assertEqual(answer['device'], 'cpu')

    def test_pcm_vad_covers_entire_file_with_bounded_overlapping_transport(self):
        with tempfile.TemporaryDirectory() as folder:
            with wave.open(str(Path(folder)/'whole-selected-track.wav'), 'wb') as wav:
                wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                wav.writeframes(b'\0'*(602*16000*2))
            sizes = []
            def vad(samples, options):
                sizes.append(len(samples))
                self.assertEqual(options.threshold, .72)
                return [{'start': 0, 'end': len(samples)}]
            with patch.object(worker, 'get_speech_timestamps', side_effect=vad), \
                    patch.object(worker, 'update_job'), patch.object(worker, 'check_cancelled'), \
                    patch.object(worker.subprocess, 'run') as ffmpeg:
                result = worker.routing_speech_spans({'id': -705}, Path('fixture'), 602., folder)
            ffmpeg.assert_not_called()
        self.assertEqual(sizes, [601*16000, 3*16000])
        self.assertEqual(result, [{'start': 0., 'end': 602.}])

    def test_truncated_pcm_cannot_be_used_as_negative_speech_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            with wave.open(str(Path(folder)/'whole-selected-track.wav'), 'wb') as wav:
                wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed')); wav.writeframes(b'\0'*32000)
            with self.assertRaisesRegex(ValueError, 'hela det valda ljudspåret'):
                worker.routing_speech_spans({'id': -706}, Path('fixture'), 40., folder)

    def test_selected_track_passes_vad_check_with_different_container_duration(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'whole-selected-track.wav'
            with wave.open(str(path),'wb') as wav:
                wav.setparams((1,2,16000,0,'NONE','not compressed'));wav.writeframes(b'\0'*(2065276*2))
            with patch.object(worker,'get_speech_timestamps',return_value=[]) as vad, \
                    patch.object(worker,'update_job'),patch.object(worker,'check_cancelled'):
                self.assertEqual(worker.routing_speech_spans({'id':-709},Path('synthetic'),129.07975,folder),[])
                vad.assert_called_once()
                with self.assertRaises(ValueError):
                    worker.routing_speech_spans({'id':-709},Path('synthetic'),129.173,folder)
                self.assertEqual(vad.call_count,1)

    def test_single_missing_pcm_frame_still_stops_before_vad(self):
        with tempfile.TemporaryDirectory() as folder:
            with wave.open(str(Path(folder)/'whole-selected-track.wav'),'wb') as wav:
                wav.setparams((1,2,16000,0,'NONE','not compressed'));wav.writeframes(b'\0'*(15999*2))
            with patch.object(worker,'get_speech_timestamps') as vad,self.assertRaises(ValueError):
                worker.routing_speech_spans({'id':-710},Path('synthetic'),1.,folder)
        vad.assert_not_called()

    def test_cloud_speech_check_uses_remote_cuda_vad_without_local_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            with wave.open(str(Path(folder)/'whole-selected-track.wav'), 'wb') as wav:
                wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed')); wav.writeframes(b'\0'*32000)
            with patch.object(worker.MODEL_JOB, 'device', 'cloud-vast', create=True), \
                    patch.object(worker, 'cloud_base_url', return_value='https://rental.invalid'), \
                    patch('vad_router.cloud_speech_timestamps', return_value=[]) as remote, \
                    patch.object(worker, 'local_speech_timestamps') as local, \
                    patch.object(worker, 'update_job'), patch.object(worker, 'check_cancelled'):
                self.assertEqual(worker.routing_speech_spans({'id': -707}, Path('fixture'), 1., folder), [])
        remote.assert_called_once()
        self.assertEqual(remote.call_args.kwargs['expected_device'], 'cuda')
        local.assert_not_called()
