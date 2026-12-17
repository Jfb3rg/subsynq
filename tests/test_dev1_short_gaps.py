import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

sys.path[:0] = ['/app', '/ai']
import dev1_inventory
import worker
from cloud_runtime import CloudRequestError
from dev1_region_routing import pcm_clip
from dev1_readers import GENERALIST, reader_for
from dev1_short_gaps import locally_supported_gaps, recover_short_gaps, short_gaps


def routing(challenger='en'):
    return {
        'units': [{'start': 0., 'end': 5., 'status': 'candidate', 'language': 'fr',
                   'native_observations': [{'start': 1.15, 'end': 1.75, 'language': challenger,
                                            'language_probability': .86}]}],
        'speech': [{'start': 1., 'end': 2.}, {'start': 3., 'end': 4.5}],
        'strict_speech': [{'start': 1.1, 'end': 1.85}, {'start': 3.1, 'end': 4.4}],
    }


def unresolved_gap():
    return {'units': [{'start': 3.18, 'end': 4.304, 'status': 'generalist', 'language': 'en',
                       'strict_vad_speech': True, 'qwen': {'language': 'en'},
                       'native_observations': [{'language': 'no', 'language_probability': .78}],
                       'previous_evidence': {'context_start': 2.68, 'context_end': 4.804,
                                             'whisper': {'language': 'en', 'probability': .735},
                                             'qwen': {'language': 'en'}}}],
            'strict_speech': [{'start': 3.492, 'end': 4.14}]}


class ShortGapTests(unittest.TestCase):
    def test_padded_recovery_needs_uncovered_speech_and_agreement_on_local_language(self):
        state = unresolved_gap()
        _, windows = next(locally_supported_gaps(state, []))
        self.assertEqual(windows, [(2.83, 4.65), (2.96, 4.65)])
        self.assertFalse(list(locally_supported_gaps(state, [{'start': 3.3, 'end': 3.5}])))
        self.assertFalse(list(locally_supported_gaps({**state, 'strict_speech': []}, [])))
        state['units'][0]['native_observations'][0]['language_probability'] = .9
        self.assertFalse(list(locally_supported_gaps(state, [])))

    def test_normal_inventory_recovers_only_a_fully_timed_agreement_on_both_devices(self):
        for device in ('cpu', 'cloud-vast'):
            for confirmed in (True, False):
                with self.subTest(device=device, confirmed=confirmed), tempfile.TemporaryDirectory() as folder:
                    audio = Path(folder) / 'selected.wav'
                    with wave.open(str(audio), 'wb') as handle:
                        handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                        handle.writeframes(b'\x11\x22' * 96000)
                    state = unresolved_gap()
                    job = {'id': 42, 'language_routing': state}
                    baseline = copy.deepcopy(state)
                    regions = [
                        {'start': 0., 'end': 2., 'owner_start': 0., 'owner_end': 2.,
                         'language': 'fr', 'reader': reader_for('fr')},
                        {'start': 3.18, 'end': 4.304, 'owner_start': 3.18, 'owner_end': 4.304,
                         'language': 'en', 'reader': GENERALIST, 'generalist': True, 'allow_empty_specialist': True},
                    ]
                    models = Mock()
                    models.qwen.side_effect = lambda function, *args: function(*args)

                    def read(job, media, models, actual_device, region, clip, *, pcm_source):
                        self.assertEqual((actual_device, pcm_source), (device, audio))
                        pcm_clip(pcm_source, clip, region['start'], region['end'])
                        if region['reader'] == GENERALIST:
                            return {'text': '', 'items': []}
                        if region['language'] == 'fr':
                            return {'text': 'Bonjour.', 'items': [{'text': 'Bonjour.', 'start': .4, 'end': 1.}]}
                        self.assertEqual(region['reader'], reader_for('en'))
                        return {'text': "Let's go.", 'items': [
                            {'text': "Let's", 'start': .5, 'end': .8}, {'text': 'go.', 'start': .89, 'end': 1.1}]}

                    def witness(end):
                        return {'language': 'English', 'text': "Let's go.", 'items': [
                            {'text': "Let's", 'start': .56, 'end': .8}, {'text': 'go', 'start': .8, 'end': end}]}

                    with patch.object(dev1_inventory, 'route', return_value=(regions, audio)), \
                            patch.object(worker, 'UNREAD_SPEECH_ENABLED', True), \
                            patch.object(worker, 'read_language_region', side_effect=read), \
                            patch.object(worker, 'qwen_transcribe', side_effect=[witness(.89), witness(1.0 if confirmed else .89)]) as qwen, \
                            patch.object(worker, 'save_asr_trace'), patch.object(worker, 'update_job'), \
                            patch.object(worker, 'check_cancelled'), patch.object(worker, 'release_cloud_gpu_memory'):
                        rows = dev1_inventory.read_inventory(worker, job, Path('original'), models, device,
                                                               {'duration_seconds': 6., 'audio_sha256': 'track'}, folder)
                    self.assertEqual(qwen.call_count, 2)
                    self.assertEqual(state, baseline)
                    self.assertEqual([r['source'] for r in rows], ['Bonjour.', "Let's go."] if confirmed else ['Bonjour.'])
                    record, = job['language_reader_plan']['short_gap_checks']
                    self.assertEqual(record['status'], 'recovered' if confirmed else 'unconfirmed')
                    self.assertEqual([w['status'] for w in record['window_checks']],
                                     ['disagreement', 'recovered' if confirmed else 'disagreement'])
                    if confirmed:
                        self.assertEqual(rows[1]['source_reader'], 'parakeet-en-v2')
                        self.assertEqual(worker.generalist_note(job, rows), '')
                        self.assertEqual(worker.generalist_doubtful_rows(job, rows, set()), [])

    def test_selects_an_exact_gap_for_each_registered_other_reader(self):
        for language in ('en', 'de', 'es', 'ja', 'sv', 'no', 'ta', 'yue'):
            with self.subTest(language=language):
                gap, = short_gaps(routing(language), [{'start': 3., 'end': 4.}])
                self.assertEqual(gap['reader'], reader_for(language))
                self.assertEqual((gap['start'], gap['end'], gap['owner_start'], gap['owner_end']), (1., 2., 1., 2.))

    def test_covered_unsupported_and_ambiguous_audio_is_not_selected(self):
        state = routing()
        self.assertEqual(short_gaps(state, [{'start': 1.9, 'end': 2.1}]), [])
        self.assertEqual(short_gaps({**state, 'strict_speech': []}, []), [])
        obs = state['units'][0]['native_observations']
        obs.append({**obs[0], 'language': 'de'})
        self.assertEqual(short_gaps(state, []), [])
        obs.pop()
        state['units'].append({'start': 1.85, 'end': 2.5, 'status': 'unconfirmed_gap'})
        self.assertEqual(short_gaps(state, []), [])

    def test_normal_inventory_keeps_original_row_and_adds_only_verified_specialist_words(self):
        for device in ('cpu', 'cloud-vast'):
            for witness, expected in (({'language': 'English', 'text': 'Look out!'}, True),
                                      ({'language': 'English', 'text': 'Look down!'}, False),
                                      ({'language': 'French', 'text': 'Look out!'}, False)):
                with self.subTest(device=device, witness=witness), tempfile.TemporaryDirectory() as folder:
                    audio = Path(folder) / 'selected.wav'
                    with wave.open(str(audio), 'wb') as handle:
                        handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                        handle.writeframes(b'\x11\x22' * 80000)
                    state = routing()
                    job = {'id': 42, 'language_routing': state}
                    before = copy.deepcopy(state)
                    region = {'start': 0., 'end': 5., 'owner_start': 0., 'owner_end': 5., 'language': 'fr',
                              'reader': reader_for('fr')}
                    models = Mock()
                    models.qwen.side_effect = lambda function, *args: function(*args)

                    def read(job, media, models, actual_device, region, clip, *, pcm_source):
                        self.assertEqual((actual_device, pcm_source), (device, audio))
                        pcm_clip(pcm_source, clip, region['start'], region['end'])
                        if region['language'] == 'fr':
                            return {'text': 'Bonjour.', 'items': [{'text': 'Bonjour.', 'start': 3., 'end': 4.}]}
                        self.assertEqual(region['reader'], reader_for('en'))
                        return {'text': 'Look out.', 'items': [{'text': 'Look', 'start': .2, 'end': .4},
                                                             {'text': 'out.', 'start': .4, 'end': .7}]}

                    with patch.object(dev1_inventory, 'route', return_value=([region], audio)), \
                            patch.object(worker, 'UNREAD_SPEECH_ENABLED', True), \
                            patch.object(worker, 'read_language_region', side_effect=read), \
                            patch.object(worker, 'qwen_identify', return_value=witness) as qwen, \
                            patch.object(worker, 'save_asr_trace'), patch.object(worker, 'update_job'), \
                            patch.object(worker, 'check_cancelled'), patch.object(worker, 'release_cloud_gpu_memory'):
                        rows = dev1_inventory.read_inventory(worker, job, Path('original'), models, device,
                                                            {'duration_seconds': 5., 'audio_sha256': 'track'}, folder)
                    qwen.assert_called_once_with(Path(folder) / 'short-gap-0.wav')
                    self.assertEqual(state, before)
                    self.assertEqual([r['source'] for r in rows], ['Look out.', 'Bonjour.'] if expected else ['Bonjour.'])
                    self.assertEqual(job['language_reader_plan']['short_gap_checks'][0]['status'],
                                     'recovered' if expected else 'disagreement')
                    self.assertEqual(len(job['language_reader_plan']['windows']), 2 if expected else 1)
                    if expected:
                        self.assertEqual((rows[0]['start'], rows[0]['end'], rows[0]['source_language']),
                                         (1.2, 1.7, 'en'))

    def test_no_witness_means_no_attempt_and_no_added_words(self):
        plan = {}
        backend = Mock()
        recover_short_gaps(backend, {'id': 1}, Path('media'), Mock(), 'cpu', Path('pcm'), routing('ta'), [],
                           plan, '/tmp')
        self.assertEqual(plan['short_gap_checks'][0]['status'], 'witness_unavailable')
        backend.read_language_region.assert_not_called()

    def test_invalid_times_and_technical_cloud_failures_are_distinct(self):
        for reading, expected in (({'text': 'Hello.', 'items': [{'text': 'Hello.', 'start': .5, 'end': 1.5}]},
                                   'timing_or_source_invalid'), (CloudRequestError('cloud unavailable'), None)):
            with self.subTest(expected=expected), patch('dev1_short_gaps.read_window') as read, \
                    patch.object(worker, 'check_cancelled'), patch.object(worker, 'update_job'), \
                    patch.object(worker, 'release_cloud_gpu_memory'):
                plan = {}
                models = Mock()
                args = (worker, {'id': 1}, Path('media'), models, 'cloud-vast', Path('pcm'), routing(), [], plan, '/tmp')
                if expected:
                    read.return_value = reading
                    recover_short_gaps(*args)
                    self.assertEqual(plan['short_gap_checks'][0]['status'], expected)
                else:
                    read.side_effect = reading
                    with self.assertRaises(CloudRequestError):
                        recover_short_gaps(*args)
                models.qwen.assert_not_called()


class UncoveredLanguageTests(unittest.TestCase):
    def test_existing_words_split_runs_of_the_same_challenger(self):
        from dev1_short_gaps import uncovered_language_runs
        spans = [(1., 1.4), (1.5, 1.8), (2., 2.4), (2.5, 2.8)]
        unit = {'language': 'en', 'native_observations': [
            {'language': 'fr', 'start': a, 'end': b, 'language_probability': .79}
            for a, b in spans]}
        rows = [{'start': 1.83, 'end': 1.94}, {'start': 2.45, 'end': 2.85}]
        runs = list(uncovered_language_runs(unit, rows))
        self.assertEqual([[o['start'] for o in run] for run in runs], [[1., 1.5], [2.]])
