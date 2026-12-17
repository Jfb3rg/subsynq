import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
from dev1_specialist_retry import proposal, review


def clips(language='no'):
    return [
        {'status': 'candidate', 'start': 22., 'end': 25., 'language': language},
        {'status': 'unresolved', 'start': 29., 'end': 30., 'context_start': 26., 'context_end': 33.,
         'vad_speech': False, 'strict_vad_speech': False,
         'native_observations': [{'start': 29., 'end': 30., 'language': language, 'language_probability': .795}],
         'word_evidence': {'witness': {'v2_no_speech_prob': .15, 'v2_language': 'th', 'v2_language_probability': .28}}},
        {'status': 'candidate', 'start': 34., 'end': 38., 'language': language},
    ]


def reading(region, last):
    a = 29.0 - region['start']
    return {'text': f'Vil ha {last}', 'items': [{'text': 'Vil', 'start': a, 'end': a + .2},
                                               {'text': 'ha', 'start': a + .2, 'end': a + .4},
                                               {'text': last, 'start': a + .4, 'end': a + .9}]}


class SpecialistRetryTests(unittest.TestCase):
    def test_native_map_and_matching_neighbors_offer_their_specialist(self):
        for language, reader in (('no', 'nb-norwegian'), ('fr', 'whisper-french')):
            with self.subTest(language=language):
                result, bounds = proposal(clips(language), 1)
                self.assertEqual((result['id'], bounds), (reader, (26., 33.)))

    def test_a_real_language_change_or_lack_of_same_language_neighbors_blocks_the_proposal(self):
        states = clips()
        for updates in ({'whisper': {'language': 'en', 'probability': .9}},
                        {'previous_evidence': {'whisper': {'language': 'en', 'probability': .9}}},
                        {'third': {'language': 'en', 'probability': .65}},
                        {'status': 'no_identified_speech'},
                        {'native_observations': []}):
            with self.subTest(updates=updates):
                self.assertIsNone(proposal([states[0], {**states[1], **updates}, states[2]], 1))
        self.assertIsNone(proposal([*states[:2], {**states[2], 'language': 'en'}], 1))
        self.assertIsNone(proposal(states[:2], 1))
        self.assertIsNone(proposal([*states[:2], {**states[2], 'start': 39., 'end': 40.}], 1))

    def test_review_uses_the_jobs_device_and_requires_stable_measured_words_without_vad(self):
        for device in ('cpu', 'cloud-vast'):
            for different in (False, True):
                with self.subTest(device=device, different=different):
                    notes = []
                    worker = Mock(SourceQualityError=type('SourceQualityError', (Exception,), {}))

                    def read(job, media, models, selected_device, region, clip, *, pcm_source):
                        self.assertEqual((selected_device, pcm_source), (device, Path('original.wav')))
                        self.assertEqual((region['reader']['id'], region['no_vad']), ('nb-norwegian', True))
                        notes.append((region['start'], region['end'], region['owner_start'], region['owner_end']))
                        return reading(region, 'henne' if different and len(notes) == 2 else 'hevn')

                    worker.read_language_region.side_effect = read
                    with patch('language_packs.load', return_value={}), patch('language_packs.reader_ready', return_value=True):
                        result = review(worker, {'id': 42}, Path('media'), Mock(), device,
                                        Path('original.wav'), clips(), Path('.'))
                    self.assertEqual(notes, [(28., 31., 29., 30.), (28.65, 30.35, 29., 30.)])
                    self.assertEqual(result[1]['status'], 'unresolved' if different else 'candidate')
                    if not different:
                        self.assertEqual(result[1]['specialist_context'], (28., 31.))
                        self.assertEqual(result[1]['continuity_reader'], 'nb-norwegian')

    def test_inactive_pack_and_unconfirmed_speech_are_not_read(self):
        for pack, witness in ((False, {'v2_no_speech_prob': .15}), (True, {'v2_no_speech_prob': .7})):
            units = clips()
            units[1]['word_evidence']['witness'] = witness
            worker = Mock()
            with patch('language_packs.load', return_value={}), patch('language_packs.reader_ready', return_value=pack):
                self.assertEqual(review(worker, {'id': 42}, Path('media'), Mock(), 'cpu',
                                        Path('original.wav'), units, Path('.')), units)
            worker.read_language_region.assert_not_called()
