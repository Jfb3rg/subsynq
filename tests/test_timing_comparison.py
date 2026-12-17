import copy
import unittest
from unittest.mock import Mock, patch

import dev1_timing_comparison as comparison


class TimingComparisonTests(unittest.TestCase):
    def test_conflicting_repeat_counts_do_not_create_a_phrase(self):
        word = {'text': 'Non', 'start': 4.1, 'end': 4.2}
        reads = [[word], [word, word], [word, word, word]]
        self.assertEqual(comparison.supported_sequence(reads), [])

    def test_uncovered_observation_logs_same_reader_and_adds_native_cue(self):
        rows = [{'start': 2., 'end': 4., 'source_language': 'fr', 'source_reader': 'french'}]
        region = {'reader': {'id': 'french'}, 'owner_start': 0., 'owner_end': 7., 'language': 'fr'}
        obs = {'start': 4.2, 'end': 4.4, 'language': 'fr'}
        routing = {'units': [{'native_observations': [obs]}], 'strict_speech': [obs]}
        plan = {'regions': [region]}
        before = copy.deepcopy(rows)
        worker = Mock()
        worker.JobCancelled = KeyboardInterrupt

        def read(worker, job, media, models, device, audio, window, clip):
            offset = window['start']
            return {'text': 'Oui', 'items': [{'text': 'Oui', 'start': 4.2-offset, 'end': 4.4-offset}]}

        with patch.object(comparison, 'read_window', side_effect=read):
            comparison.compare(worker, {'id': 8}, None, None, 'cpu', None, routing, rows, plan, '.', 7.)
        check, = plan['timing_comparison']['checks']
        self.assertEqual([w['text'] for w in check['would_add']], ['Oui'])
        self.assertEqual(len(check['reads']), 3)
        self.assertEqual(rows[:-1], before)
        self.assertEqual(rows[-1]['source'], 'Oui')
        self.assertEqual(rows[-1]['source_reader'], 'french')
        self.assertEqual(check['status'], 'added')
