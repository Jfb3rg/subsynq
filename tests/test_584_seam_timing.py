"""Reproduce the assembled timeline with synthetic readings. No models or media."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import speech_inventory
import worker
from asr_windows import validate_episode_segments
from language_readers import READERS, timed_rows
from region_routing import join_seams, reconcile_seam_times


def windows(language='sv', single=False):
    tokens = ('Många', 'går', 'redan', 'hem.') if language == 'sv' else ('Viele', 'gehen', 'schon', 'heim.')
    result = []
    for start, end, lower, upper, times in [
            (0., 8.68, 0., 6.68, [6.2, 6.4, 6.64, 6.96, 7.36]),
            (4.68, 12., 6.68, 12., [6.16, 6.36, 6.6, 7., 7.32])]:
        region = dict(start=start, end=end, owner_start=lower, owner_end=upper,
                      language=language, reader=dict(READERS[language]))
        items = [dict(text=t, start=a-start, end=b-start) for t, a, b in zip(tokens, times, times[1:])]
        if single:
            items.pop()
        reading = dict(text=' '.join(w['text'] for w in items), items=items)
        result.append(dict(**region, status='timed', timed_reading=reading, rows=timed_rows(reading, region)))
    return result


def assembled(records):
    rows = [r for record in records for r in record['rows']]
    return rows, {'seam_joins': join_seams(records, rows)}


class SeamTiming(TestCase):
    def test_only_complete_measured_word_is_used(self):
        for single in (True, False):
            with self.subTest(single=single):
                records = windows(single=single)
                rows, plan = assembled(records)
                self.assertEqual(plan['seam_joins'], [])
                with self.assertRaisesRegex(ValueError, 'överlappande'):
                    validate_episode_segments(rows)
                raw = copy.deepcopy([r['timed_reading'] for r in records])
                before = copy.deepcopy(rows)
                reconcile_seam_times(records, rows, plan)
                self.assertTrue(validate_episode_segments(rows))
                self.assertIs(rows[1], records[1]['rows'][0])
                self.assertEqual(plan['seam_timing'][0]['selected'], 'left')
                self.assertEqual(plan['seam_timing'][0]['overlap_ms'], 40)
                before[1]['asr_words'][0].update(start=6.64, end=6.96)
                before[1]['start'] = 6.64
                if single:
                    before[1]['end'] = 6.96
                self.assertEqual(rows, before)
                self.assertEqual([r['timed_reading'] for r in records], raw)
                reconcile_seam_times(records, rows, plan)
                self.assertEqual(rows, before)
                self.assertEqual(len(plan['seam_timing']), 1)

    def test_can_use_entire_right_measurement_despite_float_noise(self):
        left, right = records = windows()
        # The left B does not fit. The right A starts at the same instant
        # as the left A (apart from floating-point addition of a window offset).
        left['timed_reading']['items'][2]['end'] = 7.01
        items = right['timed_reading']['items']
        items[1]['start'] = 6.4 - right['start'] - 1e-14
        rows, plan = assembled(records)
        reconcile_seam_times(records, rows, plan)
        self.assertTrue(validate_episode_segments(rows))
        self.assertEqual(plan['seam_timing'][0]['selected'], 'right')
        self.assertEqual(rows[0]['end'], 6.6)
        self.assertEqual(rows[0]['asr_words'][-1]['start'], items[1]['start'] + right['start'])

    def test_uncertain_pairs_fail_closed(self):
        for case in ('other_word', 'repeat', 'insert', 'speaker', 'language', 'reader', 'revision', 'clock',
                     'missing', 'changed', 'wide', 'outside', 'conflict', 'wrong_owner', 'alignment', 'mixed', 'extra'):
            with self.subTest(case=case):
                left, right = records = windows()
                rows, plan = assembled(records)
                items = left['timed_reading']['items']
                if case == 'other_word':
                    items[2]['text'] = 'inte'
                elif case == 'repeat':
                    items[2]['text'] = rows[1]['asr_words'][0]['text'] = right['timed_reading']['items'][2]['text'] = 'går'
                elif case == 'insert':
                    items.insert(2, dict(text='inte', start=6.635, end=6.639))
                elif case == 'speaker':
                    right['speaker'] = rows[1]['speaker'] = 0
                elif case == 'language':
                    right['language'] = 'de'
                elif case == 'reader':
                    left['reader']['id'] = 'other'
                elif case == 'revision':
                    right['reader']['revision'] = 'changed'
                elif case == 'clock':
                    right['timed_reading']['time_source'] = 'other'
                elif case == 'missing':
                    del items[2]['end']
                elif case == 'changed':
                    rows[1]['asr_words'][0]['end'] -= .01
                elif case == 'wide':
                    items[2]['end'] = 6.94
                elif case == 'outside':
                    items[2]['end'] = 7.02
                elif case == 'conflict':
                    plan['seam_joins'].append(dict(status='seam_conflict', boundary=6.68))
                elif case == 'wrong_owner':
                    left['owner_end'] = right['owner_start'] = 6.81
                elif case == 'alignment':
                    right['timed_reading']['alignment'] = rows[1]['source_alignment'] = 'forced'
                elif case == 'mixed':
                    for r in records:
                        r['timed_reading']['alignment'] = r['rows'][0]['source_alignment'] = 'native-prefix-aligned-suffix'
                else:
                    items.insert(3, dict(items[2]))
                before = copy.deepcopy(rows)
                reconcile_seam_times(records, rows, plan)
                self.assertEqual(rows, before)
                with self.assertRaises(ValueError):
                    validate_episode_segments(rows)

    def test_shared_inventory_with_synthetic_responses(self):
        for device in ('cpu', 'cuda', 'cloud-vast', 'cloud-runpod'):
            records = windows('de')
            regions = [{k: v for k, v in r.items() if k not in ('status', 'rows', 'timed_reading')} for r in records]
            job = {'id': -1}
            def read(job, media, models, device, region, clip, **kwargs):
                clip.write_bytes(b'synthetic')
                return records[int(region['start'] > 0)]['timed_reading']

            with self.subTest(device=device), TemporaryDirectory() as folder, \
                    patch.object(speech_inventory, 'route', return_value=(regions, Path('pcm'))), \
                    patch.object(worker, 'read_language_region', side_effect=read) as model, \
                    patch.object(worker, 'update_job'), patch.object(worker, 'save_asr_trace'), \
                    patch.object(worker, 'check_cancelled'), patch.object(worker, 'release_cloud_gpu_memory'), \
                    patch.object(worker, 'UNREAD_SPEECH_ENABLED', False):
                rows = speech_inventory.read_inventory(worker, job, Path('media'), Mock(), device,
                                                     dict(duration_seconds=12., audio_sha256='a'*64), folder)
                self.assertEqual(model.call_count, 2)
                self.assertEqual([x['source'] for x in rows], ['Viele gehen', 'schon heim.'])
                self.assertEqual(rows[1]['start'], 6.64)
                plan = job['language_reader_plan']
                self.assertEqual(plan['first_readings'][1]['start'], 6.6)
                event = plan['seam_timing'][0]
                self.assertEqual(event['left_readings'], [plan['first_readings'][0]['reading_id']])
                self.assertEqual(event['right_readings'], [plan['first_readings'][1]['reading_id']])
