import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import speech_inventory
from language_readers import timed_rows
from reader_timing import check_short_times
from model_pause import ModelPaused
from speech_timing import checked_layout, pad_reading_time, written_metrics
from subtitle_layout import format_srt, parse_srt
from test_language_regions import fixture_region
import worker


def items(times):
    return [dict(text=t, start=a, end=b) for t,(a,b) in zip(
        ['Los!', 'Ja!', 'Komm', 'her.', 'Ende.'], times)]


NATIVE = [(2.,2.14), (2.14,2.16), (2.16,2.46), (2.46,2.76), (6.,7.)]
MEASURED = [(1.7,2.1), (2.1,2.5), (2.5,2.8), (2.8,3.1), (6.2,7.2)]
SPANS = [dict(start=11.6, end=13.2), dict(start=16., end=17.3)]


def export(rows):
    texts = ['Nu!', 'Ja!', 'Kom tillbaka så fort du kan!', 'Slut.']
    display = [dict(r, id=i, sv=texts[i]) for i,r in enumerate(rows)]
    padded, _ = pad_reading_time(display, SPANS, 20., readable=True)
    cues, limits = checked_layout(padded, duration=20.)
    srt = format_srt(cues)
    counts, times = written_metrics(srt)
    return [round(1000*(b-a)) for a,b in times], counts, limits, parse_srt(srt)


class ShortTimes(unittest.TestCase):
    def setUp(self):
        self.region = fixture_region('de', 10., 20.)
        self.reading = dict(text='Los! Ja! Komm her. Ende.', items=items(NATIVE))
        self.rows = timed_rows(self.reading, self.region)
        self.plan = {}
        self.job = dict(id=-1, language_reader_plan=self.plan, language_routing=dict(strict_speech=SPANS))
        self.enterContext(patch.object(worker,'QWEN_ASR_URL','http://example.invalid/qwen'))
        self.base = self.enterContext(patch.object(worker,'cloud_base_url',return_value=None))
        self.models = Mock()
        self.models.qwen.return_value = dict(items=items(MEASURED))
        for name in ('check_cancelled', 'update_job', 'release_cloud_gpu_memory', 'save_asr_trace'):
            self.enterContext(patch.object(worker, name))

    def fresh_job(self):


        self.plan.clear()
        self.job.pop('short_timing_budget',None)

    def measure(self):
        return check_short_times(worker, self.job, self.models, 'cpu', self.region, Path('clip'),
                                 self.reading, self.rows)

    def test_inventory_to_srt_without_speaker_labels(self):
        original = copy.deepcopy(self.rows)
        before, counts, limits, old_text = export(original)
        self.assertEqual(before[:3], [140,20,1600])
        self.assertEqual([x['reason'] for x in limits], ['next_cue','next_cue','hold_cap'])
        self.assertEqual(counts['very_fast'], 2)

        def read(job,media,models,device,region,clip,**kwargs):
            clip.write_bytes(b'synthetic')
            return self.reading

        for device in ('cpu','nvidia-cuda','cloud-vast'):
            self.base.return_value = 'http://example.invalid' if device.startswith('cloud-') else None
            self.models.reset_mock()
            self.fresh_job()
            with self.subTest(device=device), tempfile.TemporaryDirectory() as folder, \
                    patch.object(speech_inventory,'route',return_value=([self.region],None)), \
                    patch.object(worker,'read_language_region',side_effect=read), \
                    patch.object(worker,'UNREAD_SPEECH_ENABLED',False):
                rows = speech_inventory.read_inventory(worker, self.job, Path('example'), self.models, device,
                                                    dict(duration_seconds=20., audio_sha256='0'*64), folder)
                self.models.qwen.assert_called_once_with(worker.qwen_forced_align, Path(folder)/'specialist-0.wav',
                                                        self.reading['text'], device, 'de')
                self.assertEqual(self.models.method_calls[-1][0], 'release_qwen')
                plan = self.job['language_reader_plan']
                self.assertEqual(plan['alignments'][0]['status'], 'applied')
                self.assertEqual(plan['readings'][0]['reading']['items'], items(NATIVE))
                parent = plan['first_readings'][-1]
                self.assertEqual(parent['source'], original[-1]['source'])
                clip, index, ref = rows[-1]['reading_origin']
                self.assertRegex(clip, r'^[0-9a-f]{64}$')
                self.assertEqual((index, ref), (3, parent['reading_id']))
                self.assertEqual(rows[-1], dict(original[-1], id=3, reading_parents=[ref],
                                                reading_origin=[clip, 3, ref]))
                for a,b in zip(rows, original):
                    self.assertEqual(a['asr_source_sha256'], b['asr_source_sha256'])
                after, counts, limits, text = export(rows)
                self.assertEqual(after[:3], [400,400,1600])
                self.assertEqual([t for _,_,t in text], [t for _,_,t in old_text])
                self.assertEqual([x['ids'] for x in limits], [[0],[1],[2]])
                self.assertEqual((counts['very_fast'],counts['overlap']), (0,0))
                self.assertEqual(export(rows), export(copy.deepcopy(rows)))

    def test_no_call_without_continuous_speech_or_primary_supported_language(self):
        for change in (dict(generalist=True),dict(alternative_only=True),dict(language='no'),
                       dict(missing_pack=True),dict(owner_start=12.1),dict(owner_end=12.7)):
            with patch.dict(self.region, change):
                self.assertEqual(self.measure(), self.rows)
        for spans in ([], [dict(start=11.,end=12.15),dict(start=12.15,end=14.)]):
            with patch.dict(self.job['language_routing'], strict_speech=spans):
                self.assertEqual(self.measure(), self.rows)
        with patch.dict(self.reading, alignment='qwen3-forced-aligner'):
            self.assertEqual(self.measure(), self.rows)
        with patch('model_pause.require', side_effect=ModelPaused()):
            self.assertEqual(self.measure(), self.rows)
        self.models.qwen.assert_not_called()

    def test_real_pause_and_ordinary_rows_unchanged(self):
        for times in ([(1.7,1.84),(2.,2.02),(2.2,2.46)] + NATIVE[3:], MEASURED):
            self.reading['items'] = items(times)
            self.rows = timed_rows(self.reading, self.region)
            self.assertIs(self.measure(), self.rows)
        self.models.qwen.assert_not_called()

    def test_protect_last_display_before_a_new_voice_without_subtitles(self):
        self.job['language_routing']['strict_speech'] = [SPANS[0],dict(start=13.3,end=13.8),SPANS[1]]
        self.assertEqual(self.measure(), self.rows)
        self.assertEqual(self.plan['alignments'][0]['status'], 'kept_native')

    def test_detection_uses_milliseconds_independent_of_reader_grid(self):
        from reader_timing import _short_groups
        for length, gap, expected in [(137,77,True),(200,80,True),(201,80,False),(200,81,False)]:
            pair = [dict(start=1.,end=1.+length/1000), dict(start=1.+(length+gap)/1000,end=2.)]
            self.assertEqual(list(_short_groups(pair)), [(0,1)] if expected else [])

    def test_reject_bad_evidence_and_no_partial_repair(self):
        for index,change in [(0,dict(text='Wrong')), (0,dict(start=1.5)), (1,dict(end=2.2)),
                             (1,dict(end=2.55)), (2,dict(start=2.51)), (3,dict(end=3.21)),
                             (2,dict(end=2.5)), (1,dict(start=float('nan')))]:
            with self.subTest(change=change):
                self.fresh_job()
                response = items(MEASURED)
                response[index].update(change)
                self.models.qwen.return_value = dict(items=response)
                self.assertEqual(self.measure(), self.rows)
                self.assertEqual(self.plan['alignments'][0]['applied'], [])

    def test_reject_large_shift_even_inside_speech(self):
        self.job['language_routing']['strict_speech'] = [dict(start=10.,end=14.)]
        self.models.qwen.return_value['items'][0]['start'] = 1.49
        self.assertEqual(self.measure(), self.rows)

    def test_optional_budget_and_invalid_measurement(self):
        self.models.qwen.return_value = dict(items=[])
        for _ in range(3):
            self.assertEqual(self.measure(), self.rows)
        self.assertEqual(self.models.qwen.call_count, 2)
        self.assertEqual(len(self.plan['alignments']), 2)

    def test_service_errors_and_release_failures_propagate(self):
        from cloud_runtime import CloudRequestError
        for error in [CloudRequestError('server'), RuntimeError('out of memory'), OSError('connection')]:
            self.fresh_job()
            self.models.qwen.side_effect = error
            with self.assertRaises(type(error)):
                self.measure()
        self.fresh_job()
        self.models.release_qwen.side_effect = RuntimeError('release')
        with self.assertRaisesRegex(RuntimeError,'release'):
            self.measure()

    def test_adjacent_display_room_is_protected(self):
        for previous in (True, False):
            self.plan.clear()
            measured = timed_rows(dict(self.reading, items=items(MEASURED)), self.region)
            native = list(self.rows)
            if previous:
                neighbor = dict(self.rows[-1], start=10.4, end=11.5)
                native.insert(0, neighbor)
                measured.insert(0, neighbor)
            else:
                native[-1] = dict(native[-1], start=13.12, end=14.)
                measured[-1] = native[-1]
            with patch('reader_timing.timed_rows', return_value=measured):
                self.rows = native
                self.assertEqual(self.measure(), native)
                self.assertEqual(self.plan['alignments'][0]['status'], 'kept_native')
                self.rows = timed_rows(self.reading, self.region)

    def test_no_service_or_mismatched_execution_mode(self):
        with patch.object(worker,'QWEN_ASR_URL',''):
            self.assertEqual(self.measure(), self.rows)
        self.base.return_value = 'http://example.invalid'
        self.assertEqual(self.measure(), self.rows)
        self.models.qwen.assert_not_called()

    def test_cancellation_propagates(self):
        self.models.qwen.side_effect = worker.JobCancelled()
        with self.assertRaises(worker.JobCancelled):
            self.measure()
