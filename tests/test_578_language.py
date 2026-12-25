from pathlib import Path
import tempfile
import wave
from unittest import TestCase
from unittest.mock import Mock, patch
from hashlib import sha256

from region_routing import pcm_clip
import residual_speech as r


class Local(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.audio = self.folder / 'track.wav'
        with wave.open(str(self.audio), 'wb') as out:
            out.setparams((1, 2, 16000, 0, 'NONE', ''))
            out.writeframes(bytes(10 * 32000))
        self.w = Mock(SourceQualityError=RuntimeError, QWEN_TO_WHISPER={'English': 'en'})
        self.w.review_paused.return_value = False
        self.w.cloud_base_url.return_value = None
        self.w.whisper_language_batch.return_value = [dict(language='en', probability=0.98)]
        self.models = Mock()
        self.models.qwen.return_value = [dict(language='en')]
        self.job = dict(id=32)
        self.routing = dict(
            strict_speech=[dict(start=1.0, end=4.0)],
            units=[dict(status='candidate', language='fr', start=4.0, end=6.0)],
        )
        self.rows = []
        self.raw = dict(
            text='Come here.',
            items=[dict(text='Come', start=0.5, end=1.0), dict(text='here.', start=1.1, end=1.5)],
        )

        def read(job, media, models, device, region, clip, **kw):
            self.assertEqual((region['start'], region['end'], region['language']), (0.7, 4.0, 'en'))
            pcm_clip(self.audio, clip, region['start'], region['end'])
            return self.raw

        self.w.read_language_region.side_effect = read

        def second(worker, job, row, device, folder, state):
            digest = sha256(r.reread.clip_path(job, row, folder).read_bytes()).hexdigest()
            return dict(
                self.raw,
                language='en',
                name='whisper-large-v2',
                clip_sha256=digest,
                validation=dict(status='valid', audio_sha256=digest),
            )

        for p in (
            patch.object(r.reread, '_blocked', return_value=None),
            patch.object(r.reread, 'second_reading', side_effect=second),
            patch.object(r.reread, 'qwen_reading', return_value=None),
            patch.object(r.performance, 'memory', return_value=dict(current=0, limit=2**32, available=2**31, anon=0, file=0, inactive_file=0)),
        ):
            p.start()
            self.addCleanup(p.stop)

    def perform(self):
        return r.recover(
            self.w, self.job, None, self.models, 'cpu', self.audio, self.routing, self.rows, {}, self.folder, 10
        )

    def test_local_agreement_and_exact_clip(self):
        result = self.perform()
        self.assertEqual(result['statuses'], dict(inserted=1))
        self.assertEqual(self.rows[0]['source_language'], 'en')
        self.assertEqual(self.job['_edge_windows_used'], 1)
        self.assertEqual(result['details'][0]['window'], [0.7, 4.0])

    def test_neighbour_is_not_language_evidence(self):
        self.models.qwen.return_value = [dict(language='fr')]
        self.assertEqual(self.perform()['statuses'], dict(unknown_language=1))
        self.w.read_language_region.assert_not_called()
        self.assertEqual(self.rows, [])

    def test_budget_and_cancel_stop_before_models(self):
        self.job['_edge_windows_used'] = 2
        self.assertEqual(self.perform()['statuses'], dict(budget_exhausted=1))
        self.job['_edge_windows_used'] = 0
        self.w.check_cancelled.side_effect = InterruptedError()
        with self.assertRaises(InterruptedError):
            self.perform()
        self.w.whisper_language_batch.assert_not_called()
        self.models.qwen.assert_not_called()

    def test_inventory_and_both_export_targets(self):
        import speech_inventory as inventory
        import language_regions
        import worker
        from test_578_report import render

        units = [dict(start=0.0, end=4.0, language='en', status='candidate')]
        spans = [dict(start=0.5, end=1.5), dict(start=2.0, end=4.0)]
        self.job.update(language_routing=dict(method=inventory.DIRECT_METHOD, units=units))
        calls = []

        def recover(*args, **kwargs):
            self.job['language_routing'] = dict(strict_speech=spans, speech=spans, units=[])
            return [], self.audio

        def decode(job, media, models, device, region, clip, **kwargs):
            pcm_clip(self.audio, clip, region['start'], region['end'])
            calls.append((region['owner_start'], region['owner_end']))
            if len(calls) == 1:
                return dict(text='Later.', items=[dict(text='Later.', start=2.0, end=4.0)])
            return self.raw

        with (
            patch.object(inventory, 'route', return_value=(language_regions.regions(units, 10), self.audio)),
            patch.object(inventory, 'recover_routing', side_effect=recover),
            patch.object(worker, 'STANDARD_PIPELINE', True),
            patch.object(worker, 'UNREAD_SPEECH_ENABLED', True),
            patch.object(worker, 'REREAD_ENABLED', True),
            patch.object(worker, 'SECOND_READER_ENABLED', True),
            patch.object(worker, 'QWEN_ASR_ENABLED', False),
            patch.object(worker, 'review_paused', return_value=False),
            patch.object(worker, 'cloud_base_url', return_value=None),
            patch.object(worker, 'require_active_model'),
            patch.object(worker, 'check_language_pack'),
            patch.object(worker, 'read_language_region', side_effect=decode),
            patch.object(worker, 'save_asr_trace'),
            patch.object(worker, 'update_job'),
            patch.object(worker, 'check_cancelled'),
            patch.object(worker, 'release_cloud_gpu_memory'),
            patch('weak_speech.MODE', 'off'),
            patch('timing_comparison.compare'),
        ):
            rows = inventory.read_inventory(
                worker,
                self.job,
                Path('synthetic'),
                self.models,
                'cpu',
                dict(duration_seconds=10.0, audio_sha256='fixture'),
                self.folder,
            )
        self.assertEqual(calls, [(0.0, 6.0), (0.0, 1.85)])
        self.assertEqual([x['source'] for x in rows], ['Come here.', 'Later.'])
        report = self.job['language_reader_plan']['residual_speech']
        self.assertEqual(report['counters']['confirmed'], 1)
        for row, sv in zip(rows, ['Kom hit.', 'Senare.']):
            row.update(sv=sv, en=row['source'])
        for key in ('en', 'sv'):
            text, owners, *_ = render(rows, key)
            self.assertEqual(text.count(rows[0][key]), 1)
            r.record_export(self.job, key, rows, owners, True)
            self.assertEqual(report['targets'][key], dict(exported=1, missing=0, windows=[1]))
