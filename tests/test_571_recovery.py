import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import language_inventory
import language_evidence
from model_checks import RequiredCheckFailed
import worker


class Recovery(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.pauses = self.root / 'model-pauses.json'
        self.pauses.write_text(json.dumps({'whisper-large-v2': False}))
        cat = json.loads((Path(__file__).resolve().parents[1] / 'app/models.json').read_text())
        (self.root / 'models.json').write_text(json.dumps(cat))
        self.raw = dict(models=[dict(m, state='present', enabled=True) for m in cat['models']])
        self.status = self.root / 'models-status.json'
        self.status.write_text(json.dumps(self.raw))
        self.device = 'cpu'
        self.models = Mock()
        self.models.qwen.side_effect = lambda request, *args: request(*args)
        self.job = {'id': -1}
        self.job_device = SimpleNamespace(device='cpu')
        self.enterContext(patch.multiple(worker, CONFIG=self.root, MODEL_JOB=self.job_device,
                         LANGUAGE_UNIT_CACHE_DIR=self.root / 'cache', STANDARD_PIPELINE=True,
                         SECOND_READER_ENABLED=True, WORD_EVIDENCE_ENABLED=True, UNREAD_SPEECH_ENABLED=True,
                         GENERALIST_FALLBACK_ENABLED=True, require_standard_device=Mock(), select_audio_track=Mock(),
                         update_job=Mock(), check_cancelled=Mock(), save_asr_trace=Mock(),
                         release_cloud_gpu_memory=Mock(), trim_cpu_allocator=Mock(),
                         routing_speech_spans=Mock(return_value=[]), scan_full_language_map=self.inventory,
                         qwen_language_batch=Mock(side_effect=lambda paths, d: [dict(language=None) for _ in paths]),
                         whisper_language_batch=Mock(side_effect=lambda models, d, paths, **kw: [
                             dict(language=self.lang, probability=.44) for _ in paths]),
                         lid_language_batch=Mock(side_effect=lambda paths, d: [
                             dict(language='de', probability=.12, second='fr', second_probability=.04) for _ in paths]),
                         qwen_unload=Mock(), qwen_identify=Mock(return_value=dict(text='')), save_doubtful_report=Mock()))
        for name, result in [('language_unit_cache.primary_revision','fixture'),
                             ('language_unit_cache.reader_revisions', {'fixture':'v2'}),
                             ('word_check.local_gpu_block', None),
                             ('word_check.qwen_on_gpu',True),
                             ('reader_language_evidence.split_by_pauses', [])]:
            self.enterContext(patch(name, return_value=result))
        self.v2 = Mock()
        self.v2.transcribe.return_value = ([], SimpleNamespace(language='en', language_probability=.31))
        self.load = self.enterContext(patch('specialist_reread.load_witness', return_value=self.v2))
        self.unload = self.enterContext(patch('specialist_reread.unload_witness'))
        self.lang = 'en'

    def inventory(self, job, media, models, device, total, folder, **kwargs):
        path = Path(folder) / 'whole-selected-track.wav'
        with wave.open(str(path), 'wb') as audio:
            audio.setparams((1, 2, 16000, 0, 'NONE', ''))
            audio.writeframes(bytes(32000 * total))
        return dict(method=language_inventory.METHOD, status='complete', transcribe_calls=1, generator_exhausted=True,
                    input_scope='entire_selected_audio_track', duration_seconds=total,
                    audio_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    language_observations=[dict(start=3.25, end=23., language=self.lang, language_probability=.54)])

    def run_job(self):
        self.job_device.device = self.device
        self.job = {'id': -1}
        worker.transcribe_language_regions(self.job, self.root/'synthetic', None, self.models, self.device, 25)

    def report(self):
        return self.job['language_routing']['recovery']['word_evidence']

    def test_one_failed_load_then_skip_and_retry_only_missing_answers(self):
        self.load.side_effect = RuntimeError('/private/no-model')
        with self.assertRaises(RequiredCheckFailed) as stop:
            self.run_job()
        self.assertNotIn('/private',str(stop.exception))
        self.assertEqual(self.load.call_count,1)
        self.assertEqual(self.job['language_reader_plan']['error_type'],'RequiredCheckFailed')
        report = self.report()
        self.assertEqual([report[k] for k in ('requested','completed','failed','skipped_checks','affected_clips')],[4,2,1,1,2])
        self.assertTrue(all(u['status']=='unresolved' for u in self.job['language_routing']['recovery']['units']))
        self.load.side_effect = None
        # The synthetic input has no primary rows. Completed checks now reach
        # the ordinary "no timed rows" outcome rather than a model error.
        with self.assertRaisesRegex(worker.SourceQualityError, 'ingen tidsatt'):
            self.run_job()
        self.assertEqual(self.v2.transcribe.call_count,2)
        self.assertEqual(worker.qwen_identify.call_count,2)
        self.assertEqual(self.report()['cached'],2)
        self.unload.assert_called_once()
        with self.assertRaisesRegex(worker.SourceQualityError, 'ingen tidsatt'):
            self.run_job()
        self.assertEqual(self.report()['cached'],4)
        self.assertEqual(self.load.call_count,2)
        self.pauses.write_text(json.dumps({'whisper-large-v2':True}))
        with self.assertRaisesRegex(RequiredCheckFailed, 'pausad'):
            self.run_job()
        self.assertEqual(self.load.call_count,2)
        self.pauses.write_text(json.dumps({'whisper-large-v2':False}))
        with self.assertRaisesRegex(worker.SourceQualityError, 'ingen tidsatt'):
            self.run_job()
        self.assertEqual(self.report()['cached'],4)

    def test_recheck_before_reuse_on_all_devices(self):
        for self.device, self.lang in [('cpu','en'), ('nvidia-cuda','fr'), ('cloud-vast','es')]:
            with self.subTest(device=self.device):
                self.pauses.write_text(json.dumps({'whisper-large-v2':False}))
                def pause(*args, **kwargs):
                    self.pauses.write_text(json.dumps({'whisper-large-v2':True}))
                    return [], SimpleNamespace(language=self.lang, language_probability=.31)
                self.v2.transcribe.reset_mock()
                self.v2.transcribe.side_effect = pause
                with self.assertRaisesRegex(RequiredCheckFailed,'pausad'):
                    self.run_job()
                self.assertEqual(self.v2.transcribe.call_count,1)
                self.assertEqual(self.report()['affected_clips'],1)
                self.assertTrue(all(x['device']==self.device for x in self.report()['checks']))
        self.assertEqual(self.unload.call_count,3)

    def test_interruption_unloads_and_propagates(self):
        self.v2.transcribe.side_effect = worker.JobCancelled('cancelled')
        with self.assertRaises(worker.JobCancelled):
            self.run_job()
        self.unload.assert_called_once()

    def test_missing_answer_and_positive_speech_cannot_become_silence(self):
        u = dict(start=2., end=3., status='unresolved', strict_vad_speech=False,
                 vad_speech=False, whisper=dict(language='fr',probability=.45))
        for answer in ({'qwen':''}, {'qwen':'','v2':None},
                       {'qwen':'','v2':'bonjour','v2_no_speech_prob':.01,'v2_language':'fr'}):
            self.assertEqual(language_evidence.decide_evidence(u, {}, answer)['status'],'unresolved')
        u['vad_speech'] = True
        self.assertEqual(language_evidence.decide_evidence(u, {}, {'qwen':''})['status'],'unresolved')

    def test_clip_failure_does_not_block_the_next_clip(self):
        self.v2.transcribe.side_effect = [OSError('/private/audio'), self.v2.transcribe.return_value]
        with self.assertRaises(RequiredCheckFailed) as stop:
            self.run_job()
        self.assertNotIn('/private', str(stop.exception))
        self.assertEqual(stop.exception.reason, 'request_failed')
        self.assertEqual(self.v2.transcribe.call_count, 2)
        self.assertEqual(self.report()['affected_clips'], 1)
        self.assertEqual(self.report()['completed'], 3)
        self.unload.assert_called_once()

    def test_worker_stops_restart_without_quality_retry_or_emergency_download(self):
        import os
        import sqlite3
        from contextlib import closing

        database = self.root / 'queue.sqlite'
        job = dict(id=-1, status='restart_queued', execution_mode='cpu', media_path=str(self.root/'file.mkv'))
        subtitle = self.root / 'file.sv.srt'
        subtitle.write_bytes(b'previous')
        with closing(sqlite3.connect(database)) as db:
            db.execute('create table subtitle_jobs (id integer primary key, status text, message text)')
            db.execute("insert into subtitle_jobs values (-1, 'restart_queued', '')")
            db.commit()

        def save_status(key, status, percent, message, **kwargs):
            with closing(sqlite3.connect(database)) as db:
                db.execute('update subtitle_jobs set status=?,message=? where id=?', (status, message, key))
                db.commit()

        self.load.side_effect = RuntimeError('/private/no-model')
        self.enterContext(patch.dict(os.environ, SUBSYNQ_MODEL_AUTODOWNLOAD='0'))
        for target in ('threading.Thread', 'signal.signal', 'cpu_recovery.clear_finished', 'opensubtitles.fetch'):
            self.enterContext(patch.object(getattr(worker, target.split('.')[0]), target.split('.')[1]))
        self.enterContext(patch.object(worker.opensubtitles, 'load_settings', return_value=dict(enabled=True, automatic=True)))
        mocks = {name: Mock() for name in (
            'wait_for_database', 'gpu_health', 'set_hardware', 'recover_interrupted_jobs',
            'cleanup_orphaned_cloud_instances', 'retry_pending_cloud_destroys', 'reset_cloud_session_after_restart',
            'run_cloud_session', 'expire_kept_cloud_server', 'preflight_job', 'prepare_asr_job',
            'start_measurement', 'finish_model_job', 'hardware_preference', 'rent_cloud_chain', 'WhisperModel')}
        with patch.multiple(worker, **mocks, DATABASE=database, claim_job=Mock(side_effect=[job, KeyboardInterrupt()]),
                            defer_primary_model=Mock(return_value=True), select_job_hardware=Mock(return_value=(None, False)),
                            work=Mock(side_effect=lambda *args: self.run_job())):
            worker.update_job.side_effect = save_status
            with self.assertRaises(KeyboardInterrupt):
                worker.main()
            worker.work.assert_called_once()
            worker.finish_model_job.assert_called_once_with(-1)
            worker.rent_cloud_chain.assert_not_called()
            worker.opensubtitles.fetch.assert_not_called()
        with closing(sqlite3.connect(database)) as db:
            status, message = db.execute('select status,message from subtitle_jobs').fetchone()
        self.assertEqual(status, 'failed')
        self.assertIn('Whisper large-v2', message)
        self.assertNotIn('/private', message)
        self.assertEqual(subtitle.read_bytes(), b'previous')

    def test_failed_competing_reader_cannot_break_a_tie(self):
        unit = dict(start=0., end=4., status='unresolved', strict_vad_speech=True, vad_speech=True)
        words = dict(specialist='Taxi', qwen='Taxi', v2='Taxi')
        result = language_evidence.decide_evidence(unit, {'fr': words, 'de': dict(specialist='Taxi', error='request_failed')})
        self.assertEqual(result['status'], 'unresolved')
        self.assertEqual(result['word_evidence']['incomplete_languages'], ['de'])

    def test_gpu_verification_failure_keeps_the_reason(self):
        self.device = 'nvidia-cuda'
        with patch('word_check.local_gpu_block', return_value='gpu_reader_unverified'):
            with self.assertRaises(RequiredCheckFailed) as stop:
                self.run_job()
        self.assertEqual(stop.exception.reason, 'gpu_reader_unverified')
        self.assertEqual(self.report()['skipped_checks'], 2)
        self.load.assert_not_called()

    def test_bounded_report_event_only_once_for_a_shared_failure(self):
        import cpu_performance
        import job_performance
        from model_checks import Checks
        info = {}
        checks = Checks(info, 'cpu')
        with patch.object(cpu_performance, '_active') as meter:
            for start in range(3):
                checks.record(dict(start=start, end=start+1), 'whisper-large-v2', 'skipped_checks', 'paused')
            meter.event.assert_called_once_with('evidence_paused', 'whisper_large_v2')
        self.assertIn('pausad', job_performance._label('perf_event_', 'evidence_paused', 'sv'))
        self.assertIn('paused', job_performance._label('perf_event_', 'evidence_paused', 'en'))
