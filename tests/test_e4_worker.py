from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

import cloud_session
import cpu_recovery
import language_readers
import job_execution
import jobs
import model_pause
import worker


class Queue(unittest.TestCase):
    def setUp(self):
        self.database = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'jobs.db'
        jobs.initialize_jobs(self.database)
        self.db = self.enterContext(closing(sqlite3.connect(self.database)))
        self.db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)')
        self.enterContext(patch.multiple(worker, DATABASE=self.database, STANDARD_PIPELINE=True,
                                        _KEPT_CLOUD={'session': True, 'mode': 'cuda'}))

    def queue(self, preference):
        with self.db:
            job_execution.save_preference(self.db, preference)
        return jobs.enqueue_job(self.database, '/tv/' + preference, preference)

    def test_local_wait_does_not_block_ready_cloud_when_default_changed(self):
        cloud_session.save(self.database, {'state': 'ready'})
        cpu = self.queue('cpu')
        cloud = self.queue('cloud-vast')
        auto = self.queue('auto')
        gpu = self.queue('nvidia-cuda')
        for wanted in (cloud, auto):
            self.assertEqual(worker.claim_job(wait_local=True)['id'], wanted)
        self.assertIsNone(worker.claim_job(wait_local=True))
        for wanted in (cpu, gpu):
            self.assertEqual(worker.claim_job()['id'], wanted)

    def test_marked_retry_is_local_even_if_saved_as_cloud(self):
        cloud_session.save(self.database, {'state': 'ready'})
        job_id = self.queue('cloud-vast')
        with self.db:
            self.db.execute("INSERT INTO metadata VALUES (?, 'cpu.v1.2')", (cpu_recovery.PREFIX + str(job_id),))
        self.assertIsNone(worker.claim_job(wait_local=True))
        self.assertEqual(worker.claim_job()['execution_mode'], 'cpu')

    def test_starting_session_does_not_overwrite_local_wait_message(self):
        cloud_session.save(self.database, {'state': 'starting'})
        ids = [self.queue(p) for p in ('auto', 'cpu', 'cloud-vast', 'nvidia-cuda')]
        with self.db:
            self.db.execute("UPDATE subtitle_jobs SET status='restart_queued' WHERE id=?", (ids[1],))
            self.db.execute("UPDATE subtitle_jobs SET status='delete_queued' WHERE id=?", (ids[3],))
        self.assertEqual(worker.claim_job(wait_local=True)['id'], ids[3])
        self.assertIsNone(worker.claim_job(wait_local=True))
        notes = dict(self.db.execute('SELECT id,message FROM subtitle_jobs'))
        self.assertEqual(notes[ids[1]], worker.WAITING_FOR_MODELS_MESSAGE)
        for i in [0, 2]:
            self.assertIn('molnsession', notes[ids[i]])
        self.assertEqual(worker.claim_job()['id'], ids[1])


class Catalogue(unittest.TestCase):
    devices = ('cpu', 'nvidia-cuda', 'cloud-simulated')

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source, self.clip = self.root/'track.wav', self.root/'clip.wav'
        with wave.open(str(self.source), 'wb') as out:
            out.setparams((1, 2, 16000, 0, 'NONE', ''))
            out.writeframes(bytes(32000))
        self.catalogue = model_pause.catalogue(self.root)
        self.status = self.root/'models-status.json'
        self.status.write_text(json.dumps({'models': [dict(m, enabled=True, state='present') for m in self.catalogue]}))
        self.pauses = self.root/'model-pauses.json'
        self.active = {m['id']: False for m in self.catalogue}
        self.pauses.write_text(json.dumps(self.active))
        self.enterContext(patch.multiple(worker, CONFIG=self.root, STANDARD_PIPELINE=True,
                                        MODEL_JOB=SimpleNamespace(device='cpu'), QWEN_ASR_URL='http://synthetic'))
        self.enterContext(patch.object(worker, 'release_cloud_gpu_memory'))
        self.base = self.enterContext(patch.object(worker, 'cloud_base_url', return_value=None))

    def test_every_catalogue_entry_rechecks_pause_and_availability(self):
        for device in self.devices:
            worker.MODEL_JOB.device = device
            for m in self.catalogue:
                with self.subTest(device=device, role=m.get('role', m['kind']), model=m['id']):
                    worker.require_active_model(name=m['name'])
                    self.pauses.write_text(json.dumps(dict(self.active, **{m['id']: True})))
                    with self.assertRaises(model_pause.ModelPaused):
                        worker.require_active_model(model_id=m['id'])
                    self.pauses.write_text(json.dumps(self.active))
                    worker.require_active_model(model_id=m['id'])

    def test_all_planned_readers_reach_their_backend_on_each_device(self):
        for device in self.devices:
            worker.MODEL_JOB.device = device
            cloud = device.startswith('cloud-')
            self.base.return_value = 'https://synthetic' if cloud else None
            for reader in [*language_readers.READERS.values(), language_readers.SPANISH_MEXICAN, language_readers.GENERALIST]:
                with self.subTest(device=device, reader=reader['id'], lang=reader['language']):
                    models = Mock(remote=Mock() if cloud else None)
                    models.create_whisper.return_value.transcribe.return_value = ([], None)
                    models.qwen.return_value = dict(reader=reader['id'], device='cpu' if device=='cpu' else 'cuda')
                    kind = reader['kind']
                    region = dict(reader=reader, language=reader['language'], start=0., end=1., generalist=kind=='generalist')
                    with patch('chinese_reader.read') as chinese, patch('generalist_reader.read') as generalist:
                        worker.read_language_region({}, None, models, device, region, self.clip, pcm_source=self.source)
                    if kind == 'whisper':
                        args, kwargs = models.create_whisper.call_args
                        self.assertEqual(args[0], reader['name'] if cloud else reader.get('local_path', reader['name']))
                        self.assertEqual(kwargs.get('device'), None if cloud else 'cpu' if device=='cpu' else 'cuda')
                        models.create_whisper.return_value.transcribe.assert_called_once()
                    elif kind == 'generalist':
                        generalist.assert_called_once()
                    elif kind == 'sensevoice':
                        chinese.assert_called_once()
                    else:
                        expected = {'qwen':worker.qwen_transcribe, 'parakeet':worker.qwen_request_json,
                                    'ctc':worker.ctc_read_mexican}
                        self.assertIs(models.qwen.call_args.args[0], expected[kind])
                    self.assertEqual(self.clip.read_bytes(), self.source.read_bytes())

    def test_invalid_pcm_and_missing_session_stop_before_dispatch(self):
        for device in self.devices:
            worker.MODEL_JOB.device = device
            self.base.return_value = 'https://synthetic' if device.startswith('cloud-') else None
            for reader in language_readers.READERS.values():
                with self.subTest(device=device, reader=reader['id']):
                    models = Mock()
                    region = dict(reader=reader, language=reader['language'], start=0., end=2.)
                    with self.assertRaisesRegex(ValueError, 'ljudgräns'):
                        worker.read_language_region({}, None, models, device, region, self.clip, pcm_source=self.source)
                    self.assertEqual(models.mock_calls, [])
        self.base.return_value = None
        with self.assertRaisesRegex(RuntimeError, 'anslutning'):
            worker.read_language_region({}, None, models, device, region, self.clip, pcm_source=self.source)
        self.assertEqual(models.mock_calls, [])

    def test_corrupt_status_and_pause_stop_before_whisper_and_reuse(self):
        models = worker.SequentialASRModels(None)
        with patch.object(worker, 'WhisperModel') as load:
            models.create_whisper('large-v3', device='cpu', reuse=True)
            model_pause.set_paused(self.root, 'whisper-large-v3', True)
            with self.assertRaises(model_pause.ModelPaused):
                models.create_whisper('large-v3', device='cpu', reuse=True)
            self.status.write_text('{')
            with self.assertRaises(model_pause.ModelStatusUnknown):
                worker.reread_whisper('large-v2')
            load.assert_called_once()

    def test_rereads_never_fall_back_to_cpu(self):
        with patch.object(worker, 'WhisperModel') as cpu, patch.object(worker.native_whisper, 'load_model') as gpu:
            worker.MODEL_JOB.device = 'nvidia-cuda'
            worker.reread_whisper('large-v3')
            gpu.assert_called_once_with('large-v3', 'cuda')
            worker.MODEL_JOB.device = 'cloud-simulated'
            with self.assertRaisesRegex(RuntimeError, 'anslutning'):
                worker.reread_whisper('large-v3')
            cpu.assert_not_called()
