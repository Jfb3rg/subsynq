import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import language_readers
import specialist_reread
import worker


class Events:
    def __init__(self):
        self.log, self.resident = [], set()

    def add(self, name):
        self.log.append((name, frozenset(self.resident)))


class MemoryOrderTests(unittest.TestCase):
    def rows(self, count=3):
        return [{'id': i + 1, 'start': 3. + i * 2, 'end': 4. + i * 2, 'source': f'Palabra {i}.', 'source_language': 'es', 'source_reader': 'whisper-spanish'} for i in range(count)]

    def run_reread(self, count=3, *, qwen_text='Otra palabra.'):
        events = Events()
        rows = self.rows(count)
        job = {'id': -741, 'media_path': '/media/x.mkv', 'language_reader_plan': {'status': 'complete', 'windows': [
            {'start': 0., 'end': 100., 'language': 'es', 'reader': dict(language_readers.READERS['es'])}]}}

        class Session:
            def __init__(self, remote=None):
                pass

            def close(self):
                events.resident.discard('specialist')

        def read(job_, media, session, device, region, clip, pcm_source=None):
            events.resident.add('specialist')
            events.add(f"specialist:{region['owner_start']}")
            return {'text': 'Palabra.', 'items': [{'text': 'Palabra.', 'start': 2.1, 'end': 2.8}]}

        class V2:
            def __init__(self):
                events.resident.add('v2')
                events.add('v2-load')

            def transcribe(self, clip, **options):
                events.add('v2-read')
                return iter([SimpleNamespace(text='Otra palabra.', avg_logprob=-.2, words=[SimpleNamespace(word='Otra', start=0., end=.3, probability=.9)])]), SimpleNamespace()

        class Release:
            def __call__(self, *a, **k):
                if 'v2' in events.resident and not self.holder['state']:
                    events.resident.discard('v2')
                    events.add('v2-released')

        def identify(clip, language=None, **kw):
            events.add('qwen')
            return {'text': qwen_text, 'language': 'Spanish'}

        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            Path(temp, 'x').touch()
            stack.enter_context(patch.object(worker, 'STANDARD_PIPELINE', True))
            stack.enter_context(patch.object(worker, 'REREAD_ENABLED', True))
            stack.enter_context(patch.object(worker, 'SECOND_READER_ENABLED', True, create=True))
            stack.enter_context(patch.object(worker, 'SOURCE_VOTE_ENABLED', True, create=True))
            stack.enter_context(patch.object(worker.MODEL_JOB, 'device', 'cpu', create=True))
            for name in ('release_language_model_before_asr', 'release_cloud_gpu_memory', 'check_cancelled', 'update_job', 'require_standard_device', 'qwen_unload'):
                stack.enter_context(patch.object(worker, name))
            stack.enter_context(patch.object(worker, 'trim_cpu_allocator', side_effect=lambda: events.resident.discard('v2')))
            stack.enter_context(patch.object(worker, 'audio_map', return_value='0:a:0'))
            stack.enter_context(patch.object(worker, 'SequentialASRModels', side_effect=lambda remote=None: Session()))
            stack.enter_context(patch.object(worker, 'read_language_region', side_effect=read))
            stack.enter_context(patch.object(worker, 'reread_whisper', side_effect=lambda name: V2()))
            stack.enter_context(patch.object(worker, 'qwen_health', return_value=True))
            stack.enter_context(patch.object(worker, 'qwen_identify', side_effect=identify))
            def extract(args, **kw):
                Path(args[-1]).write_bytes(b'clip')
                return SimpleNamespace(returncode=0)
            stack.enter_context(patch('specialist_reread.subprocess.run', side_effect=extract))
            stack.enter_context(patch('model_pause.require'))
            changed = specialist_reread.reread(worker, job, rows, [r['id'] for r in rows])
        return events, job, rows, changed

    def test_two_models_are_never_in_the_workers_memory_at_the_same_time(self):
        events, *_ = self.run_reread()
        for name, resident in events.log:
            self.assertLessEqual(len(resident), 1, f'{name} ran with {sorted(resident)} resident')

    def test_every_specialist_reading_comes_before_the_second_reader_is_loaded_and_it_is_loaded_once(self):
        events, *_ = self.run_reread(count=4)
        names = [name for name, _ in events.log]
        specialist = [i for i, n in enumerate(names) if n.startswith('specialist')]
        v2_load = [i for i, n in enumerate(names) if n == 'v2-load']
        self.assertEqual(len(specialist), 4)
        self.assertEqual(len(v2_load), 1)
        self.assertGreater(v2_load[0], max(specialist))
        self.assertEqual(names.count('v2-read'), 4)

    def test_the_second_reader_is_gone_before_qwen_is_asked_and_the_votes_come_last(self):
        events, job, rows, changed = self.run_reread()
        names = [name for name, _ in events.log]
        self.assertLess(max(i for i, n in enumerate(names) if n == 'v2-read'), min(i for i, n in enumerate(names) if n == 'qwen'))
        for name, resident in events.log:
            if name == 'qwen':
                self.assertNotIn('v2', resident)
        self.assertEqual(sorted(changed), [1, 2, 3] if changed else [])

    def test_the_records_still_hold_both_witnesses_and_the_decision_for_every_row(self):
        _, job, *_ = self.run_reread()
        self.assertEqual([r['id'] for r in job['reread_rows']], [1, 2, 3])
        for record in job['reread_rows']:
            self.assertIn('second_reader', record)
            self.assertIn('qwen_reader', record)
            self.assertIn('vote', record)

    def test_a_row_without_specialist_underlay_gets_no_witnesses_as_before(self):
        events = Events()
        job = {'id': -742, 'media_path': '/media/x.mkv', 'language_reader_plan': {'status': 'complete', 'windows': []}}
        rows = self.rows(1)
        with ExitStack() as stack:
            stack.enter_context(patch.object(worker, 'STANDARD_PIPELINE', True))
            stack.enter_context(patch.object(worker, 'REREAD_ENABLED', True))
            stack.enter_context(patch.object(worker.MODEL_JOB, 'device', 'cpu', create=True))
            for name in ('release_language_model_before_asr', 'release_cloud_gpu_memory', 'check_cancelled', 'update_job', 'require_standard_device', 'trim_cpu_allocator'):
                stack.enter_context(patch.object(worker, name))
            loader = stack.enter_context(patch.object(worker, 'reread_whisper'))
            specialist_reread.reread(worker, job, rows, [1])
            loader.assert_not_called()
        self.assertIn('error', job['reread_rows'][0])
        self.assertNotIn('second_reader', job['reread_rows'][0])


if __name__ == '__main__':
    unittest.main()
