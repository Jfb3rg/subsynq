import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch, ANY

sys.path[:0] = ['/app', '/ai']
import worker

LOGS = {'bootstrap.log': 'boot ok', 'ollama.log': 'line 1\nllama runner terminated: signal: aborted (core dumped)', 'qwen.log': None, 'gateway.log': 'GET /health'}


class Reply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def serve(logs=LOGS):
    return patch.object(worker.urllib.request, 'urlopen', side_effect=lambda request, timeout=0: Reply(json.dumps({'status': 'ok', 'logs': logs}).encode()))


class CloudLogTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        patcher = patch.object(worker, 'CONFIG', self.folder)
        patcher.start()
        self.addCleanup(patcher.stop)

    def saved(self, job=7081):
        return json.loads((self.folder / 'cloud-logs' / f'job-{job}.json').read_text(encoding='utf-8'))

    def test_the_servers_logs_are_saved_with_the_job(self):
        with serve():
            worker.record_cloud_logs({'id': 7081}, 'https://cloud:1/t')
        record = self.saved()
        self.assertEqual(record['job_id'], 7081)
        self.assertIn('signal: aborted', record['logs']['ollama.log'])
        self.assertIsNone(record['logs']['qwen.log'])
        self.assertFalse(record['failed'])

    def test_a_failed_job_prints_the_end_of_the_logs_that_say_why(self):
        with serve(), patch('builtins.print') as shown:
            worker.record_cloud_logs({'id': 7081}, 'https://cloud:1/t', failed=True)
        text = '\n'.join(str(call.args[0]) for call in shown.call_args_list)
        self.assertIn('ollama.log', text)
        self.assertIn('signal: aborted', text)
        self.assertTrue(self.saved()['failed'])

    def test_an_unreachable_server_is_no_error(self):
        with patch.object(worker.urllib.request, 'urlopen', side_effect=urllib.error.URLError('gone')):
            self.assertIsNone(worker.record_cloud_logs({'id': 82}, 'https://cloud:1/t', failed=True))
        self.assertFalse((self.folder / 'cloud-logs').exists())

    def test_manual_session_attempts_keep_separate_start_failure_logs(self):
        with serve():
            worker.record_cloud_logs({'id': -1}, 'https://cloud:1/t', failed=True)
            worker.record_cloud_logs({'id': -1}, 'https://cloud:1/t', failed=True)
        records = list((self.folder / 'cloud-logs').glob('start-*.json'))
        self.assertEqual(len(records), 2)
        self.assertTrue(all(json.loads(p.read_text())['failed'] for p in records))

    def test_an_unwritable_folder_is_no_error(self):
        with serve(), patch.object(worker, 'CONFIG', Path('/proc/nonexistent')):
            self.assertIsNone(worker.record_cloud_logs({'id': 83}, 'https://cloud:1/t'))

    def test_the_recorder_saves_the_logs_when_the_job_ends_well_and_when_it_fails(self):
        for outcome in ('ok', 'error'):
            with self.subTest(outcome=outcome), patch.object(worker, 'record_cloud_vram'), \
                    patch.object(worker, 'record_cloud_logs') as logs:
                try:
                    with worker.vram_recorder({'id': 84}, 'https://cloud:1/t'):
                        if outcome == 'error':
                            raise RuntimeError('Översättningsmotorn svarade HTTP 500')
                except RuntimeError:
                    pass
                logs.assert_called_once_with({'id': 84}, 'https://cloud:1/t', failed=outcome == 'error', deadline=ANY)

    def test_the_failure_of_the_job_is_not_hidden_by_the_recorder(self):
        with patch.object(worker, 'record_cloud_vram'), patch.object(worker, 'record_cloud_logs'):
            with self.assertRaisesRegex(RuntimeError, 'HTTP 500'):
                with worker.vram_recorder({'id': 85}, 'https://cloud:1/t'):
                    raise RuntimeError('Översättningsmotorn svarade HTTP 500')


if __name__ == '__main__':
    unittest.main()
