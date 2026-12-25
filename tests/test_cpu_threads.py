import io
import json
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
import worker

COMPOSE = Path(__file__).resolve().parents[1]/'compose.yaml'


def block(text, name):
    part = text[text.index(f'\n  {name}:\n'):]
    return re.split(r'\n  [a-z][a-z0-9-]*:\n', part[len(name) + 4:], maxsplit=1)[0]


class ThreadCountTests(unittest.TestCase):
    def sent(self, device, request, threads):
        with patch.object(worker.MODEL_JOB, 'device', device, create=True), patch.object(worker.MODEL_JOB, 'job_id', None, create=True), \
                patch.object(worker, 'CPU_THREADS', threads), patch.object(worker, 'STANDARD_PIPELINE', True), \
                patch.object(worker, 'TRANSLATE_URL', 'https://example/token/ollama/api/generate'), \
                patch.object(worker, 'cloud_base_url', return_value='https://example' if device.startswith('cloud-') else ''), patch.object(worker, 'require_active_model'), \
                patch.object(worker.urllib.request, 'urlopen', side_effect=lambda *a, **k: io.BytesIO(
                    b'{"done":true,"model":"gemma4:12b","done_reason":"stop","response":"{}"}')) as opening, patch('builtins.print'):
            worker.send_ollama(request)
        return json.loads(opening.call_args.args[0].data)['options']

    def test_a_cpu_job_uses_the_configured_thread_count_and_the_caller_keeps_its_request(self):
        request = {'model': 'gemma4:12b', 'options': {'num_ctx': 8192, 'num_thread': 6, 'seed': 1, 'temperature': 0}}
        options = self.sent('cpu', request, 8)
        self.assertEqual(options['num_thread'], 8)
        self.assertEqual(options['num_gpu'], 0)
        self.assertEqual(request['options']['num_thread'], 6)

    def test_without_the_setting_the_request_is_exactly_as_before(self):
        request = {'model': 'gemma4:12b', 'options': {'num_ctx': 8192, 'num_thread': 6}}
        self.assertEqual(self.sent('cpu', request, None)['num_thread'], 6)

    def test_a_request_without_a_thread_count_gets_none_added_for_it(self):
        self.assertNotIn('num_thread', self.sent('cpu', {'model': 'gemma4:12b', 'options': {'num_ctx': 4096}}, 8))

    def test_a_rented_gpu_is_not_touched_by_the_local_setting(self):
        request = {'model': 'gemma4:12b', 'options': {'num_ctx': 8192, 'num_thread': 6}}
        with patch('gpu_policy.require_cloud_gpu', side_effect=lambda url, req, name, *check: req):
            options = self.sent('cloud-gpu-1', request, 8)
        self.assertEqual(options['num_thread'], 6)

    def test_only_a_sensible_setting_is_used(self):
        for value, expected in (('8', 8), (' 12 ', 12), ('', None), ('abc', None), ('0', None), ('-3', None), ('1000', None), ('6.5', None), (None, None)):
            with self.subTest(value=value):
                self.assertEqual(worker.cpu_threads_from(value), expected)


class ComposeTests(unittest.TestCase):
    def setUp(self):
        if not COMPOSE.is_file():
            self.skipTest('compose.yaml is not mounted in this test environment')
        self.text = COMPOSE.read_text(encoding='utf-8')

    def test_the_engine_has_eight_cpus_of_time_for_its_eight_threads_and_is_not_pinned_to_cores(self):
        engine = block(self.text, 'translate-engine')
        self.assertNotRegex(engine, r'\n    cpuset:')
        self.assertRegex(engine, r'\n    cpus:\s*8\n')
        self.assertIn('mem_limit: 16g', engine)

    def test_the_worker_asks_for_as_many_threads_as_the_engine_has_cpus(self):
        worker_block = block(self.text, 'worker')
        self.assertRegex(worker_block, r'SUBSYNQ_CPU_THREADS:\s*"\d+"')
        threads = int(re.search(r'SUBSYNQ_CPU_THREADS:\s*"(\d+)"', worker_block).group(1))
        cpus = int(re.search(r'\n    cpus:\s*(\d+)\n', block(self.text, 'translate-engine')).group(1))
        self.assertEqual((threads, cpus), (8, 8))


if __name__ == '__main__':
    unittest.main()
