"""Keep PyAV consistent across independent runtime and deployment paths."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ai'))
import cloud_preflight


class PyAVBuildTests(unittest.TestCase):
    def test_prepared_images_check_both_interpreters(self):
        for bad_index in (0, 1, None):
            with self.subTest(index=bad_index), patch.object(cloud_preflight.subprocess, 'run') as run:
                run.side_effect = [Mock(stdout='outdated\n' if i == bad_index else '18.1.1\n') for i in range(2)]
                if bad_index is None:
                    cloud_preflight.check_audio_runtimes()
                    self.assertEqual([c.args[0][0] for c in run.call_args_list],
                                     [sys.executable, '/opt/qwen/bin/python'])
                    self.assertTrue(run.call_args_list[1].kwargs['env']['LD_LIBRARY_PATH'].startswith('/opt/qwen/lib:'))
                else:
                    with self.assertRaisesRegex(RuntimeError, 'PyAV'):
                        cloud_preflight.check_audio_runtimes()

    def test_dependency_locks_match(self):
        for path in ('constraints-worker.txt', 'constraints-qwen.txt', 'constraints-specialist.txt',
                     'requirements-tested.txt', 'requirements-pyav.txt'):
            lines = (Path(cloud_preflight.__file__).parent / path).read_text().splitlines()
            self.assertEqual([line.split()[0] for line in lines if line.startswith('av==')], ['av==18.1.1'], path)

    def test_independent_builds(self):
        if not (ROOT / 'Dockerfile.ai').exists():
            self.skipTest('source tree not mounted')
        for filename in ('Dockerfile.ai', 'Dockerfile.ai-cuda', 'ai/alternative_asr_probe.py'):
            source = (ROOT / filename).read_text()
            self.assertIn('av==18.1.1', source, filename)
            self.assertNotIn('av==18.1.0', source, filename)
