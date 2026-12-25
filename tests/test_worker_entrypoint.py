from pathlib import Path
import subprocess
import sys
import unittest


class WorkerEntrypoint(unittest.TestCase):
    @unittest.skipUnless(Path('/ai/worker.py').is_file() and Path('/app/subtitle_publication.py').is_file(),
                         'requires the worker filesystem layout')
    def test_worker_bootstraps_shared_modules_without_pythonpath(self):
        subprocess.run([sys.executable, '-I', '-B', '-c',
                        "import sys; sys.path.insert(0, '/ai'); import worker; "
                        "assert worker.publication.__file__ == '/app/subtitle_publication.py'"],
                       check=True, timeout=40)
