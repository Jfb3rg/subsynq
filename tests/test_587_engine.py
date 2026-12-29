"""0.8.587: the optional collector beside the local engine. Synthetic cgroup files and a stand-in engine, no Docker."""
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import tempfile
import time
import unittest

import pressure_monitor as pm

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT/'tools/engine-pressure'
EVENTS = 'low 0\nhigh 3\nmax 4\noom 0\noom_kill 0\noom_group_kill 0\n'
PSI = 'some avg10=0.00 avg60=0.00 avg300=0.00 total=1234\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=99\n'


def until(check, seconds=6):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = check()
        if value:
            return value
        time.sleep(.02)
    raise AssertionError('timed out')


@unittest.skipUnless(shutil.which('perl'), 'perl')
class CollectorTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix='subsynq-587-')
        self.addCleanup(folder.cleanup)
        base = Path(folder.name)
        self.dir, self.group, self.cgroup = base/'out', base/'cg', base/'self'
        self.dir.mkdir()
        self.dir.chmod(0o750)
        self.group.mkdir()
        self.cgroup.write_text('0::/\n')
        self.put(self.group)
        self.file = self.dir/'pressure.json'
        self.engine = self.run_process(['sleep', '60'])

    def put(self, group, **changes):
        files = {'memory.current': '5000\n', 'memory.max': '17179869184\n', 'memory.events': EVENTS,
                 'memory.stat': 'anon 3000\nfile 0\nfile_mapped 7\n', 'memory.pressure': PSI}
        for name, text in {**files, **{k.replace('_', '.', 1): v for k, v in changes.items()}}.items():
            (group/name).write_text(text)

    def run_process(self, args, **kwargs):
        process = subprocess.Popen(args, stdin=subprocess.DEVNULL, **kwargs)

        def stop():
            if process.poll() is None:
                process.kill()
            process.wait()
            if process.stderr:
                process.stderr.close()
        self.addCleanup(stop)
        return process

    def collect(self, directory=None, engine=None):
        return self.run_process(['perl', TOOL/'collector.pl', str(directory or self.dir),
                                 str(engine or self.engine.pid), str(self.group), str(self.cgroup)],
                                stderr=subprocess.PIPE, text=True)

    def sample(self, after=0, generation=None):
        def check():
            try:
                data = pm.engine_file(str(self.file))
            except FileNotFoundError:
                return None
            return data if data['seq'] > after and data['generation'] != generation else None
        return until(check)

    def refused(self, code, **kwargs):
        process = self.collect(**kwargs)
        self.assertEqual(process.wait(5), 1)
        self.assertIn(code, process.stderr.read())

    def test_values_follow_the_worker_contract(self):
        before = time.monotonic_ns()//1_000_000
        self.collect()
        data = self.sample()
        after = time.monotonic_ns()//1_000_000
        self.assertTrue(before <= data['at_ms'] <= after)
        self.assertGreater(data['generation'], 0)
        self.assertEqual({k: data[k] for k in data if k not in ('at_ms', 'generation', 'seq')},
                         dict(version=1, current=5000, limit=17179869184, anon=3000, file=0,
                              high=3, max=4, oom=0, oom_kill=0, psi=1234))
        later = self.sample(data['seq'])
        self.assertEqual(later['generation'], data['generation'])
        self.assertGreater(later['at_ms'], data['at_ms'])
        self.assertEqual(stat.S_IMODE(self.file.stat().st_mode), 0o640)
        self.assertLessEqual(self.file.stat().st_size, 4096)

    def test_missing_and_unlimited_values_are_omitted(self):
        self.put(self.group, memory_max='max\n', memory_events='high x\nmax 4\n', memory_stat='anon -1\n')
        (self.group/'memory.pressure').unlink()
        self.collect()
        data = self.sample()
        self.assertEqual(data.keys(), {'version', 'generation', 'seq', 'at_ms', 'current', 'max'})

    def test_read_error_removes_the_snapshot_and_recovers(self):
        process = self.collect()
        first = self.sample()
        (self.group/'memory.current').rename(self.group/'gone')
        until(lambda: not self.file.exists())
        self.assertIsNone(process.poll())
        (self.group/'gone').rename(self.group/'memory.current')
        again = self.sample(first['seq'])
        self.assertEqual(again['generation'], first['generation'])

    def test_only_the_own_group_is_read(self):
        own = self.group/'system.slice/docker-x.scope'
        own.mkdir(parents=True)
        self.put(own, memory_current='77\n')
        self.cgroup.write_text('0::/system.slice/docker-x.scope\n')
        self.collect()
        self.assertEqual(self.sample()['current'], 77)
        for text in ('0::/../other\n', '5:memory:/docker/x\n'):
            self.cgroup.write_text(text)
            until(lambda: not self.file.exists())

    def test_readers_never_see_a_partial_file(self):
        self.collect()
        self.sample()
        end = time.monotonic() + 2.5
        while time.monotonic() < end:
            pm.engine_file(str(self.file))  # raises on a partial, empty or missing file

    def test_signal_and_engine_exit_remove_the_snapshot(self):
        process = self.collect()
        self.sample()
        process.send_signal(signal.SIGTERM)
        self.assertEqual(process.wait(5), 0)
        self.assertFalse(self.file.exists())
        self.assertIsNone(self.engine.poll())
        process = self.collect()
        self.sample()
        self.engine.kill()  # a zombie until reaped, and that also counts as ended
        self.assertEqual(process.wait(5), 0)
        self.assertFalse(self.file.exists())

    def test_killed_collector_leaves_an_aging_file_and_a_new_generation_follows(self):
        process = self.collect()
        old = self.sample()
        process.kill()
        process.wait()
        self.assertTrue(self.file.exists())
        future = old['generation'] + 10**9  # the wall clock was set back since
        (self.dir/'.lock').write_text(f'{future}\n')
        self.collect()
        self.assertEqual(self.sample(generation=old['generation'])['generation'], future+1)

    def test_second_writer_is_refused_and_the_first_continues(self):
        self.collect()
        first = self.sample()
        self.refused('second_writer')
        self.assertEqual(self.sample(first['seq'])['generation'], first['generation'])

    def test_unsafe_directories_are_refused(self):
        link = self.dir.parent/'link'
        link.symlink_to(self.dir)
        self.refused('no_directory', directory=link)
        self.refused('no_directory', directory=self.dir/'missing')
        self.dir.chmod(0o770)
        self.refused('unsafe_mode')
        if os.geteuid():
            self.refused('wrong_owner', directory='/usr')
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_planted_links_are_replaced_not_followed(self):
        victim = self.dir.parent/'victim'
        victim.write_text('keep')
        self.file.symlink_to(victim)
        (self.dir/'.pressure.tmp').symlink_to(victim)
        self.collect()
        until(lambda: self.file.exists() and not self.file.is_symlink())
        self.sample()
        self.assertEqual(victim.read_text(), 'keep')

    @unittest.skipIf(os.geteuid() == 0, 'root ignores modes')
    def test_write_failure_keeps_running_and_recovers(self):
        process = self.collect()
        first = self.sample()
        self.dir.chmod(0o550)
        time.sleep(2.2)
        stuck = pm.engine_file(str(self.file))
        time.sleep(1.2)
        self.assertEqual(pm.engine_file(str(self.file)), stuck)  # ages; the reader rejects it after three seconds
        self.assertIsNone(process.poll())
        self.dir.chmod(0o750)
        self.assertEqual(self.sample(stuck['seq'])['generation'], first['generation'])


class StartTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix='subsynq-587-')
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.dir.chmod(0o750)

    def start(self, *command, **env):
        process = subprocess.Popen(['/bin/sh', TOOL/'start.sh', *command], stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                   env={**os.environ, 'SUBSYNQ_PRESSURE_DIR': str(self.dir), **env})
        self.addCleanup(lambda: process.poll() is None and process.kill())
        return process

    def test_engine_keeps_pid_signal_and_exit_status(self):
        process = self.start('/bin/sh', '-c', 'trap "exit 7" TERM; echo $$; while :; do sleep .05; done')
        self.assertEqual(int(process.stdout.readline()), process.pid)
        process.send_signal(signal.SIGTERM)
        process.communicate(timeout=10)  # also proves that the collector ended and let go of stderr
        self.assertEqual(process.returncode, 7)

    def test_engine_starts_when_the_collector_cannot(self):
        for env in ({'SUBSYNQ_PRESSURE_DIR': str(self.dir/'missing')}, {'PATH': str(self.dir)}):
            with self.subTest(env=env):
                process = self.start('/bin/sh', '-c', 'exit 5', **env)
                process.communicate(timeout=10)
                self.assertEqual(process.returncode, 5)
        process = self.start()
        process.communicate(timeout=10)
        self.assertEqual(process.returncode, 64)


class ComposeTest(unittest.TestCase):
    def test_overlay_is_optional_and_narrow(self):
        import yaml
        base = yaml.safe_load((ROOT/'compose.yaml').read_text())
        extra = yaml.safe_load((ROOT/'compose.pressure.yaml').read_text())
        self.assertEqual(extra.keys(), {'services', 'volumes'})
        self.assertEqual(extra['services'].keys(), {'translate-engine', 'worker'})
        engine, worker = extra['services']['translate-engine'], extra['services']['worker']
        self.assertRegex(engine['image'], r'@sha256:[0-9a-f]{64}$')
        self.assertEqual(engine.keys(), {'image', 'entrypoint', 'command', 'environment', 'volumes'})
        self.assertEqual(worker.keys(), {'environment', 'volumes'})
        self.assertNotIn('SUBSYNQ_PRESSURE_FILE', base['services']['worker']['environment'])
        writable = [v for v in engine['volumes']+worker['volumes'] if not v.get('read_only')]
        self.assertEqual([(v['type'], v['source']) for v in writable], [('volume', 'engine-pressure')])
        self.assertIn(writable[0], engine['volumes'])
        self.assertNotIn('docker.sock', (ROOT/'compose.pressure.yaml').read_text())
        options = dict(x.partition('=')[::2] for x in extra['volumes']['engine-pressure']['driver_opts']['o'].split(','))
        self.assertNotIn('user', base['services']['translate-engine'])
        self.assertEqual(options['uid'], '0')
        self.assertEqual(options['gid'], base['services']['worker']['user'].split('}:')[1])
        path = Path(worker['environment']['SUBSYNQ_PRESSURE_FILE'])
        self.assertEqual(str(path.parent), engine['environment']['SUBSYNQ_PRESSURE_DIR'])
        self.assertEqual({v['target'] for v in writable+worker['volumes']}, {str(path.parent)})


if __name__ == '__main__':
    unittest.main()
