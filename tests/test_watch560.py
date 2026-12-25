import contextlib
import io
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/name) for name in ('ai','app','tools')]
import model_load_watch as watch

G = 1024**3
M = 1024**2
PAGE = os.sysconf('SC_PAGE_SIZE')
OWNERS = {'worker': (101, 'system.slice/docker-aaaa1111.scope', 8*G),
          'service': (201, 'system.slice/docker-bbbb2222.scope', 11*G),
          'engine': (301, 'system.slice/docker-cccc3333.scope', 16*G),
          'web': (401, 'system.slice/docker-dddd4444.scope', 3*G)}


class Host:

    def __init__(self, root):
        self.proc, self.cg = root/'proc', root/'cg'
        self.proc.mkdir()
        self.cg.mkdir()
        (self.cg/'cgroup.controllers').write_text('cpuset cpu io memory pids\n')
        self.t = 0.0
        self.actions = []
        self.signals = []
        self.vm = dict(pgmajfault=10, oom_kill=0, workingset_refault_anon=0, workingset_refault_file=5, other=1)
        self.available = 6*G
        self.write_host()
        for role, (pid, path, limit) in OWNERS.items():
            self.group(path, limit)
            self.process(pid, 1, path, rss_pages=1000)

    def write_host(self):
        (self.proc/'meminfo').write_text('MemTotal:       %d kB\nMemFree:  1 kB\nMemAvailable:   %d kB\n'
                                          % (32*G//1024, self.available//1024))
        (self.proc/'vmstat').write_text(''.join('%s %d\n' % kv for kv in self.vm.items()))

    def group(self, path, limit):
        folder = self.cg/path
        folder.mkdir(parents=True)
        (folder/'memory.max').write_text('max\n' if limit is None else '%d\n' % limit)
        (folder/'cpu.max').write_text('400000 100000\n')
        (folder/'cgroup.procs').write_text('')
        self.mem(path, current=2*G, anon=1*G, file=1*G, inactive_file=G//2)
        self.cpu(path)
        self.events(path)
        (folder/'memory.pressure').write_text('some avg10=0.00 avg60=0.00 avg300=0.00 total=100\n'
                                              'full avg10=0.00 avg60=0.00 avg300=0.00 total=50\n')

    def mem(self, path, **values):
        folder = self.cg/path
        stat = getattr(self, 'stat_'+path, None) or dict(anon=0, file=0, active_file=0, inactive_file=0,
                                                         shmem=0, pgfault=100, pgmajfault=3,
                                                         workingset_refault_anon=0, workingset_refault_file=7,
                                                         unrelated=9)
        current = values.pop('current', None)
        stat.update(values)
        setattr(self, 'stat_'+path, stat)
        if current is not None:
            (folder/'memory.current').write_text('%d\n' % current)
        (folder/'memory.stat').write_text(''.join('%s %d\n' % kv for kv in stat.items()))

    def cpu(self, path, **values):
        cpu = getattr(self, 'cpu_'+path, None) or dict(usage_usec=1000, user_usec=800, system_usec=200,
                                                       nr_periods=10, nr_throttled=0, throttled_usec=0)
        cpu.update(values)
        setattr(self, 'cpu_'+path, cpu)
        (self.cg/path/'cpu.stat').write_text(''.join('%s %d\n' % kv for kv in cpu.items()))

    def events(self, path, **values):
        ev = getattr(self, 'ev_'+path, None) or dict(low=0, high=0, max=0, oom=0, oom_kill=0, oom_group_kill=0)
        ev.update(values)
        setattr(self, 'ev_'+path, ev)
        (self.cg/path/'memory.events').write_text(''.join('%s %d\n' % kv for kv in ev.items()))

    def process(self, pid, ppid, path, rss_pages=10, start=500, name='python3'):
        folder = self.proc/str(pid)
        (folder/'fd').mkdir(parents=True, exist_ok=True)
        fields = ['S', str(ppid)] + ['0']*17 + [str(start), '0', '0']
        (folder/'stat').write_text('%d (%s) %s\n' % (pid, name, ' '.join(fields)))
        (folder/'statm').write_text('5000 %d 0 0 0 0 0\n' % rss_pages)
        (folder/'cgroup').write_text('0::/%s\n' % path)
        procs = self.cg/path/'cgroup.procs'
        procs.write_text(procs.read_text() + '%d\n' % pid)

    def kill(self, pid, path):
        for item in (self.proc/str(pid)).rglob('*'):
            if item.is_file():
                item.unlink()
        for item in sorted((self.proc/str(pid)).rglob('*'), reverse=True):
            item.rmdir()
        (self.proc/str(pid)).rmdir()
        procs = self.cg/path/'cgroup.procs'
        procs.write_text(''.join(l+'\n' for l in procs.read_text().split() if l != str(pid)))

    def at(self, when, action):
        self.actions.append((when, action))
        self.actions.sort(key=lambda item: item[0])

    def run_due(self):
        while self.actions and self.actions[0][0] <= self.t:
            self.actions.pop(0)[1]()

    def wait(self, seconds):
        if self.signals and self.signals[0][0] <= self.t + seconds:
            when, event = self.signals.pop(0)
            self.t = max(self.t, when)
            self.run_due()
            return event
        self.t += seconds
        self.run_due()
        return None

    def clock(self):
        return self.t

    def observe(self, marker, owners=None, timeout=3600, **kw):
        owners = owners or {role: pid for role, (pid, _, _) in OWNERS.items()}
        return watch.observe560(owners, marker, timeout, proc=self.proc, cgroup=self.cg,
                                clock=self.clock, wait=self.wait, **kw)


class Watch560(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.host = Host(self.root)
        self.marker = self.root/'done'
        self.host.signals.append((2.0, 'start'))
        self.host.at(20.0, self.marker.touch)

    def path(self, role):
        return OWNERS[role][1]

    def assertIncomplete(self, result, *codes):
        self.assertIs(result['complete'], False)
        self.assertNotIn('schema', result)
        for code in codes:
            self.assertIn(code, result['reasons'])
        self.assertTrue(set(result['reasons']) <= set(watch.REASONS))

    def test_full_coverage_adds_schema_and_deltas(self):
        h = self.host
        w = self.path('worker')
        child = 102
        h.at(5.0, lambda: h.process(child, 101, w, rss_pages=2000))
        h.at(5.0, lambda: h.mem(w, current=5*G, anon=4*G, file=G, inactive_file=G//2))
        h.at(9.0, lambda: (h.kill(child, w), h.mem(w, current=3*G, anon=2*G)))
        h.at(12.0, lambda: (h.cpu(w, usage_usec=9000, nr_throttled=4, throttled_usec=777),
                            h.mem(w, pgmajfault=13, workingset_refault_file=17),
                            h.events(w, max=2, high=1)))
        ready = []
        result = h.observe(self.marker, ready=lambda: ready.append(h.t), retain=('worker',))
        self.assertEqual(result['reasons'], [])
        self.assertIs(result['complete'], True)
        self.assertEqual(result['schema'], 560)
        self.assertEqual(ready, [0.0])
        self.assertEqual(result['observed_ms'], 45000)
        self.assertEqual(result['trial_ms'], 18000)
        self.assertGreaterEqual(result['samples'], 66)
        self.assertLessEqual(result['max_gap_ms'], 1000)
        worker = result['owners']['worker']
        self.assertEqual(worker['peak_children'], 1)
        self.assertEqual((worker['initial_children'], worker['final_children']), (0, 0))
        self.assertEqual(worker['peak_rss_sum_bytes'], 3000*PAGE)
        self.assertEqual(worker['final_rss_sum_bytes'], 1000*PAGE)
        cg = worker['cgroup']
        self.assertEqual(cg['peak_current_bytes'], 5*G)
        self.assertEqual(cg['peak_anon_bytes'], 4*G)
        self.assertEqual(cg['peak_charged_bytes'], 4*G + G//2)
        self.assertEqual(cg['min_margin_bytes'], 8*G - (4*G + G//2))
        self.assertEqual(cg['reserve_bytes'], 8*G//10)
        self.assertEqual(cg['limit_bytes'], 8*G)
        self.assertEqual(cg['cpu_quota_millicores'], 4000)
        self.assertEqual((cg['initial_procs'], cg['peak_procs'], cg['final_procs']), (1, 2, 1))
        self.assertTrue(cg['generation_stable'])
        d = cg['delta']
        self.assertEqual((d['cpu_usage_usec'], d['cpu_nr_throttled'], d['cpu_throttled_usec']), (8000, 4, 777))
        self.assertEqual((d['pgmajfault'], d['workingset_refault_file']), (10, 10))
        self.assertEqual((d['events_max'], d['events_high'], d['events_oom_kill']), (2, 1, 0))
        self.assertNotIn('unrelated', json.dumps(d))
        peak = result['concurrent_peak']
        self.assertEqual(peak['current_bytes'], 5*G + 3*2*G)
        self.assertEqual(peak['owners_current_bytes']['worker'], 5*G)
        self.assertEqual(peak['at_ms'], 5000)
        self.assertEqual(result['min_available_bytes'], 6*G)
        self.assertEqual(result['host']['delta']['oom_kill'], 0)

    def test_result_is_accepted_by_the_unchanged_gate(self):
        import cpu_performance as p
        import model_load_check as gate
        result = self.host.observe(self.marker)
        self.assertIs(result['complete'], True)
        meter = p.Meter(self.root/'report.json', 'test', {'id': 11}, 1, '0.8.559', 'cpu')
        pairs = []
        for i in range(3):
            folder = self._sub('pair%d' % i)
            pairs.append(folder)
            (folder/'order.txt').write_text('BA' if i % 2 else 'AB')
            for group in ('A', 'B'):
                root = folder/group
                root.mkdir()
                meta = dict.fromkeys(gate.MATCH, 'fixed')
                meta.update(device='cpu', cache='warm', track=0, automatic_quality=True, memory_ok=True,
                            restarted=False, active_after=False, observed_ms=result['observed_ms'])
                (root/'trial.json').write_text(json.dumps(meta))
                (root/'watch.json').write_text(json.dumps(result))
                (root/'quality.json').write_text(json.dumps(dict.fromkeys(gate.QUALITY, ['x'])))
                (root/'output.srt').write_bytes(b'1\n00:00:00,000 --> 00:00:01,000\nTest\n')
                k = 10 if group == 'A' else 8
                a = dict(meter.a, elapsed_ms=100*k, outcome='completed', cleanup='confirmed',
                         metrics=dict(raw_ms=40*k, srt_ms=90*k))
                data = dict(meter.data, attempts=[a], version='0.8.558' if group == 'A' else '0.8.559')
                (root/'report.json').write_text(json.dumps(data))
        self.assertTrue(gate.check('combined', pairs)['passed'])
        self.marker.unlink()
        bad = Host(self._sub('bad'))
        bad.at(20.0, self._touch)  # No start signal: incomplete, and the gate must refuse it.
        (root/'watch.json').write_text(json.dumps(bad.observe(self.marker)))
        with self.assertRaises(ValueError):
            gate.check('combined', pairs)

    def test_result_passes_the_existing_559_gate_rules(self):
        result = self.host.observe(self.marker)
        # Same checks as tools/model_load_check.load for watch.json.
        nonneg = lambda x: type(x) is int and x >= 0
        self.assertTrue(result['complete'] is True and nonneg(result['samples']) and result['samples'] >= 46)
        self.assertTrue(nonneg(result['min_available_bytes']) and result['min_available_bytes'])
        for role, status in result['owners'].items():
            self.assertIn(role, ('web','engine','service','worker'))
            self.assertFalse(status.get('missing'))
            self.assertLessEqual(status['final_children'], status['initial_children'])
            self.assertTrue(nonneg(status['final_rss_sum_bytes']) and status['final_rss_sum_bytes'])
        self.assertLess(len(json.dumps(result)), 65536)

    def test_switch_signal_takes_an_immediate_sample(self):
        h = self.host
        e = self.path('engine')
        h.signals.append((7.4, 'switch'))
        h.at(7.4, lambda: h.mem(e, current=14*G, anon=7*G, file=7*G, inactive_file=6*G))
        h.at(7.5, lambda: h.mem(e, current=2*G, anon=G, file=G, inactive_file=G//2))
        result = h.observe(self.marker)
        self.assertIs(result['complete'], True)
        self.assertEqual(result['switch_samples'], 1)
        self.assertEqual(result['owners']['engine']['cgroup']['peak_current_bytes'], 14*G)
        self.assertEqual(result['concurrent_peak']['at_ms'], 7400)

    def test_no_private_data_in_output(self):
        for result in (self.host.observe(self.marker),
                       self.host.observe(self.marker, owners={'worker': 101, 'web': 101})):
            strings = []
            def walk(x):
                if isinstance(x, dict):
                    strings.extend(x)
                    for v in x.values():
                        walk(v)
                elif isinstance(x, list):
                    for v in x:
                        walk(v)
                elif isinstance(x, str):
                    strings.append(x)
                else:
                    self.assertTrue(x is None or type(x) in (int, bool), x)
            walk(result)
            # Only fixed keys, role names and reason codes: no path, PID, name or container id.
            for text in strings:
                self.assertRegex(text, r'^[a-z0-9_]+$')
                for secret in ('docker', 'aaaa', 'slice', 'python', 'scope'):
                    self.assertNotIn(secret, text)
            self.assertNotIn(str(self.root), json.dumps(result))

    def test_start_signal_is_required_once_and_before_the_marker(self):
        self.host.signals.clear()
        self.assertIncomplete(self.host.observe(self.marker), 'no_start', 'marker_before_start')
        self.marker.unlink()
        other = Host(self._sub('twice'))
        other.signals[:] = [(1.0, 'start'), (3.0, 'start')]
        other.at(20.0, self._touch)
        self.assertIncomplete(other.observe(self.marker), 'repeated_start')

    def test_signals_outside_the_trial_are_ambiguous(self):
        self.host.signals[:] = [(1.0, 'switch'), (2.0, 'start'), (30.0, 'switch')]
        self.assertIncomplete(self.host.observe(self.marker), 'early_signal', 'late_signal')

    def test_counter_reset_is_never_a_negative_delta(self):
        h = self.host
        h.at(10.0, lambda: h.cpu(self.path('service'), usage_usec=10))
        result = h.observe(self.marker)
        self.assertIncomplete(result, 'counter_reset')
        self.assertIsNone(result['owners']['service']['cgroup']['delta'])
        self.marker.unlink()
        h2 = Host(self._sub('h2'))
        h2.signals.append((2.0, 'start'))
        h2.at(10.0, lambda: (h2.vm.update(pgmajfault=1), h2.write_host()))
        h2.at(20.0, self._touch)
        self.assertIncomplete(h2.observe(self.marker), 'counter_reset')

    def _sub(self, name):
        folder = self.root/name
        folder.mkdir()
        return folder

    def _touch(self):
        self.marker.touch()

    def test_restart_new_generation_or_moved_cgroup(self):
        h = self.host
        h.at(10.0, lambda: h.process(201, 1, self.path('service'), start=999))
        result = h.observe(self.marker)
        self.assertIncomplete(result, 'restart')
        self.assertFalse(result['owners']['service']['cgroup']['generation_stable'])
        for change in ('gone', 'moved', 'recreated'):
            self.marker.unlink()
            h = Host(self._sub(change))
            h.signals.append((2.0, 'start'))
            h.at(20.0, self._touch)
            w = self.path('worker')
            if change == 'gone':
                h.at(10.0, lambda h=h: h.kill(101, w))
            elif change == 'moved':
                h.at(10.0, lambda h=h: (h.proc/'101'/'cgroup').write_text('0::/system.slice/other.scope\n'))
            else:
                def recreate(h=h):
                    # New directory created while the old exists: a new cgroup instance.
                    folder, fresh = h.cg/w, h.cg/(w + '.new')
                    fresh.mkdir()
                    for p in folder.iterdir():
                        (fresh/p.name).write_text(p.read_text())
                        p.unlink()
                    folder.rmdir()
                    fresh.rename(folder)
                h.at(10.0, recreate)
            self.assertIncomplete(h.observe(self.marker), 'restart')

    def test_gap_and_slow_sample(self):
        h = self.host
        real_wait = h.wait
        def stalled(seconds):
            event = real_wait(seconds)
            if 10.0 <= h.t < 11.0:
                h.t += 0.5
            return event
        h.wait = stalled
        result = h.observe(self.marker)
        self.assertIncomplete(result, 'gap')
        self.assertGreater(result['max_gap_ms'], 1250)
        self.marker.unlink()
        h2 = Host(self._sub('skew'))
        h2.signals.append((2.0, 'start'))
        h2.at(20.0, self._touch)
        ticks = iter(range(10**6))
        original = watch._host
        def slow(proc):
            if next(ticks) == 15:
                h2.t += 0.3
            return original(proc)
        with patch.object(watch, '_host', slow):
            self.assertIncomplete(h2.observe(self.marker), 'skew')

    def test_read_error_and_missing_metric(self):
        h = self.host
        h.at(10.0, lambda: (h.cg/self.path('web')/'memory.stat').write_text('anon 1\n'))
        self.assertIncomplete(h.observe(self.marker), 'read_error')
        self.marker.unlink()
        h2 = Host(self._sub('pressure'))
        h2.signals.append((2.0, 'start'))
        h2.at(20.0, self._touch)
        h2.at(10.0, lambda: (h2.cg/self.path('web')/'memory.pressure').unlink())
        self.assertIncomplete(h2.observe(self.marker), 'read_error')

    @unittest.skipIf(os.geteuid() == 0, 'root ignores directory permissions')
    def test_unreadable_subgroup_is_not_counted_as_empty(self):
        h = self.host
        inner = h.cg/self.path('engine')/'inner'
        inner.mkdir()
        (inner/'cgroup.procs').write_text('')
        h.at(10.0, lambda: inner.chmod(0))
        self.addCleanup(inner.chmod, 0o755)
        self.assertIncomplete(h.observe(self.marker), 'read_error')

    def test_remaining_children_and_processes(self):
        h = self.host
        h.at(5.0, lambda: h.process(302, 301, self.path('engine')))
        self.assertIncomplete(h.observe(self.marker), 'children_left')
        self.marker.unlink()
        h2 = Host(self._sub('orphan'))
        h2.signals.append((2.0, 'start'))
        h2.at(20.0, self._touch)
        h2.at(5.0, lambda: h2.process(303, 1, self.path('engine')))
        result = h2.observe(self.marker)
        self.assertIncomplete(result, 'children_left')
        self.assertEqual(result['owners']['engine']['final_children'], 0)

    def test_oom_in_owner_or_host(self):
        h = self.host
        h.at(10.0, lambda: h.events(self.path('engine'), oom_kill=1, oom=1))
        self.assertIncomplete(h.observe(self.marker), 'oom')
        self.marker.unlink()
        h2 = Host(self._sub('hostoom'))
        h2.signals.append((2.0, 'start'))
        h2.at(20.0, self._touch)
        h2.at(10.0, lambda: (h2.vm.update(oom_kill=1), h2.write_host()))
        self.assertIncomplete(h2.observe(self.marker), 'host_oom')

    def test_web_does_not_need_a_model_reserve(self):
        h = self.host
        web = self.path('web')
        (h.cg/web/'memory.max').write_text(str(512*M))
        h.mem(web, current=80*M, anon=70*M, file=9*M, inactive_file=4*M)
        result = h.observe(self.marker, retain=('worker',))
        self.assertTrue(result['complete'], result['reasons'])
        self.assertEqual(result['owners']['web']['cgroup']['reserve_bytes'], 0)
        self.assertEqual(result['owners']['worker']['cgroup']['reserve_bytes'], 8*G//10)

    def test_memory_budget(self):
        h = self.host
        w = self.path('worker')

        h.at(10.0, lambda: h.mem(w, current=7*G + 600*M, anon=6*G, file=G + 600*M, inactive_file=200*M))
        self.assertIncomplete(h.observe(self.marker, retain=('worker',)), 'budget')
        self.marker.unlink()
        h2 = Host(self._sub('reclaimable'))
        h2.signals.append((2.0, 'start'))
        h2.at(20.0, self._touch)
        h2.at(10.0, lambda: h2.mem(w, current=7*G + 600*M, anon=6*G, file=G + 600*M, inactive_file=G + 500*M))
        self.assertIs(h2.observe(self.marker, retain=('worker',))['complete'], True)
        self.marker.unlink()
        h3 = Host(self._sub('host'))
        h3.signals.append((2.0, 'start'))
        h3.at(20.0, self._touch)
        h3.at(10.0, lambda: (setattr(h3, 'available', G - 1024), h3.write_host()))
        result = h3.observe(self.marker)
        self.assertIncomplete(result, 'host_budget')
        self.assertEqual(result['min_available_bytes'], G - 1024)

    def test_unlimited_or_changed_limit_is_unknown_budget(self):
        (self.host.cg/self.path('web')/'memory.max').write_text('max\n')
        result = self.host.observe(self.marker)
        self.assertIncomplete(result, 'unknown_limit')
        self.assertIsNone(result['owners']['web']['cgroup']['limit_bytes'])
        self.marker.unlink()
        h = Host(self._sub('limit'))
        h.signals.append((2.0, 'start'))
        h.at(20.0, self._touch)
        h.at(10.0, lambda: (h.cg/self.path('web')/'memory.max').write_text('%d\n' % (4*G)))
        self.assertIncomplete(h.observe(self.marker), 'read_error')

    def test_cgroup_identity_must_be_unambiguous(self):
        h = self.host
        (h.proc/'401'/'cgroup').write_text('0::/%s\n' % self.path('worker'))
        self.assertIncomplete(h.observe(self.marker), 'shared_cgroup')
        nested = self.path('worker') + '/inner'
        h.group(nested, 2*G)
        (h.proc/'401'/'cgroup').write_text('0::/%s\n' % nested)
        self.assertIncomplete(h.observe(self.marker), 'shared_cgroup')
        for text, code in (('12:memory:/docker/x\n0::/a\n', 'not_v2'), ('0::/\n', 'cgroup_path'),
                           ('0::/../escape\n', 'cgroup_path'), ('0::/missing.scope\n', 'cgroup_path')):
            (h.proc/'401'/'cgroup').write_text(text)
            self.assertIncomplete(h.observe(self.marker), code)
        (h.proc/'401'/'cgroup').write_text('0::/%s\n' % self.path('web'))
        (h.cg/'cgroup.controllers').unlink()
        self.assertIncomplete(h.observe(self.marker), 'not_v2')

    def test_invalid_trials(self):
        h = self.host
        owners = {'worker': 101}
        self.assertIncomplete(h.observe(self.marker, owners={'worker': 101, 'web': 101}), 'invalid')
        self.assertIncomplete(h.observe(self.marker, owners={'other': 101}), 'invalid')
        self.assertIncomplete(h.observe(self.marker, owners={'worker': 999}), 'restart')
        self.assertIncomplete(h.observe(self.marker, owners=owners, timeout=0), 'invalid')
        self.marker.touch()
        self.assertIncomplete(h.observe(self.marker, owners=owners), 'invalid')
        self.marker.unlink()
        self.marker.symlink_to(self.root/'nowhere')
        self.assertIncomplete(h.observe(self.marker, owners=owners), 'invalid')

    def test_timeout_without_marker(self):
        self.host.actions.clear()
        result = self.host.observe(self.marker, timeout=30)
        self.assertIncomplete(result, 'timeout')
        self.assertEqual(result['observed_ms'], 0)

    def test_process_names_with_parentheses(self):
        h = self.host
        h.process(402, 401, self.path('web'), name='a) b (c', rss_pages=1)
        result = h.observe(self.marker)
        self.assertEqual(result['owners']['web']['final_children'], 1)
        self.assertIs(result['complete'], True)

    def test_unstable_process_scan(self):
        with patch.object(watch, '_descendants', return_value=[777]):
            self.assertIncomplete(self.host.observe(self.marker), 'process_race')

    def test_interrupt_is_reported(self):
        h = self.host
        h.at(10.0, lambda: (_ for _ in ()).throw(KeyboardInterrupt()))
        self.assertIncomplete(h.observe(self.marker), 'interrupted')


class Command(unittest.TestCase):
    def test_559_mode_stays_default_and_560_needs_the_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder)/'done'
            out = io.StringIO()
            with patch.object(sys, 'argv', ['w', str(marker), 'worker=1']), patch.object(watch, 'psutil', None), \
                    patch.object(watch, 'main560') as full, contextlib.redirect_stdout(out):
                self.assertEqual(watch.main(), 1)
            full.assert_not_called()
            self.assertEqual(json.loads(out.getvalue()), {'complete': False})
            out = io.StringIO()
            with patch.object(sys, 'argv', ['w', str(marker), 'worker=1', '--schema', '560']), \
                    patch.object(watch, 'main560', return_value={'complete': True, 'schema': 560}) as full, \
                    contextlib.redirect_stdout(out):
                self.assertEqual(watch.main(), 0)
            full.assert_called_once_with(['worker=1'], marker, 21600, [])
            with patch.object(sys, 'argv', ['w', str(marker), 'worker=1', '--schema', '559']), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                watch.main()

    def test_560_owner_arguments(self):
        for entries in (['worker=0'], ['worker=1', 'worker=2'], ['x=1'], ['worker'], ['worker=a']):
            self.assertEqual(watch.main560(entries, Path('/nonexistent/m'), 10),
                             {'complete': False, 'reasons': ['invalid']})

    def test_real_signals_are_queued_not_fatal(self):
        # Always run the signal check in a fresh interpreter. Other test modules
        # can leave threads that receive process-wide signals before this thread.
        if __name__ != '__main__':
            import subprocess
            subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()),
                            type(self).__name__ + '.' + self._testMethodName], check=True, timeout=30)
            return
        with watch.Signals() as signals:
            self.assertIsNone(signals.wait(0))
            os.kill(os.getpid(), signal.SIGUSR2)
            os.kill(os.getpid(), signal.SIGUSR1)
            self.assertEqual({signals.wait(1), signals.wait(1)}, {'start', 'switch'})
            self.assertIsNone(signals.wait(0.01))
            os.kill(os.getpid(), signal.SIGUSR1)  # Pending at exit: drained, not fatal.
        self.assertEqual(signal.getsignal(signal.SIGUSR1), signal.SIG_DFL)
        self.assertFalse({signal.SIGUSR1, signal.SIGUSR2} & signal.pthread_sigmask(signal.SIG_BLOCK, []))

    @unittest.skipUnless(Path('/proc/self/cgroup').is_file() and Path('/sys/fs/cgroup/cgroup.controllers').is_file(),
                         'cgroup v2 host required')
    def test_real_proc_formats(self):
        pid = os.getpid()
        ppid, start = watch._stat(Path('/proc'), pid)
        self.assertEqual(ppid, os.getppid())
        self.assertGreater(start, 0)
        try:
            path = watch._cgroup_of(Path('/proc'), pid)
        except watch.Fail as error:
            self.skipTest('not a pure v2 path here: ' + str(error))
        self.assertTrue((Path('/sys/fs/cgroup')/path.lstrip('/')/'cgroup.procs').is_file())
        host = watch._host(Path('/proc'))
        self.assertGreater(host['total'], host['available'] // 2)
        self.assertEqual(set(host['counters']), set(watch.HOST))


if __name__ == '__main__':
    unittest.main()
