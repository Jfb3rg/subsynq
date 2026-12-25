"""Model load watch for SubSynq."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

try:
    import psutil
except ImportError:
    psutil = None

ROLES = ('worker','web','engine','service')


def observe(owners, marker, timeout, *, clock=time.monotonic, sleep=time.sleep):
    start = clock()
    if marker.exists() or marker.is_symlink() or not owners or timeout <= 0:
        raise ValueError('invalid trial')
    result = {name: {} for name in owners}
    ended = None
    samples = 0
    lowest = None
    while True:
        now = clock()
        if ended is None:
            if marker.is_file() and not marker.is_symlink():
                ended = now
            elif now-start >= timeout:
                raise TimeoutError('no cleanup marker')
        available = psutil.virtual_memory().available
        lowest = min(available, lowest) if lowest is not None else available
        for role, parent in owners.items():
            state = result[role]
            if role not in ROLES or not parent.is_running():
                raise RuntimeError('invalid owner or process restart')
            try:
                children = parent.children(recursive=True)
                memory = sum(proc.memory_info().rss for proc in [parent, *children])
                values = {'rss_sum_bytes':memory, 'children':len(children)}
                if hasattr(parent,'num_fds'):
                    values['parent_fds'] = parent.num_fds()
            except (psutil.Error, OSError):
                state['missing'] = state.get('missing',0) + 1
                continue
            for key, value in values.items():
                state.setdefault('initial_'+key,value)
                state['peak_'+key] = max(state.get('peak_'+key,0),value)
                state['final_'+key] = value
        samples += 1
        if ended is not None and now-ended >= 45:
            break
        sleep(1)
    return dict(observed_ms=int((now-ended)*1000), samples=samples, min_available_bytes=lowest,
                owners=result, complete=all('missing' not in state for state in result.values()))




SCHEMA = 560
PROC = Path('/proc')
CGROUP = Path('/sys/fs/cgroup')
INTERVAL = 1.0          # s between scheduled samples
MAX_GAP = 1.25          # s; a longer distance between two samples is a gap
MAX_SKEW = 0.25         # s; one sample of all owners must be this concurrent
SETTLE = 45             # s after the cleanup marker
SCAN_TRIES = 3
MIB = 1024**2
GIB = 1024**3
RESERVE_SHARE = 10      # % of the container limit, see ai/load_policy.py
RESERVE_MIN = 512*MIB
HOST_MIN = GIB
ENGINE_ATTENTION = 15*GIB

CPU = ('usage_usec','user_usec','system_usec','nr_periods','nr_throttled','throttled_usec')
GAUGES = ('anon','file','active_file','inactive_file','shmem')
COUNTERS = ('pgfault','pgmajfault','workingset_refault_anon','workingset_refault_file')
EVENTS = ('low','high','max','oom','oom_kill')
OPTIONAL_EVENTS = ('oom_group_kill',)
HOST = ('pgmajfault','oom_kill','workingset_refault_anon','workingset_refault_file')
FAILURES = ('oom','oom_kill','oom_group_kill')
REASONS = ('invalid','not_v2','cgroup_path','shared_cgroup','read_error','gap','skew','counter_reset',
           'restart','children_left','oom','host_oom','unknown_limit','budget','host_budget',
           'no_start','repeated_start','early_signal','late_signal','marker_before_start',
           'process_race','timeout','interrupted')


class Fail(Exception):
    pass


def _int(text):
    value = int(text)
    if value < 0:
        raise ValueError('negative')
    return value


def _pairs(path):
    result = {}
    for line in path.read_text().splitlines():
        key, value = line.split()
        if key in result:
            raise ValueError('duplicate')
        result[key] = _int(value)
    return result


def _pressure(path):
    result = {}
    for line in path.read_text().splitlines():
        kind, *fields = line.split()
        totals = [f[6:] for f in fields if f.startswith('total=')]
        if kind not in ('some','full') or len(totals) != 1 or kind in result:
            raise ValueError('pressure')
        result[kind] = _int(totals[0])
    return result


def _stat(proc, pid):
    head, _, rest = (proc/str(pid)/'stat').read_text().rpartition(')')
    fields = rest.split()
    if not head or len(fields) < 20:
        raise ValueError('stat')
    return int(fields[1]), int(fields[19])


def _cgroup_of(proc, pid):
    lines = [line for line in (proc/str(pid)/'cgroup').read_text().splitlines() if line]
    if len(lines) != 1 or not lines[0].startswith('0::'):
        raise Fail('not_v2')
    path = lines[0][3:]
    parts = path.split('/')
    if (not path.startswith('/') or path == '/' or '..' in parts or '.' in parts
            or any(not part for part in parts[1:])):
        raise Fail('cgroup_path')
    return path


def _limit(text):
    text = text.strip()
    return None if text == 'max' else _int(text)


def _quota(text):
    quota, period = text.split()
    return None if quota == 'max' else _int(quota)*1000 // max(_int(period), 1)


def _raise(error):
    raise error


def _procs(folder):
    count = 0
    for root, dirs, files in os.walk(folder, onerror=_raise, followlinks=False):
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d))]
        count += sum(1 for line in Path(root, 'cgroup.procs').read_text().split() if line)
    return count


def _host(proc):
    info = {}
    for line in (proc/'meminfo').read_text().splitlines():
        key, _, rest = line.partition(':')
        if key in ('MemAvailable','MemTotal'):
            value, unit = rest.split()
            if unit != 'kB' or key in info:
                raise ValueError('meminfo')
            info[key] = _int(value)*1024
    vm = _pairs(proc/'vmstat')
    return dict(available=info['MemAvailable'], total=info['MemTotal'],
                counters={key: vm[key] for key in HOST})


def _table(proc):
    table = {}
    for entry in proc.iterdir():
        if entry.name.isdigit():
            try:
                table[int(entry.name)] = _stat(proc, entry.name)
            except (FileNotFoundError, ProcessLookupError):
                continue
    return table


def _descendants(table, pid):
    children = {}
    for child, (parent, _) in table.items():
        children.setdefault(parent, []).append(child)
    found, todo = [], list(children.get(pid, ()))
    while todo:
        child = todo.pop()
        found.append(child)
        todo.extend(children.get(child, ()))
    return found


class Owner:
    def __init__(self, role, pid, proc, cgroup):
        if role not in ROLES or type(pid) is not int or pid <= 0:
            raise Fail('invalid')
        self.role, self.pid, self.proc = role, pid, proc
        try:
            _, self.start = _stat(proc, pid)
            self.path = _cgroup_of(proc, pid)
        except (FileNotFoundError, ProcessLookupError):
            raise Fail('restart') from None
        except (OSError, ValueError):
            raise Fail('read_error') from None
        self.folder = cgroup/self.path.lstrip('/')
        try:
            if self.folder.is_symlink() or not self.folder.is_dir():
                raise Fail('cgroup_path')
            self.inode = self.folder.stat().st_ino
            self.limit = _limit((self.folder/'memory.max').read_text())
            self.quota = _quota((self.folder/'cpu.max').read_text())
            self.pressure = (self.folder/'memory.pressure').is_file()
            self.events = set(OPTIONAL_EVENTS) & set(_pairs(self.folder/'memory.events'))
        except (OSError, ValueError):
            raise Fail('read_error') from None
        try:
            os.listdir(proc/str(pid)/'fd')
            self.fds = True
        except PermissionError:  # Not our process: fd count is simply not reported.
            self.fds = False
        except OSError:
            raise Fail('read_error') from None

    def alive(self):
        try:
            _, start = _stat(self.proc, self.pid)
            path = _cgroup_of(self.proc, self.pid)
            inode = self.folder.stat().st_ino
        except (OSError, ValueError, Fail):
            return False
        return start == self.start and path == self.path and inode == self.inode

    def read(self):
        f = self.folder
        stat = _pairs(f/'memory.stat')
        cpu = _pairs(f/'cpu.stat')
        events = _pairs(f/'memory.events')
        counters = {'cpu_'+k: cpu[k] for k in CPU}
        counters.update((k, stat[k]) for k in COUNTERS)
        counters.update(('events_'+k, events[k]) for k in EVENTS + tuple(sorted(self.events)))
        if self.pressure:
            for kind, total in _pressure(f/'memory.pressure').items():
                counters['pressure_'+kind+'_usec'] = total
        if _limit((f/'memory.max').read_text()) != self.limit:
            raise ValueError('limit changed')
        values = dict(current=_int((f/'memory.current').read_text()), procs=_procs(f),
                      **{k: stat[k] for k in GAUGES})
        return values, counters


def _sample(owners, proc):
    for _ in range(SCAN_TRIES):
        table = _table(proc)
        page = os.sysconf('SC_PAGE_SIZE')
        result = {}
        try:
            for role, owner in owners.items():
                pids = [owner.pid, *_descendants(table, owner.pid)]
                rss = 0
                for pid in pids:
                    rss += int((proc/str(pid)/'statm').read_text().split()[1]) * page
                result[role] = dict(rss_sum_bytes=rss, children=len(pids)-1)
                if owner.fds:
                    result[role]['parent_fds'] = len(os.listdir(proc/str(owner.pid)/'fd'))
        except (FileNotFoundError, ProcessLookupError):
            if not all(owner.alive() for owner in owners.values()):
                raise Fail('restart') from None
            continue
        return result
    raise Fail('process_race')


def _keep(state, key, value):
    state.setdefault('initial_'+key, value)
    state['peak_'+key] = max(state.get('peak_'+key, value), value)
    state['final_'+key] = value


def observe560(owners, marker, timeout, *, proc=PROC, cgroup=CGROUP, clock=time.monotonic,
               wait=None, ready=None, retain=()):
    reasons = set()
    begin = clock()
    report = dict(complete=False, reasons=[])

    def done():
        if not reasons <= set(REASONS):  # Only fixed codes may leave the tool.
            reasons.intersection_update(REASONS)
            reasons.add('invalid')
        report['reasons'] = sorted(reasons)
        report['complete'] = not reasons
        if report['complete']:
            report['schema'] = SCHEMA
        return report

    if (not set(retain) <= set(owners) - {'web'} or marker.exists() or marker.is_symlink() or not owners or timeout <= 0
            or len(set(owners.values())) != len(owners)):
        reasons.add('invalid')
        return done()
    try:
        if not (cgroup/'cgroup.controllers').is_file():
            raise Fail('not_v2')
        live = {role: Owner(role, pid, proc, cgroup) for role, pid in owners.items()}
    except Fail as error:
        reasons.add(str(error))
        return done()
    if len({o.path for o in live.values()}) != len(live) or any(
            a.path.startswith(b.path+'/') for a in live.values() for b in live.values()):
        reasons.add('shared_cgroup')
        return done()
    if wait is None:
        wait = lambda seconds: time.sleep(seconds)
    state = {role: {} for role in live}
    groups = {role: {} for role in live}
    first, last = {}, {}
    host_first = host_last = None
    concurrent = None
    lowest = None
    samples = switches = 0
    previous = None
    max_gap = max_skew = 0.0
    started = ended = None
    dead = set()

    def take(now):
        nonlocal host_first, host_last, concurrent, lowest, samples, previous, max_gap, max_skew
        if previous is not None:
            max_gap = max(max_gap, now-previous)
            if now-previous > MAX_GAP:
                reasons.add('gap')
        previous = now
        try:
            host = _host(proc)
            if host_last and any(host['counters'][k] < host_last['counters'][k] for k in HOST):
                reasons.add('counter_reset')
            host_first = host_first or host
            host_last = host
            lowest = host['available'] if lowest is None else min(lowest, host['available'])
            if host['available'] < HOST_MIN:
                reasons.add('host_budget')
        except (OSError, ValueError, KeyError):
            reasons.add('read_error')
            host = None
        try:
            processes = _sample({r: o for r, o in live.items() if r not in dead}, proc)
        except Fail as error:
            reasons.add(str(error))
            processes = {}
        totals = dict(current=0, anon=0, file=0, rss=0)
        complete_row = host is not None
        for role, owner in live.items():
            if role in dead:
                complete_row = False
                continue
            if not owner.alive():
                reasons.add('restart')
                dead.add(role)
                complete_row = False
                continue
            try:
                values, counters = owner.read()
            except (OSError, ValueError, KeyError):
                reasons.add('read_error')
                complete_row = False
                continue
            if role not in processes:
                complete_row = False
            else:
                for key, value in processes[role].items():
                    _keep(state[role], key, value)
                totals['rss'] += processes[role]['rss_sum_bytes']
            if role in last and any(counters[k] < last[role].get(k, 0) for k in counters):
                reasons.add('counter_reset')
            if role in last and set(counters) != set(last[role]):
                reasons.add('read_error')
            first.setdefault(role, counters)
            last[role] = counters
            group = groups[role]
            for key in ('current', 'procs') + GAUGES:
                _keep(group, key, values[key])
            charged = max(values['anon'], values['current'] - values['inactive_file'])
            _keep(group, 'charged', charged)
            if owner.limit is None:
                reasons.add('unknown_limit')
            else:
                margin = owner.limit - charged
                group['min_margin_bytes'] = min(group.get('min_margin_bytes', margin), margin)
                if margin < (max(owner.limit*RESERVE_SHARE//100, RESERVE_MIN) if role in retain else 0):
                    reasons.add('budget')
            for key in ('current', 'anon', 'file'):
                totals[key] += values[key]
        skew = clock() - now
        max_skew = max(max_skew, skew)
        if skew > MAX_SKEW:
            reasons.add('skew')
        if complete_row and (concurrent is None or totals['current'] > concurrent['current_bytes']):
            concurrent = dict(current_bytes=totals['current'], anon_bytes=totals['anon'],
                              file_bytes=totals['file'], rss_sum_bytes=totals['rss'],
                              available_bytes=host['available'], at_ms=int((now-begin)*1000),
                              owners_current_bytes={r: groups[r]['final_current'] for r in live})
        samples += 1

    next_tick = begin
    now = begin
    try:
        take(now)
        if ready:
            ready()
        while True:
            event = wait(max(0.0, next_tick + INTERVAL - clock()))
            now = clock()
            if event is None:
                next_tick += INTERVAL
                if now - next_tick > INTERVAL:  # Fell behind: the gap is recorded, restart the grid.
                    next_tick = now
            elif event == 'start':
                if started is not None:
                    reasons.add('repeated_start')
                else:
                    started = now
            elif event == 'switch':
                switches += 1
                if started is None:
                    reasons.add('early_signal')
                elif ended is not None:
                    reasons.add('late_signal')
            if ended is None:
                if marker.is_file() and not marker.is_symlink():
                    ended = now
                    if started is None:
                        reasons.add('marker_before_start')
                elif marker.exists() or marker.is_symlink():
                    reasons.add('invalid')
                elif now - begin >= timeout:
                    reasons.add('timeout')
                    break
            elif event == 'start':
                reasons.add('late_signal')
            take(now)
            if ended is not None and now - ended >= SETTLE:
                break
    except KeyboardInterrupt:
        reasons.add('interrupted')
    if started is None:
        reasons.add('no_start')
    if ended is None:
        reasons.add('timeout')

    owners_out = {}
    for role, owner in live.items():
        out = dict(state[role])
        group = groups[role]
        if out.get('final_children', 0) > out.get('initial_children', 0) or \
                group.get('final_procs', 0) > group.get('initial_procs', 0):
            reasons.add('children_left')
        delta = None
        if role in first and role in last and not reasons & {'counter_reset', 'restart'}:
            delta = {k: last[role][k] - first[role][k] for k in sorted(last[role])}
            if any(delta.get('events_'+k) for k in FAILURES):
                reasons.add('oom')
        elif role in first and role in last:
            if any(last[role].get('events_'+k, 0) > first[role].get('events_'+k, 0) for k in FAILURES):
                reasons.add('oom')
        cg = {k+'_bytes' if k not in ('initial_procs','peak_procs','final_procs') else k: v
              for k, v in group.items() if k != 'min_margin_bytes'}
        cg.update(limit_bytes=owner.limit, cpu_quota_millicores=owner.quota,
                  min_margin_bytes=group.get('min_margin_bytes'),
                  reserve_bytes=None if owner.limit is None else
                  max(owner.limit*RESERVE_SHARE//100, RESERVE_MIN) if role in retain else 0,
                  generation_stable=role not in dead, delta=delta)
        out['cgroup'] = cg
        owners_out[role] = out
    host_delta = None
    if host_first and host_last:
        host_delta = {k: host_last['counters'][k] - host_first['counters'][k] for k in HOST}
        if host_delta['oom_kill'] > 0:
            reasons.add('host_oom')
    attention = []
    if groups.get('engine', {}).get('peak_current', 0) > ENGINE_ATTENTION:
        attention.append('engine_over_15gib')
    report.update(
        observed_ms=int((now-ended)*1000) if ended is not None else 0,
        trial_ms=int((ended-started)*1000) if started is not None and ended is not None else None,
        samples=samples, switch_samples=switches, min_available_bytes=lowest,
        max_gap_ms=int(max_gap*1000), max_skew_ms=int(max_skew*1000),
        host=dict(total_bytes=host_first['total'] if host_first else None,
                  initial_available_bytes=host_first['available'] if host_first else None,
                  final_available_bytes=host_last['available'] if host_last else None,
                  delta=host_delta),
        concurrent_peak=concurrent, attention=attention, owners=owners_out)
    return done()


class Signals:
    SIGNALS = {signal.SIGUSR1: 'switch', signal.SIGUSR2: 'start'}

    def __enter__(self):
        self.old = signal.pthread_sigmask(signal.SIG_BLOCK, set(self.SIGNALS))
        return self

    def wait(self, seconds):
        info = signal.sigtimedwait(set(self.SIGNALS), max(0.0, seconds))
        return None if info is None else self.SIGNALS[info.si_signo]

    def __exit__(self, *exc):
        handlers = {sig: signal.signal(sig, signal.SIG_IGN) for sig in self.SIGNALS}
        while signal.sigtimedwait(set(self.SIGNALS), 0) is not None:
            pass
        signal.pthread_sigmask(signal.SIG_SETMASK, self.old)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        return False


def main560(entries, marker, timeout, retain=()):
    owners = {}
    try:
        for entry in entries:
            role, pid = entry.split('=')
            if role not in ROLES or role in owners or int(pid) <= 0:
                raise ValueError()
            owners[role] = int(pid)
    except ValueError:
        return dict(complete=False, reasons=['invalid'])

    def ready():
        sys.stderr.write('ready\n')
        sys.stderr.flush()
    with Signals() as signals:
        return observe560(owners, marker, timeout, wait=signals.wait, ready=ready, retain=retain)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('marker', type=Path)
    parser.add_argument('owners', nargs='+')
    parser.add_argument('--timeout', type=int, default=21600)
    parser.add_argument('--schema', type=int, choices=(SCHEMA,),
                        help='full 0.8.560 cgroup v2 measurement; omit for 0.8.559 output')
    parser.add_argument('--retain', action='append', choices=('worker','engine','service'), default=[])
    args = parser.parse_args()
    if args.retain and not args.schema:
        parser.error('--retain requires --schema 560')
    if args.schema == SCHEMA:
        result = main560(args.owners, args.marker, args.timeout, args.retain)
        print(json.dumps(result))
        return 0 if result['complete'] else 1
    owners = {}
    try:
        if psutil is None:
            raise RuntimeError('psutil missing')
        for entry in args.owners:
            role, pid = entry.split('=')
            if role not in ROLES or role in owners or int(pid) <= 0:
                raise ValueError()
            owners[role] = psutil.Process(int(pid))
        result = observe(owners, args.marker, args.timeout)
    except (ValueError, RuntimeError, OSError) + ((psutil.Error,) if psutil else ()):
        result = {'complete':False}
    print(json.dumps(result))
    return 0 if result['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
