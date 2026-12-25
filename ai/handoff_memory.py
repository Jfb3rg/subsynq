import re
import threading

import cpu_performance as performance

POINTS = ('before_load', 'loaded', 'compute', 'after_compute', 'released')
FIELDS = ('current', 'anon', 'file', 'inactive_file', 'limit', 'available')
LIMIT = 48                  # points kept per record
SAMPLE_SECONDS = .25
SAMPLE_LIMIT = 14400        # one hour of samples, then the sampler stops by itself
METRICS = (*(f'handoff_mem_{p}_max_bytes' for p in POINTS), 'handoff_mem_alternative_peak_delta_max_bytes',
           'handoff_mem_host_min_available_bytes', 'handoff_mem_points', 'handoff_mem_missing',
           'handoff_mem_oom_events', 'handoff_mem_pressure_changed', 'handoff_mem_unload_verified',
           'handoff_mem_unload_unverified', 'handoff_mem_samples')
REASONS = ('offered', 'received', 'rejected', 'released', 'held')


def code(value):
    return re.sub('[^a-z0-9_]', '_', str(value or 'unknown').lower())[:24] or 'unknown'


def _snapshot():
    try:
        mem = performance.memory()
    except Exception:
        return None
    if not isinstance(mem, dict) or type(mem.get('current')) is not int or mem['current'] < 0:
        return None
    return mem


class Trace:

    def __init__(self, record, *, remote=False):
        self.record = record
        self.store = record.setdefault('memory', {'points': [], 'missing': 0})
        self.remote = remote
        self.load_seen = False
        self.store['owner'] = 'remote' if remote else 'worker'
        self.before = None
        self.oom = None
        self.sampler = None

    def point(self, name, *, models=None):
        try:
            if name == 'before_load':
                self.load_seen = False
            if name == 'loaded':
                self.load_seen = True
            # Never attribute the local worker's cgroup to a rented model.
            mem = None if self.remote else _snapshot()
            if mem is None:
                self.store['missing'] += 1
                performance.add('handoff_mem_missing')
                return None
            entry = {'point': name, **{k: mem[k] for k in FIELDS if type(mem.get(k)) is int}}
            oom = (mem.get('oom') or 0) + (mem.get('oom_kill') or 0)
            if self.oom is not None and oom > self.oom:
                entry['oom_events'] = oom - self.oom
                performance.add('handoff_mem_oom_events', oom - self.oom)
            self.oom = oom if self.oom is None else max(self.oom, oom)
            if name == 'before_load':
                self.before = mem
            if name == 'after_compute' and self.before is not None and type(mem.get('peak')) is int:
                # Alternative estimate, shown separately and never used to lower a reservation.
                entry['alternative_peak_growth'] = max(0, mem['peak'] - self.before['current'])
                highest('handoff_mem_alternative_peak_delta_max_bytes', entry['alternative_peak_growth'])
            if name == 'released' and models is not None and getattr(models, 'remote', None) is None:
                verified = getattr(models, 'active', None) is None
                entry['unload_verified'] = verified
                performance.add('handoff_mem_unload_verified' if verified else 'handoff_mem_unload_unverified')
            self._keep(entry)
            highest(f'handoff_mem_{name}_max_bytes', entry.get('current'))
            if type(entry.get('available')) is int:
                lowest('handoff_mem_host_min_available_bytes', entry['available'])
            performance.add('handoff_mem_points')
            return entry
        except Exception:
            return None

    def _keep(self, entry):
        points = self.store['points']
        if len(points) >= LIMIT:
            points.pop(0)
            self.store['dropped'] = self.store.get('dropped', 0) + 1
        points.append(entry)

    def pressure(self, reason):
        if reason in ('pressure_changed', 'pressure_unknown'):
            self.store[reason] = self.store.get(reason, 0) + 1
            if reason == 'pressure_changed':
                performance.add('handoff_mem_pressure_changed')

    # ---- sampling while the read computes ----------------------------------------------------------
    def start_compute(self):
        if self.remote:
            return
        self.stop_compute()
        try:
            self.sampler = _Sampler()
            self.sampler.start()
        except Exception:
            self.sampler = None

    def stop_compute(self):
        sampler, self.sampler = self.sampler, None
        if sampler is None:
            return
        try:
            sampler.finish()
            if sampler.count:
                entry = {'point': 'compute', 'current': sampler.highest, 'samples': sampler.count}
                if sampler.available is not None:
                    entry['available'] = sampler.available
                    lowest('handoff_mem_host_min_available_bytes', sampler.available)
                self._keep(entry)
                highest('handoff_mem_compute_max_bytes', sampler.highest)
                performance.add('handoff_mem_samples', sampler.count)
            else:
                self.store['missing'] += 1
                performance.add('handoff_mem_missing')
        except Exception:
            pass


class _Sampler(threading.Thread):
    def __init__(self):
        super().__init__(name='handoff-memory', daemon=True)
        self.halt = threading.Event()
        self.highest, self.available, self.count = 0, None, 0

    def run(self):
        for _ in range(SAMPLE_LIMIT):
            mem = _snapshot()
            if mem is not None:
                self.count += 1
                self.highest = max(self.highest, mem['current'])
                if type(mem.get('available')) is int:
                    self.available = mem['available'] if self.available is None else min(self.available, mem['available'])
            if self.halt.wait(SAMPLE_SECONDS):
                break

    def finish(self):
        self.halt.set()
        self.join(timeout=2)


def executor(record, reader, backend, reason, outcome):
    try:
        key = code(reader) + ':' + code(backend)
        table = record.setdefault('executors', {})
        if key not in table and len(table) >= 16:
            key = 'other:' + code(backend)
        row = table.setdefault(key, {})
        name = outcome if reason is None else f'{outcome}_{code(reason)}'
        row[name] = row.get(name, 0) + 1
    except Exception:
        pass


def highest(key, value):
    if type(value) is int and value >= 0:
        performance.highest(key, value)


def lowest(key, value):
    if type(value) is int and value >= 0:
        performance.lowest(key, value)
