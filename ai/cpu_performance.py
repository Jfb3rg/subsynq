from contextlib import closing, contextmanager, suppress
from datetime import datetime, timezone
from functools import wraps
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import threading
import time

_active = None
LIMIT = 256 * 1024
TERMINAL = ('completed', 'failed', 'quality_failed', 'cancelled')


def utc():
    return datetime.now(timezone.utc)


def milliseconds(start):
    return (time.monotonic_ns() - start) // 1_000_000


def memory(root=Path('/sys/fs/cgroup'), host=Path('/proc/meminfo')):
    result = {}
    for key, name in [('current', 'current'), ('peak', 'peak'), ('limit', 'max')]:
        with suppress(OSError, ValueError):
            result[key] = int((root / ('memory.' + name)).read_text())
    for name, keys in [('stat', ('anon', 'file')), ('events', ('oom', 'oom_kill'))]:
        with suppress(OSError, ValueError):
            for line in (root / ('memory.' + name)).read_text().splitlines():
                key, value = line.split()
                if key in keys:
                    result[key] = int(value)
    with suppress(OSError, ValueError, IndexError):
        for line in host.read_text().splitlines():
            if line.startswith('MemAvailable:'):
                result['available'] = int(line.split()[1]) * 1024
    return result


def read(path, job_id, instance):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        return None
    data = json.loads(path.read_bytes())
    if (data.get('schema') in (1, 2) and data.get('job_id') == job_id and data.get('instance') == instance
            and 1 <= len(data['attempts']) <= 2):
        return data


def write(path, data):
    raw = json.dumps(data, separators=(',', ':'), allow_nan=False).encode()
    if len(raw) > LIMIT or path.parent.is_symlink() or path.is_symlink():
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(raw)
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


class Meter:
    def __init__(self, path, instance, job, number, version, device='cpu'):
        self.path = path
        self.lock = threading.RLock()
        self.local = threading.local()
        self.owner = threading.get_ident()
        self.stop = threading.Event()
        self.ids, self.windows = set(), set()
        self.spans = {}
        self.unique_samples = 0
        self.http_intervals = []
        now = utc()
        queue = setup = None
        with suppress(Exception):
            queued = datetime.fromisoformat(job['created_at' if number == 1 else 'updated_at'])
            claimed = datetime.fromisoformat(job['_claimed_at'])
            queue = max(0, int((claimed - queued).total_seconds() * 1000))
            setup = max(0, int((now - claimed).total_seconds() * 1000))
        self.start = time.monotonic_ns()
        self.a = dict(number=number, started_at=now.isoformat(), updated_at=now.isoformat(),
                      elapsed_ms=0, queue_ms=queue, phase='setup', outcome='running', device=device,
                      cleanup='unknown', metrics={}, phases={}, memory={}, peaks={}, dropped=0, events=[])
        self.data = dict(schema=2, job_id=job['id'], instance=instance, version=version, attempts=[])
        if number == 2:
            with suppress(Exception):
                prior = read(path, job['id'], instance)['attempts'][0]
                if prior['number'] == 1:
                    prior['outcome'] = 'interrupted'
                    self.data['attempts'].append(prior)
        self.data['attempts'].append(self.a)
        if setup is not None:
            self.add('dispatch_ms', setup)
        self.initial = memory()
        self.tick('setup', True)

    def sample(self):
        while not self.stop.wait(1):
            with suppress(Exception):
                self.tick(save=milliseconds(self.saved) >= 5000)

    def add(self, key, value=1):
        with self.lock:
            metrics = self.a['metrics']
            metrics[key] = metrics.get(key, 0) + max(0, int(value))

    def event(self, kind, model='', ms=0, *, parent=None):
        with self.lock:
            events = self.a['events']
            if len(events) >= 64:
                events.pop(0)
                self.a['dropped'] += 1
            events.append(dict(at_ms=milliseconds(self.start), phase=parent or self.a['phase'],
                               kind=kind, model=model, ms=ms))

    def tick(self, phase=None, save=False, release=None):
        with self.lock:
            if self.stop.is_set() and threading.get_ident() != self.owner:
                return
            a = self.a
            elapsed = milliseconds(self.start)
            old = a['phase']
            a['phases'][old] = a['phases'].get(old, 0) + elapsed - a['elapsed_ms']
            a.update(elapsed_ms=elapsed, updated_at=utc().isoformat())
            mem = memory()
            for key in ('oom', 'oom_kill'):
                if key in mem and key in self.initial:
                    mem[key] = max(0, mem[key] - self.initial[key])
                else:
                    mem.pop(key, None)
            state = a['memory']
            for key in ('current', 'peak', 'limit', 'available', 'anon', 'file', 'oom', 'oom_kill'):
                state[key] = mem.get(key)
            if release:
                state[release] = mem.get('current')
                if release == 'before_release':
                    state['after_release'] = None
            if 'current' in mem:
                state['observed'] = max(state.get('observed', 0), mem['current'])
                a['peaks'][old] = max(a['peaks'].get(old, 0), mem['current'])
            if phase:
                a['phase'] = phase
            if save:
                self.saved = time.monotonic_ns()
                write(self.path, self.data)


def safe(fn):
    @wraps(fn)
    def guarded(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception:
            return None
    return guarded


def enabled():
    return os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard' and os.getenv('SUBSYNQ_JOB_PERFORMANCE', '1') == '1'


def folder(config):
    base = Path(config) / 'job-performance'
    if base.is_symlink():
        raise ValueError('linked folder')
    base.mkdir(mode=0o700, exist_ok=True)
    return base


def identity(db):
    return db.execute("SELECT value FROM metadata WHERE key='instance_id'").fetchone()[0]


@safe
def begin(config, database, job, number, version, device='cpu'):
    global _active
    if not enabled():
        return
    with closing(sqlite3.connect(database, timeout=1)) as db:
        instance = identity(db)
    path = folder(config) / f"job-{job['id']}.json"
    _active = Meter(path, instance, job, number, version, device)
    threading.Thread(target=_active.sample, daemon=True).start()


@safe
def reconcile(config, database, interrupted=()):
    if not enabled():
        return
    base = folder(config)
    with closing(sqlite3.connect(database, timeout=1)) as db:
        instance = identity(db)
        finished = []
        for path in base.glob('job-*.json'):
            with suppress(Exception):
                number = int(re.fullmatch(r'job-([1-9][0-9]{0,18})\.json', path.name)[1])
                status, updated = db.execute('SELECT status,updated_at FROM subtitle_jobs WHERE id=?', (number,)).fetchone()
                if number in interrupted:
                    data = read(path, number, instance)
                    if data and data['attempts'][-1]['outcome'] == 'running':
                        data['attempts'][-1]['outcome'] = 'cancelled' if status == 'cancelled' else 'interrupted'
                        write(path, data)
                if status in TERMINAL:
                    finished.append((updated, number, path))
        for _, number, path in sorted(finished, reverse=True)[100:]:
            with suppress(Exception):
                report = read(path, number, instance)
                if report:
                    from job_performance import validate
                    validate(report)
                    path.unlink()


@safe
def finish(database):
    global _active
    meter, _active = _active, None
    if not meter:
        return
    meter.stop.set()
    with meter.lock:
        meter.a['outcome'] = 'unknown'
        with suppress(Exception), closing(sqlite3.connect(database, timeout=1)) as db:
            status = db.execute('SELECT status FROM subtitle_jobs WHERE id=?', (meter.data['job_id'],)).fetchone()[0]
            meter.a['outcome'] = status if status in TERMINAL else 'interrupted'
        meter.tick(save=True)
    reconcile(meter.path.parent.parent, database)

@safe
def add(key, value=1):
    if _active:
        _active.add(key, value)


@safe
def change(phase, release=None):
    if _active and threading.get_ident() == _active.owner:
        _active.tick(phase, True, release)


@safe
def cleanup(status):
    if _active:
        _active.a['cleanup'] = status


@safe
def context(requested, effective):
    meter = _active
    if not meter or type(effective) is not int or not 0 < effective < 2**31:
        return
    with meter.lock:
        m = meter.a['metrics']
        if type(requested) is not int or requested <= 0:
            requested = effective
        meter.add('ctx_changes', int(m.get('ctx_effective', effective) != effective))
        meter.add('ctx_raised', int(requested < effective))
        m.update(ctx_requested=requested, ctx_effective=effective)


@safe
def release(reason, *, llm=False):
    if _active:
        _active.event('release_' + reason, 'ollama' if llm else getattr(_active, 'last_reader', ''))


@safe
def ollama(result):
    if _active and isinstance(result, dict):
        phase = _active.a['phase']
        for field, suffix in (('prompt_eval_duration', 'prompt_ms'), ('eval_duration', 'eval_ms'),
                              ('load_duration', 'load_ms'), ('prompt_eval_count', 'tokens')):
            if type(result.get(field)) is int and result[field] >= 0:
                add('llm_' + phase + '_' + suffix, result[field] if suffix == 'tokens' else result[field] // 1000000)
        if type(result.get('prompt_eval_count')) is int:
            add('prompt_tokens', result['prompt_eval_count'])
        for key, dest in [('load_duration', 'load_ms'), ('prompt_eval_duration', 'prompt_ms'),
                          ('eval_duration', 'eval_ms'), ('eval_count', 'eval_tokens')]:
            if isinstance(result.get(key), (int, float)):
                add(dest, result[key] if key == 'eval_count' else result[key] / 1e6)


@safe
def review(rows):
    if _active:
        with _active.lock:
            _active.ids.update(row['id'] for row in rows)
            _active.a['metrics']['unique_rows'] = len(_active.ids)
            add('review_rows', len(rows))
            _active.event('review_block', ms=0)
            add('review_blocks')


@safe
def window(region, track):
    if not _active:
        return
    a, b = round(region['start'] * 16000), round(region['end'] * 16000)
    key = (str(track), a, b, region['reader']['id'], region.get('language'),
           *(bool(region.get(k)) for k in ('no_vad', 'independent_languages', 'align_language')))
    with _active.lock:
        add('windows')
        add('audio_ms', (b-a)//16)
        track_id = str(track)
        if b > a and len(_active.windows) < 50000:
            delta = insert_span(_active.spans.setdefault(track_id, []), a, b)
            _active.unique_samples += delta
            _active.a['metrics']['unique_audio_ms'] = _active.unique_samples // 16
        elif len(_active.windows) >= 50000:
            _active.a['metrics'].pop('unique_audio_ms', None)
        if key in _active.windows:
            add('repeated')
        elif len(_active.windows) < 50000:
            _active.windows.add(key)
        else:
            add('untracked')


def insert_span(spans, a, b):
    # Sorted, disjoint half-open intervals. Return newly covered samples.
    from bisect import bisect_left
    i = bisect_left(spans, (a,))
    if i and spans[i-1][1] >= a:
        i -= 1
    j, covered = i, 0
    while j < len(spans) and spans[j][0] <= b:
        x, y = spans[j]
        a, b = min(a, x), max(b, y)
        covered += y-x
        j += 1
    spans[i:j] = [(a, b)]
    return b-a-covered


@safe
def request_time(started, ended):
    meter = _active
    if meter and ended >= started:
        with meter.lock:
            a, b = int(started*1000), int(ended*1000)
            meter.add('http_ms', (ended-started)*1000)
            if len(meter.http_intervals) < 50000:
                meter.add('http_active_ms', insert_span(meter.http_intervals, a, b))
            else:
                meter.a['metrics'].pop('http_active_ms', None)


@safe
def service_result(data, client_start=None):
    # Never retain the raw reply, a service identifier, or arbitrary keys.
    meter = _active
    if not meter or not isinstance(data, dict) or data.get('schema') != 'subsynq.service_perf/1':
        return
    if data.get('service') != 'qwen-asr' or data.get('device') not in ('cpu', 'cuda'):
        return
    if data.get('route') == '/specialist/parakeet-en-v2':
        prefix = 'svc_parakeet_'
    elif data.get('route') in ('/identify', '/transcribe'):
        prefix = 'svc_qwen_'
    else:
        return
    with meter.lock:
        meter.add(prefix + data['device'])
        if type(data.get('process_start')) is bool:
            meter.add(prefix + 'starts', int(data['process_start']))
        for key in ('asr', 'aligner', 'parakeet'):
            loaded = (data.get('loads') or {}).get(key)
            if type(loaded) is bool:
                meter.add(prefix + key + '_loads', int(loaded))
        for key in ('audio','service','startup_exit','load','read','decode','aligner','transcribe'):
            value = data.get('audio_ms') if key == 'audio' else (data.get('ms') or {}).get(key)
            if type(value) in (int,float) and 0 <= value <= 86400000:
                meter.add(prefix + key + '_ms', round(value))
                if key == 'service' and client_start is not None:
                    outside = milliseconds(client_start) - round(value)
                    if outside >= 0:
                        meter.add(prefix + 'outside_ms', outside)
        metrics = meter.a['metrics']
        memory = data.get('memory') or {}
        for source in ('cgroup_before','cgroup_after','cuda'):
            fields = ('allocated_bytes','reserved_bytes') if source == 'cuda' else ('current_bytes','anon_bytes','file_bytes')
            for key in fields:
                value = (memory.get(source) or {}).get(key)
                if type(value) is int and 0 <= value < 2**60:
                    name = prefix + key
                    metrics[name] = max(metrics.get(name,0), value)


@contextmanager
def service_window(model, region):
    # qwen() releases Whisper and prepares the runtime before the service
    meter = _active
    if not meter:
        yield
        return
    previous = getattr(meter.local, 'service', None)
    meter.local.service = (model, region)
    try:
        yield
    finally:
        meter.local.service = previous


@contextmanager
def service_stage():
    pair = getattr(_active.local, 'service', None) if _active else None
    model, audio = pair or ('', None)
    with stage('decode', model, kind='qwen', audio=audio):
        yield


def label(model):
    name = str(model).lower()
    # Resolve specialists before substring matching, e.g. French large-v3.
    from language_readers import READERS, SPANISH_MEXICAN
    for reader in (*READERS.values(), SPANISH_MEXICAN):
        if model and model in (reader.get('name'), reader.get('local_path')):
            code = reader['id'].replace('-', '_')
            if re.fullmatch('[a-z0-9_]{1,24}', code):
                return {'kb_swedish':'swedish', 'nb_norwegian':'nb_whisper',
                        'parakeet_en_v2':'parakeet'}.get(code, code)
    for part, key in [('qwen', 'qwen'), ('nb-whisper', 'nb_whisper'), ('large-v3', 'large_v3'), ('large-v2', 'large_v2'),
                      ('swedish', 'swedish'), ('kb-whisper', 'swedish'), ('parakeet', 'parakeet')]:
        if part in name:
            return key
    return 'other' if name else ''


@contextmanager
def stage(phase, model='', kind=None, *, audio=None):
    meter = _active
    if not meter:
        yield
        return
    old = meter.a['phase']
    change(phase)
    started = time.monotonic_ns()
    completed = False
    try:
        yield
        completed = True
    finally:
        with suppress(Exception):
            ms = milliseconds(started)
            key = label(model)
            if kind == 'loads' and key:
                previous = getattr(meter, 'last_reader', None)
                meter.add('whisper_switches', int(bool(previous and previous != key)))
                meter.last_reader = key
            if kind:
                add(kind)
                if key and kind != 'qwen':
                    add(key + '_' + kind)
            if key:
                add(key + '_' + phase + '_ms', ms)
            if completed and audio is not None and key:
                add(key + '_audio_ms', (audio['end']-audio['start'])*1000)
                add(key + '_window_ms', ms)
            if kind == 'qwen':
                add('qwen_ms', ms)
            # Preserve which part of the read needed this model, even after
            # detailed events roll out of the bounded history.
            if key and phase in ('load', 'decode'):
                add(f'{key}_{old}_{phase}_ms', ms)
            meter.event(kind or phase, key, ms, parent=old if phase in ('load', 'decode') else None)
        change(old)


def timed(phase):
    def decorate(fn):
        @wraps(fn)
        def timed_call(*args, **kwargs):
            if not _active:
                return fn(*args, **kwargs)
            with stage(phase):
                return fn(*args, **kwargs)
        return timed_call
    return decorate


@safe
def milestone(key):
    if _active:
        with _active.lock:
            _active.a['metrics'].setdefault(key, milliseconds(_active.start))
