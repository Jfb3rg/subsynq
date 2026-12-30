from contextlib import closing, contextmanager, suppress
from datetime import datetime, timezone
from functools import partial, wraps
import hashlib
from itertools import count
import json
import load_policy
import os
from pathlib import Path
import performance_writer
import pressure_monitor
import re
import sqlite3
import tempfile
import threading
import time

_active = None
_unsettled = {}      # (database, job id) -> (report, start, claim) of an ended attempt whose report lacks its outcome
_restarts = {}       # facts of a restart that the storage could not take yet
UNSETTLED, RESTARTS = 256, 8
LIMIT = 256 * 1024
TERMINAL = ('completed', 'failed', 'quality_failed', 'cancelled')
_writer = performance_writer.Writer()
_positions = performance_writer.Positions()
_generations = count(1)     # one per measured attempt in this process


def utc():
    return datetime.now(timezone.utc)


def milliseconds(start):
    return (time.monotonic_ns() - start) // 1_000_000


def memory(root=Path('/sys/fs/cgroup'), host=Path('/proc/meminfo')):
    result = {}
    for key, name in [('current', 'current'), ('peak', 'peak'), ('limit', 'max')]:
        with suppress(OSError, ValueError):
            result[key] = int((root / ('memory.' + name)).read_text())
    for name, keys in [('stat', ('anon', 'file', 'inactive_file')), ('events', ('oom', 'oom_kill'))]:
        with suppress(OSError, ValueError):
            for line in (root / ('memory.' + name)).read_text().splitlines():
                key, value = line.split()
                if key in keys:
                    result[key] = int(value)
    with suppress(OSError, ValueError, IndexError):
        for line in host.read_text().splitlines():
            if line.startswith('MemTotal:'):
                result['total'] = int(line.split()[1]) * 1024
            if line.startswith('SwapFree:'):
                result['swap_free'] = int(line.split()[1]) * 1024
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
        return False
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(raw)
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)
    return True


def snapshot(data):
    """A consistent copy, taken under the measurement lock. Encoding and storage happen later."""
    return dict(data, attempts=[{key: dict(value) if isinstance(value, dict) else list(value) if isinstance(value, list) else value
                                 for key, value in attempt.items()} for attempt in data['attempts']])


def notice(status, job_id, reason):
    """Lost reports are also visible in the worker's log. Codes and numbers only."""
    with suppress(Exception):
        print(json.dumps({'event': 'performance_report', 'status': status, 'job_id': job_id, 'reason': reason}), flush=True)


def fingerprint(owner):
    """The claim that measured an attempt, as a number the report can hold. None without a known owner."""
    return int(hashlib.sha256(owner.encode()).hexdigest()[:15], 16) if isinstance(owner, str) and owner else None


def current_claim(db, job_id):
    """The claim that has the job now, 0 when nobody has it, None when the database does not know."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='subtitle_attempts'").fetchone():
        return None
    row = db.execute('SELECT owner FROM subtitle_attempts WHERE job_id=?', (job_id,)).fetchone()
    return (fingerprint(row[0]) or 0) if row else None


def owned(claim, current):
    """Whether the job is still in the claim that measured the attempt. None when either side is unknown."""
    return None if not claim or current is None else claim == current


def reading(database, timeout=1):
    """Never creates a missing database."""
    return closing(sqlite3.connect(Path(database).absolute().as_uri() + '?mode=ro', timeout=timeout, uri=True))


def job_state(database, data, claim):
    """'gone' only when the database says that this installation no longer has the job, 'busy' when it gives no answer.
    Otherwise 'own' or 'other' for the claim, or 'unknown' when there is no claim to compare."""
    try:
        with reading(database, 0.2) as db:
            if (identity(db) != data['instance']
                    or db.execute('SELECT 1 FROM subtitle_jobs WHERE id=?', (data['job_id'],)).fetchone() is None):
                return 'gone'
            return {True: 'own', False: 'other', None: 'unknown'}[owned(claim, current_claim(db, data['job_id']))]
    except Exception:
        return 'busy'


def moment(attempt):
    return datetime.fromisoformat(attempt['started_at'])


def prior_attempt(saved):
    """The first attempt of the job, as the second one keeps it. It ended without an outcome unless it has a stored one."""
    prior = saved['attempts'][0]
    if prior['number'] == 1:
        return prior if prior['outcome'] in TERMINAL else dict(prior, outcome='interrupted')


def store(path, data, generation, sequence, database=None, claim=None):
    """Writer thread only: check the report on disk again, then replace it. True when it was replaced, False when the
    report belongs to something else. An error means that the storage could not take it."""
    last = data['attempts'][-1]
    final = last['outcome'] != 'running'
    if _positions.stale(path, generation, sequence, final):
        return False
    with performance_writer.exclusive(path.parent):
        state = job_state(database, data, claim) if database else 'unknown'
        if state == 'gone':
            return False
        saved = None
        with suppress(ValueError, KeyError, TypeError, AttributeError):
            saved = read(path, data['job_id'], data['instance'])
        current = saved['attempts'][-1] if saved else {}
        if (current.get('number'), current.get('started_at')) == (last['number'], last['started_at']):
            # The report is still this attempt's own, whoever has the job by now.
            if current['outcome'] != 'running' and last['outcome'] not in TERMINAL:
                return False
        elif not _positions.first(path, generation) or state == 'other':
            # Only the attempt that wrote the report may go on writing it. A removed report stays removed.
            return False
        elif state == 'busy':
            raise performance_writer.Busy('the owner of the job is not known')
        elif state == 'unknown' and (not saved and os.path.lexists(path)
                                     or saved and moment(last) <= moment(current) <= utc()):
            # Without a claim to compare, a report from a later attempt stays. A start in the future proves nothing.
            return False
        if last['number'] == 2:
            # The end of the first attempt may have reached the disk after the second one had started.
            with suppress(Exception):
                prior = prior_attempt(saved)
                known = data['attempts'][0]
                if prior and (known is last and moment(prior) <= moment(last) or known['started_at'] == prior['started_at']
                              and known['updated_at'] < prior['updated_at']):
                    data = dict(data, attempts=[prior, last])
        if not write(path, data):
            raise OSError('the report cannot be stored')
    _positions.store(path, generation, sequence, final)
    return True


def close(path, job_id, instance, started, decide):
    """Give the last attempt the outcome that `decide` finds, if the report still ends with the attempt that began at `started`."""
    with performance_writer.exclusive(path.parent):
        data = read(path, job_id, instance)
        last = data['attempts'][-1] if data else {}
        outcome = decide(last) if data and last['started_at'] == started else None
        if not outcome or outcome == last['outcome']:
            return False
        if last['outcome'] == 'running' and outcome in TERMINAL and len(last['metrics']) < 512:
            last['metrics']['report_final_lost'] = 1        # the outcome is known, the last measurements are not
        last['outcome'] = outcome
        if not write(path, data):
            raise OSError('the report cannot be stored')
        return True


# Snapshot the effective trial variants once per attempt. Numeric, bounded

TRIALS = {
    'defer': ('DEFER_PRIMARY', ('1', 'handoff')),
    'unread': ('REUSE_UNREAD', ('reuse', '1', 'shadow')),
    'service': ('REUSE_SERVICE', ('both', 'align', 'identify')),
    'prefix': ('TEXT_PREFIX', ('instructions', '1', 'passage')),
    'review': ('REVIEW_TRIAL', ('brief', 'source')),
    'short': ('SHORT_FORM', ('1',)),
    'gap': ('GAP_INDEX', ('1',)),
}


def trial_settings(env):
    values = {'trial_schema': 1}
    for key, (option, choices) in TRIALS.items():
        raw = env.get('SUBSYNQ_' + option, '0')
        if key in ('review', 'gap', 'unread'):
            raw = raw.strip()
        if key in ('review', 'unread'):
            raw = raw.lower()
        values['trial_' + key] = choices.index(raw) + 1 if raw in choices else 0
    for key in ('reader_groups', 'label_groups', 'repair_batch'):
        option = 'SUBSYNQ_' + key.upper()
        if option in env:
            raw = env[option]
            values['trial_' + key] = int((raw.strip() if key == 'repair_batch' else raw) == '1')
    return values


def sample_trials(metrics, mem, interval):
    metrics['trial_gap_ms'] = max(metrics.get('trial_gap_ms', 0), interval)
    for name in ('anon', 'file'):
        value = mem.get(name)
        if type(value) is int and value >= 0:
            key = 'trial_' + name + '_bytes'
            metrics[key] = max(metrics.get(key, 0), value)
    current, limit, available = (mem.get(key) for key in ('current', 'limit', 'available'))
    if type(current) is int and current >= 0:
        metrics['trial_samples'] = metrics.get('trial_samples', 0) + 1
        if type(limit) is int and limit > 0:
            room = max(0, limit - current)
            key = 'trial_headroom_bytes'
            metrics[key] = min(metrics.get(key, room), room)
            if type(available) is int and available >= 0:
                metrics.setdefault('trial_low_memory', 0)
            if room < max(512 * 1024**2, limit // 10):
                metrics['trial_low_memory'] = 1
    if type(available) is int and 0 <= available < 1024**3:
        metrics['trial_low_memory'] = 1


class Meter:
    def __init__(self, path, instance, job, number, version, device='cpu', database=None):
        self.path = path
        self.database = database
        self.claim = fingerprint(job.get('_owner'))
        self.missed = 0         # snapshots the storage never took
        self.generation = next(_generations)
        self.sequence = 0
        self.lock = threading.RLock()
        self.local = threading.local()
        self.owner = threading.get_ident()
        self.stop = threading.Event()
        self.ids, self.windows = set(), set()
        self.spans = {}
        self.unique_samples = 0
        self.http_intervals = []
        self.operation_intervals = []
        self.text_ids = {}
        self.release_reason = 'other'
        self.serial = device in ('cpu', 'cuda')
        self.unknown_load = False
        self.last_http_end = 0
        self.last_reader = ''
        self.last_track = ''
        self.op_spans = {}
        self.min_available = None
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
                prior = prior_attempt(read(path, job['id'], instance))
                if prior:
                    self.data['attempts'].append(prior)
        self.data['attempts'].append(self.a)

        # Older reports lack the marker; the view shows their totals as combined.
        self.a['metrics']['op_split'] = OPERATIONS_VERSION
        self.a['metrics'].update(trial_settings(os.environ))
        if self.claim:
            self.a['metrics']['draft_claim'] = self.claim       # binds the report to the claim, not shown in the view
        if setup is not None:
            self.add('dispatch_ms', setup)
        self.pressure = pressure_monitor.Monitor(self)
        if self.pressure.mode == 'off':
            self.pressure = None
        self.initial = memory()
        self.tick('setup', True)

    def sample(self):
        while not self.stop.wait(1):
            with suppress(Exception):
                self.tick(save=milliseconds(self.saved) >= 5000)

    def add(self, key, value=1):
        with self.lock:
            metrics = self.a['metrics']
            # Keep room for core totals, release reasons and direct assignments.
            core = (key in ('work_active_ms','work_partial','load_ms','prompt_ms','eval_ms','eval_tokens','calls','http') or
                    key.startswith('ml_') and ('_release_' in key or key.endswith(('_starts','_load_ms','_reused')))
                    or key.startswith(('trial_', 'risk_', 'draft_')) or op_total(key))
            # Reserve two totals per phase, even when the detail ring is full.
            cap = 485 - 2 * len(PHASE_CODES) if core else 400 if key.startswith(('ml_', 'svc_')) or op_field(key) else 340
            if key not in metrics and len(metrics) >= cap:
                metrics['metrics_dropped'] = metrics.get('metrics_dropped', 0) + 1
                self.serial = False
                return
            metrics[key] = metrics.get(key, 0) + max(0, int(value))

    def event(self, kind, model='', ms=0, *, parent=None):
        with self.lock:
            events = self.a['events']
            # Maintain phase totals independently of the bounded detail ring.
            phase = parent or self.a['phase']
            if phase not in PHASE_CODES:
                phase = 'other'
            metrics = self.a['metrics']
            for field, amount in (('count', 1), ('ms', ms)):
                name = f'events_{phase}_{field}'
                metrics[name] = metrics.get(name, 0) + max(0, int(amount))
            if len(events) >= 64:
                events.pop(0)
                self.a['dropped'] += 1
                self.a['metrics']['events_dropped'] = self.a['dropped']
            events.append(dict(at_ms=milliseconds(self.start), phase=phase,
                               kind=kind, model=model, ms=ms))

    def tick(self, phase=None, save=False, release=None):
        data = None
        with self.lock:
            if self.stop.is_set() and threading.get_ident() != self.owner:
                return
            a = self.a
            elapsed = milliseconds(self.start)
            old = a['phase']
            interval = max(0, elapsed - a['elapsed_ms'])
            a['phases'][old] = a['phases'].get(old, 0) + elapsed - a['elapsed_ms']
            a.update(elapsed_ms=elapsed, updated_at=utc().isoformat())
            mem = memory()
            for key in ('oom', 'oom_kill'):
                if key in mem and key in self.initial:
                    mem[key] = max(0, mem[key] - self.initial[key])
                else:
                    mem.pop(key, None)
            sample_trials(a['metrics'], mem, interval)
            state = a['memory']
            for key in ('current', 'peak', 'limit', 'available', 'anon', 'file', 'oom', 'oom_kill'):
                state[key] = mem.get(key)
            if release:
                state[release] = mem.get('current')
                if release == 'before_release':
                    state['after_release'] = None
            if 'available' in mem:
                self.min_available = min(mem['available'], self.min_available if self.min_available is not None else mem['available'])
                a['metrics']['host_min_available_bytes'] = self.min_available
            if 'current' in mem:
                state['observed'] = max(state.get('observed', 0), mem['current'])
                a['peaks'][old] = max(a['peaks'].get(old, 0), mem['current'])
            if self.pressure:
                with suppress(Exception):
                    self.pressure.tick(elapsed, mem)
            if phase:
                a['phase'] = phase
            if save:
                self.saved = time.monotonic_ns()
                self.sequence += 1
                if self.missed:
                    a['metrics']['report_missed'] = self.missed
                data, sequence = snapshot(self.data), self.sequence
                if self.pressure:
                    with suppress(Exception):
                        self.pressure.export(data['attempts'][-1]['metrics'])
        if data:
            self.submit(data, sequence)

    def submit(self, data, sequence):
        """Outside the lock. Only the job's own thread waits, and only for a limited time."""
        path, generation, database, claim = self.path, self.generation, self.database, self.claim
        final = data['attempts'][-1]['outcome'] != 'running'

        def lost(reason):
            self.missed += 1
            if final:
                notice('outcome_lost', data['job_id'], reason)
                remember(database, data['job_id'], path, data['attempts'][-1]['started_at'], claim)
        task = _writer.submit(('report', path, generation), lambda: store(path, data, generation, sequence, database, claim),
                              sequence=sequence, keep=final, lost=lost)
        if threading.get_ident() == self.owner:
            _writer.wait(task, performance_writer.FINAL_WAIT if final else performance_writer.PHASE_WAIT, always=final)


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
    _unsettled.pop((str(database), job['id']), None)
    _active = Meter(path, instance, job, number, version, device, database)
    threading.Thread(target=_active.sample, daemon=True).start()
    if _active.pressure:
        _active.pressure.start()


def remember(database, job_id, path, started, claim):
    """The report of an ended attempt lacks its outcome. The job in the database has it, or will have it."""
    if not database:
        return
    key = str(database), job_id
    known = _unsettled.get(key)
    if not known or known[1] <= started:
        _unsettled.pop(key, None)
        _unsettled[key] = path, started, claim
    while len(_unsettled) > UNSETTLED:
        with suppress(StopIteration, KeyError, RuntimeError):
            old = next(iter(_unsettled))
            del _unsettled[old]
            notice('outcome_unsettled', old[1], 'full')
    _writer.later(recover)


def recover():
    """Writer thread only: settle what was lost earlier. True while something remains."""
    for waiting, action in ((_restarts, lambda key: _restarts[key]()), (_unsettled, lambda key: _settle(*key))):
        for key in list(waiting):
            try:
                action(key)
            except (OSError, sqlite3.Error) as error:
                saved = waiting.pop(key, None)
                if saved:
                    waiting[key] = saved        # another report goes first next time
                if isinstance(error, (performance_writer.Busy, sqlite3.Error)):
                    return True                 # each further try would only wait again
            except Exception:
                waiting.pop(key, None)          # cannot be settled by trying again
            else:
                if waiting is _restarts:
                    waiting.pop(key, None)
    return bool(_restarts or _unsettled)


@safe
def settle(database, job_id):
    """The queue could not take the outcome when the attempt ended. Now it has one: give the same attempt that outcome."""
    if (str(database), job_id) in _unsettled:
        task = _writer.submit(('settle', str(database), job_id), lambda: _settle(database, job_id), keep=True,
                              lost=lambda reason: _writer.later(recover))
        _writer.wait(task, performance_writer.FINAL_WAIT)


def _settle(database, job_id):
    key = str(database), job_id
    saved = _unsettled.get(key)
    if not saved:
        return
    path, started, claim = saved
    with reading(database) as db:
        instance = identity(db)
        row = db.execute('SELECT status FROM subtitle_jobs WHERE id=?', (job_id,)).fetchone()
        own = owned(claim, current_claim(db, job_id))
    if row and own is not False and row[0] not in TERMINAL:
        return

    def decide(last):
        if own is False or claim and own is None:
            # The status belongs to another claim, or nobody knows to which one.
            return 'interrupted' if own is False and last['outcome'] == 'running' else None
        return row[0] if last['outcome'] in ('running', 'interrupted', 'unknown') else None
    if row and close(path, job_id, instance, started, decide):
        notice('outcome_settled', job_id, 'database')
    if _unsettled.get(key) == saved:
        _unsettled.pop(key, None)
    return True


@safe
def reconcile(config, database, interrupted=(), numbers=None):
    """`numbers` is given after a restart: the attempt each interrupted job was in, None when that is not certain."""
    if not enabled():
        return
    interrupted, numbers = frozenset(interrupted), None if numbers is None else dict(numbers)
    # A restart carries facts of its own and is kept. Plain pruning may be replaced or dropped.
    key = ('reconcile', str(config), str(database), interrupted, None if numbers is None else frozenset(numbers.items()))
    run, lost = partial(_reconcile, config, database, interrupted, numbers, utc()), None
    if numbers is not None:
        def lost(reason):
            notice('restart_lost', None, reason)
            _restarts[key] = run
            while len(_restarts) > RESTARTS:
                _restarts.pop(next(iter(_restarts)), None)
            _writer.later(recover)
    task = _writer.submit(key, run, keep=numbers is not None, lost=lost)
    _writer.wait(task, performance_writer.FINAL_WAIT)


def restart_outcome(last, status, own, interrupted, number, since):
    """What a restart proves about the last measured attempt. None leaves the report as it is.

    `own` tells whether the job is still in the claim that measured it. Only then is the job's status its outcome."""
    running = last['outcome'] == 'running'
    if last['outcome'] in TERMINAL:
        return None
    if own is False:
        return 'interrupted' if running else None       # the restart or a later claim took the job from it
    if own:
        return status if status in TERMINAL else None   # an unfinished job in this very claim is alive
    if moment(last) >= since:
        return None                                     # began after the restart
    if last['metrics'].get('draft_claim'):
        return 'unknown' if running else None           # measured by a claim the database has no trace of
    # Reports from before 0.8.588 name no claim.
    if not interrupted:
        return status if running and status in TERMINAL else None
    # Only a verified publication or a cancellation is an outcome of the attempt itself.
    outcome = status if status in ('completed', 'cancelled') else 'interrupted'
    if last['number'] == number:
        return outcome if running or outcome != 'interrupted' else None
    if not running:
        return None
    # An uncertain attempt may be an earlier one. A later attempt than the reported one leaves the reported one interrupted.
    return outcome if outcome == 'interrupted' else 'unknown' if number is None else 'interrupted'


def _reconcile(config, database, interrupted, numbers, since):
    if numbers is None and (_unsettled or _restarts):
        recover()
    base, failed = folder(config), None
    with closing(sqlite3.connect(database, timeout=1)) as db:
        instance = identity(db)
        finished = []
        for path in base.glob('job-*.json'):
            try:
                number = int(re.fullmatch(r'job-([1-9][0-9]{0,18})\.json', path.name)[1])
                status, updated = db.execute('SELECT status,updated_at FROM subtitle_jobs WHERE id=?', (number,)).fetchone()
                if status in TERMINAL:
                    finished.append((updated, number, path))
                data = read(path, number, instance) if numbers is not None else None
                if data:
                    current = current_claim(db, number)

                    def decide(last):
                        return restart_outcome(last, status, owned(last['metrics'].get('draft_claim'), current),
                                               number in interrupted, numbers.get(number), since)
                    last = data['attempts'][-1]
                    if decide(last) not in (None, last['outcome']):
                        close(path, number, instance, last['started_at'], decide)
            except (performance_writer.Busy, sqlite3.Error):
                raise
            except OSError as error:
                failed = error
            except Exception:
                continue            # not a report this version can judge
        for _, number, path in sorted(finished, reverse=True)[100:]:
            try:
                # The same lock as every write: nothing can change between the check and the removal.
                with performance_writer.exclusive(base):
                    report = read(path, number, instance)
                    if report:
                        from job_performance import validate
                        validate(report)
                        # The job may have been started again while earlier reports were handled.
                        status = db.execute('SELECT status FROM subtitle_jobs WHERE id=?', (number,)).fetchone()
                        if status and status[0] in TERMINAL and identity(db) == instance:
                            path.unlink(missing_ok=True)
            except performance_writer.Busy:
                raise
            except Exception:
                continue
    if failed:
        raise failed
    return True


@safe
def finish(database):
    global _active
    meter, _active = _active, None
    if not meter:
        return
    meter.stop.set()
    if meter.pressure:
        meter.pressure.stopped.set()
    outcome, own = 'unknown', None
    with suppress(Exception), closing(sqlite3.connect(database, timeout=1)) as db:
        status = db.execute('SELECT status FROM subtitle_jobs WHERE id=?', (meter.data['job_id'],)).fetchone()[0]
        current = current_claim(db, meter.data['job_id'])
        if identity(db) == meter.data['instance'] and not (meter.claim and current is None):
            own = owned(meter.claim, current)
            # The status of a later claim is not the outcome of this attempt.
            outcome = status if status in TERMINAL and own is not False else 'interrupted'
    with meter.lock:
        meter.a['outcome'] = outcome
        total = meter.a['phases'].get('load',0) + sum(meter.a['metrics'].get(k, 0) for k in
                ('svc_qwen_load_ms', 'svc_parakeet_load_ms', 'load_ms'))
        if (meter.serial and not meter.unknown_load and total <= milliseconds(meter.start)
                and not meter.a['metrics'].get('metrics_dropped')):
            meter.a['metrics']['load_serial'] = 1
    if outcome not in TERMINAL and own is not False:
        remember(database, meter.data['job_id'], meter.path, meter.a['started_at'], meter.claim)
    meter.tick(save=True)
    reconcile(meter.path.parent.parent, database)

@safe
def add(key, value=1):
    if _active:
        _active.add(key, value)


@safe
def draft_value(key, value):
    """Keep terminal and first-fault codes after the event ring has wrapped."""
    meter = _active
    if meter and key.startswith('draft_') and type(value) is int and value >= 0:
        with meter.lock:
            metrics = meter.a['metrics']
            if key in metrics or len(metrics) < 485 - 2 * len(PHASE_CODES):
                metrics[key] = value


@safe
def highest(key, value):
    _extreme(key, value, max)


@safe
def lowest(key, value):
    _extreme(key, value, min)


def _extreme(key, value, pick):
    meter = _active
    if not meter or type(value) is not int or value < 0 or not key.endswith('_bytes'):
        return
    with meter.lock:
        metrics = meter.a['metrics']
        if key not in metrics and len(metrics) >= 400:
            metrics['metrics_dropped'] = metrics.get('metrics_dropped', 0) + 1
            meter.serial = False
            return
        metrics[key] = pick(metrics[key], value) if key in metrics else value


@safe
def evidence_problem(model, reason):
    if _active:
        code = re.sub('[^a-z0-9_]', '_', model.lower())[:48]
        _active.event('evidence_' + reason, code)


@safe
def media(key, seconds):
    meter = _active
    if (meter and key in ('media_container_ms', 'media_track_ms') and type(seconds) in (int, float)
            and 0 < seconds <= 7 * 86400):
        with meter.lock:
            metrics = meter.a['metrics']
            if key not in metrics and len(metrics) < 485 - 2 * len(PHASE_CODES):
                metrics[key] = round(seconds * 1000)


@safe
def change(phase, release=None):
    if _active and threading.get_ident() == _active.owner:
        _active.tick(phase, True, release)


@safe
def cleanup(status):
    if _active:
        if status == 'unknown':
            _active.release_reason = 'end'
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
def switching():
    if _active and _active.release_reason == 'other':
        _active.release_reason = 'switch'


@safe
def release(reason, *, llm=False):
    if _active:
        if llm and reason == 'slow':
            _active.release_reason = 'speed'
        if not llm:
            cause = {'close':'end','switch':'switch','qwen':'switch','model_reuse_paused':'pause',
                     'model_reuse_error':'error','model_reuse_budget':'memory'}.get(reason, 'other')
            _active.add(f'ml_{group(_active.last_reader)}_release_{cause}')
        _active.event('release_' + reason, 'ollama' if llm else getattr(_active, 'last_reader', ''))


@safe
def ollama(result, model=None):
    llm_observed(result)
    if _active and isinstance(result, dict):
        phase = _active.a['phase']
        # A nonzero load_duration includes engine dispatch even on a warm
        # request. Never count that as a confirmed model start.
        family = 'gemma' if 'gemma' in str(model).lower() else 'other'
        if result.get('done_reason') == 'unload':
            add('ml_' + family + '_release_' + getattr(_active, 'release_reason', 'end'))
            _active.release_reason = 'other'
            return
        if type(result.get('weights_loaded')) is bool:
            add('ml_' + family + ('_starts' if result['weights_loaded'] else '_reused'))
        if type(result.get('load_duration')) is int and result['load_duration'] >= 0:
            add('ml_' + family + '_load_ms', result['load_duration'] // 1000000)
        else:
            _active.unknown_load = True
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
        _active.last_track = track_id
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
            if a < meter.last_http_end or threading.get_ident() != meter.owner:
                meter.serial = False
            meter.last_http_end = max(b, meter.last_http_end)
            meter.add('http_ms', (ended-started)*1000)
            if len(meter.http_intervals) < 50000:
                meter.add('http_active_ms', insert_span(meter.http_intervals, a, b))
            else:
                meter.a['metrics'].pop('http_active_ms', None)


@safe
def service_result(data, client_start=None):
    # Never retain the raw reply, a service identifier, or arbitrary keys.
    meter = _active
    service_observed(data, client_start)
    if meter and client_start is not None and (not isinstance(data, dict) or data.get('schema') != 'subsynq.service_perf/1'):
        meter.unknown_load = True
    if not meter or not isinstance(data, dict) or data.get('schema') != 'subsynq.service_perf/1':
        return
    if data.get('service') != 'qwen-asr' or data.get('device') not in ('cpu', 'cuda'):
        return
    if client_start is not None:
        service_coverage(data, client_start)
    if data.get('route') == '/specialist/parakeet-en-v2':
        prefix = 'svc_parakeet_'
    elif data.get('route') in ('/identify', '/transcribe', '/languages', '/align'):
        prefix = 'svc_qwen_'
    else:
        return
    with meter.lock:
        service_models(meter, data)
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
def service_window(model, region, operation=None):
    # qwen() releases Whisper and prepares the runtime before the service
    # timer. Only attribute the actual service interval to this window.

    # the physical call inside it does, and an inner declaration refines it.
    meter = _active
    if not meter:
        yield
        return
    previous = getattr(meter.local, 'service', None)
    meter.local.service = (model, region)
    try:
        with declare(operation, model, region):
            yield
    finally:
        meter.local.service = previous


@contextmanager
def service_stage():
    pair = getattr(_active.local, 'service', None) if _active else None
    model, audio = pair or ('', None)
    with _frame('service'):
        with stage('decode', model, kind='qwen', audio=audio):
            yield


#
# One physical model request is one frame. A frame is opened by the
# innermost place that knows a request is made: SequentialASRModels.qwen
# (service_stage), qwen_request_json/call_ollama (service_call) or a local
# decode (stage('decode')). A frame opened while another frame is active on
# the same thread joins it, so a request is counted once however many
# wrappers it passes. `operation()`/`service_window()` only describe the work;
# a declaration inside an open frame refines that frame (innermost wins), and
# two different inner declarations in one frame make it 'combined'.

OPERATIONS_VERSION = 1
OPERATIONS = ('asr', 'lid', 'align', 'review', 'unknown', 'combined')
OP_TOTALS = ('calls', 'completed', 'failed', 'cancelled', 'ms', 'audio_ms')
OP_FIELDS = OP_TOTALS + ('requests', 'unsent', 'unique_audio_ms', 'repeat_audio_ms', 'untracked_audio_ms',
                         'cache', 'worker', 'service', 'cloud', 'service_ms', 'loads', 'load_ms', 'reuses',
                         'load_unknown')
# Fallback when nobody declared the operation. One request to /transcribe
# reads and aligns inseparably; /identify returns language and text.
ROUTE_OPERATIONS = (('/specialist/parakeet-en-v2', 'asr'), ('/transcribe', 'combined'),
                    ('/identify', 'combined'), ('/languages', 'lid'), ('/align', 'unknown'))
# Requests that run no model operation. Never counted, never inherit one.
HOUSEKEEPING = ('/unload', '/health', '/ready', '/status', '/load', '/release')
CANCELLED = frozenset(('JobCancelled', 'ModelPaused', 'KeyboardInterrupt', 'SystemExit', 'GeneratorExit'))
# Ordered: specific names first (e.g. the Tamil CTC aligner before any 'aligner').
OP_MODELS = (('ctc-tamil', 'ctc_tamil'), ('vakyansh', 'ctc_tamil'), ('ctc-spanish-mx', 'ctc_spanish_mx'),
             ('qwen3-tamil', 'qwen_tamil'), ('forcedaligner', 'qwen3_aligner'), ('qwen3-aligner', 'qwen3_aligner'),
             ('voxlingua', 'voxlingua'), ('gemma', 'gemma'), ('sensevoice', 'sensevoice_chinese'),
             ('combined', 'combined'))


def op_total(key):
    parts = key.split('_', 2)
    return key == 'op_split' or (len(parts) == 3 and parts[0] == 'op' and parts[1] in OPERATIONS
                                 and parts[2] in OP_TOTALS)


def op_field(key):
    parts = key.split('_', 2)
    return len(parts) == 3 and parts[0] == 'op' and parts[1] in OPERATIONS and parts[2] in OP_FIELDS


def _route_operation(route):
    route = str(route or '').split('?')[0].rstrip('/')
    if route.endswith(HOUSEKEEPING):
        return False
    for suffix, op in ROUTE_OPERATIONS:
        if route.endswith(suffix):
            return op
    return None


def _op_model(model):
    name = str(model or '').lower()
    for part, code in OP_MODELS:
        if part in name:
            return code
    with suppress(Exception):
        code = label(model)
        if code and re.fullmatch('[a-z0-9_]{1,24}', code):
            return code
    return 'other' if name else ''


def _intervals(audio):
    items = audio if isinstance(audio, (list, tuple)) else [audio] if audio is not None else []
    result = []
    for item in items[:4096]:
        with suppress(Exception):
            a, b = round(float(item['start']) * 16000), round(float(item['end']) * 16000)
            if 0 <= a < b <= 7 * 86400 * 16000:
                result.append((a, b))
    return result


def _stack(meter):
    local = getattr(meter, 'local', None)
    if local is None:
        return None
    if not hasattr(local, 'ops'):
        local.ops = []
    return local.ops


@contextmanager
def declare(operation=None, model=None, audio=None, *, track=None):
    meter = _active
    stack = None
    with suppress(Exception):
        stack = _stack(meter) if meter else None
    if stack is None:
        yield
        return
    pushed = False
    with suppress(Exception):
        top = stack[-1] if stack else {}
        entry = dict(top)
        if operation is not None:
            entry['op'] = operation if operation in OPERATIONS else 'unknown'
        if model is not None:
            entry['model'] = model
        if audio is not None:
            entry['audio'] = audio
        if track is not None:
            entry['track'] = str(track)
        stack.append(entry)
        pushed = True
        frame = getattr(meter.local, 'frame', None)
        if frame is not None:
            _refine(frame, operation, model, audio, track)
    try:
        yield
    finally:
        if pushed:
            with suppress(Exception):
                stack.pop()


# Public name used by call sites; `declare` stays for service_window.
operation = declare


def _refine(frame, op, model, audio, track):
    if op is not None:
        op = op if op in OPERATIONS else 'unknown'
        if frame['refined_op'] is None:
            frame['refined_op'] = op
        elif frame['refined_op'] != op:
            frame['refined_op'] = 'combined'
    if model is not None:
        if frame['refined_model'] is None:
            frame['refined_model'] = model
        elif _op_model(frame['refined_model']) != _op_model(model):
            frame['refined_model'] = 'combined'
    if audio is not None:
        if frame['refined_audio'] is None:
            frame['refined_audio'] = []
        frame['refined_audio'].extend(_intervals(audio))
    if track is not None:
        frame['track'] = str(track)


@contextmanager
def _frame(location, route=None, *, default=None, model=None, audio=None, phase=None, http=True):
    meter = _active
    local = getattr(meter, 'local', None) if meter else None
    if local is None:
        yield
        return
    current = getattr(local, 'frame', None)
    if current is not None:
        # Joined: the outer frame is the physical request.
        with suppress(Exception):
            if route and not current['route']:
                current['route'] = route
            if model and not current['model']:
                current['model'] = model
        yield
        return
    frame = None
    with suppress(Exception):
        stack = _stack(meter)
        top = stack[-1] if stack else {}
        frame = dict(location=location, route=route, direct=route is not None, default=default, op=top.get('op'), http=http,
                     # The opener's own model/audio is innermost and wins over a declaration.
                     model=model if model else top.get('model'),
                     audio=_intervals(audio if audio is not None else top.get('audio')),
                     track=top.get('track'), phase=phase or meter.a['phase'],
                     refined_op=None, refined_model=None, refined_audio=None, requests=None,
                     observed=False, service_ms=0, loads=0, load_ms=0, reuses=0, unknown=False,
                     started=time.monotonic_ns())
        local.frame = frame
        if meter.pressure:
            frame['maintenance'] = _route_operation(route) is False
            meter.pressure.opened(frame)
    error = None
    try:
        yield
    except BaseException as caught:
        error = caught
        raise
    finally:
        if frame is not None:
            with suppress(Exception):
                local.frame = None
            with suppress(Exception):
                if meter.pressure:
                    meter.pressure.closed(frame, error is not None and type(error).__name__ not in CANCELLED,
                                          cancelled=type(error).__name__ in CANCELLED)
            with suppress(Exception):
                _record(meter, frame, error)


@contextmanager
def service_call(route=None, *, model=None, operation=None, remote=None):
    meter = _active
    if meter and _route_operation(route) is False:
        # Keep maintenance outside any enclosing decode frame.
        previous = getattr(meter.local, 'frame', None)
        meter.local.frame = None
        try:
            with _frame(location='service', route=route, model=model):
                yield
        finally:
            meter.local.frame = previous
        return
    if remote is None:
        remote = False
        with suppress(Exception):
            remote = bool(meter) and str(meter.a.get('device', '')).startswith('cloud')
    location = 'cloud' if remote else 'service'
    with declare(operation) if operation is not None else _nothing():
        with _frame(location, route, model=model):
            yield


@contextmanager
def _nothing():
    yield


@safe
def service_attempt():
    meter = _active
    frame = getattr(getattr(meter, 'local', None), 'frame', None) if meter else None
    if meter:
        # From now on a service frame without an attempt really sent nothing.
        meter.attempt_hook = True
    if frame is not None:
        frame['requests'] = (frame['requests'] or 0) + 1
        if meter.pressure:
            meter.pressure.sent(frame)


@safe
def cache_hit(op=None):
    meter = _active
    if not meter:
        return
    meter.add('cache_hits')
    if op is None:
        stack = _stack(meter) or []
        op = stack[-1].get('op') if stack else None
    if op is not None:
        meter.add(f"op_{op if op in OPERATIONS else 'unknown'}_cache")


def _record(meter, frame, error):
    op = frame['refined_op'] or frame['op']
    route_op = _route_operation(frame['route'])
    if route_op is False:
        return                              # housekeeping, e.g. /unload
    if op is None:
        op = route_op or frame['default']
    if op is None and frame['route'] != 'llm':
        return
    requests = frame['requests']
    if requests is None:
        # A local decode is one run. A service frame counts as one request
        # until the worker reports attempts (service_attempt); after that an
        # attempt-less frame stopped before anything was sent.
        requests = 0 if frame['http'] and getattr(meter, 'attempt_hook', False) else 1
    prefix = 'op_' + (op or 'text') + '_'
    if requests == 0:
        meter.add(prefix + 'unsent')
        return
    ms = milliseconds(frame['started'])
    name = type(error).__name__ if error is not None else ''
    outcome = 'completed' if error is None else 'cancelled' if name in CANCELLED else 'failed'
    with meter.lock:
        # A time line of physical requests, including direct witnesses. Do
        # not add nested service timings or times measured on another host.
        # service_stage and stage('decode') already publish their own event.
        if frame['direct']:
            meter.event('op_' + (op or 'text'), _op_model(frame['refined_model'] or frame['model']),
                        ms, parent=frame['phase'])
        if len(meter.operation_intervals) < 50000:
            begin = (frame['started'] - meter.start) // 1000000
            meter.add('work_active_ms', insert_span(meter.operation_intervals, begin, begin + ms))
        else:
            meter.add('work_partial')
        if op is None:
            return  # ordinary text generation has its own counters
        meter.add(prefix + 'calls')
        meter.add(prefix + outcome)
        meter.add(prefix + 'ms', ms)
        meter.add(prefix + frame['location'])
        if frame['http']:
            meter.add(prefix + 'requests', requests)
            if frame['observed']:
                # Only what the engine itself reported; zero values add no key.
                for field in ('service_ms', 'loads', 'load_ms', 'reuses'):
                    if frame[field] > 0:
                        meter.add(prefix + field, frame[field])
            if not frame['observed'] or frame['unknown']:
                meter.add(prefix + 'load_unknown')
        audio = frame['refined_audio'] if frame['refined_audio'] is not None else frame['audio']
        track = frame['track'] if frame['track'] is not None else getattr(meter, 'last_track', '')
        spans = meter.op_spans.setdefault((str(track), op), [])
        for a, b in audio:
            meter.add(prefix + 'audio_ms', (b - a) // 16)
            if sum(len(s) for s in meter.op_spans.values()) < 50000:
                fresh = insert_span(spans, a, b)
                meter.add(prefix + 'unique_audio_ms', fresh // 16)
                if b - a - fresh > 0:
                    meter.add(prefix + 'repeat_audio_ms', (b - a - fresh) // 16)
            else:
                meter.add(prefix + 'untracked_audio_ms', (b - a) // 16)
        phase = frame['phase'] if frame['phase'] in PHASE_CODES else 'other'
        meter.add(prefix + 'in_' + phase)
        meter.add(prefix + 'in_' + phase + '_ms', ms)
        code = _op_model(frame['refined_model'] or frame['model'])
        if code:
            meter.add(prefix + 'by_' + code)


PHASE_CODES = frozenset(("setup", "audio", "language_map", "silero", "asr", "load", "decode", "gaps", "pauses",
                         "timing", "source", "reread", "translate", "review", "repair", "export", "cleanup", "other"))


def service_observed(data, client_start=None):
    with suppress(Exception):
        meter = _active
        local = getattr(meter, 'local', None) if meter else None
        if local is None:
            return
        frame = getattr(local, 'frame', None)
        valid = (isinstance(data, dict) and data.get('schema') == 'subsynq.service_perf/1'
                 and data.get('device') in ('cpu', 'cuda'))
        if frame is None:
            if client_start is None:
                return
            # Direct call outside any frame (worker not yet wrapping it): count
            # the successful reply once, with the route's fallback operation.
            route = data.get('route') if valid else None
            with _frame('cloud' if str(meter.a.get('device', '')).startswith('cloud') else 'service',
                        route if isinstance(route, str) else None, default='unknown'):
                frame = local.frame
                frame['started'] = client_start
                frame['requests'] = 1           # this reply proves one physical request
                _observe(frame, data if valid else None)
            return
        _observe(frame, data if valid else None)


def _observe(frame, data):
    if frame is None:
        return
    if data is None:
        frame['unknown'] = True
        return
    frame['observed'] = True
    value = (data.get('ms') or {}).get('service')
    if type(value) in (int, float) and 0 <= value <= 86400000:
        frame['service_ms'] += round(value)
    if not frame['route'] and isinstance(data.get('route'), str):
        frame['route'] = data['route']
    items = data.get('models')
    if isinstance(items, list) and items:
        for item in items[:4]:
            if not isinstance(item, dict):
                continue
            if item.get('event') == 'reuse':
                frame['reuses'] += 1
            elif item.get('event') == 'load' and item.get('outcome') != 'error':
                frame['loads'] += 1
                duration = item.get('load_ms')
                if type(duration) in (int, float) and 0 <= duration <= 86400000:
                    frame['load_ms'] += round(duration)
                else:
                    frame['unknown'] = True
            else:
                frame['unknown'] = True
    else:
        # Legacy protocol: a loaded flag names a start, not its duration.
        loads = data.get('loads')
        if isinstance(loads, dict) and any(type(v) is bool for v in loads.values()):
            frame['loads'] += sum(v is True for v in loads.values())
            frame['unknown'] = frame['unknown'] or any(v is True for v in loads.values())
        else:
            frame['unknown'] = True


@safe
def llm_observed(result):
    frame = getattr(getattr(_active, 'local', None), 'frame', None) if _active else None
    if frame is None or not isinstance(result, dict) or result.get('done_reason') == 'unload':
        return
    loaded = result.get('weights_loaded')
    if type(loaded) is bool:
        frame['observed'] = True
        if loaded:
            frame['loads'] += 1
            duration = result.get('load_duration')
            if type(duration) is int and duration >= 0:
                frame['load_ms'] += duration // 1000000
        else:
            frame['reuses'] += 1
    else:
        frame['unknown'] = True


@safe
def safe_snapshot():
    return load_policy.snapshot()


def group(key):
    if key == 'nb_whisper':
        return 'nb'
    return 'whisper' if key in ('large_v2','large_v3','swedish') else 'other'


@safe
def reused(model):
    add('ml_' + group(label(model)) + '_reused')


@safe
def amd_load(result):
    if not _active or _active.a['device'] != 'amd':
        return
    for name in ('whisper', 'qwen'):
        pair = (result.get('weight_perf') or {}).get(name)
        if (isinstance(pair, list) and len(pair) == 2 and type(pair[0]) is bool
                and type(pair[1]) is int and 0 <= pair[1] <= 86400000):
            add('ml_' + name + ('_starts' if pair[0] else '_reused'))
            if pair[0]:
                add('ml_' + name + '_load_ms', pair[1])
            add('ml_' + name + '_release_end')
        else:
            add('remote_load_unknown')


@safe
def remote_load(result, reader):
    meter = _active
    if not meter or not isinstance(result, dict):
        return
    meter.serial = False
    data = result.get('weight_perf')
    if not isinstance(data, dict) or result.get('device') != 'cuda':
        meter.add('remote_load_unknown')
        return
    started, elapsed = data.get('loaded'), data.get('load_ms')
    family = group(label(reader))
    if type(started) is not bool or type(elapsed) is not int or not 0 <= elapsed <= 86400000:
        meter.add('remote_load_unknown')
        return
    if started:
        meter.add('ml_' + family + '_starts')
        meter.add('ml_' + family + '_load_ms', elapsed)
    else:
        meter.add('ml_' + family + '_reused')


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
def stage(phase, model='', kind=None, *, audio=None, operation=None):
    meter = _active
    if not meter:
        yield
        return
    old = meter.a['phase']
    change(phase)
    before = None
    if phase == 'load':
        before = safe_snapshot()
    started = time.monotonic_ns()
    completed = False
    # A local (or remote Whisper) decode is itself one physical model run.
    # Service decodes get their frame from service_stage instead.
    physical = phase == 'decode' and kind != 'qwen'
    try:
        with (declare(operation) if operation is not None else _nothing()), \
                (_frame('cloud' if str(getattr(meter, 'a', {}).get('device', '')).startswith('cloud') else 'worker',
                        default='lid' if old == 'language_map' else 'asr', model=model, audio=audio, phase=old,
                        http=False)
                 if physical else _nothing()):
            yield
        completed = True
    finally:
        with suppress(Exception):
            ms = milliseconds(started)
            key = label(model)
            if phase == 'load':
                family = group(key or 'large_v3')
                if completed and kind == 'reloads' and ms == 0:
                    meter.add('load_noop')
                elif completed:
                    meter.add(f'ml_{family}_starts')
                    meter.add(f'ml_{family}_load_ms', ms)
                else:
                    meter.add(f'ml_{family}_rejected')
                    meter.unknown_load = True
                if before:
                    for field, value in load_policy.delta(before, safe_snapshot() or {}).items():
                        meter.add(f'ml_{family}_{field}', value)
                if meter.owner != threading.get_ident():
                    meter.serial = False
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
                if phase == 'decode':
                    # Every model call, finished or not; windows/audio_ms only count completed reads.
                    add(key + '_decode_calls')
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

SERVICE_FAMILIES = {'parakeet_en_v2':'parakeet', 'qwen3_asr':'qwen',
                    'qwen3_asr_finetune':'qwen', 'qwen3_aligner':'align'}


def service_models(meter, data):
    def release(family, reason):
        cause = {'process_exit':'end', 'aligner_swap':'switch', 'align':'switch', 'model_switch':'switch',
                 'other_reader':'switch', 'ctc':'switch', 'sensevoice':'switch', 'timeout':'error',
                 'error':'error', 'unload':'end', 'idle':'end'}.get(reason, 'other')
        meter.add(f'ml_{family}_release_{cause}')

    def entries(field):
        items = data.get(field)
        if isinstance(items, list):
            for item in items[:4]:
                if isinstance(item, dict) and isinstance(item.get('model'), str):
                    family = SERVICE_FAMILIES.get(item['model'])
                    if family:
                        yield family, item

    for family, item in entries('released'):
        if item.get('confirmed') is True:
            release(family, item.get('reason') if isinstance(item.get('reason'), str) else None)
        else:
            meter.add('unconfirmed_releases')
    models = list(entries('models'))
    if not models:
        # Legacy protocol: a loaded flag confirms a start, not a duration per weight.
        loads = data.get('loads')
        if isinstance(loads, dict):
            for key, family in [('parakeet','parakeet'), ('asr','qwen'), ('aligner','align')]:
                if loads.get(key) is True:
                    meter.add(f'ml_{family}_starts')
        else:
            meter.unknown_load = True
        return
    for family, item in models:
        if item.get('event') == 'reuse':
            meter.add(f'ml_{family}_reused')
            continue
        if item.get('event') != 'load' or item.get('outcome') == 'error':
            meter.unknown_load = True
            continue
        meter.add(f'ml_{family}_starts')
        duration = item.get('load_ms')
        if type(duration) in (int, float) and 0 <= duration <= 86400000:
            meter.add(f'ml_{family}_load_ms', round(duration))
        else:
            meter.unknown_load = True
        for source, keys in [('io', ('read_bytes', 'cpu_ms', 'major_faults')),
                             ('memory', ('anon_bytes', 'file_bytes')),
                             ('cuda', ('reserved_bytes','allocated_bytes'))]:
            values = item.get(source)
            if not isinstance(values, dict):
                continue
            for key in keys:
                value = values.get(key)
                if type(value) not in (int, float) or not 0 <= value < 2**60:
                    continue
                name = 'ml_' + family + '_' + ('majflt' if key == 'major_faults' else key)
                if source != 'io':
                    value = max(0, round(value)-meter.a['metrics'].get(name, 0))
                meter.add(name, round(value))
        if item.get('released') in ('process_exit', 'aligner_swap'):
            release(family, item['released'])


@safe
def service_coverage(response, start):
    if not _active:
        return
    if not isinstance(response, dict) or response.get('incomplete') or threading.get_ident() != _active.owner:
        _active.unknown_load = True
        return
    times = response.get('ms')
    ms = times.get('load') if isinstance(times, dict) else None
    if not (type(ms) in (int, float) and 0 <= ms <= milliseconds(start)+1):
        _active.unknown_load = True


def comparison(fn):
    @wraps(fn)
    def measured(*args, **kwargs):
        meter = _active
        if not meter:
            return fn(*args, **kwargs)
        start = time.monotonic_ns()
        try:
            with text_role('comparison'):
                return fn(*args, **kwargs)
        finally:
            with suppress(Exception):
                meter.add('comparison_ms', milliseconds(start))
    return measured


@contextmanager
def text_role(role):
    meter = _active
    if not meter:
        yield
        return
    previous = getattr(meter.local, 'text_role', None)
    meter.local.text_role = role
    try:
        yield
    finally:
        meter.local.text_role = previous


def current_role():
    meter = _active
    return (getattr(meter.local, 'text_role', None) or meter.a['phase']) if meter else None


@safe
def text_request(job, event, request, result):
    meter = _active
    if not meter or event == 'model_start':
        return
    previous = getattr(job, 'prefix_owner', None)
    job.prefix_owner = None
    if event != 'model_complete' or request.get('keep_alive') == 0 or result.get('done_reason') != 'stop':
        return
    role = current_role()
    if role not in ('translate', 'source', 'review', 'repair', 'comparison', 'language'):
        role = 'other'
    meter.add('text_' + role + '_calls')
    for field, suffix in (('prompt_eval_count','input_tokens'), ('eval_count','output_tokens')):
        value = result.get(field)
        if type(value) is int and value >= 0:
            meter.add('text_' + role + '_' + suffix, value)
    for field in ('load', 'eval'):
        duration = result.get(field + '_duration')
        if type(duration) is int and duration >= 0:
            meter.add('text_' + role + '_' + field + '_ms', duration // 1000000)
    # A common byte prefix is only an opportunity. Keep no input in the report.
    prefix = (request.get('system') or '', request.get('prompt') or '')
    if all(isinstance(s, str) for s in prefix):
        body = json.dumps(prefix,ensure_ascii=False).encode()[:32768]
        scope = (job.job_id, job.attempt, job.device, role, request.get('model'),
                 getattr(job, 'translation_scope', None), (request.get('options') or {}).get('num_ctx'))
        previous_scope, before = getattr(job, 'text_prefix', (None, b''))
        if scope == previous_scope:
            shared = next((i for i,(a,b) in enumerate(zip(before,body)) if a!=b),min(len(before),len(body)))
            meter.add('text_shared_bytes', shared)
        job.text_prefix = scope, body
    duration = result.get('prompt_eval_duration')
    if type(duration) is int and duration >= 0:
        meter.add('text_' + role + '_ms', duration // 1000000)
    import inference_speed
    pair = inference_speed.measured_prompt(result)
    identity = result.get('model_digest'), result.get('engine_instance')
    if (not pair or not all(isinstance(s, str) and 0 < len(s) <= 128 for s in identity)
            or not getattr(job, 'context_profile_verified', False)):
        meter.add('text_prefix_unknown')
        return
    owner = (identity, job.job_id, job.attempt, job.device, role, request.get('model'),
             getattr(job, 'translation_scope', None),
             (request.get('options') or {}).get('num_ctx'), (request.get('options') or {}).get('num_batch'))
    meter.add('text_' + role + '_computed', pair[0])
    job.prefix_owner = owner
    if owner == previous and result.get('weights_loaded') is False:
        cached = result['prompt_eval_count'] - pair[0]
        if cached > 0:
            meter.add('text_prefix_reused')
            meter.add('text_cached_tokens', cached)


@safe
def targets(role, rows, language=''):
    meter = _active
    if not meter or role not in ('translate','source','review','repair'):
        return
    with meter.lock:
        seen = meter.text_ids.setdefault((role,language),set())
        for row in rows:
            key = row.get('id')
            if type(key) is not int:
                continue
            if key in seen:
                meter.add('text_'+role+'_overlap')
            elif len(seen) < 50000:
                seen.add(key)
                meter.add('text_'+role+'_targets')
            else:
                meter.add('work_partial')

def pressure():
    return getattr(_active, 'pressure', None)


@safe
def remote_samples(base, context):
    monitor = pressure()
    if monitor and monitor.remote:
        monitor.attach(pressure_monitor.gateway(base, context) if base else None)


@safe
def gpu_begin():
    monitor = pressure()
    if monitor and not monitor.remote and monitor.device != 'cpu':
        with monitor.lock:
            return monitor, monitor.generation, pressure_monitor.clock(), monitor.context()


@safe
def gpu_sample(values, observation=None):
    monitor = pressure()
    if monitor and observation:
        owner, generation, started, context = observation
        with monitor.lock:
            if owner is monitor and generation == monitor.generation:
                monitor.local_gpu(values, started, context)


@safe
def text_sample(request, result, started, ok, parallel):
    monitor = pressure()
    if monitor:
        frame = getattr(monitor.meter.local, 'frame', None) or {}
        monitor.text(request, result, round((time.monotonic() - started) * 1000), ok, parallel,
                     (frame.get('requests') or 0) > 1)

@contextmanager
def auxiliary(operation):
    """Mark housekeeping separately from physical model questions."""
    monitor = pressure()
    token = None
    if monitor:
        with suppress(Exception), monitor.lock:
            frame = getattr(monitor.meter.local, 'frame', None) or {}
            monitor.end_attempt(frame, False)
            monitor.logical += 1
            token = monitor.logical
            phase = pressure_monitor.code(pressure_monitor.PHASES, monitor.meter.a['phase'])
            op = pressure_monitor.code(pressure_monitor.OPS, operation)
            monitor.busy[token] = (phase, op, 0, pressure_monitor.clock())
    try:
        yield
    finally:
        if token is not None:
            with suppress(Exception), monitor.lock:
                monitor.busy.pop(token, None)
