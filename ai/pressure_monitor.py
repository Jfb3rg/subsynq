"""Bounded observations. No ability to launch, retry, stop or unload a model."""
import collections
import json
import os
import stat
import statistics
import threading
import time
import urllib.request

import inference_speed

LIMIT = 4096
MAX_AGE = 3000
PHASES = ('other', 'setup', 'audio', 'language_map', 'silero', 'asr', 'load', 'decode',
          'gaps', 'pauses', 'timing', 'source', 'reread', 'translate', 'review', 'repair', 'export', 'cleanup')
OPS = ('unknown', 'text', 'asr', 'lid', 'align', 'review', 'combined', 'unload', 'preload', 'placement', 'probe')
COUNTERS = ('high', 'max', 'oom', 'oom_kill', 'psi')
FIELDS = {'version', 'current', 'limit', 'anon', 'file', *COUNTERS}
REMOTE = {'age_ms', 'group_age_ms', 'gpu_seq', 'available', 'total', 'vram_free', 'vram_total'}
LOCAL = {'at_ms', 'generation', 'seq'}


def clock():
    return time.monotonic_ns() // 1_000_000


def count(x):
    return type(x) is int and 0 <= x < 2**63


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate counter')
    return result


def decode(raw, remote=False):
    if len(raw) > LIMIT:
        raise ValueError('oversized')
    data = json.loads(raw, object_pairs_hook=unique)
    if (type(data) is not dict or not data.keys() <= FIELDS | (REMOTE if remote else LOCAL)
            or data.get('version') != 1 or not all(count(v) for v in data.values())):
        raise ValueError('invalid sample')
    if remote:
        if 'age_ms' not in data or data.get('group_age_ms', 0) > data.get('age_ms', 0):
            raise ValueError('no age')
        for used, total in [('available', 'total'), ('vram_free', 'vram_total')]:
            if used in data and data[used] > data.get(total, 2**63):
                raise ValueError('capacity')
    elif not LOCAL <= data.keys() or not data['generation']:
        raise ValueError('no producer')
    return data


def engine_file(path):
    # A FIFO must not strand the reader. A sibling rename is safe after open.
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > LIMIT:
            raise ValueError('not a snapshot')
        return decode(os.read(fd, LIMIT + 1))
    finally:
        os.close(fd)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def gateway(base, context):
    if not base.startswith('https://') or context is None:
        raise ValueError('pressure requires pinned TLS')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect(),
                                         urllib.request.HTTPSHandler(context=context))

    def read():
        with opener.open(base + '/pressure', timeout=.7) as reply:
            return decode(reply.read(LIMIT + 1), remote=True)
    return read


def code(values, key):
    return values.index(key) if key in values else 0


class Trend:
    """Fixed reference and disjoint windows. Ratios use sums, never mean token rates."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.groups = collections.OrderedDict()
        self.identity = None

    def observe(self, identity, size, duration, pair):
        if identity != self.identity:
            self.reset()
            self.identity = identity
        if size not in self.groups:
            if len(self.groups) >= 8:
                self.groups.popitem(last=False)
            self.groups[size] = ([], None, False, False)
        window, base, prev_rate, prev_latency = self.groups[size]
        window.append((duration, pair))
        if len(window) < (16 if base is None else 8):
            return {}
        latency = statistics.median(x for x, _ in window)
        rate = None
        if all(p and p[0] > 0 and p[1] > 0 for _, p in window):
            rate = sum(p[0] for _, p in window) / sum(p[1] for _, p in window)
        window.clear()
        if base is None:
            self.groups[size] = (window, (latency, rate), False, False)
            return {}
        ref, speed = base
        slow_rate = bool(rate and speed and rate < .6 * speed)
        slow_latency = bool(ref and latency >= 2 * ref)
        self.groups[size] = (window, base, slow_rate, slow_latency)
        return dict(baseline_ms=round(ref), window_ms=round(latency),
                    ratio=round(1000 * rate / speed) if rate and speed else None,
                    warning=int(slow_rate and prev_rate) + 2 * int(slow_latency and prev_latency))


class Monitor:
    """One per attempt. Reports only integers. The policy reads independent raw samples."""
    def __init__(self, meter):
        self.meter = meter
        self.lock = meter.lock
        self.device = meter.a['device']
        self.remote = self.device.startswith('cloud')
        self.mode = os.getenv('SUBSYNQ_PRESSURE_MODE', 'report')
        if self.mode not in ('report', 'off', 'apply'):
            self.mode = 'report'
        self.metrics = {'p_mode': ('off', 'report', 'apply').index(self.mode)}
        self.busy = {}
        self.last = (0, 0, 0)
        self.seq = self.logical = 0
        self.trend = Trend()
        self.audio = Trend()
        self.history = collections.deque(maxlen=3)
        self.card_history = collections.deque(maxlen=3)
        self.source = None
        self.generation = 0
        self.prev = None
        self.stopped = threading.Event()
        self.thread = None
        self.gpu = None
        self.managed = self.first_error = None
        self.positions = collections.deque(maxlen=32)
        self.path = os.getenv('SUBSYNQ_PRESSURE_FILE')
        self.consumed = self.next_load = self.blocked = False

    def attach(self, reader):
        with self.lock:
            self.source = reader
            self.generation += 1
            self.managed = None
            self.gap()
            self.trend.reset()
            self.audio.reset()
            self.start()

    def start(self):
        if self.thread is None and (self.source or self.path and not self.remote):
            self.thread = threading.Thread(target=self._collect, daemon=True, name='pressure-monitor')
            self.thread.start()

    def _collect(self):
        while not self.stopped.is_set() and not self.meter.stop.is_set():
            with self.lock:
                source, generation = self.source, self.generation
                context = self.context()
            if source or self.path and not self.remote:
                start = clock()
                try:
                    data = source() if source else engine_file(self.path)
                    with self.lock:
                        if not self.meter.stop.is_set() and self.generation == generation:
                            self.accept(data, start, context)
                except Exception:
                    with self.lock:
                        if self.generation == generation:
                            self.gap()
                            self.metrics['p_unavailable'] = self.metrics.get('p_unavailable', 0) + 1
            self.stopped.wait(1)

    def context(self):
        if len(self.busy) == 1:
            return next(iter(self.busy.values()))[:3]
        return (code(PHASES, self.meter.a['phase']), 0, 0)

    def extreme(self, key, value, at, context, *, minimum=False):
        if not count(value):
            return False
        k = 'p_' + key
        old = self.metrics.get(k + '_bytes')
        if old is not None and (value >= old if minimum else value <= old):
            return False
        self.metrics.update({k + '_bytes': value, k + '_at_ms': at, k + '_phase': context[0],
                             k + '_op': context[1], k + '_seq': context[2]})
        return True

    def tick(self, elapsed, mem):
        phase, op, seq = ctx = self.context()
        old, before, previous = self.last
        if elapsed - old > self.metrics.get('p_gap_ms', 0):
            self.metrics.update(p_gap_ms=elapsed-old, p_gap_start_ms=old, p_gap_from=before,
                                p_gap_to=phase, p_gap_first=previous, p_gap_last=seq)
        self.last = elapsed, phase, seq
        self.positions.append((elapsed, ctx))
        self.extreme('host', mem.get('available'), elapsed, ctx, minimum=True)
        self.extreme('worker', mem.get('current'), elapsed, ctx)
        for k in ('total', 'swap_free'):
            if count(mem.get(k)):
                self.metrics['p_host_' + k + '_bytes'] = mem[k]

    def gap(self):
        self.history.clear()
        self.card_history.clear()
        self.prev = None
        self.managed = None

    def covered(self, context, earliest):
        # The sequence changes on every send, including retries. A concurrent
        # operation marks an otherwise continuous call as ambiguous.
        if context == self.context() and len(self.busy) == 1:
            active = next(iter(self.busy.values()))
            if len(active) == 4 and active[3] <= earliest:
                return context
        return (0, 0, 0)

    def accept(self, data, start, context):
        now = clock()
        origin = self.meter.start // 1_000_000
        # Only the local producer shares our monotonic clock. For the gateway
        # keep both bounds of the network interval instead of assuming zero RTT.
        if self.remote:
            age = data.get('group_age_ms', data['age_ms'])
            earliest, latest = start - age, now
            gpu_time = start - data['age_ms']
        else:
            earliest = latest = data['at_ms']
        if not 0 <= now - earliest <= MAX_AGE or now < start:
            self.gap()
            self.metrics['p_stale'] = self.metrics.get('p_stale', 0) + 1
            return
        if not any(k in data for k in ('current', 'available', 'vram_free')):
            self.gap()
            self.metrics['p_unavailable'] = self.metrics.get('p_unavailable', 0) + 1
            return
        if self.prev is not None:
            same = data.get('generation') == self.prev.get('generation')
            if same and not self.remote and data['seq'] == self.prev['seq']:
                return
            if (not same or any(data[k] < self.prev[k] for k in (*COUNTERS, 'seq', 'at_ms')
                                if k in data and k in self.prev)):
                self.gap()
                self.trend.reset()
                self.audio.reset()
                self.metrics['p_resets'] = self.metrics.get('p_resets', 0) + 1
            elif earliest - self.prev['sampled'] > MAX_AGE:
                self.gap()
            else:
                for k in COUNTERS:
                    if k in data and k in self.prev:
                        name = 'p_delta_' + k
                        self.metrics[name] = self.metrics.get(name, 0) + data[k] - self.prev[k]
        sample = dict(data, sampled=earliest, latest=latest, source=self.generation)
        self.prev = sample
        at = max(0, earliest-origin)
        group = self.covered(context, earliest)
        if not self.remote:
            sample['available'] = self.meter.a['memory'].get('available')
            sample['host_at'] = self.last[0] + origin
            if self.gpu:
                sample.update(self.gpu)
        else:
            sample['host_at'] = earliest
            self.extreme('remote', data.get('available'), at, group, minimum=True)
            if 0 <= now-gpu_time <= MAX_AGE:
                sample['gpu_at'] = gpu_time
                if self.extreme('gpu', data.get('vram_free'), max(0,gpu_time-origin),
                                self.covered(context, gpu_time), minimum=True):
                    self.metrics['p_gpu_age_ms'] = now-gpu_time
            else:
                sample.pop('vram_free', None)
            # Old gateways did not identify repeats. Show the reading only.
            if 'gpu_seq' not in data:
                sample.pop('vram_free', None)
        self.history.append(sample)
        if 'gpu_seq' not in sample or 'vram_free' not in sample:
            self.card_history.clear()
        elif not self.card_history or self.card_history[-1]['gpu_seq'] != sample['gpu_seq']:
            if self.card_history and sample['gpu_seq'] < self.card_history[-1]['gpu_seq']:
                self.card_history.clear()
            self.card_history.append(sample)
        if self.first_error is not None:
            failed, source, producer = self.first_error
            if (source == self.generation and producer == data.get('generation') and earliest > failed
                    and 'current' in data and 'p_after_error_ms' not in self.metrics):
                self.metrics.update(p_after_error_ms=at, p_after_error_bytes=data['current'])
        if self.extreme('engine', data.get('current'), at, group):
            self.metrics['p_age_ms'] = now-earliest
            for name in ('limit', 'anon', 'file'):
                self.metrics.pop('p_engine_' + name + '_bytes', None)
                if name in data:
                    self.metrics['p_engine_' + name + '_bytes'] = data[name]
        self.metrics['p_samples'] = self.metrics.get('p_samples', 0) + 1

    def local_gpu(self, values, started, context):
        if self.remote or self.device == 'cpu':
            return
        free, total = (values or {}).get('vram_free_bytes'), (values or {}).get('vram_total_bytes')
        now = clock()
        if (count(free) and count(total) and 0 <= free <= total and total
                and 0 <= now-started <= MAX_AGE):
            self.gpu = dict(vram_free=free, vram_total=total, gpu_at=started, gpu_seq=started)
            if self.extreme('gpu', free, max(0,started-self.meter.start//1_000_000),
                            self.covered(context, started), minimum=True):
                self.metrics['p_gpu_age_ms'] = now-started
        else:
            self.gpu = None
            self.card_history.clear()
            self.metrics['p_gpu_missing'] = self.metrics.get('p_gpu_missing', 0) + 1

    def opened(self, frame):
        """For services the logical frame may still be a cache hit."""
        with self.lock:
            self.logical += 1
            frame['p_id'] = self.logical
            if not frame['http']:
                self.sent(frame)

    def sent(self, frame):
        with self.lock:
            if frame['p_id'] in self.busy:
                self.closed(frame, True)
            if frame.get('maintenance'):
                self.metrics['p_maintenance'] = self.metrics.get('p_maintenance', 0) + 1
                op = 'unload' if '/unload' in frame['route'] else 'probe'
                self.busy[frame['p_id']] = (code(PHASES, frame['phase']), code(OPS, op), 0, clock())
                return
            self.seq += 1
            self.metrics['p_calls'] = self.seq
            op = frame.get('refined_op') or frame['op'] or frame['default']
            if frame['route'] == 'llm' and not op:
                op = 'review' if frame['phase'] == 'review' else 'text'
            self.busy[frame['p_id']] = (code(PHASES, frame['phase']), code(OPS, op), self.seq, clock())
            if len(self.busy) > 1:
                self.trend.reset()
                self.audio.reset()
                for value in self.busy:
                    self.busy[value] = (*self.busy[value][:4], True)

    def end_attempt(self, frame, failed):
        if frame.get('p_id') in self.busy:
            self.closed(frame, failed)

    def closed(self, frame, failed, *, cancelled=False):
        with self.lock:
            active = self.busy.pop(frame.get('p_id'), None)
            if not active:
                return
            phase, op, seq, started = active[:4]
            ms = clock() - started
            if frame.get('maintenance'):
                if failed:
                    self.metrics['p_maintenance_failed'] = self.metrics.get('p_maintenance_failed', 0) + 1
                return
            if cancelled:
                return
            if failed:
                self.fault(seq)
            if ms > self.metrics.get('p_long_ms', 0):
                self.metrics.update(p_long_ms=ms, p_long_seq=seq)
            if op == code(OPS, 'text'):
                return
            spans = frame.get('refined_audio') or frame.get('audio') or ()
            samples = sum(end - start for start, end in spans)
            if (not frame.get('observed') or frame.get('unknown') or frame.get('loads') != 0
                    or not frame.get('reuses')):
                if samples:
                    self.audio.reset()
                return
            if (not failed and samples and ms > 0 and len(active) == 4
                    and (frame.get('requests') or 1) == 1 and frame.get('model')):
                group = (phase, op, frame.get('refined_model') or frame.get('model'), self.generation, self.device)
                self.record(self.audio.observe(group, samples.bit_length(), ms, (samples, ms)), 'audio')

    def fault(self, seq=None):
        with self.lock:
            seq = seq or self.context()[2]
            if seq:
                self.metrics['p_last_err_seq'] = seq
                if self.first_error is not None:
                    return
                failed = clock()
                sample = self.history[-1] if self.history else {}
                self.first_error = failed, self.generation, sample.get('generation')
                self.metrics.update(p_first_err_seq=seq, p_first_err_ms=max(0, failed-self.meter.start//1_000_000))
                if ('current' in sample and sample['sampled'] <= sample.get('latest', sample['sampled']) <= failed
                        and failed - sample['sampled'] <= MAX_AGE):
                    self.metrics.update(p_before_error_bytes=sample['current'], p_error_age_ms=failed-sample['sampled'])

    def record(self, values, category):
        if not values:
            return
        if values['warning']:
            self.metrics['p_warnings'] = self.metrics.get('p_warnings', 0) + 1
        # Keep the last warning through later normal windows.
        elif self.metrics.get('p_warnings'):
            return
        for key in ('baseline_ms', 'window_ms', 'ratio', 'warning', 'provisional', 'window_kind'):
            self.metrics.pop('p_' + key, None)
        self.metrics.update({'p_' + key: value for key, value in values.items()})
        self.metrics['p_window_kind'] = int(category == 'audio')

    def text(self, request, result, ms, ok, parallel=False, retry=False):
        with self.lock:
            if request.get('keep_alive') == 0:
                self.trend.reset()
                return
            if self.next_load:
                self.next_load = False
                if isinstance(result, dict) and count(result.get('load_duration')):
                    self.metrics['p_reload_ms'] = result['load_duration'] // 1000000
            if not ok:
                # The frame sees the exception type. A retry closes the old
                # attempt in sent(), before assigning its next sequence.
                return
            if parallel or len(self.busy) != 1 or len(next(iter(self.busy.values()))) != 4:
                self.trend.reset()
                return
            if retry or not isinstance(result, dict) or result.get('done_reason') != 'stop':
                return
            if result.get('weights_loaded'):
                self.trend.reset()
                return
            identity = inference_speed.engine_identity(result)
            pair = inference_speed.measured_prompt(result)
            ins, outs = result.get('prompt_eval_count'), result.get('eval_count')
            if not (count(ins) and count(outs) and ms > 0 and ins and outs):
                self.metrics['p_unmatched'] = self.metrics.get('p_unmatched', 0) + 1
                return
            if result.get('prompt_eval_cached_count') == ins:
                return
            if not identity:
                # Ordinary engines often omit the runner ID. Keep descriptive
                # latency windows, but no rate claims or verified warning.
                self.metrics['p_unmatched'] = self.metrics.get('p_unmatched', 0) + 1
                pair = None
            shape = inference_speed.engine_shape(result, request)
            options = request.get('options') or {}
            group = (identity, request.get('model'), self.device, shape,
                     options.get('num_thread'), options.get('num_gpu'), self.context()[:2])
            if self.trend.identity != group:
                # The first response could include an unreported cold load.
                self.trend.reset()
                self.trend.identity = group
                return
            work = pair[0] if pair else ins
            values = self.trend.observe(group, (bool(pair), work.bit_length(), outs.bit_length()), ms, pair)
            if values and not pair:
                values.update(warning=0, provisional=1)
            elif values:
                values['provisional'] = 0
            self.record(values, 'text')

    def export(self, target):
        # The existing validator caps the map at 512, including assignments
        # made outside Meter.add(). Reserve core results before detail.
        fields = {k:v for k, v in self.metrics.items() if count(v)}
        # Trim optional detail, not release/error/recovery records. This is
        # the snapshot copy, never the live map used by other counters.
        critical = ('p_mode', 'p_action', 'p_decision_seq', 'p_first_err_ms', 'p_error_age_ms',
                    'p_before_error_bytes', 'p_after_error_bytes', 'p_after_error_ms',
                    'p_window_kind', 'p_warning', 'p_provisional', 'p_baseline_ms', 'p_window_ms', 'p_ratio', 'p_release_ms', 'p_reload_ms', 'p_warnings',
                    'p_delta_oom_kill', 'p_delta_oom', 'p_proposals', 'p_shortages', 'p_first_err_seq', 'p_last_err_seq', 'p_gap_ms',
                    'p_host_bytes', 'p_engine_bytes', 'p_remote_bytes', 'p_gpu_bytes')
        priority = dict(zip(critical, range(len(critical))))
        ordered = sorted(fields, key=lambda k: priority.get(k, len(critical)))
        lost = max(0, len(fields)-64)
        fields = {k:fields[k] for k in ordered[:64]}
        for key in list(target):
            if key.startswith('p_'):
                target.pop(key)
        optional = [k for k in target if k.startswith(('svc_', 'ml_', 'op_')) and
                    not k.endswith(('_calls','_ms','_failed','_starts','_reused','_completed','_cancelled'))
                    and '_release_' not in k]
        while optional and len(target) + len(fields) + 1 > 512:
            del target[optional.pop()]
            lost += 1
        # A full legacy map without optional service detail must still leave
        # room for the error and decision groups and the truncation counter.
        core = sum(k in priority for k in fields)
        if len(target) + core + 1 > 512:
            def protect(k):
                return (k == 'metrics_dropped' or k.startswith(('draft_', 'risk_', 'trial_'))
                        or '_release_' in k or k.endswith(('_failed', '_cancelled')))
            for k in sorted(target, key=protect):
                if len(target) + core + 1 <= 512:
                    break
                if k not in ('draft_claim', 'metrics_dropped'):
                    target.pop(k)
                    lost += 1
        if lost or len(target) + len(fields) > 512:
            target.setdefault('metrics_dropped', 0)
            target['metrics_dropped'] += lost + max(0, len(target) + len(fields) - 512)
        target.update(list(fields.items())[:max(0, 512-len(target))])
