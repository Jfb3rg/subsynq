import json
import os
from pathlib import Path
import sys
import time

from resident_asr import ResidentASRProcess, serve_requests


reader = None


def release(reason=None):
    global reader
    current, reader = reader, None
    if current is not None:
        entry = count_release(reason)
        started = time.monotonic()
        try:
            current.close()
        finally:
            confirm_release(entry, current, started)


def read(wav_path, device, timeout, prepare, perf=None):
    global reader
    started = reader is None
    previous = None
    if reader is None:
        prepare()
        # Why the previous Parakeet process of this service instance went away ('none': there was none).
        previous = PERF_STATE['parakeet_last_release'] if PERF_STATE['parakeet_starts'] else 'none'
        reader = ResidentASRProcess([sys.executable, '-u', __file__, device])
        PERF_STATE['parakeet_starts'] += 1
    if perf is not None:
        perf.resident(reader.process, started, previous)
    try:
        result = reader.request(wav_path, timeout=timeout)
    except TimeoutError as error:
        release('timeout')
        # The worker retries exactly this failure once, with the original clip.
        raise RuntimeError('Qwen-processen tog för lång tid och avbröts.') from error
    except BaseException:
        release('error')
        raise
    # The child always reports its own timing; only a measured request passes it on.
    child = result.pop('_perf', None)
    if isinstance(child, dict):
        note_loads(child.get('models'))
    return result if perf is None else perf.finish(result, child)


def load_parakeet(device):
    import torch
    from nemo.collections.asr.models import ASRModel

    source = Path('/models/hf-files/nvidia--parakeet-tdt-0.6b-v2/parakeet-tdt-0.6b-v2.nemo')
    if not source.is_file() and device == 'cuda':
        from huggingface_hub import hf_hub_download

        source = Path(hf_hub_download('nvidia/parakeet-tdt-0.6b-v2', 'parakeet-tdt-0.6b-v2.nemo',
                                     revision='ae9ad07059c7c739ffaf932226a8fe64ae2620b0'))
    active = ASRModel.restore_from(str(source), map_location=torch.device(device)).to(device).eval()
    if any(t.device.type != device for t in (*active.parameters(), *active.buffers())):
        raise RuntimeError('Parakeet ligger på fel enhet.')
    print(f'Parakeet laddad på {device}', flush=True)
    return active


def parakeet_reading(model, wav_path, device):
    import torch

    with torch.inference_mode():
        hypothesis = model.transcribe([wav_path], batch_size=1, return_hypotheses=True,
                                      timestamps=True, verbose=False)[0]
    words = hypothesis.timestamp.get('word', [])
    return {'status': 'ok', 'language': 'English', 'text': hypothesis.text,
            'reader': 'parakeet-en-v2', 'device': device,
            'items': [{'text': w['word'], 'start': float(w['start']), 'end': float(w['end'])} for w in words]}


def serve(device, signal):
    model = None
    served = 0

    def read_clip(wav_path):
        nonlocal model, served
        started = time.monotonic()
        loaded = model is None
        before = after = None
        if model is None:
            before = safe_probe()
            model = load_parakeet(device)
            after = safe_probe()
        ready = time.monotonic()
        result = parakeet_reading(model, wav_path, device)
        if isinstance(result, dict):
            served += 1
            # A verified start: this process restored the checkpoint for this very clip.
            perf = {'loaded': loaded, 'ms': {'read': elapsed_ms(ready)}}
            if loaded:
                perf['ms']['load'] = round((ready - started) * 1000, 1)
            perf['cuda'] = cuda_memory()
            entry = {'model': 'parakeet_en_v2', 'event': 'load' if loaded else 'reuse', 'owner': 'resident',
                     't': started, 'run_ms': perf['ms']['read'], 'uses': served}
            if loaded:
                entry['load_ms'] = perf['ms']['load']
                entry.update(probe_delta(before, after))
            perf['models'] = [entry]
            result['_perf'] = perf
        return result

    serve_requests(signal, read_clip)


# ---------------------------------------------------------------------------------------------
# Durations are milliseconds on the monotonic clock of the process that measured them; a key that
# is missing means unknown. No audio, text, language clue, path, address or key is ever recorded.

PERF_SCHEMA = 'subsynq.service_perf/1'
CHILD_PERF_ENV = 'SUBSYNQ_QWEN_PERF_FILE'
PERF_ROUTES = ('/transcribe', '/identify', '/languages', '/specialist/parakeet-en-v2')
# Per service process: a new id after every start, including the Qwen service's in-place restart.

# itself reported, a release of a live process. They are per instance and never reset otherwise.
PERF_STATE = {'instance': os.urandom(6).hex(), 'started': time.monotonic(), 'seq': 0,
              'child_starts': 0, 'parakeet_starts': 0, 'parakeet_releases': {},
              'model_loads': {}, 'model_releases': {}, 'release_n': 0, 'release_log': [],
              'parakeet_last_release': None}
# Who released a live Parakeet process, read from the caller chain (the service passes no reason).
# The service's own boot copy must stay small (cloud boot script limit), so no reason is passed in.
RELEASE_FILES = (('sensevoice', 'sensevoice'), ('ctc_specialists', 'ctc'))
RELEASE_CALLERS = (('unload_when_idle', 'idle'), ('load_model', 'model_switch'), ('align_text', 'align'),
                   ('run_child', 'other_reader'), ('do_POST', 'unload'))
# Fixed codes only: nothing else ever leaves the service in a model entry.
MODEL_CODES = ('qwen3_asr', 'qwen3_asr_finetune', 'qwen3_aligner', 'parakeet_en_v2')
RELEASE_CODES = ('idle', 'model_switch', 'align', 'sensevoice', 'ctc', 'other_reader', 'unload', 'timeout',
                 'error', 'aligner_swap', 'process_exit', 'other')
MAX_MODEL_ENTRIES = 4


def elapsed_ms(since):
    return round((time.monotonic() - since) * 1000, 1)


def count_release(reason=None, model='parakeet_en_v2'):
    try:
        if reason is None:
            names, files, frame = set(), set(), sys._getframe(2)
            while frame is not None and len(names) < 16:
                names.add(frame.f_code.co_name)
                files.add(Path(frame.f_code.co_filename).stem)
                frame = frame.f_back
            reason = next((code for stem, code in RELEASE_FILES if stem in files), None) or \
                next((code for name, code in RELEASE_CALLERS if name in names), 'other')
        reason = reason if reason in RELEASE_CODES else 'other'
        if model == 'parakeet_en_v2':
            releases = PERF_STATE['parakeet_releases']
            releases[reason] = releases.get(reason, 0) + 1
            PERF_STATE['parakeet_last_release'] = reason
        count_model_release(model, reason)
        PERF_STATE['release_n'] += 1
        entry = {'n': PERF_STATE['release_n'], 'model': model, 'reason': reason}
        log = PERF_STATE['release_log']
        log.append(entry)
        del log[:-16]
        return entry
    except Exception:
        return None


def count_model_release(model, reason):
    by_model = PERF_STATE['model_releases'].setdefault(model, {})
    by_model[reason] = by_model.get(reason, 0) + 1


def confirm_release(entry, current, started):
    try:
        if entry is not None:
            entry['confirmed'] = current.process.poll() is not None
            entry['release_ms'] = elapsed_ms(started)
    except Exception:
        pass


def note_loads(entries):
    try:
        for entry in entries or ():
            if isinstance(entry, dict) and entry.get('event') == 'load' and entry.get('model') in MODEL_CODES:
                loads = PERF_STATE['model_loads']
                loads[entry['model']] = loads.get(entry['model'], 0) + 1
    except Exception:
        pass


def load_probe():
    found = {'t': time.monotonic()}
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        found.update(cpu_ms=(usage.ru_utime + usage.ru_stime) * 1000, major_faults=int(usage.ru_majflt))
    except Exception:
        pass
    try:
        with open('/proc/self/io', encoding='ascii') as io:
            for line in io:
                name, _, value = line.partition(':')
                if name == 'read_bytes':
                    found['read_bytes'] = int(value)
    except (OSError, ValueError):
        pass
    found['memory'] = memory_status()
    found['cuda'] = cuda_memory()
    return found


def safe_probe():
    try:
        return load_probe()
    except Exception:
        return {}


def probe_delta(before, after):
    result = {}
    try:
        work = {}
        for key in ('cpu_ms', 'major_faults', 'read_bytes'):
            if key in before and key in after and after[key] >= before[key]:
                value = after[key] - before[key]
                work[key] = round(value, 1) if key == 'cpu_ms' else int(value)
        if work:
            result['io'] = work
        memory = {key: after['memory'][key] for key in ('rss_bytes', 'anon_bytes', 'file_bytes')
                  if key in (after.get('memory') or {})}
        if memory:
            result['memory'] = memory
        cuda = {key: after['cuda'][key] for key in ('allocated_bytes', 'reserved_bytes') if key in (after.get('cuda') or {})}
        if cuda:
            result['cuda'] = cuda
    except Exception:
        pass
    return result


def clean_models(entries, lower, upper, started):
    cleaned = []
    for entry in entries if isinstance(entries, list) else ():
        try:
            if not isinstance(entry, dict) or entry.get('model') not in MODEL_CODES \
                    or entry.get('event') not in ('load', 'reuse') or entry.get('owner') not in ('child', 'resident'):
                continue
            item = {key: entry[key] for key in ('model', 'event', 'owner')}
            for key in ('load_ms', 'run_ms', 'free_ms'):
                if type(entry.get(key)) in (int, float) and 0 <= entry[key] <= 86400000:
                    item[key] = round(entry[key], 1)
            if type(entry.get('uses')) is int and entry['uses'] > 0:
                item['uses'] = entry['uses']
            if entry.get('outcome') == 'error':
                item['outcome'] = 'error'
            if entry.get('released') in RELEASE_CODES:
                item['released'] = entry['released']
            for group, keys in (('io', ('cpu_ms', 'major_faults', 'read_bytes')),
                                ('memory', ('rss_bytes', 'anon_bytes', 'file_bytes')),
                                ('memory_after_free', ('rss_bytes', 'anon_bytes', 'file_bytes')),
                                ('cuda', ('allocated_bytes', 'reserved_bytes'))):
                values = {key: value for key, value in (entry.get(group) or {}).items()
                          if key in keys and type(value) in (int, float) and 0 <= value < 2**60}
                if values:
                    item[group] = values
            moment = entry.get('t')
            if type(moment) in (int, float) and lower is not None and lower <= moment <= upper:
                item['at_ms'] = round((moment - started) * 1000, 1)
            cleaned.append(item)
        except Exception:
            continue
        if len(cleaned) >= MAX_MODEL_ENTRIES:
            break
    return cleaned


def memory_status(pid='self', root='/proc'):
    names = {'VmRSS': 'rss_bytes', 'VmHWM': 'peak_rss_bytes', 'RssAnon': 'anon_bytes',
             'RssFile': 'file_bytes', 'RssShmem': 'shmem_bytes'}
    found = {}
    try:
        with open(f'{root}/{pid}/status', encoding='ascii', errors='replace') as status:
            for line in status:
                name, _, value = line.partition(':')
                if name in names and value.split()[1:2] == ['kB']:
                    found[names[name]] = int(value.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return found


def cpu_seconds(pid='self', root='/proc'):
    try:
        with open(f'{root}/{pid}/stat', encoding='ascii', errors='replace') as stat:
            fields = stat.read().rsplit(')', 1)[1].split()
        ticks = os.sysconf('SC_CLK_TCK')
        return {'user': int(fields[11]) / ticks, 'system': int(fields[12]) / ticks}
    except (OSError, ValueError, IndexError):
        return None


def cgroup_memory(root='/sys/fs/cgroup'):
    found = {}
    try:
        with open(f'{root}/memory.current', encoding='ascii') as current:
            found['current_bytes'] = int(current.read())
    except (OSError, ValueError):
        return found
    try:
        with open(f'{root}/memory.peak', encoding='ascii') as peak:
            found['peak_bytes'] = int(peak.read())
    except (OSError, ValueError):
        pass
    try:
        with open(f'{root}/memory.max', encoding='ascii') as limit:
            found['limit_bytes'] = int(limit.read())
    except (OSError, ValueError):
        pass
    for name, wanted in (('memory.stat', {'anon': 'anon_bytes', 'file': 'file_bytes', 'inactive_file': 'inactive_file_bytes'}),
                         ('memory.events', {'oom': 'oom', 'oom_kill': 'oom_kill'})):
        try:
            with open(f'{root}/{name}', encoding='ascii') as counters:
                for line in counters:
                    key, _, value = line.partition(' ')
                    if key in wanted:
                        found[wanted[key]] = int(value)
        except (OSError, ValueError):
            pass
    return found


def owner_memory():
    group = cgroup_memory()
    try:
        values = {row.split(':')[0]: int(row.split()[1])*1024
                  for row in Path('/proc/meminfo').read_text().splitlines()
                  if row.startswith(('MemAvailable:', 'MemTotal:'))}
        group['available_bytes'] = values['MemAvailable']
        if Path('/sys/fs/cgroup/memory.max').read_text().strip() == 'max':
            group['limit_bytes'] = values['MemTotal']
    except (OSError, KeyError, ValueError, IndexError):
        pass
    return group


def whisper_cuda_memory():
    import ctypes
    try:
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        cuda = ctypes.CDLL('libcuda.so.1')
        # CTranslate2 may own the context on another thread. Readers in this

        # context, restore this thread's stack and balance the reference.
        flags, active = ctypes.c_uint(), ctypes.c_int()
        if (cuda.cuDevicePrimaryCtxGetState(0, ctypes.byref(flags), ctypes.byref(active))
                or not active.value):
            return {}
        context = ctypes.c_void_p()
        if cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), 0):
            return {}
        try:
            if cuda.cuCtxPushCurrent_v2(context):
                return {}
            try:
                if cuda.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)) == 0:
                    return dict(device_free_bytes=free.value, device_total_bytes=total.value)
            finally:
                cuda.cuCtxPopCurrent_v2(ctypes.byref(context))
        finally:
            cuda.cuDevicePrimaryCtxRelease_v2(0)
    except (AttributeError, OSError):
        pass
    return {}


def idle_cuda_memory():
    import subprocess
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=memory.free,memory.total',
                                 '--format=csv,noheader,nounits'], capture_output=True,
                                timeout=2, check=True, text=True)
        line, = result.stdout.strip().splitlines()
        free, total = (int(value) * 1024**2 for value in line.split(','))
        return dict(device_free_bytes=free, device_total_bytes=total)
    except (ValueError, OSError, subprocess.SubprocessError):
        return {}


def cuda_memory():
    try:
        cuda = sys.modules['torch'].cuda
        if not cuda.is_initialized():
            return {}
        free, total = cuda.mem_get_info()
        return {'allocated_bytes': int(cuda.memory_allocated()), 'reserved_bytes': int(cuda.memory_reserved()),
                'peak_allocated_bytes': int(cuda.max_memory_allocated()),
                'peak_reserved_bytes': int(cuda.max_memory_reserved()),
                'device_free_bytes': int(free), 'device_total_bytes': int(total)}
    except Exception:
        return {}


def audio_ms(path):
    import wave
    try:
        with wave.open(str(path), 'rb') as audio:
            rate = audio.getframerate()
            return round(audio.getnframes() * 1000 / rate, 1) if rate > 0 else None
    except Exception:
        return None


class ServiceMeter:

    def __init__(self, route, wav_path, device):
        self.started = self.spawned = time.monotonic()
        self.sidecar = self.process = self.cpu = None
        self.merged = False
        self.release_mark = PERF_STATE['release_n']
        PERF_STATE['seq'] += 1
        self.perf = {'schema': PERF_SCHEMA, 'service': 'qwen-asr', 'instance': PERF_STATE['instance'],
                     'seq': PERF_STATE['seq'], 'route': route if route in PERF_ROUTES else 'other',
                     'device': str(device), 'ms': {}, 'memory': {'cgroup_before': cgroup_memory()}}
        if route == '/specialist/parakeet-en-v2':
            self.perf['model'] = 'parakeet-en-v2'
        duration = audio_ms(wav_path)
        if duration is not None:
            self.perf['audio_ms'] = duration

    def child_options(self, out_path):
        PERF_STATE['child_starts'] += 1
        self.perf.update(mode='child', process_start=True)
        self.spawned = time.monotonic()
        try:
            options = {'env': {**os.environ, CHILD_PERF_ENV: out_path + '.perf'}}
        except Exception:
            return {}
        self.sidecar = out_path + '.perf'
        return options

    def child_exit(self):
        self.perf['ms']['child_wall'] = elapsed_ms(self.spawned)

    def resident(self, process, started, release_before=None):
        try:
            self.perf.update(mode='resident', process_start=started)
            if started and release_before in (*RELEASE_CODES, 'none'):
                self.perf['release_before'] = release_before
            self.process, self.cpu = process, cpu_seconds(process.pid)
            self.spawned = time.monotonic()
        except Exception:
            pass

    def finish(self, result, child=None):
        perf, ms = self.perf, self.perf['ms']
        try:
            if self.process is not None:
                ms['read_wall'] = elapsed_ms(self.spawned)
                if isinstance(child, dict):
                    ms.update(child.get('ms') or {})
                    perf['loads'] = {'parakeet': bool(child.get('loaded'))}
                    if child.get('cuda'):
                        perf['memory']['cuda'] = child['cuda']
                    models = clean_models(child.get('models'), self.spawned, time.monotonic(), self.started)
                    if models:
                        perf['models'] = models
                after = cpu_seconds(self.process.pid)
                if self.cpu and after:
                    perf['cpu_s'] = {name: round(after[name] - self.cpu[name], 3) for name in after}
                perf['memory']['model_process'] = memory_status(self.process.pid)
            elif self.sidecar:
                self.merge_child_report(perf, ms)
            ms['service'] = elapsed_ms(self.started)
            perf['memory'].update(service_process=memory_status(), cgroup_after=owner_memory() if perf.get('device') == 'cuda' else cgroup_memory())
            service_cuda = cuda_memory()
            if service_cuda:
                perf['memory']['service_cuda'] = service_cuda
            self.add_releases(perf)
            perf['counters'] = {'child_starts': PERF_STATE['child_starts'],
                                'parakeet_starts': PERF_STATE['parakeet_starts'],
                                'parakeet_releases': dict(PERF_STATE['parakeet_releases']),
                                'model_loads': dict(PERF_STATE['model_loads']),
                                'model_releases': {model: dict(reasons) for model, reasons
                                                   in PERF_STATE['model_releases'].items()}}
            perf['uptime_s'] = round(time.monotonic() - PERF_STATE['started'], 1)
        except Exception:
            perf['incomplete'] = True
        result['perf'] = perf
        return result

    def add_releases(self, perf):
        try:
            released = []
            for entry in PERF_STATE['release_log']:
                if entry['n'] > self.release_mark and len(released) < MAX_MODEL_ENTRIES:
                    item = {'model': entry['model'], 'reason': entry['reason']}
                    if type(entry.get('confirmed')) is bool:
                        item['confirmed'] = entry['confirmed']
                    if type(entry.get('release_ms')) in (int, float):
                        item['release_ms'] = entry['release_ms']
                    released.append(item)
            if released:
                perf['released'] = released
        except Exception:
            pass

    def read_child_report(self):
        if self.merged or not self.sidecar:
            return None
        self.merged = True
        try:
            report = json.loads(Path(self.sidecar).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return None
        if not isinstance(report, dict):
            return None
        try:
            models = report.get('models') if isinstance(report.get('models'), list) else []
            note_loads(models)
            for entry in models:
                if isinstance(entry, dict) and entry.get('model') in MODEL_CODES and entry.get('event') == 'load' \
                        and entry.get('released') in ('aligner_swap', 'process_exit'):
                    count_model_release(entry['model'], entry['released'])
        except Exception:
            pass
        return report

    def merge_child_report(self, perf, ms):
        report = self.read_child_report()
        if report is None:
            return
        ms.update({name: value for name, value in (report.get('ms') or {}).items()
                   if isinstance(value, (int, float))})
        for key in ('model', 'loads', 'cpu_s'):
            if key in report:
                perf[key] = report[key]
        if report.get('memory'):
            perf['memory']['model_process'] = report['memory']
        if report.get('cuda'):
            perf['memory']['cuda'] = report['cuda']
        # Process start, Python and model-library imports, writing the answer and exit.
        if 'child_wall' in ms and 'child' in ms and ms['child_wall'] >= ms['child']:
            ms['startup_exit'] = round(ms['child_wall'] - ms['child'], 1)
        if 'transcribe' in ms and ('aligner' in ms or not (perf.get('loads') or {}).get('aligner')):
            decode = ms['transcribe'] - ms.get('aligner', 0)
            if decode >= 0:
                ms['decode'] = round(decode, 1)
        models = clean_models(report.get('models'), self.spawned, time.monotonic(), self.started)
        if models:
            perf['models'] = models

    def close(self):
        try:
            self.read_child_report()            # a failed child still loaded what it reported
        except Exception:
            pass
        if self.sidecar:
            try:
                os.unlink(self.sidecar)
            except OSError:
                pass


class ChildMeter:

    def __init__(self, path):
        self.path = path
        self.started = self.last = time.monotonic()
        self.report = {'ms': {}}
        self.loads = []                  # every from_pretrained this process ran, in order
        self.align_calls = []            # [start, end] of each aligner.align call

    def instrument(self, load_model, asr_model):
        try:
            space = load_model.__globals__
            for name, code in (('Qwen3ASRModel', None), ('Qwen3ForcedAligner', 'qwen3_aligner')):
                if space.get(name) is not None and not isinstance(space[name], TimedLoader):
                    space[name] = TimedLoader(space[name], self, code, asr_model)
        except Exception:
            pass

    def mark(self, name):
        now = time.monotonic()
        self.report['ms'][name] = round((now - self.last) * 1000, 1)
        self.last = now

    def loaded(self, model, official, stamped):
        try:
            self.record_load(model, official, stamped)
        except Exception:
            pass

    def record_load(self, model, official, stamped):
        self.mark('load')
        aligner = getattr(model, 'forced_aligner', None)
        lazy = type(aligner).__name__ == 'LazyAligner'
        # Without the sequential mode load_model has loaded the aligner already, in this fresh process.
        self.report.update(model='qwen3-asr' if official else 'qwen3-asr-finetune',
                           loads={'asr': True, 'aligner': bool(stamped and aligner is not None and not lazy)})
        if stamped and lazy:
            self.watch(aligner)

    def watch(self, aligner):
        original = aligner.align

        def align(*args, **kwargs):
            started, fresh = time.monotonic(), getattr(aligner, 'real', None) is None
            try:
                return original(*args, **kwargs)
            finally:
                try:
                    self.align_calls.append([started, time.monotonic()])
                    ms = self.report['ms']
                    ms['aligner'] = round(ms.get('aligner', 0) + (time.monotonic() - started) * 1000, 1)
                    if fresh and getattr(aligner, 'real', None) is not None:
                        self.report['loads']['aligner'] = True
                except Exception:
                    pass
        aligner.align = align

    def write(self):
        try:
            import resource
            self.report['ms']['child'] = elapsed_ms(self.started)
            usage = resource.getrusage(resource.RUSAGE_SELF)
            self.report['cpu_s'] = {'user': round(usage.ru_utime, 3), 'system': round(usage.ru_stime, 3)}
            self.report['memory'] = memory_status()
            self.report['cuda'] = cuda_memory()
            models = self.model_entries()
            if models:
                self.report['models'] = models
            Path(self.path).write_text(json.dumps(self.report), encoding='utf-8')
        except Exception:
            pass

    def model_entries(self):
        entries = []
        try:
            ms = self.report['ms']
            aligner_total = sum(end - start for start, end in self.align_calls) * 1000
            for load in self.loads[:MAX_MODEL_ENTRIES]:
                entry = {'model': load['model'], 'event': 'load', 'owner': 'child', 't': load['start'],
                         'load_ms': round((load['end'] - load['start']) * 1000, 1), 'released': 'process_exit'}
                if load.get('error'):
                    entry['outcome'] = 'error'
                entry.update(probe_delta(load['before'], load['after']))
                if load['model'] == 'qwen3_aligner':
                    call = next((c for c in self.align_calls if c[0] <= load['start'] <= c[1]), None)
                    if call is not None:
                        free = (load['start'] - call[0]) * 1000
                        run = aligner_total - free - entry['load_ms']
                        if run >= 0:
                            entry['run_ms'] = round(run, 1)
                        # The ASR weights were dropped inside this call, before the aligner loaded.
                        for asr in entries:
                            if asr['model'] != 'qwen3_aligner' and asr['t'] <= call[0]:
                                asr.update(released='aligner_swap', free_ms=round(free, 1))
                                memory = {key: load['before']['memory'][key] for key in
                                          ('rss_bytes', 'anon_bytes', 'file_bytes')
                                          if key in (load['before'].get('memory') or {})}
                                if memory:
                                    asr['memory_after_free'] = memory
                # An aligner loaded with the ASR (not the sequential LazyAligner) is not timed per call:
                # the ASR's reading time would include alignment, so it stays unknown.
                elif 'transcribe' in ms and len([x for x in self.loads if x['model'] != 'qwen3_aligner']) == 1 \
                        and (self.align_calls or not (self.report.get('loads') or {}).get('aligner')):
                    run = ms['transcribe'] - aligner_total
                    if run >= 0:
                        entry['run_ms'] = round(run, 1)
                entries.append(entry)
        except Exception:
            return []
        return entries


class TimedLoader:

    def __init__(self, original, meter, code, asr_model):
        self._original, self._meter, self._code, self._asr_model = original, meter, code, asr_model

    def from_pretrained(self, *args, **kwargs):
        before, started, error = safe_probe(), time.monotonic(), True
        try:
            loaded = self._original.from_pretrained(*args, **kwargs)
            error = False
            return loaded
        finally:
            try:
                code = self._code or ('qwen3_asr' if args[:1] == (self._asr_model,) else 'qwen3_asr_finetune')
                self._meter.loads.append({'model': code, 'start': started, 'end': time.monotonic(),
                                          'before': before, 'after': safe_probe(), 'error': error})
            except Exception:
                pass

    def __getattr__(self, name):
        return getattr(self._original, name)


if __name__ == '__main__':
    serve(sys.argv[1], int(sys.argv[2]))
