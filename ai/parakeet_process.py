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
        count_release(reason)
        current.close()


def read(wav_path, device, timeout, prepare, perf=None):
    global reader
    started = reader is None
    if reader is None:
        prepare()
        reader = ResidentASRProcess([sys.executable, '-u', __file__, device])
        PERF_STATE['parakeet_starts'] += 1
    if perf is not None:
        perf.resident(reader.process, started)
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

    def read_clip(wav_path):
        nonlocal model
        started = time.monotonic()
        loaded = model is None
        if model is None:
            model = load_parakeet(device)
        ready = time.monotonic()
        result = parakeet_reading(model, wav_path, device)
        if isinstance(result, dict):
            # A verified start: this process restored the checkpoint for this very clip.
            perf = {'loaded': loaded, 'ms': {'read': elapsed_ms(ready)}}
            if loaded:
                perf['ms']['load'] = round((ready - started) * 1000, 1)
            perf['cuda'] = cuda_memory()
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
PERF_STATE = {'instance': os.urandom(6).hex(), 'started': time.monotonic(), 'seq': 0,
              'child_starts': 0, 'parakeet_starts': 0, 'parakeet_releases': {}}
# Who released a live Parakeet process, read from the caller chain (the service passes no reason).
RELEASE_CALLERS = (('unload_when_idle', 'idle'), ('load_model', 'model_switch'), ('align_text', 'align'),
                   ('run_child', 'other_reader'), ('do_POST', 'unload'))


def elapsed_ms(since):
    return round((time.monotonic() - since) * 1000, 1)


def count_release(reason=None):
    try:
        if reason is None:
            names, frame = set(), sys._getframe(2)
            while frame is not None and len(names) < 16:
                names.add(frame.f_code.co_name)
                frame = frame.f_back
            reason = next((code for name, code in RELEASE_CALLERS if name in names), 'other')
        releases = PERF_STATE['parakeet_releases']
        releases[reason] = releases.get(reason, 0) + 1
    except Exception:
        pass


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
    for name, wanted in (('memory.stat', {'anon': 'anon_bytes', 'file': 'file_bytes'}),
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

    def resident(self, process, started):
        try:
            self.perf.update(mode='resident', process_start=started)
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
                after = cpu_seconds(self.process.pid)
                if self.cpu and after:
                    perf['cpu_s'] = {name: round(after[name] - self.cpu[name], 3) for name in after}
                perf['memory']['model_process'] = memory_status(self.process.pid)
            elif self.sidecar:
                self.merge_child_report(perf, ms)
            ms['service'] = elapsed_ms(self.started)
            perf['memory'].update(service_process=memory_status(), cgroup_after=cgroup_memory())
            service_cuda = cuda_memory()
            if service_cuda:
                perf['memory']['service_cuda'] = service_cuda
            perf['counters'] = {'child_starts': PERF_STATE['child_starts'],
                                'parakeet_starts': PERF_STATE['parakeet_starts'],
                                'parakeet_releases': dict(PERF_STATE['parakeet_releases'])}
            perf['uptime_s'] = round(time.monotonic() - PERF_STATE['started'], 1)
        except Exception:
            perf['incomplete'] = True
        result['perf'] = perf
        return result

    def merge_child_report(self, perf, ms):
        try:
            report = json.loads(Path(self.sidecar).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return
        if not isinstance(report, dict):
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

    def close(self):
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
            Path(self.path).write_text(json.dumps(self.report), encoding='utf-8')
        except Exception:
            pass


if __name__ == '__main__':
    serve(sys.argv[1], int(sys.argv[2]))
