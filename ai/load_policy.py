from dataclasses import dataclass
from contextlib import suppress
from pathlib import Path
import time


@dataclass(frozen=True)
class Owner:
    job: int
    attempt: int
    device: str
    instance: object
    revision: object
    precision: str
    settings: object
    reader: str


def decide(active, target, *, supported, budget, paused=False, failed=False):
    if paused or failed or target is None:
        return 'release'
    if not supported:
        return 'ordinary'
    if active is None:
        return 'load'
    if not isinstance(active, Owner) or active != target or budget is not True:
        return 'release'
    if not all((active.job, active.attempt, active.instance, active.device, active.revision,
                active.precision, active.reader, active.settings)):
        return 'release'
    return 'reuse'


def margin(current, limit, available, *, gpu=False, free=None, reserve=None):
    if any(type(x) is not int or x < 0 for x in (current, limit, available)) or not limit:
        return False
    if limit-current < max(512*1024**2, limit//10) or available < 1024**3:
        return False
    return not gpu or (type(free) is int and type(reserve) is int and free >= reserve > 0)


def snapshot(proc=Path('/proc/self'), group=Path('/sys/fs/cgroup')):
    values = {'cpu_ms': time.process_time_ns() // 1_000_000}
    for path, names in ((proc/'io', {'read_bytes:':'read_bytes'}),
                        (group/'memory.stat', {'workingset_refault_file':'refaults', 'pgscan':'scanned'}),
                        (group/'memory.events', {'high':'pressure_high', 'oom_kill':'oom_kill'})):
        with suppress(OSError, ValueError):
            for line in path.read_text().splitlines():
                key, value = line.split()
                if key in names:
                    values[names[key]] = int(value)
    with suppress(OSError, ValueError, IndexError):
        values['majflt'] = int((proc/'stat').read_text().rsplit(')', 1)[1].split()[9])
    with suppress(OSError, ValueError, IndexError):
        first = (group/'io.pressure').read_text().splitlines()[0]
        if first.startswith('some '):
            values['io_stall_us'] = int(first.split('total=')[1])
    return values


def delta(before, after):
    return {k: after[k]-v for k, v in before.items() if k in after and after[k] >= v}


def backend(device, remote):
    if remote:
        return 'cuda' if str(device).startswith('cloud-') and not device.startswith('cloud-cpu-') else None
    return {'cpu': 'cpu', 'nvidia-cuda': 'cuda'}.get(device)


def cuda_margin(memory):
    if not isinstance(memory, dict):
        return False
    free, total = memory.get('device_free_bytes'), memory.get('device_total_bytes')
    return (type(free) is int and type(total) is int
            and max(1024**3, total//10) <= free <= total)


def gpu_budget(memory):
    if not isinstance(memory, dict) or not cuda_margin(memory.get('cuda')):
        return False
    group = memory.get('cgroup_after')
    keys = ('current_bytes', 'limit_bytes', 'available_bytes', 'anon_bytes', 'file_bytes',
            'inactive_file_bytes', 'oom', 'oom_kill')
    if not isinstance(group, dict) or any(type(group.get(k)) is not int or group[k] < 0 for k in keys):
        return False
    current, limit, available, anon, file, cold, oom, killed = (group[k] for k in keys)
    return (not oom and not killed and cold <= file <= current <= limit and anon <= current
            and margin(max(anon, current-cold), limit, available))


def proof(data):
    if not isinstance(data, dict) or data.get('route') != '/specialist/parakeet-en-v2':
        return None
    entries = data.get('models')
    if not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], dict):
        return None
    mem = data.get('memory')
    group = mem.get('cgroup_after') if isinstance(mem, dict) else None
    if not isinstance(group, dict):
        return None
    def select(source, keys):
        return {key:source[key] for key in keys if key in source}

    result = select(data, ('schema','service','route','mode','device','incomplete','instance','seq','process_start'))
    result['models'] = [select(entries[0], ('owner','model','event','released','outcome','uses'))]
    result['memory'] = {'cgroup_after':select(group, ('current_bytes','limit_bytes','anon_bytes','file_bytes',
                                                     'inactive_file_bytes','oom','oom_kill','available_bytes'))}
    if isinstance(mem.get('cuda'), dict):
        result['memory']['cuda'] = select(mem['cuda'], ('device_free_bytes','device_total_bytes'))
    return result


def service_owner(data, job_id, attempt, reader, device):
    if not isinstance(data, dict) or data.get('schema') != 'subsynq.service_perf/1':
        return None
    if (data.get('service') != 'qwen-asr' or data.get('route') != '/specialist/parakeet-en-v2'
            or data.get('mode') != 'resident' or data.get('device') != device or data.get('incomplete')
            or reader.get('id') != 'parakeet-en-v2' or not reader.get('revision')
            or not isinstance(data.get('instance'), str) or not 1 <= len(data['instance']) <= 64):
        return None
    entries = data.get('models')
    if not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], dict):
        return None
    entry = entries[0]
    if (entry.get('owner') != 'resident' or entry.get('model') != 'parakeet_en_v2'
            or entry.get('event') not in ('load', 'reuse') or 'released' in entry or 'outcome' in entry):
        return None
    return Owner(job_id, attempt, device, data['instance'], reader['revision'], 'native',
                 (reader.get('name'), reader.get('language')), reader['id'])


def offer(data, job_id, attempt, reader, following, device, available):
    source = service_owner(data, job_id, attempt, reader, device)
    if source is None or reader != following:
        return None
    mem = data.get('memory')
    group = mem.get('cgroup_after') if isinstance(mem, dict) else None
    if not isinstance(group, dict) or group.get('oom_kill') or group.get('oom'):
        return None
    current, cold = group.get('current_bytes'), group.get('inactive_file_bytes', 0)
    file, anon = group.get('file_bytes', 0), group.get('anon_bytes', 0)
    seq, uses = data.get('seq'), data['models'][0].get('uses')
    if (any(type(n) is not int or n < 0 for n in (current, cold, file, anon, seq, uses))
            or not seq or not uses or not cold <= file <= current or anon > current
            or device not in ('cpu', 'cuda')
            or not (gpu_budget(mem) if device == 'cuda' else
                    margin(max(anon, current-cold), group.get('limit_bytes'), available))):
        return None
    return source, seq, uses


def received(pending, data, job, attempt, reader, device):
    # The second proof comes from the actual response. A timeout/reload,
    # intervening request or service restart invalidates the offer.
    source, seq, uses = pending
    target = service_owner(data, job, attempt, reader, device)
    if target is None or decide(source, target, supported=True, budget=True) != 'reuse':
        return False
    entry = data['models'][0]
    return (entry['event'] == 'reuse' and data.get('process_start') is False
            and type(data.get('seq')) is int and data['seq'] == seq+1
            and type(entry.get('uses')) is int and entry['uses'] == uses+1)
