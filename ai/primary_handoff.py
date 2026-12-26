import math
import os
import time

import cpu_performance as performance
import language_unit_cache
import load_policy
from memory_pressure import cpu_budget, pressure, pressure_change


def enabled():
    return os.getenv('SUBSYNQ_DEFER_PRIMARY') == 'handoff'


def setup(factory, device, job_id, attempt):
    if not enabled():
        return factory()
    revision = language_unit_cache.primary_revision()
    initial = pressure()
    model = factory()
    if revision and revision == language_unit_cache.primary_revision():
        model._setup_proof = (job_id, attempt, device, revision, id(model.model), initial, time.monotonic())
    return model


def claim(model, settings, job_id, attempt, device, duration):
    proof = getattr(model, '_setup_proof', None)
    if not enabled() or not isinstance(proof, tuple) or len(proof)!=7:
        return False
    model._setup_proof = None
    if device not in ('cpu','nvidia-cuda') or not job_id or not attempt:
        return False
    expected = (('large-v3',), dict(device='cpu' if device=='cpu' else 'cuda',
                compute_type='int8' if device=='cpu' else 'float16', cpu_threads=cpu_budget(6) if device == 'cpu' else 6,
                download_root='/models', local_files_only=True))
    revision = language_unit_cache.primary_revision()
    if (not revision or proof[:5] != (job_id,attempt,device,revision,id(model.model))
            or settings!=expected or not 0 <= time.monotonic()-proof[-1] <= 60
            or type(duration) not in (int,float) or not math.isfinite(duration) or duration<=0):
        return False
    backend = model.model
    if (getattr(backend, 'device', None) != expected[1]['device']
            or getattr(backend, 'compute_type', None) not in
            (('int8', 'int8_float32') if device == 'cpu' else ('float16',))):
        return False
    # Reserve decoder workspace plus full 16 kHz PCM and feature buffers.
    # Hard cap is checked without discounting cache or counting swap.
    reserve = 1024**3 + math.ceil(duration)*16000*16
    mem = performance.memory()
    if (any(type(mem.get(k)) is not int or mem[k]<0 for k in ('current','anon','file','limit','available'))
            or max(mem['anon'],mem['file'])>mem['current']
            or not load_policy.margin(mem['current']+reserve, mem['limit'], mem['available']-reserve)):
        return False
    if device!='cpu':
        from parakeet_process import whisper_cuda_memory
        gpu = whisper_cuda_memory()
        if not load_policy.cuda_margin(gpu) or not load_policy.cuda_margin(
                dict(gpu, device_free_bytes=gpu['device_free_bytes']-reserve)):
            return False
    return pressure_change(proof[-2], pressure()) is None
