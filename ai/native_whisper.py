"""Local CTranslate2 Whisper: one cache, CPU or NVIDIA, no HTTP service."""
import ctranslate2
from faster_whisper import WhisperModel
from memory_pressure import cpu_budget

DEVICE_ID = 'nvidia-cuda'


def cuda_health():
    """Probe the runtime, not subtitle quality. Never load Whisper or Qwen."""
    try:
        if ctranslate2.get_cuda_device_count() < 1:
            return None
        if 'float16' not in ctranslate2.get_supported_compute_types('cuda', 0):
            return None
        return {'status': 'ready', 'device': 'NVIDIA CUDA',
                'device_id': DEVICE_ID, 'backend': 'local-ctranslate2'}
    except (RuntimeError, OSError):
        return None


def load_model(name, device='cpu'):
    if device not in ('cpu', 'cuda'):
        raise ValueError('Whisper-enheten måste vara cpu eller cuda.')
    if device == 'cuda' and cuda_health() is None:
        raise RuntimeError('NVIDIA CUDA är inte redo; ingen tyst CPU-reserv startas.')
    return WhisperModel(name, device=device,
                        compute_type='int8' if device == 'cpu' else 'float16',
                        cpu_threads=cpu_budget(6) if device == 'cpu' else 6, download_root='/models', local_files_only=True)


def with_memory(health):
    """Read the active device or a single unambiguous idle card. No model load."""
    from parakeet_process import whisper_cuda_memory, idle_cuda_memory
    memory = whisper_cuda_memory() or idle_cuda_memory()
    free, total = memory.get('device_free_bytes'), memory.get('device_total_bytes')
    if type(free) is int and type(total) is int and 0 <= free <= total and total > 0:
        return dict(health, vram_free_bytes=free, vram_total_bytes=total)
    return health
