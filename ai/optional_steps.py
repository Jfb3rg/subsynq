import http.client
import subprocess

from language_packs import LanguagePackOff
from model_pause import ModelPaused, ModelStatusUnknown

FAILURES = (RuntimeError, OSError, MemoryError, subprocess.SubprocessError, http.client.HTTPException)


def must_stop(worker, error):
    cancelled = getattr(worker, 'JobCancelled', None)
    if isinstance(cancelled, type) and isinstance(error, cancelled):
        return True
    from word_check import GpuUnverified
    return isinstance(error, GpuUnverified)


def failure_code(worker, error):
    if must_stop(worker, error):
        raise error
    if isinstance(error, ModelPaused):
        return 'model_paused'
    if isinstance(error, (ModelStatusUnknown, LanguagePackOff)):
        return 'reader_unavailable'
    if isinstance(error, FileNotFoundError):
        return 'missing_clip'
    if isinstance(error, MemoryError):
        return 'model_memory'
    if isinstance(error, (TimeoutError, subprocess.TimeoutExpired)):
        return 'model_timeout'
    return 'model_error'
