import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REVISION = '787efb7be7493f05df20fa8693772d68ce1f3304'
ROOT = Path('/models/pianissimo-no') / REVISION
FILES = {
    'config.json':'abe9e29a004fa73f0bf7196990b79f0208df42f2869d7a44fa987d17caef5637',
    'vocab.txt':'d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d',
    'nemo128.onnx':'5b4a84c52eeaa615dc46d781cc7e4598f9b432184831d57493c48adcd01371a9',
    'tokenizer.model':'eacec2b0a77f336d4a2ca4a25a7047575d3c2b74de47e997f4c205126ed3135e',
    'prompt.onnx':'fecaff2a6e3a95e2f7c441263062f7f04d33ea80bdcee308f7e93c4c4dbc2879',
    'decoder_joint-model.int8.onnx':'073abf9dfd0ce7b6599dd601d42282b2f080da10afae634f2c7989b153295314',
    'encoder-model.int8.onnx':'dda868690225e5348ac1c2cc31957959afe1970119bd6542559f6845a111309a',
}


def room(root=Path('/sys/fs/cgroup'), meminfo=Path('/proc/meminfo')):
    try:
        available = next(int(s.split()[1])*1024 for s in meminfo.read_text().splitlines() if s.startswith('MemAvailable:'))
        raw = (root/'memory.max').read_text().strip()
        if raw == 'max':
            return available >= 4*2**30
        limit = int(raw)
        used = int((root/'memory.current').read_text())
        inactive = next(int(s.split()[1]) for s in (root/'memory.stat').read_text().splitlines()
                        if s.startswith('inactive_file '))
        return available >= 4*2**30 and limit - used + min(inactive, used) >= 3*2**30
    except (StopIteration, IndexError, OSError, ValueError):
        return False


def witness(worker, job, device, clip):
    return batch(worker, job, device, [clip])[0]


def batch(worker, job, device, clips):
    if not clips:
        return []
    if len(clips)>8:
        raise ValueError('Witness budget exceeded')
    for attempt in range(2):
        result = _attempt(worker, job, device, clips)
        if isinstance(result, list):
            return result
        if result.get('reason') == 'piano_timeout':
            worker.performance.add('piano_timeouts')
        if result.get('reason') != 'piano_timeout':
            break
    return [dict(result) for _ in clips]


def _attempt(worker, job, device, clips):
    if os.getenv('SUBSYNQ_DEV_PIANO') != '1' or not worker.DEV1_EXPERIMENT:
        return {'reason':'piano_disabled'}
    if device != 'cpu' or worker.cloud_base_url():
        return {'reason':'piano_device'}
    if not ROOT.is_dir():
        return {'reason':'piano_missing'}
    worker.check_cancelled(job['id'])
    worker.require_active_model(model_id='pianissimo-no')
    if not room():
        worker.trim_cpu_allocator()
        if not room():
            return {'reason':'piano_memory'}
    started = time.monotonic()
    try:
        child = subprocess.Popen([sys.executable, __file__, *(str(Path(c).resolve()) for c in clips)],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 env={**os.environ, 'HF_HUB_OFFLINE':'1', 'OMP_NUM_THREADS':'4'})
    except OSError:
        return {'reason':'piano_failed'}
    try:
        while True:
            worker.check_cancelled(job['id'])
            worker.require_active_model(model_id='pianissimo-no')
            if time.monotonic() - started > 60:
                return {'reason':'piano_timeout'}
            try:
                data = child.communicate(timeout=.25)[0]
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        if child.poll() is None:
            child.kill()
        child.wait()
        child.stdout.close()
    if child.returncode or len(data)>8192:
        return {'reason':'piano_failed'}
    try:
        answer = json.loads(data)
        if isinstance(answer,list) and len(answer)==len(clips) and all(
                isinstance(a,dict) and isinstance(a.get('text'),str) and a.get('language')=='no'
                and a.get('device')==device and a.get('revision')==REVISION for a in answer):
            worker.performance.add('piano_loads')
            worker.performance.add('piano_load_ms',round(answer[0]['load_seconds']*1000))
            return answer
    except ValueError:
        pass
    return {'reason':'piano_failed'}


def recognize(clips):
    from importlib.metadata import version
    import wave
    import numpy as np
    import onnxruntime as rt
    import onnx_asr
    if rt.__version__ != '1.30.0' or version('onnx-asr') != '0.13.0' or {p.name for p in ROOT.iterdir()} != set(FILES):
        raise ValueError('Unexpected model package')
    for name, digest in FILES.items():
        path = ROOT/name
        with path.open('rb') as f:
            if path.is_symlink() or hashlib.file_digest(f,'sha256').hexdigest() != digest:
                raise ValueError('Unexpected model revision')
    def audio(clip):
        with wave.open(str(clip),'rb') as f:
            if (f.getframerate(),f.getnchannels(),f.getsampwidth()) != (16000,1,2) or not 0<f.getnframes()<=16000*12:
                raise ValueError('Invalid audio')
            raw = f.readframes(f.getnframes())
            if len(raw) != 2*f.getnframes():
                raise ValueError('Incomplete audio')
        return np.frombuffer(raw, dtype='<i2').astype(np.float32)/32768
    opts = rt.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = 4, 1
    started = time.monotonic()
    model = onnx_asr.load_model(path=ROOT, quantization='int8', sess_options=opts, providers=['CPUExecutionProvider'])
    load = time.monotonic() - started
    return [dict(text=model.recognize(audio(clip), sample_rate=16000).strip(), language='no',
                family='parakeet', device='cpu', revision=REVISION, load_seconds=load if i==0 else 0.) for i,clip in enumerate(clips)]


if __name__ == '__main__':
    print(json.dumps(recognize(sys.argv[1:])))
