import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from mrx_audio import MODEL_SHA256, RESOLUTIONS, MAX_WINDOWS, MAX_WINDOW_BYTES, HOP, prepare

MAX_BODY = MAX_WINDOWS * (4 * ((MAX_WINDOW_BYTES + 2) // 3) + 256) + 64
PYTHON = '/root/qwen-venv/bin/python'


def decode(body):
    request = json.loads(body)
    clips = request.get('clips') if isinstance(request, dict) else None
    if not isinstance(clips, list) or not 1 <= len(clips) <= MAX_WINDOWS:
        raise ValueError('Ogiltigt antal musikfönster.')
    for clip in clips:
        if (not isinstance(clip, dict) or set(clip) != {'audio', 'sha256', 'start', 'end'}
                or not isinstance(clip['audio'], str)):
            raise ValueError('Ogiltigt musikfönster.')
        pcm = base64.b64decode(clip['audio'], validate=True)
        a, b = clip['start'], clip['end']
        if (not 0 < len(pcm) <= MAX_WINDOW_BYTES or len(pcm) % 2
                or type(a) is not int or type(b) is not int or not 0 <= a < b <= len(pcm) // 2
                or hashlib.sha256(pcm).hexdigest() != clip['sha256']):
            raise ValueError('Musikfönstrets ljud, klippgränser eller SHA256 stämmer inte.')
        yield pcm, a, b, clip['sha256']


def cuda_session(ort, model, frames):
    opts = ort.SessionOptions()
    # Fix the metadata dimensions so ORT folds shape operations before it assigns kernels.
    opts.add_free_dimension_override_by_name('B', 1)
    opts.add_free_dimension_override_by_name('T', frames)
    opts.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
    session = ort.InferenceSession(str(model), sess_options=opts,
                                   providers=[('CUDAExecutionProvider', {'device_id': 0, 'use_tf32': 0})])
    session.disable_fallback()
    if session.get_providers()[:1] != ['CUDAExecutionProvider']:
        raise RuntimeError('MRX saknar CUDA. Ingen CPU-reserv används.')
    return session


def spectral_inputs(data, device, torch):
    signal = torch.tensor(data, device=device, dtype=torch.float32)
    windows = [torch.hann_window(n, device=device) for n in RESOLUTIONS]
    spectra = [torch.stft(signal, n, hop_length=HOP, window=w, normalized=True, return_complex=True)
               for n, w in zip(RESOLUTIONS, windows)]
    return signal, windows, spectra


def infer(model, data, low, high, gain, torch, ort):
    import numpy as np
    device = torch.device('cuda:0')
    signal, windows, spectra = spectral_inputs(data * gain, device, torch)
    frames = spectra[0].shape[-1]
    session = cuda_session(ort, model, frames)
    binding = session.io_binding()
    inputs = [spec.abs().unsqueeze(0).contiguous() for spec in spectra]
    masks = [torch.empty((1, 3, n // 2 + 1, frames), dtype=torch.float32, device=device) for n in RESOLUTIONS]
    for n, tensor, mask in zip(RESOLUTIONS, inputs, masks):
        binding.bind_input(f'mag_{n}', 'cuda', 0, np.float32, tuple(tensor.shape), tensor.data_ptr())
        binding.bind_output(f'mask_{n}', 'cuda', 0, np.float32, tuple(mask.shape), mask.data_ptr())
    # PyTorch's FFT and ORT may use different CUDA streams.
    torch.cuda.synchronize(device)
    session.run_with_iobinding(binding)
    binding.synchronize_outputs()
    return ratios(signal, windows, spectra, masks, low, high, torch)


def ratios(signal, windows, spectra, masks, low, high, torch):
    source = signal[low:high].square().mean().sqrt()
    if not source.isfinite().item() or source.item() <= 1e-6:
        raise ValueError('Musikanalysen saknar mätbar ljudsignal.')
    values = []
    for stem in (0, 1):
        estimate = sum(torch.istft(mask[0, stem] * spec, n, hop_length=HOP, window=w,
                                   normalized=True, length=len(signal))
                       for n, w, spec, mask in zip(RESOLUTIONS, windows, spectra, masks))
        values.append(estimate[low:high].square().mean().sqrt() / source)
    music, db = torch.stack((values[0], 20 * values[1].clamp_min(1e-9).log10())).tolist()
    import math
    if not math.isfinite(music) or not math.isfinite(db):
        raise ValueError('Musikanalysen gav ett ogiltigt modellvärde.')
    return {'music': music, 'dialogue_db': db}


def child(model, body):
    # PyTorch loads the CUDA/cuDNN libraries installed for the rented Qwen service.
    import torch
    import onnxruntime as ort
    if not torch.cuda.is_available() or 'CUDAExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError('MRX saknar CUDA. Ingen CPU-reserv används.')
    with Path(model).open('rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != MODEL_SHA256:
            raise RuntimeError('MRX-modellens kontrollsumma stämmer inte.')
    results = []
    with torch.inference_mode():
        for pcm, start, end, digest in decode(body):
            data, low, high, gain = prepare(pcm, start, end)
            result = infer(model, data, low, high, gain, torch, ort)
            results.append({**result, 'sha256': digest, 'start': start, 'end': end})
    return {'status': 'ok', 'device': 'cuda', 'model_sha256': MODEL_SHA256, 'scores': results}


def local_child(model, body):
    sys.path.insert(0, '/opt/mrx-cuda')
    import onnxruntime as ort
    from mrx_audio import measures
    if 'CUDAExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError('MRX saknar CUDA. Ingen CPU-reserv används.')
    with Path(model).open('rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != MODEL_SHA256:
            raise RuntimeError('MRX-modellens kontrollsumma stämmer inte.')

    class Network:
        def run(self, names, inputs):
            frames = next(iter(inputs.values())).shape[-1]
            return cuda_session(ort, model, frames).run(names, inputs)

    results = []
    for pcm, start, end, digest in decode(body):
        score = measures(Network(), pcm, start, end)
        results.append({**score, 'sha256': digest, 'start': start, 'end': end})
    return {'status': 'ok', 'device': 'cuda', 'model_sha256': MODEL_SHA256, 'scores': results}


def run(model, body, *, local=False):
    # Let the child own and release all MRX CUDA memory.
    with tempfile.TemporaryDirectory(prefix='mrx-cuda-') as folder:
        source, target = Path(folder) / 'request.json', Path(folder) / 'response.json'
        source.write_bytes(body)
        try:
            command = [sys.executable if local else PYTHON, '-u', __file__, str(model), str(source), str(target)]
            if local:
                command.append('--local')
            process = subprocess.run(command, timeout=240)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError('CUDA-kontrollen överskred fyra minuter.') from error
        result = json.loads(target.read_text()) if target.is_file() else {}
        if process.returncode or result.get('status') != 'ok':
            raise RuntimeError(result.get('error') or 'CUDA-kontrollen gav inget svar.')
        return result


if __name__ == '__main__':
    model, source, target = sys.argv[1:4]
    try:
        measure = local_child if sys.argv[4:] == ['--local'] else child
        answer = measure(model, Path(source).read_bytes())
    except Exception as error:
        Path(target).write_text(json.dumps({'status': 'error', 'error': str(error)[:450]}))
        raise SystemExit(1)
    Path(target).write_text(json.dumps(answer))
