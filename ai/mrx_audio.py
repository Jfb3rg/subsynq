import re
import subprocess

RATE = 44100
PCM_RATE = 16000
HOP = 256
RESOLUTIONS = (1024, 2048, 8192)
MODEL_ID = 'mrx-dialogue-check'
MODEL_FILE = 'mrx.int8.onnx'
MODEL_SHA256 = 'd876c92d224f5d8cd2207d528b23369da895a6de71fb24132416fcb16f9f8424'
MAX_WINDOWS = 24
MAX_WINDOW_BYTES = 15 * PCM_RATE * 2


def resample(data):
    import numpy as np
    run = subprocess.run(
        ['ffmpeg', '-v', 'error', '-f', 's16le', '-ar', str(PCM_RATE), '-ac', '1', '-i', 'pipe:0',
         '-f', 'f32le', '-ar', str(RATE), '-ac', '1', 'pipe:1'],
        input=data, capture_output=True, check=True, timeout=15)
    return np.frombuffer(run.stdout, dtype='<f4')


def loudness_gain(data):
    import numpy as np
    run = subprocess.run(
        ['ffmpeg', '-hide_banner', '-f', 'f32le', '-ar', str(RATE), '-ac', '1', '-i', 'pipe:0',
         '-af', 'ebur128', '-f', 'null', '-'],
        input=data.astype('<f4').tobytes(), capture_output=True, check=True, timeout=15)
    levels = re.findall(rb'I:\s+(-?[0-9.]+) LUFS', run.stderr)
    level = float(levels[-1]) if levels else -70.
    return 10 ** (np.clip(-27. - level, -30., 30.) / 20.)


def spectrogram(data, size):
    import numpy as np
    window = np.hanning(size + 1)[:-1].astype(np.float32)
    padded = np.pad(data, (size // 2, size // 2), mode='reflect')
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::HOP]
    return np.fft.rfft(frames * window, norm='ortho').T.astype(np.complex64), window


def reconstruct(spec, window, length):
    import numpy as np
    size = len(window)
    frames = np.fft.irfft(spec.T, n=size, norm='ortho').astype(np.float32) * window
    total = max(length + size, (len(frames) - 1) * HOP + size)
    out, weight = np.zeros(total, dtype=np.float32), np.zeros(total, dtype=np.float32)
    squared = window ** 2
    for i, frame in enumerate(frames):
        start = i * HOP
        out[start:start + size] += frame
        weight[start:start + size] += squared
    owned = slice(size // 2, size // 2 + length)
    return out[owned] / np.maximum(weight[owned], 1e-8)


def prepare(pcm, owner_start, owner_end):
    import numpy as np
    data = resample(pcm)
    if len(data) <= max(RESOLUTIONS):
        raise ValueError('För kort ljud för musikanalys.')
    low, high = (round(value * RATE / PCM_RATE) for value in (owner_start, owner_end))
    if not 0 <= low < high <= len(data):
        raise ValueError('Musikanalysen saknar giltiga klippgränser.')
    gain = loudness_gain(data)
    return data, low, high, gain


def measures(session, pcm, owner_start, owner_end):
    import numpy as np
    data, low, high, gain = prepare(pcm, owner_start, owner_end)
    specs = [spectrogram(data * gain, size) for size in RESOLUTIONS]
    inputs = {f'mag_{n}': np.abs(spec)[None] for n, (spec, _) in zip(RESOLUTIONS, specs)}
    masks = session.run([f'mask_{n}' for n in RESOLUTIONS], inputs)
    def rms(signal):
        return float(np.sqrt(np.mean(signal ** 2)))
    source = rms(data[low:high])
    if not np.isfinite(source) or source <= 1e-6:
        raise ValueError('Musikanalysen saknar en mätbar ljudsignal.')
    ratios = []
    for stem in (0, 1):
        signal = sum(reconstruct(mask[0, stem] * spec, window, len(data))
                     for (spec, window), mask in zip(specs, masks))
        ratios.append(rms(signal[low:high]) / (gain * source))
    if not np.isfinite(ratios).all():
        raise ValueError('Musikanalysen gav ett ogiltigt modellvärde.')
    return {'music': ratios[0], 'dialogue_db': float(20 * np.log10(max(1e-9, ratios[1])))}
