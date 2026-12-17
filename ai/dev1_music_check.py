import hashlib
import wave
from pathlib import Path

from language_evidence import heard, normalized, usable
from language_regions import UNVERIFIED_DIALOGUE

from mrx_audio import MODEL_FILE, MODEL_ID, MODEL_SHA256, PCM_RATE, measures

MODEL = Path('/models/hf-files/audiojs--mrx') / MODEL_FILE
CONTEXT = 1.25
MAX_CHECKS = 12
MUSIC_MINIMUM = .70
DIALOGUE_MAXIMUM_DB = -38.5


def candidate(unit):
    if (unit.get('status') != 'unresolved'
            or unit.get('vad_speech') is not False
            or unit.get('strict_vad_speech') is not False
            or not 2.5 <= unit['end'] - unit['start'] <= 12.):
        return False
    evidence = unit.get('word_evidence') or {}
    witness = evidence.get('witness')
    if not isinstance(witness, dict) or witness.get('error') or not {'qwen', 'v2'} <= witness.keys():
        return False
    # Protect corroborated words, even if the VAD missed them or music is prominent.
    if heard(witness):
        return False
    texts = [witness.get('qwen'), witness.get('v2')]
    for reading in (evidence.get('readings') or {}).values():
        if reading.get('error'):
            return False
        texts.extend((reading.get('specialist'), reading.get('qwen'), reading.get('v2')))
    words = [normalized(text).split() for text in texts if usable(text)]
    # An agreeing two-word phrase from the unhinted witnesses is enough to withhold judgment.
    qwen, whisper = (normalized(witness[name]).split() for name in ('qwen', 'v2'))
    if set(zip(qwen, qwen[1:])).intersection(zip(whisper, whisper[1:])):
        return False
    return bool(words)


def check(worker, job, audio, decisions, *, path=MODEL, remote=None):
    from cloud_runtime import CloudRequestError, music_measurements
    from model_pause import ModelPaused
    selected = [(i, u) for i, u in enumerate(decisions) if candidate(u)][:MAX_CHECKS]
    info = {'model': 'MRX', 'checked': [], 'recognized': 0, 'device': 'cuda' if remote is not None else 'cpu'}
    if not selected or (remote is None and not path.is_file()):
        return decisions, info
    try:
        worker.require_active_model(model_id=MODEL_ID)
        windows = []
        with wave.open(str(audio), 'rb') as wav:
            if (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) != (PCM_RATE, 2, 1):
                raise ValueError('Musikanalysen kräver ljudspårets PCM.')
            total = wav.getnframes()
            for _, unit in selected:
                worker.check_cancelled(job['id'])
                start, end = round(unit['start'] * PCM_RATE), round(unit['end'] * PCM_RATE)
                for left, right in ((start, end), (max(0, start - round(CONTEXT * PCM_RATE)),
                                                   min(total, end + round(CONTEXT * PCM_RATE)))):
                    wav.setpos(left)
                    data = wav.readframes(right - left)
                    if len(data) != 2 * (right - left):
                        raise ValueError('Musikanalysen fick avbrutet ljud.')
                    windows.append((data, start - left, end - left))
        if remote is not None:
            remote.ensure_runtime()
            scores = music_measurements(remote.base_url, windows)
            worker.check_cancelled(job['id'])
        else:
            import onnxruntime as ort
            with path.open('rb') as file:
                if hashlib.file_digest(file, 'sha256').hexdigest() != MODEL_SHA256:
                    raise ValueError('Musikanalysens modellfil har fel kontrollsumma.')
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1
            session = ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])
            scores = []
            for window in windows:
                worker.check_cancelled(job['id'])
                scores.append(measures(session, *window))
        if len(scores) != len(windows):
            raise ValueError('Musikanalysen saknar mätvärden för ett eller flera fönster.')
        result = list(decisions)
        for offset, (i, unit) in enumerate(selected):
            pair = scores[2 * offset:2 * offset + 2]
            record = {'start': unit['start'], 'end': unit['end'], 'windows': pair}
            info['checked'].append(record)
            if all(window['music'] >= MUSIC_MINIMUM and window['dialogue_db'] <= DIALOGUE_MAXIMUM_DB
                   for window in pair):
                result[i] = {**unit, 'status': 'no_identified_speech', 'basis': UNVERIFIED_DIALOGUE,
                             'music_evidence': record}
                info['recognized'] += 1
        return result, info
    except worker.JobCancelled:
        raise
    except ModelPaused:
        info['paused'] = True
        return decisions, info
    except Exception as error:
        if remote is not None:
            raise CloudRequestError(f'Moln-GPU: musikkontrollen misslyckades. {error}') from error
        # A local read failure leaves the existing language evidence intact.
        info.update(error=type(error).__name__, recognized=0)
        return decisions, info
