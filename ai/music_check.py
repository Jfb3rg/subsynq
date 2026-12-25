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


def check(worker, job, audio, decisions, *, path=MODEL, remote=None, device=None):
    from cloud_runtime import CloudRequestError, music_measurements
    from model_pause import ModelPaused, ModelStatusUnknown
    from speech_intervals import distribute, skip_selected
    stats = job.setdefault('language_reader_plan', {}).setdefault('budgets', {})['music'] = {}
    choices = [dict(u, index=i) for i,u in enumerate(decisions) if candidate(u)]
    selected = [(u['index'], decisions[u['index']]) for u in distribute(
        choices, MAX_CHECKS, stats, risk=lambda r: r['end']-r['start'])]
    device = device or ('cloud-gpu' if remote is not None else 'cpu')
    cloud = device.startswith('cloud-')
    info = {'model': 'MRX', 'checked': [], 'recognized': 0, 'device': 'cpu' if device == 'cpu' else 'cuda'}
    if not selected:
        return decisions, dict(info, reason='no_candidates')
    measuring = False
    try:
        worker.check_cancelled(job['id'])
        worker.require_active_model(model_id=MODEL_ID)
        if cloud != (remote is not None):
            raise CloudRequestError('Musikkontrollen saknar anslutning för valt körsätt.')
        if not cloud and device not in ('cpu', 'nvidia-cuda'):
            stats['reason'] = 'unsupported_device'
            return decisions, dict(info, reason='unsupported_device')
        if not cloud and not path.is_file():
            stats['reason'] = 'missing_model'
            return decisions, dict(info, reason='missing_model')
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
        measuring = True
        stats['performed'] = len(selected)
        if cloud:
            remote.ensure_runtime()
            scores = music_measurements(remote.base_url, windows)
            worker.check_cancelled(job['id'])
        elif device == 'nvidia-cuda':
            from cloud_mrx import run
            from cloud_runtime import music_payload, music_scores
            clips, body = music_payload(windows)
            scores = music_scores(clips, run(path, body, local=True))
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
        stats['recovered'] = info['recognized']
        return result, info
    except worker.JobCancelled:
        raise
    except ModelPaused:
        stats['reason'] = 'paused'
        return decisions, dict(info, paused=True, reason='paused')
    except ModelStatusUnknown as error:
        stats['reason'] = 'unavailable'
        return decisions, dict(info, reason='unavailable', detail=str(error))
    except Exception as error:
        if cloud and (measuring or isinstance(error, CloudRequestError)):
            raise CloudRequestError(f'Moln-GPU: musikkontrollen misslyckades. {error}') from error
        # A local read failure leaves the existing language evidence intact.
        stats['reason'] = 'measurement_failed' if measuring else 'invalid_pcm'
        info.update(error=type(error).__name__, recognized=0,
                    reason='measurement_failed' if measuring else 'invalid_pcm', detail=str(error)[:200])
        return decisions, info
    finally:
        if not measuring and stats.get('reason'):
            for _, item in selected:
                skip_selected(stats, item, stats['reason'])
