import math
import os
import wave
from pathlib import Path

TIMELINE_PROFILE = 'selected-track-pcm-v1'
CLOCK_PROFILE = 'container-presentation-v1'
RATE = 16000
# Holes from 50 ms are filled, repeated audio is trimmed; ordinary time stamp jitter is never edited.
CLOCK_FILTER = f'aresample={RATE}:async=1:min_hard_comp=0.05:first_pts=0'


class UnknownClock(ValueError):
    pass


def sample(seconds):
    return round(seconds * RATE)


def video_time(clip_start, local_sample=0):
    return (clip_start + local_sample) / RATE


def decode_command(media, stream_map, target, start=None, seconds=None):
    seek = [] if start is None else ['-ss', str(start)]
    length = [] if seconds is None else ['-t', str(seconds)]
    return ['ffmpeg', '-v', 'error', *seek, '-i', str(media), *length, '-map', stream_map, '-af', CLOCK_FILTER,
            '-ac', '1', '-ar', str(RATE), '-c:a', 'pcm_s16le', '-y', str(target)]


def clock(probe, index):
    track = next((t for t in probe.get('audio') or () if t.get('index') == index), None)
    if track is None or 'start_seconds' not in track or 'start_seconds' not in probe:
        return {'profile': CLOCK_PROFILE, 'status': 'unmeasured', 'stream': index}
    video = next(iter(probe.get('video') or ()), None)
    origin, first = probe['start_seconds'], track['start_seconds']
    result = {'profile': CLOCK_PROFILE, 'stream': index, 'container_start_seconds': origin,
              'audio_start_seconds': first, 'video_start_seconds': (video or {}).get('start_seconds')}
    if origin is None or first is None:
        return {**result, 'status': 'unknown' if video else 'audio_only'}
    shown = result['video_start_seconds']
    return {**result, 'status': 'measured', 'audio_offset_seconds': round(first - origin, 6),
            'audio_offset_samples': sample(first - origin),
            'audio_to_video_seconds': None if shown is None else round(first - shown, 6)}


def require_clock(record):
    if record and record.get('status') == 'unknown':
        raise UnknownClock('Videons tidsbas kunde inte fastställas för det valda ljudspåret. Ingen undertext tidsätts.')
    return record


def keep(job, audio, digest):
    folder = job.get('_word_folder')
    job.pop('_source_pcm', None)
    if not folder:
        return None
    target = Path(folder) / 'selected-track.wav'
    try:
        target.unlink(missing_ok=True)
        os.link(audio, target)
        info = target.stat()
    except (OSError, TypeError):
        return None
    job['_source_pcm'] = {'path': str(target), 'size': info.st_size, 'mtime_ns': info.st_mtime_ns,
                          'audio_sha256': digest, 'stream': job.get('audio_stream')}
    return target


def kept(job):
    record = job.get('_source_pcm')
    if not isinstance(record, dict) or record['stream'] != job.get('audio_stream'):
        return None
    plan = job.get('language_reader_plan') or {}
    if plan.get('audio_sha256') != record['audio_sha256']:
        return None
    try:
        info = os.stat(record['path'])
    except OSError:
        return None
    return Path(record['path']) if (info.st_size, info.st_mtime_ns) == (record['size'], record['mtime_ns']) else None


def cut(source, target, start, end):
    if not (math.isfinite(start) and math.isfinite(end)):
        raise ValueError('Ogiltig ljudgräns.')
    with wave.open(str(source), 'rb') as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, RATE):
            raise ValueError('Ljudspåret har fel format.')
        a, b = max(0, sample(start)), min(audio.getnframes(), sample(end))
        if a >= b:
            raise ValueError('Ljudgränsen ligger utanför det valda spåret.')
        audio.setpos(a)
        data = audio.readframes(b - a)
    if len(data) != (b - a) * 2:
        raise ValueError('Ljudspåret är avbrutet.')
    with wave.open(str(target), 'wb') as output:
        output.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        output.writeframes(data)
    return video_time(a), video_time(b)


def pcm_timeline(path):
    with wave.open(str(path), 'rb') as audio:
        frames = audio.getnframes()
        if ((audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000)
                or audio.getcomptype() != 'NONE' or frames <= 0):
            raise ValueError('Helfilsavläsningen kräver hela det valda ljudspåret som mono PCM16/16000 Hz.')
        # A header alone cannot establish that the complete PCM is present.
        audio.setpos(frames-1)
        if len(audio.readframes(1)) != 2:
            raise ValueError('Det valda ljudspårets PCM-fil är avbruten.')
    return {'profile': TIMELINE_PROFILE, 'frames': frames, 'sample_rate': 16000,
            'duration_seconds': frames/16000}
