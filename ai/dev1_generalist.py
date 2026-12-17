import subprocess
from contextlib import nullcontext
from pathlib import Path

from full_track_whisper import capture_segment_languages
from language_evidence import NO_SPEECH_LIMIT, usable
from language_map import LANGUAGE_CODES
from specialist_translation import language_code

CONTEXT_SECONDS = 8.
FAILED_LOGPROB = -1.0       # faster-whisper's own limit for a failed decoding
FOREIGN_MINIMUM = .8        # a language the file has no decided clip in is accepted only when the segment was decoded in it with at least this certainty
_ALIASES = {'nb': 'no', 'nob': 'no', 'nno': 'nn'}


def cut_window(worker, job, media, region, target, pcm_source):
    start, end = region['start'], region['end']
    if pcm_source is not None:
        import wave
        from dev1_region_routing import pcm_clip
        with wave.open(str(pcm_source)) as audio:
            total = audio.getnframes() / 16000
        a, _ = pcm_clip(pcm_source, target, max(0., start - CONTEXT_SECONDS), min(total, end + CONTEXT_SECONDS))
        return a
    first = max(0., start - CONTEXT_SECONDS)
    subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(first), '-i', str(media), '-t', str(end + CONTEXT_SECONDS - first), '-map', worker.audio_map(job),
                    '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', '-y', str(target)], capture_output=True, check=True, timeout=90)
    return first


def read(worker, job, media, models, device, region, clip, pcm_source=None):
    reader = region['reader']
    start, end = region['start'], region['end']
    duration = end - start
    window = Path(clip).with_name(Path(clip).stem + '-context.wav')
    first = cut_window(worker, job, media, region, window, pcm_source)
    local = device in ('cpu', worker.native_whisper.DEVICE_ID)
    active = (models.create_whisper(reader['name'], device='cpu' if device == 'cpu' else 'cuda', compute_type='int8' if device == 'cpu' else 'float16',
                                    cpu_threads=6, download_root='/models', local_files_only=True)
              if local else models.create_whisper(reader['name']))
    worker.require_active_model(model_id='silero-vad')
    def decode(language):
        options = {'language': None, 'multilingual': True} if language is None else {'language': language}
        with capture_segment_languages(models.active) if local and language is None else nullcontext():
            segments, _ = active.transcribe(str(window), word_timestamps=True, condition_on_previous_text=False, vad_filter=False, beam_size=5, **options)
            return list(segments)

    known = region.get('missing_specialist') or region.get('missing_pack')

    def keep(segments):
        items, refused = [], 0
        for segment in segments:
            estimate, logprob = getattr(segment, 'no_speech_prob', None), getattr(segment, 'avg_logprob', None)
            if (isinstance(estimate, (int, float)) and estimate >= NO_SPEECH_LIMIT) or (isinstance(logprob, (int, float)) and logprob < FAILED_LOGPROB):
                continue
            language = _ALIASES.get(getattr(segment, 'language', None), getattr(segment, 'language', None))
            if not language:
                language = region['language']          # no language of its own (a rented server does not report one): the neighbours' language
            elif language not in LANGUAGE_CODES or not language_code(language):
                continue
            if known and language != known:
                continue
            allowed = region.get('allowed_languages')
            if allowed and language not in allowed and (getattr(segment, 'language_probability', None) or 0) < FOREIGN_MINIMUM:
                refused += 1
                continue            # Whisper's guess of a language nothing else in the file is in (Russian, Turkish on noise) is a made-up reading
            joined = False
            for word in getattr(segment, 'words', None) or []:
                raw = str(word.word)
                continues = bool(items) and joined and not raw.startswith(' ')      # "C" + "'est": Whisper's tokens of one written word have no space between them
                joined = True
                a, b = first + word.start, first + word.end
                if not start <= (a + b) / 2 < end:
                    if continues:
                        joined = False
                    continue
                a, b = max(0., a - start), min(duration, b - start)
                text = raw.strip()
                if not text or b <= a:
                    continue
                if continues and a >= items[-1]['end'] - .00001:
                    items[-1]['text'] += text
                    items[-1]['end'] = b
                elif not items or a >= items[-1]['end'] - .00001:
                    items.append({'text': text, 'start': a, 'end': b, 'language': language})
        return items, refused

    # A missing specialist leaves a confirmed language. Tell the fallback that
    # language even when the audio context contains another speaker or language.
    items, refused = keep(decode(known))
    if not known and not items and refused and region.get('language'):
        # The language guess was not trusted (Whisper heard "Én... to... tre!" as Korean at 30 %): read the clip once more with the neighbours' language told. The same guards
        # apply to what that gives; a clip with no segments at all (music) is never forced into words.
        items, _ = keep(decode(region['language']))
    text = ' '.join(item['text'] for item in items)
    if not usable(text, 2):
        return {'text': '', 'items': [], 'generalist_language_items': True}
    return {'text': text, 'items': items, 'generalist_language_items': True}
