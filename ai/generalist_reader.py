import subprocess
from word_times import seconds as word_seconds
from contextlib import nullcontext
from pathlib import Path

from full_track_whisper import capture_segment_languages
from language_evidence import NO_SPEECH_LIMIT, usable
from language_map import number
from language_registry import canonical, raw_evidence, same_language
from subtitle_layout import is_wide

CONTEXT_SECONDS = 8.
FAILED_LOGPROB = -1.0       # faster-whisper's own limit for a failed decoding
FOREIGN_MINIMUM = .8        # a language the file has no decided clip in is accepted only when the segment was decoded in it with at least this certainty


def cut_window(worker, job, media, region, target, pcm_source):
    start, end = region['start'], region['end']
    if pcm_source is not None:
        import wave
        from region_routing import pcm_clip
        with wave.open(str(pcm_source)) as audio:
            total = audio.getnframes() / 16000
        a, _ = pcm_clip(pcm_source, target, max(0., start - CONTEXT_SECONDS), min(total, end + CONTEXT_SECONDS))
        return a
    first = max(0., start - CONTEXT_SECONDS)
    import selected_audio
    whole = selected_audio.kept(job)
    if whole is not None:
        return selected_audio.cut(whole, target, first, end + CONTEXT_SECONDS)[0]
    subprocess.run(selected_audio.decode_command(media, worker.audio_map(job), target, first, end + CONTEXT_SECONDS - first),
                   capture_output=True, check=True, timeout=90)
    return first


def _window_length(path):
    import wave
    with wave.open(str(path)) as clip:
        return clip.getnframes()/clip.getframerate()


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
    rejected = []                         # every dropped segment: raw language, time, text and reason, before any filter
    raw_words, conflicts = [], []         # E3/A08: the decoder's word times before any pruning, and time conflicts

    def keep(segments, forced=None):
        items, refused = [], 0
        raw_words[:] = []
        conflicts[:] = []
        for segment in segments:
            told = getattr(segment, 'language', None)
            language = canonical(told)

            def reject(reason):
                a, b = number(getattr(segment, 'start', None)), number(getattr(segment, 'end', None))
                rejected.append({'start': None if a is None else first + a, 'end': None if b is None else first + b,
                                 'language': language, **raw_evidence(told),
                                 'language_probability': number(getattr(segment, 'language_probability', None)),
                                 'text': str(getattr(segment, 'text', None) or '').strip(), 'decoding_language': forced, 'reason': reason})

            estimate, logprob = getattr(segment, 'no_speech_prob', None), getattr(segment, 'avg_logprob', None)
            if (isinstance(estimate, (int, float)) and estimate >= NO_SPEECH_LIMIT) or (isinstance(logprob, (int, float)) and logprob < FAILED_LOGPROB):
                reject('no_speech_or_failed_decoding')
                continue
            if not told:
                if not forced:
                    refused += 1
                    reject('segment_language_missing')
                    continue        # never the neighbours' language by assumption: the clip is read again with that language TOLD (below)
                language = canonical(forced)
            if language is None:
                reject('unknown_language_code')
                continue
            if known:
                if not same_language(language, known):
                    reject('other_language_than_confirmed')
                    continue
                language = known    # nb/nn/no name one language: no language switch inside the reading
            allowed = region.get('allowed_languages')
            if allowed and not any(same_language(language, code) for code in allowed) and (getattr(segment, 'language_probability', None) or 0) < FOREIGN_MINIMUM:
                refused += 1
                reject('unconfirmed_foreign_language')
                continue            # Whisper's guess of a language nothing else in the file is in (Russian, Turkish on noise) is a made-up reading
            joined = False
            for word in getattr(segment, 'words', None) or []:
                raw = str(word.word)
                continues = bool(items) and joined and not raw.startswith(' ')      # "C" + "'est": Whisper's tokens of one written word have no space between them
                joined = True
                a, b = first + word_seconds(word.start), first + word_seconds(word.end)
                if not start <= (a + b) / 2 < end:
                    if continues:
                        joined = False
                    continue
                a, b = max(0., a - start), min(duration, b - start)
                text = raw.strip()
                # Preserve a measured instant. timed_rows validates the duration of the entire row.
                if not text or b < a:
                    continue
                attached = continues and (is_wide(text[:1]) or is_wide(items[-1]['text'][-1:]))
                continues = continues and not attached
                join = {'attached': True} if attached else {}
                raw_words.append({'text': text, 'start': a, 'end': b, 'language': language})
                if continues and a >= items[-1]['end'] - .00001:
                    items[-1]['text'] += text
                    items[-1]['end'] = b
                elif not items or a >= items[-1]['end'] - .00001:
                    items.append({'text': text, 'start': a, 'end': b, 'language': language, **join})
                else:
                    # E3/A08: a word that starts before the previous one ends (20 ms) was dropped here, and "I do not
                    # agree" became "I do agree". The word is kept exactly once: its start is bounded by the previous
                    # word's measured end (its own measured end stays when later), the decoder's raw times are kept
                    # beside it and the reading reports the conflict as its own outcome. No word or time is made up.
                    bound = items[-1]['end']
                    conflict = {'text': text, 'raw_start': a, 'raw_end': b, 'bounded_start': bound,
                                'bounded_end': max(bound, b)}
                    conflicts.append(conflict)
                    if continues:
                        items[-1]['text'] += text
                        items[-1]['end'] = max(bound, b)
                    else:
                        items.append({'text': text, 'start': bound, 'end': max(bound, b), 'language': language,
                                      'time_conflict': {'raw_start': a, 'raw_end': b}, **join})
        return items, refused

    # A missing specialist leaves a confirmed language. Tell the fallback that
    # language even when the audio context contains another speaker or language.
    items, refused = keep(decode(known), known)
    decoding = known
    if not known and not items and refused and region.get('language'):
        # The language guess was not trusted (Whisper heard "Én... to... tre!" as Korean at 30 %): read the clip once more with the neighbours' language told. The same guards
        # apply to what that gives; a clip with no segments at all (music) is never forced into words.
        decoding = region['language']
        items, _ = keep(decode(decoding), decoding)
    text = ''.join(('' if item.get('attached') else ' ') + item['text'] for item in items).strip()
    evidence = {**({'audio_window': {'start':first, 'end':first + _window_length(window)}} if window.is_file() else {}),
                'raw_items': [dict(item) for item in raw_words],
                **({'decoding_language': decoding} if decoding else {}),
                **({'rejected_segments': rejected} if rejected else {}),
                **({'timing_conflicts': [dict(item) for item in conflicts], 'retime_required': True} if conflicts else {})}
    if not usable(text, 2):
        return {'text': '', 'items': [], 'generalist_language_items': True, **evidence}
    return {'text': text, 'items': items, 'generalist_language_items': True, **evidence}


def remeasure(worker, job, models, device, region, clip, reading, now=None):
    if not reading.get('retime_required'):
        return reading
    from time import time
    from forced_alignment import LANGUAGES
    plan = job.setdefault('language_reader_plan', {})
    languages = {item.get('language') for item in reading.get('items') or []}
    language = next(iter(languages)) if len(languages) == 1 else None
    record = {'stage': 'generalist_remeasure', 'start': region['start'], 'end': region['end'], 'language': language,
              'device': device, 'conflicts': [dict(item) for item in reading.get('timing_conflicts') or []],
              'at': time() if now is None else now}

    def unresolved(reason, **extra):
        record.update(status='unresolved', reason=reason, **extra)
        plan.setdefault('unresolved', []).append(record)
        return {**reading, 'remeasure': dict(record)}

    if language is None or (language not in LANGUAGES and language != 'ta'):
        return unresolved('no_supported_aligner')
    from reader_timing import _measure, _prepare, independent, QWEN_ALIGNER, TAMIL_ALIGNER
    if not independent(TAMIL_ALIGNER if language == 'ta' else QWEN_ALIGNER, reading):
        return unresolved('self_confirmation')
    aligned_region = {**region, 'language': language}
    plan.setdefault('alignments', []).append(record)      # the caller then releases the aligner like any other alignment
    _prepare(worker, job, models, aligned_region)
    try:
        aligned = _measure(worker, models, device, aligned_region, clip, reading, record)
    except Exception as error:
        if isinstance(error, getattr(worker, 'JobCancelled', ())):
            raise
        return unresolved('aligner_error', error_type=type(error).__name__)
    reported = (aligned.get('raw_alignment') or {}).get('device')
    from model_response import expected_device
    if not reported or reported != expected_device(device):
        return unresolved('device_unverified', reported_device=reported)
    measured, decoded = aligned.get('items') or [], reading.get('items') or []
    if [item['text'] for item in measured] != [item['text'] for item in decoded]:
        return unresolved('words_differ')
    from language_readers import unit_issue
    issue = unit_issue(measured, region['end'] - region['start'])     # clip end checked before any rounding
    if issue and issue[0] == 'outside_audio':
        return unresolved('invalid_clip_end', excess_ms=issue[2].get('excess_ms'))
    if any(not (0 <= item['start'] < item['end'] <= region['end'] - region['start'] + 1e-6) for item in measured) or any(
            b['start'] < a['end'] for a, b in zip(measured, measured[1:])):
        return unresolved('aligner_overlap')
    record['status'] = 'measured'
    plan.setdefault('generalist_remeasures', []).append(record)
    items = [{**old, 'start': new['start'], 'end': new['end'], 'measured_by': aligned['alignment']} for old, new in zip(decoded, measured)]
    result = {**reading, 'items': items, 'alignment': aligned['alignment'], 'raw_alignment': aligned.get('raw_alignment'),
              'remeasure': dict(record)}
    result.pop('retime_required', None)
    return result
