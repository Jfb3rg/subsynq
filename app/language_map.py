import math

import language_registry

METHOD = 'whole-track-native-v1'
MIN_LANGUAGE_PROBABILITY = .8
LANGUAGE_CODES = language_registry.CODES


def number(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        return None
    return float(value)


def observation(segment, total):
    start, end = number(segment.get('start')), number(segment.get('end'))
    if start is None or end is None or not 0 <= start < end <= total+.00001:
        raise ValueError('Helfilsavläsningen gav ogiltiga native segmenttider.')
    raw = segment.get('raw_language') or segment.get('detected_language') or segment.get('language')
    # An unknown code is kept as it was heard and never becomes a known language.
    language = language_registry.canonical(raw) or str(raw or '').strip().lower()
    probability = number(segment.get('language_probability'))
    if probability is None or not 0 <= probability <= 1:
        probability = None
    text = str(segment.get('text') or '')
    silence, logprob = number(segment.get('no_speech_prob')), number(segment.get('avg_logprob'))
    usable = any(c.isalpha() for c in text) and silence is not None and logprob is not None \
        and not (silence > .8 and logprob < -1.)
    candidate = usable and language in LANGUAGE_CODES and probability is not None and probability >= MIN_LANGUAGE_PROBABILITY
    return {**segment, 'start': start, 'end': end, 'language_probability': probability,
            **language_registry.raw_evidence(raw),
            'detected_language': language or None, 'language': language if candidate else None,
            'status': 'candidate' if candidate else 'uncertain', 'confirmed': False}


def summarize(total, readings, *, condition_on_previous_text=True):
    total = number(total)
    if total is None or total <= 0:
        raise ValueError('Helfilskartan kräver en positiv ändlig ljudlängd.')
    observations = [observation(r, total) for r in readings]
    # Native times can overlap. Keep disagreement rather than assigning an
    # overlapping word to a guessed language. Gaps are unassigned audio, not
    # proven silence; they need acoustic checking before a complete source.
    cuts = sorted({0., total, *(r['start'] for r in observations),
                   *(min(total, r['end']) for r in observations)})
    regions = []
    for start, end in zip(cuts, cuts[1:]):
        covered = [r for r in observations if r['start'] <= start and r['end'] >= end]
        languages = {r['language'] for r in covered if r['language']}
        distinct = {language_registry.macro(code) for code in languages}      # two names of Norwegian are no conflict
        consistent = bool(covered) and all(r['status'] == 'candidate' for r in covered) and len(distinct) == 1
        status = 'candidate' if consistent else 'conflict' if len(distinct) > 1 else 'uncertain'
        language = next(iter(languages if len(languages) == 1 else distinct)) if consistent else None
        reason = 'native_speech' if consistent else 'no_native_segment' if not covered else 'unresolved_native_language'
        if regions and (regions[-1]['language'], regions[-1]['status'], regions[-1]['reason']) == (language, status, reason):
            regions[-1]['end'] = end
        else:
            regions.append({'start': start, 'end': end, 'language': language,
                            'status': status, 'reason': reason, 'confirmed': False})
    return {'status': 'complete', 'method': METHOD, 'duration_seconds': total, 'model': 'Whisper large-v3',
            'input_scope': 'entire_selected_audio_track', 'transcribe_calls': 1,
            'condition_on_previous_text': condition_on_previous_text, 'word_timestamps': True,
            'covered_seconds': total, 'confirmed': False, 'readings': observations, 'regions': regions,
            'candidate_languages': sorted({r['language'] for r in observations if r['language']}),
            'limitation': 'Native språk-/ordobservationer; hela filen är avläst men källkvalitet och tomma ljudområden är inte därmed godkända.'}
