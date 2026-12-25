from meaning_guard import meaning_change
from model_families import family
from source_units import comparison

SUPPORT, CONTRADICTION, NO_ANSWER, INVALID = 'support', 'contradiction', 'no_answer', 'invalid'


def examine(before, after, language=None, *, families=1, current_families=1):
    kinds = meaning_change(before, after, language)
    if 'name' in kinds:
        from meaning_guard import names, core
        import collections
        tokens = [collections.Counter(core(t) for t in s.split()) for s in (before, after)]
        if all(tokens[0][word] == tokens[1][word] for word in set(names(before)) | set(names(after))):
            kinds.remove('name')  # casing alone does not change a name
    if not kinds:
        return {'decision': 'replace', 'meaning': []}
    if families >= 2 and families > current_families:
        return {'decision': 'replace', 'meaning': kinds, 'families': families}
    return {'decision': 'keep_open', 'meaning': kinds, 'reason': 'meaning_without_independent_audio'}


def verdict(source, reading):
    if not isinstance(reading, dict) or reading.get('skipped') or reading.get('skip_status'):
        return NO_ANSWER
    if reading.get('error'):
        return INVALID
    validation = reading.get('validation')
    if (not isinstance(validation, dict) or validation.get('status') != 'valid' or not reading.get('clip_sha256')
            or validation.get('audio_sha256') != reading['clip_sha256']):
        return INVALID
    if not str(reading.get('text') or '').strip():
        return NO_ANSWER
    return SUPPORT if comparison(reading['text']) == comparison(source) else CONTRADICTION


def family_evidence(record, source, specialist_heard, previous=None):
    evidence = {}

    def add(reader, value, text):
        name = family(reader)
        rank = (CONTRADICTION, SUPPORT, NO_ANSWER, INVALID)
        old = evidence.get(name)
        if name and (old is None or rank.index(value) < rank.index(old['verdict'])):
            evidence[name] = {'verdict': value, 'reader': reader, **({'text': text} if text else {})}

    if record.get('error'):
        add(record.get('reader'), INVALID, None)
    elif specialist_heard is not None:
        add(record.get('reader'), NO_ANSWER if not specialist_heard.strip() else
            SUPPORT if comparison(specialist_heard) == comparison(source) else CONTRADICTION, specialist_heard)
    for role, name in (('second_reader', 'whisper-large-v2'), ('qwen_reader', 'qwen3-asr')):
        reading = record.get(role)
        if reading is not None:
            add(name, verdict(source, reading), str((reading if isinstance(reading, dict) else {}).get('text') or ''))
    for name, old in (previous or {}).items():
        now = evidence.get(name)
        if old['verdict'] == CONTRADICTION and (now is None or now['verdict'] in (NO_ANSWER, INVALID)):
            evidence[name] = {**old, 'carried': True, **({'latest': now['verdict']} if now else {})}
    return evidence


def contradicted(record, specialist):
    return sorted(name for name, item in (record.get('family_evidence') or {}).items()
                  if item.get('verdict') == CONTRADICTION and name != family(specialist))
