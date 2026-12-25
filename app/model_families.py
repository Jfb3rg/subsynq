from language_readers import GENERALIST, READERS, SPANISH_MEXICAN, reader_for
from language_gaps import QWEN_TO_WHISPER, whisper_language

FAMILIES = {'whisper-large-v2': 'whisper', 'whisper-large-v3': 'whisper', 'nb-norwegian': 'whisper',
            'nb-whisper': 'whisper', 'whisper': 'whisper', 'v2': 'whisper', 'qwen3-asr': 'qwen', 'qwen': 'qwen',
            'parakeet': 'parakeet', 'parakeet-en': 'parakeet', 'pianissimo': 'parakeet'}
for _reader in (*READERS.values(), GENERALIST, SPANISH_MEXICAN):
    for _name in (_reader['id'], _reader.get('name') or _reader['id']):
        FAMILIES[str(_name).lower()] = 'whisper' if _reader['kind'] == 'generalist' else _reader['kind']

def family(reader):
    name = str(reader or '').strip().lower()
    if name in FAMILIES:
        return FAMILIES[name]
    for prefix in ('whisper', 'nb-', 'qwen', 'parakeet'):
        if name.startswith(prefix):
            return FAMILIES.get(prefix.rstrip('-'), 'whisper')
    return name or None


def independent_report(specialist, witnesses, language=None):
    own = family(specialist) if specialist else None
    unknown = [name for name in witnesses if str(name).lower() not in FAMILIES]
    families = sorted({family(name) for name in witnesses if name and name not in unknown})
    independent = [name for name in families if name and name != own]
    report = {'mode': 'report', 'specialist_family': own, 'witness_families': families,
              'independent_families': independent, 'would_apply': len(independent) >= 2}
    if unknown or not specialist or str(specialist).lower() not in FAMILIES:
        report.update(would_apply=False, unknown_readers=unknown, reason='unknown_reader')
    if language and language not in QWEN_TO_WHISPER.values():
        report['would_apply'] = False
        report['independent_support_missing'] = True
    return report


def verified_vote(specialist, language, device, v2, qwen, *, timed=False, original_language=None):
    import model_response
    def reported_code(reader, value):
        # The Qwen service keeps the full language name in the raw response
        # while the validated receipt uses the corresponding Whisper code.
        if reader == 'qwen3-asr' and isinstance(value, str):
            return whisper_language(value) or model_response.language_code(value)
        return model_response.language_code(value)

    problems, confirmed = {}, []
    if not reader_for(original_language or language, specialist) or not specialist:
        problems['specialist'] = 'unsupported_reader'
    target = model_response.expected_device(device)
    for reader, reading, model, role in (('whisper-large-v2', v2, 'large-v2', 'clip'),
                                         ('qwen3-asr', qwen, 'qwen3-asr', 'qwen-reading' if timed else 'qwen-identify')):
        verdict = model_response.verdict_of(reading)
        if reader == 'qwen3-asr' and language not in QWEN_TO_WHISPER.values():
            problems[reader] = 'unsupported_language'
        elif reading.get('error') or reading.get('skipped'):
            problems[reader] = 'unavailable'
        elif not model_response.may_support_correction(verdict):
            problems[reader] = verdict['status'] if verdict else 'unknown_identity'
        elif any(
                reported_code(reader, code) != model_response.language_code(language)
                for code in (reading.get('language'), verdict.get('language'), verdict.get('requested_language'))
                if code is not None):
            problems[reader] = 'language_conflict'
        elif (verdict.get('schema') != model_response.SCHEMA or verdict.get('model') != model
              or not target or verdict.get('device') != target or verdict.get('role') != role
              or reading.get('name') != reader or verdict.get('reasons')):
            problems[reader] = 'identity_mismatch'
        elif (not isinstance(verdict.get('audio_sha256'), str) or len(verdict['audio_sha256']) != 64
              or not all(c in '0123456789abcdef' for c in verdict['audio_sha256'])):
            problems[reader] = 'unknown_audio'
        else:
            confirmed.append(reader)
    if len(confirmed) == 2 and v2['validation']['audio_sha256'] != qwen['validation']['audio_sha256']:
        problems['audio'] = 'audio_mismatch'
        confirmed.clear()
    report = independent_report(specialist, confirmed, language)
    if not problems and not report['would_apply']:
        problems['support'] = 'same_family'
    report.update(mode='report' if problems else 'verified', rejected=problems, would_apply=not problems)
    return report
