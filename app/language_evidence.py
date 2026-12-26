import difflib
import unicodedata

from asr_windows import _is_boilerplate, _normalized
from language_map import MIN_LANGUAGE_PROBABILITY
from number_words import confirmation_numbers, spell

MIN_SIMILARITY = .9
MIN_CHARACTERS = 3
THIRD_MINIMUM = .5          # a third-model answer under this certainty names no candidate language
NATIVE_MINIMUM = .8         # a whole-track reading under this certainty names no candidate language
MAXIMUM_CANDIDATES = 3
RULE = ('E5 timed dialogue check; the specialist, Qwen3-ASR and Whisper large-v2 (both told the language) hear the same words, similarity >= 0.9 (no accents or ligatures, numbers as words); '
        'no speech: the strict detector heard none and neither Whisper large-v2 (its own estimate under 0.6) nor Qwen3-ASR heard speech; unreadable: the detector heard speech and no reader produced a word; '
        'a language Qwen3-ASR cannot be told: Whisper large-v3 (0.8) and the third model name it and large-v2 hears speech in it')
NO_SPEECH_BASIS = 'strict_vad_negative_no_word_agreement'
NO_SPEECH_LIMIT = .6         # Whisper's own no-speech point; measured: Norwegian speech 0.04-0.07, French and English 0.11-0.18, music and tones 0.67-0.81
LANGUAGE_AGREEMENT_BASIS = 'language_agreement_with_speech'
_ALIASES = {'nb': 'no', 'nob': 'no', 'nno': 'nn'}
UNREADABLE_BASIS = 'no_reader_produced_words'


_LIGATURES = {'œ': 'oe', 'Œ': 'OE', 'æ': 'ae', 'Æ': 'AE', 'ß': 'ss', 'ĳ': 'ij', 'Ĳ': 'IJ'}


def fold(text):
    folded = []
    for char in unicodedata.normalize('NFC', str(text or '')):
        if 'LATIN' in unicodedata.name(char, ''):
            folded.append(_LIGATURES.get(char) or ''.join(c for c in unicodedata.normalize('NFKD', char) if not unicodedata.combining(c)))
        else:
            folded.append(char)
    return ''.join(folded)


def normalized(text, language=None):
    return _normalized(fold(spell(str(text or ''), language)))


def repetitive(text):
    tokens = normalized(text).split()
    if len(tokens) < 6:
        return False
    return any(len(tokens) >= 4 * period and all(tokens[i] == tokens[i % period] for i in range(len(tokens))) for period in range(1, 5))


def usable(text, minimum=MIN_CHARACTERS):
    return len(normalized(text).replace(' ', '')) >= minimum and not _is_boilerplate(str(text or '')) and not repetitive(text)


def confirmation_text(text, language=None):
    import re
    signed = re.sub(r'[-–](?=\d)', '−', str(text or ''))
    original = unicodedata.normalize('NFC', confirmation_numbers(signed, language)).lower()
    if language == 'fr':
        original = original.replace('œ', 'oe')
    original = re.sub(r'(?<=\d)[.,:](?=\d)', lambda m: {'.':'∎', ',':'∕', ':':'∶'}[m[0]], original)
    # Do not let a punctuation tokenizer discard Indic vowel signs or Latin accents.
    return ' '.join(''.join(c if unicodedata.category(c)[0] in 'LMN' or c in '−+%€$£∎∕∶' else ' '
                            for c in original).split())


def similarity(a, b, language=None):
    a, b = confirmation_text(a, language), confirmation_text(b, language)
    if not a or not b:
        return 0.0
    if a != b and fold(a) == fold(b):
        return 0.0
    # A lost sign is significant even if most of a long sentence agrees.
    if [c for c in a if c in '−+%€$£∎∕∶'] != [c for c in b if c in '−+%€$£∎∕∶']:
        return 0.0
    # A single changed combining sign can change a whole word, even on long rows.
    def marks(text):
        return [(i, c) for i, c in enumerate(text) if unicodedata.category(c).startswith('M')]
    if marks(a) != marks(b):
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def language_support(unit):
    sources = {}
    strong = set()
    reliable = {}

    def add(source, language, certainty=None, minimum=0.):
        language = _language(language)
        if not language or (certainty is not None and
                            (type(certainty) not in (int, float) or not minimum <= certainty <= 1)):
            return
        sources.setdefault(language, set()).add(source)
        if certainty is None or certainty >= THIRD_MINIMUM:
            reliable.setdefault(language, set()).add(source)
        if certainty is not None and certainty >= NATIVE_MINIMUM:
            strong.add(language)

    add('qwen', (unit.get('qwen') or {}).get('language'))
    whisper = unit.get('whisper') or {}
    add('whisper', whisper.get('language'), whisper.get('probability') or 0)
    third = unit.get('third') or {}
    add('third', third.get('language'), third.get('probability') or 0, THIRD_MINIMUM)
    for observation in unit.get('native_observations') or []:
        add('whisper', observation.get('language'), observation.get('language_probability') or 0, NATIVE_MINIMUM)
    return {language: (len(reliable.get(language, ())), language in strong) for language in sources}


def _rank(support, language):
    count, strong = support.get(_language(language), (0, False))
    # Stable presentation only. The spelling of a language code never decides a vote.
    return (-count, not strong, str(language))


def _can_check(unit, language):
    from language_regions import language_conflict
    third = unit.get('third') or {}
    probability = third.get('probability')
    return (not language_conflict(unit, language)
            or (_language(third.get('language')) == language
                and type(probability) in (float, int) and NATIVE_MINIMUM <= probability <= 1))


def candidate_languages(unit, supported):
    from language_regions import needs_dialogue_evidence
    if needs_dialogue_evidence(unit):
        return []
    support = language_support(unit)
    found = [lang for lang in support if lang in supported and _can_check(unit, lang)]
    return sorted(found, key=lambda language: _rank(support, language))[:MAXIMUM_CANDIDATES]


def needs_confirmation(text):
    # A stock phrase can also be the beginning of a sentence. Never accept a credit
    # attribution, a slogan by itself, or a token loop through this path.
    words = normalized(text)
    if not words or repetitive(text) or usable(text):
        return False
    if not _is_boilerplate(text):
        return any(ch.isalpha() for ch in words)
    return (any(words.startswith(prefix + ' ') for prefix in ('thanks for watching', 'thank you for watching'))
            and len(words.split()) >= 5 and not _is_boilerplate(' '.join(words.split()[3:]))
            or 'untertitel' in words and ('einschalten' in words or 'ausschalten' in words)
            or '字幕' in words and ('打开' in words or '关闭' in words))


def corroborated(unit, reading, language, witness):
    # This can authorize a specialist read, never transcription from a language guess.
    if not isinstance(reading, dict) or reading.get('error') or not witness or witness.get('error'):
        return False
    text = reading.get('specialist')
    if not needs_confirmation(text) or not confirmation_text(text, language):
        return False
    if (unit.get('music_evidence') or unit.get('singing_only') or not
            (unit.get('strict_vad_speech') or unit.get('vad_speech'))):
        return False
    if not (language_support(unit).get(language, (0,))[0] or _language(witness.get('v2_language')) == language):
        return False
    if witness.get('v2_language') and _language(witness['v2_language']) != language:
        return False
    if witness.get('qwen_language'):
        from language_gaps import whisper_language
        if (whisper_language(witness['qwen_language']) or _language(witness['qwen_language'])) != language:
            return False
    prob = witness.get('v2_no_speech_prob')
    if type(prob) not in (int, float) or not 0 <= prob < NO_SPEECH_LIMIT:
        return False
    return all(confirmation_text(t, language) == confirmation_text(text, language)
               for t in (witness.get('qwen'), witness.get('v2')))


def evidenced(reading, language=None):
    if not isinstance(reading, dict) or reading.get('error'):
        return False
    specialist, qwen, v2 = reading.get('specialist'), reading.get('qwen'), reading.get('v2')
    return (usable(specialist) and usable(qwen) and usable(v2)
            and similarity(specialist, qwen, language) >= MIN_SIMILARITY and similarity(specialist, v2, language) >= MIN_SIMILARITY)


def heard(witness):
    witness = witness or {}
    return usable(witness.get('qwen')) and usable(witness.get('v2')) and similarity(witness['qwen'], witness['v2']) >= MIN_SIMILARITY


def v2_speech(witness):
    witness = witness or {}
    probability = witness.get('v2_no_speech_prob')
    return usable(witness.get('v2')) and (probability is None or probability < NO_SPEECH_LIMIT)


def speech_heard(witness):
    witness = witness or {}
    return v2_speech(witness) or usable(witness.get('qwen'))


def _language(code):
    return _ALIASES.get(code, code)


def language_agreement(unit, witness, qwenless):
    from language_regions import language_conflict
    witness = witness or {}
    if witness.get('error') or witness.get('v2_no_speech_prob') is None or not v2_speech(witness):
        return None
    whisper, third = unit.get('whisper') or {}, unit.get('third') or {}
    language = _language(whisper.get('language'))
    if (language in qwenless and (whisper.get('probability') or 0) >= MIN_LANGUAGE_PROBABILITY
            and _language(third.get('language')) == language and (third.get('probability') or 0) >= THIRD_MINIMUM
            and _language(witness.get('v2_language')) == language and not language_conflict(unit, language)):
        return whisper['language']
    return None


def decide_evidence(unit, readings, witness=None, qwenless=frozenset()):
    if unit.get('status') != 'unresolved':
        return unit
    if witness is not None and not all(isinstance(witness.get(key), str) for key in ('qwen', 'v2')):
        witness = {**witness, 'error': witness.get('error') or 'incomplete'}
    record = {'rule': RULE, 'readings': readings, 'witness': witness}
    result = {**unit, 'word_evidence': record}
    from language_regions import UNVERIFIED_DIALOGUE, language_conflict, needs_dialogue_evidence
    if needs_dialogue_evidence(unit):
        if witness is None or witness.get('error') or not {'qwen', 'v2'} <= witness.keys():
            return result
        whisper = unit.get('whisper') or {}
        language = _language(witness.get('v2_language'))
        if (language and language == whisper.get('language') and not language_conflict(unit, language)
                and v2_speech(witness) and witness.get('v2_no_speech_prob') is not None
                and (witness.get('v2_language_probability') or 0) >= MIN_LANGUAGE_PROBABILITY
                and heard(witness)):
            result.update(status='candidate', language=language, basis='unhinted_dialogue_agreement', vad_missed=True)
        elif speech_heard(witness):
            result.update(basis='unconfirmed_dialogue_words')
        else:
            result.update(status='no_identified_speech', basis=UNVERIFIED_DIALOGUE)
        return result
    # A missing competing reading cannot break a tie in favour of the
    # surviving language. Unrelated or ineligible readers have no vote.
    incomplete = sorted(lang for lang, reading in readings.items()
                        if reading.get('error') and _can_check(unit, lang))
    if incomplete:
        record['incomplete_languages'] = incomplete
        return result
    support = language_support(unit)
    passed = sorted((language for language, reading in readings.items()
                     if (evidenced(reading, language) or corroborated(unit, reading, language, witness))
                     and _can_check(unit, language)),
                    key=lambda language: _rank(support, language))
    if len(passed) == 1:
        result.update(status='candidate', language=passed[0], basis='word_evidence')
    elif len(passed) > 1:
        record['conflict'] = passed
        if len({normalized(readings[language]['specialist'], language) for language in passed}) == 1:
            # The same words whichever language they were read as ("Taxi"): only stronger model support may choose, never the order of the readings.
            if _rank(support, passed[0])[0] != _rank(support, passed[1])[0]:
                result.update(status='candidate', language=passed[0], basis='word_evidence_same_words', tie_break='model_support')
            else:
                record['tie'] = 'equal_words_equal_support'
    elif language_agreement(unit, witness, qwenless):
        result.update(status='candidate', language=language_agreement(unit, witness, qwenless), basis=LANGUAGE_AGREEMENT_BASIS)
        record['families'] = {'whisper': ['large-v3', 'large-v2'], 'third': ['voxlingua107-lid']}
    elif witness is not None and not witness.get('error') and not any(reading.get('error') for reading in readings.values()):
        nothing = (not any(usable(reading.get('specialist')) for reading in readings.values())
                   and not usable(witness.get('qwen')) and not usable(witness.get('v2')))
        if not unit.get('strict_vad_speech') and not speech_heard(witness):
            result.update(status='no_identified_speech', basis=NO_SPEECH_BASIS)
        elif unit.get('strict_vad_speech') and nothing:
            result.update(status='no_identified_speech', basis=UNREADABLE_BASIS)       # the detector heard speech, no reader produced one word
    if result.get('status') == 'candidate' and not unit.get('strict_vad_speech'):
        # Settled although the strict detector heard nothing: the clip holds speech the detector's filter would remove, so its specialist must read it WITHOUT that filter
        result['vad_missed'] = True
    return result


# Only after primary timing and all retries. Borrow the short specialist retry
# window, but never borrow the language or emit either witness's words.
MIN_MAP_SUPPORT = .75  # A potential specialist retry must never be treated as a weak gap, even if it failed.
MAX_DIALOGUE_GAP = 4.
MAX_DIALOGUE_GAPS_TOTAL = 15.


def _weak_dialogue_gap(unit, completed):
    from language_map import number
    from language_regions import needs_dialogue_evidence

    def weak(value, threshold=MIN_LANGUAGE_PROBABILITY):
        p = number(value)
        return p is not None and 0 <= p < threshold

    if (unit.get('basis') != 'unconfirmed_dialogue_words' or unit.get('language')
            or unit.get('confirmed_source_words') is not False or not needs_dialogue_evidence(unit)
            or not {'qwen3-asr', 'whisper-large-v2'} <= completed):
        return False
    previous = unit.get('previous_evidence') or {}
    if previous.get('status') != 'unresolved':
        return False
    for attempt, keys in ((previous, ('qwen', 'whisper')), (unit, ('qwen', 'whisper', 'third'))):
        digest = (attempt.get('whisper') or {}).get('source_sha256')
        for key in keys:
            answer = attempt.get(key) or {}
            verdict = answer.get('validation') or {}
            if (not digest or answer.get('source_sha256') != digest or answer.get('error')
                    or verdict.get('status') != 'valid' or verdict.get('reasons')):
                return False
        if not weak(attempt['whisper'].get('probability')):
            return False
    native = unit.get('native_observations') or []
    if (not weak(unit['third'].get('probability')) or not native
            or not all(weak(o.get('language_probability'), MIN_MAP_SUPPORT) for o in native)):
        return False
    evidence = unit.get('word_evidence') or {}
    witness = evidence.get('witness') or {}
    absence = number(witness.get('v2_no_speech_prob'))
    return (evidence.get('rule') == RULE and evidence.get('readings') == {} and not evidence.get('split_attempt')
            and not witness.get('error') and all(isinstance(witness.get(k), str) for k in ('qwen', 'v2'))
            and absence is not None and 0 <= absence <= 1 and weak(witness.get('v2_language_probability'))
            and speech_heard(witness) and not heard(witness))


def withhold_dialogue_gaps(units, total, checks, primary_readings):
    """Report brief disagreements after a successful primary pass. Never convert a technical failure to a gap."""
    from language_regions import GENERALIST_MAXIMUM_SHARE
    from speech_intervals import union

    pending = [u for u in units if u['status'] == 'unresolved']
    if (not pending or not any(r.get('status') == 'timed' and r.get('rows') and r.get('language')
                               and not r.get('alternative_only') for r in primary_readings)
            or 'skipped' in checks or checks.get('failed') != 0 or checks.get('skipped_checks') != 0
            or not checks.get('requested') or checks.get('completed') != checks['requested']):
        return units
    receipts = checks.get('checks') or []
    if len(receipts) != checks['completed']:
        return units
    completed = {}
    for check in receipts:
        if check.get('outcome') != 'completed' or check.get('reason') or check.get('stage') != 'word_evidence':
            return units
        completed.setdefault((check['start'], check['end']), set()).add(check['model'])
    for unit in pending:
        span = unit['start'], unit['end']
        if not 0 <= span[0] < span[1] <= total or not _weak_dialogue_gap(unit, completed.get(span, set())):
            return units
    # Adjacent pieces cannot bypass the per-clip cap. Count existing gaps
    # and generalist fallback against the same share, even on short tracks.
    gaps = union((u['start'], u['end']) for u in pending)
    seconds = sum(b-a for a, b in gaps)
    uncertain = union((u['start'], u['end']) for u in units
                      if u['status'] != 'candidate' and u.get('basis') != NO_SPEECH_BASIS)
    if (any(b-a > MAX_DIALOGUE_GAP + 1e-8 for a, b in gaps) or seconds > MAX_DIALOGUE_GAPS_TOTAL + 1e-8
            or sum(b-a for a, b in uncertain) > total * GENERALIST_MAXIMUM_SHARE + 1e-8):
        return units
    checks.update(withheld_dialogue_clips=len(pending), withheld_dialogue_seconds=round(seconds, 5))
    return [{**unit, 'status': 'unconfirmed_gap'} if unit['status'] == 'unresolved' else unit for unit in units]


def no_speech_clips(units):
    from language_regions import UNVERIFIED_DIALOGUE
    kinds = {NO_SPEECH_BASIS: 'no_speech', UNREADABLE_BASIS: 'unreadable', UNVERIFIED_DIALOGUE: 'unverified_dialogue'}
    return [{'start': unit['start'], 'end': unit['end'], 'kind': kinds.get(unit.get('basis'), 'unverified_dialogue'),
             'heard': {key: str(((unit.get('word_evidence') or {}).get('witness') or {}).get(key) or '') for key in ('qwen', 'v2')}}
            for unit in units if unit.get('status') == 'unconfirmed_gap'
            or (unit.get('status') == 'no_identified_speech' and unit.get('basis') in kinds)]
