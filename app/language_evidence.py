import difflib
import unicodedata

from asr_windows import _is_boilerplate, _normalized
from language_map import MIN_LANGUAGE_PROBABILITY
from number_words import spell

MIN_SIMILARITY = .9
MIN_CHARACTERS = 3
THIRD_MINIMUM = .5          # a third-model answer under this certainty names no candidate language
NATIVE_MINIMUM = .8         # a whole-track reading under this certainty names no candidate language
MAXIMUM_CANDIDATES = 3
RULE = ('the specialist, Qwen3-ASR and Whisper large-v2 (both told the language) hear the same words, similarity >= 0.9 (no accents or ligatures, numbers as words); '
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


def similarity(a, b, language=None):
    a, b = normalized(a, language), normalized(b, language)
    return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def candidate_languages(unit, supported):
    found = []
    from language_regions import native_conflict, needs_dialogue_evidence
    if needs_dialogue_evidence(unit):
        return []

    def add(language, certainty=None, minimum=0.):
        if (language and language in supported and language not in found
                and (language != 'en' or not native_conflict(unit, language))
                and (certainty is None or certainty >= minimum)):
            found.append(language)
    add((unit.get('qwen') or {}).get('language'))
    add((unit.get('whisper') or {}).get('language'))
    third = unit.get('third') or {}
    add(third.get('language'), third.get('probability') or 0, THIRD_MINIMUM)
    for observation in unit.get('native_observations') or []:
        add(observation.get('language'), observation.get('language_probability') or 0, NATIVE_MINIMUM)
    return found[:MAXIMUM_CANDIDATES]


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
    witness = witness or {}
    if witness.get('error') or witness.get('v2_no_speech_prob') is None or not v2_speech(witness):
        return None
    whisper, third = unit.get('whisper') or {}, unit.get('third') or {}
    language = _language(whisper.get('language'))
    if (language in qwenless and (whisper.get('probability') or 0) >= MIN_LANGUAGE_PROBABILITY
            and _language(third.get('language')) == language and _language(witness.get('v2_language')) == language):
        return whisper['language']
    return None


def decide_evidence(unit, readings, witness=None, qwenless=frozenset()):
    if unit.get('status') != 'unresolved':
        return unit
    record = {'rule': RULE, 'readings': readings, 'witness': witness}
    result = {**unit, 'word_evidence': record}
    from language_regions import UNVERIFIED_DIALOGUE, native_conflict, needs_dialogue_evidence
    if needs_dialogue_evidence(unit):
        if witness is None or witness.get('error') or not {'qwen', 'v2'} <= witness.keys():
            return result
        whisper = unit.get('whisper') or {}
        language = _language(witness.get('v2_language'))
        if (language and language == whisper.get('language') and not native_conflict(unit, language)
                and v2_speech(witness) and witness.get('v2_no_speech_prob') is not None
                and (witness.get('v2_language_probability') or 0) >= MIN_LANGUAGE_PROBABILITY
                and heard(witness)):
            result.update(status='candidate', language=language, basis='unhinted_dialogue_agreement', vad_missed=True)
        else:
            result.update(status='no_identified_speech', basis=UNVERIFIED_DIALOGUE)
        return result
    passed = [language for language, reading in readings.items()
              if evidenced(reading, language) and (language != 'en' or not native_conflict(unit, language))]
    if len(passed) == 1:
        result.update(status='candidate', language=passed[0], basis='word_evidence')
    elif len(passed) > 1:
        record['conflict'] = passed
        if len({normalized(readings[language]['specialist'], language) for language in passed}) == 1:
            result.update(status='candidate', language=passed[0], basis='word_evidence_same_words')     # the same words whichever language they were read as
    elif language_agreement(unit, witness, qwenless):
        result.update(status='candidate', language=language_agreement(unit, witness, qwenless), basis=LANGUAGE_AGREEMENT_BASIS)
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


def no_speech_clips(units):
    from language_regions import UNVERIFIED_DIALOGUE
    kinds = {NO_SPEECH_BASIS: 'no_speech', UNREADABLE_BASIS: 'unreadable', UNVERIFIED_DIALOGUE: 'unverified_dialogue'}
    return [{'start': unit['start'], 'end': unit['end'], 'kind': kinds.get(unit.get('basis'), 'unverified_dialogue'),
             'heard': {key: str(((unit.get('word_evidence') or {}).get('witness') or {}).get(key) or '') for key in ('qwen', 'v2')}}
            for unit in units if unit.get('status') == 'unconfirmed_gap'
            or (unit.get('status') == 'no_identified_speech' and unit.get('basis') in kinds)]
