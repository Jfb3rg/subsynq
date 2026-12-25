import re
from collections import Counter

from source_units import aligned_words, comparison, word as lexical_word
from reread import usable_readings
from meaning_guard import meaning_change

MAXIMUM_CHANGED = 3
MAXIMUM_SHARE = .4
RECURRING = 2          # the word occurs in this many other rows: it is part of the file's vocabulary
_SENTENCE_END = re.compile(r'[.!?…]["\'”’»)\]]*$')
_ENGLISH_NEGATION = frozenset({'no', 'not', 'never', 'none', 'nothing', 'nobody', 'nowhere', 'neither', 'nor', 'cannot'})
_APOSTROPHES = str.maketrans({'’': "'", '‘': "'", 'ʼ': "'"})


def core(token):
    return re.sub(r"[^\w']", '', str(token).casefold())


def edges(token):
    match = re.match(r'^(\W*)(.*?)(\W*)$', str(token), re.S)
    return match.group(1), match.group(2), match.group(3)


def _spoken(value):
    name = str(value or '').strip().lower()
    if not name:
        return None
    if name in ('nb', 'nn', 'no', 'norwegian', 'bokmål', 'bokmal', 'nynorsk'):
        return 'no'
    if len(name) == 2 and name.isalpha():
        return name
    try:
        from language_gaps import whisper_language
        return whisper_language(name)
    except Exception:
        return None


def english_negation(token):
    word = core(token.translate(_APOSTROPHES))
    if word == 'cannot':
        return "can't"
    return word if word in _ENGLISH_NEGATION or word.endswith("n't") else ''


def vote_substitution(current, readings, other_sources=(), *, language=None, specialist=None, specialist_failed=False, timed_row=None, native_rows=None):
    from model_families import independent_report
    usable = {name: reading for name, reading in usable_readings(current, readings)}
    record = {'current': current, 'readings': [dict(reading) for reading in readings], 'families': ['qwen', 'whisper-v2']}
    record['family_vote'] = independent_report(
        specialist, [reading.get('reader') or {'v2': 'whisper-large-v2', 'qwen': 'qwen3-asr'}.get(reading.get('name'), reading.get('name'))
                     for reading in readings if str(reading.get('text') or '').strip()], language)
    if set(usable) != {'v2', 'qwen'}:
        return None, {**record, 'decision': 'båda läsarna behövs och måste ge en användbar läsning'}
    record.update(status='unresolved', applied=False, confirmed=False)
    if comparison(usable['v2']['text']) != comparison(usable['qwen']['text']):
        return None, {**record, 'decision': 'läsarna hörde olika ord', 'conflict': 'words'}
    text = usable['qwen']['text']
    record.update(agreement=1.0, candidate=text)
    spoken = _spoken(language)
    heard = {reading.get('name'): _spoken(reading.get('language')) for reading in readings
             if reading.get('name') in usable and reading.get('language')}
    if spoken and any(code and code != spoken for code in heard.values()):
        return None, {**record, 'decision': 'en läsare angav ett annat språk: ursprunget behålls', 'language_conflict': heard}
    if specialist_failed:
        return None, {**record, 'decision': 'specialistens omläsning misslyckades: rösten väger inte upp felet',
                      'specialist_failed': True}
    # Preserve the specialist's punctuation and capitals on untouched words.
    # Check names on the actual spliced proposal below.
    kinds = [k for k in meaning_change(current, text, language) if k != 'name']
    if kinds:
        return None, {**record, 'decision': 'ändrad betydelse (' + ', '.join(kinds) + ') kräver separat ljudkontroll',
                      'meaning_conflict': kinds, **({'negation_conflict': True} if 'negation' in kinds else {})}
    if comparison(text) == comparison(current):
        record['status'] = 'match'
        return None, {**record, 'decision': 'läsningen stämmer med nuvarande text'}
    old, new = current.split(), text.split()
    if len(old) != len(new):
        return None, {**record, 'decision': 'olika antal ord: ersätts inte (ett tillägg eller en borttagning kräver nya tider)'}
    changed = [i for i, (a, b) in enumerate(zip(old, new)) if comparison(a) != comparison(b)]
    if len(old) < 2 or not any(i not in changed and comparison(t) for i,t in enumerate(old)):
        return None, {**record, 'decision': 'saknar säkra ordgränser', 'report_only': True}
    if not changed:
        return None, {**record, 'decision': 'samma ord som nuvarande text'}
    if len(changed) > min(MAXIMUM_CHANGED, max(1, int(MAXIMUM_SHARE * len(old)))):
        return None, {**record, 'decision': 'för många ord skiljer: en annan replik, inte ett felhört ord'}
    if language == 'en' and any(english_negation(old[i]) != english_negation(new[i]) for i in changed):
        return None, {**record, 'decision': 'ändrad negation kräver separat ljudkontroll', 'negation_conflict': True,
                      'meaning_conflict': ['negation']}
    seen = Counter(core(word) for source in other_sources for word in str(source).split())
    for i in changed:
        _, body, _ = edges(old[i])
        _, heard, _ = edges(new[i])
        if (not lexical_word(body) or not lexical_word(heard)
                or comparison(body) != comparison(old[i]) or comparison(heard) != comparison(new[i])):
            return None, {**record, 'decision': 'osäkra ordgränser eller skyddade tecken', 'report_only': True}
        mid_sentence = i > 0 and not _SENTENCE_END.search(old[i - 1])
        if (mid_sentence and body[:1].isupper()) or seen[core(old[i])] >= RECURRING:
            return None, {**record, 'decision': 'ett namn eller ett ord som återkommer i filmen ersätts inte'}
    tokens, edits = list(old), []
    for i in changed:
        lead, body, trail = edges(old[i])
        _, heard, _ = edges(new[i])
        if i == 0 and body[:1].isupper() and heard[:1].islower():
            heard = heard[:1].upper() + heard[1:]
        tokens[i] = lead + heard + trail
        edits.append({'index': i, 'before': old[i], 'after': tokens[i]})
    # Splice by offsets. In particular, keep the exact original whitespace.
    it = iter(tokens)
    proposal = re.sub(r'\S+', lambda _: next(it), current)
    kinds = meaning_change(current, proposal, language)
    if kinds:
        # E3/A09, enforced at once in every language: negation, number (sign, unit, range) or name.
        return None, {**record, 'decision': 'ändrad betydelse (' + ', '.join(kinds) + ') kräver separat ljudkontroll',
                      'meaning_conflict': kinds, **({'negation_conflict': True} if 'negation' in kinds else {})}
    if comparison(proposal) != comparison(text):
        return None, {**record, 'decision': 'förslaget motsvarar inte de båda läsningarna'}
    if ([comparison(t) for t in usable['v2']['text'].split()] != [comparison(t) for t in new]
            or not aligned_words(timed_row, native_rows, proposal, edits)):
        return None, {**record, 'status': 'invalid_timing', 'report_only': True,
                      'decision': 'Läsarna styrker inte samma ordgränser.'}
    return proposal, {**record, 'status': 'proposed', 'decision': 'ersatt (ordbyte)', 'changed': edits}
