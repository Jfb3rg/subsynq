import re
from collections import Counter

from asr_windows import _normalized
from reread import usable_readings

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


def english_negation(token):
    word = core(token.translate(_APOSTROPHES))
    if word == 'cannot':
        return "can't"
    return word if word in _ENGLISH_NEGATION or word.endswith("n't") else ''


def vote_substitution(current, readings, other_sources=(), *, language=None):
    usable = {name: reading for name, reading in usable_readings(current, readings)}
    record = {'current': current, 'readings': [dict(reading) for reading in readings], 'families': ['qwen', 'whisper-v2']}
    if set(usable) != {'v2', 'qwen'}:
        return None, {**record, 'decision': 'båda läsarna behövs och måste ge en användbar läsning'}
    if _normalized(usable['v2']['text']) != _normalized(usable['qwen']['text']):
        return None, {**record, 'decision': 'läsarna hörde olika ord'}
    text = usable['qwen']['text']
    record.update(agreement=1.0, candidate=text)
    if _normalized(text) == _normalized(current):
        return None, {**record, 'decision': 'läsningen stämmer med nuvarande text'}
    old, new = current.split(), text.split()
    if len(old) != len(new):
        return None, {**record, 'decision': 'olika antal ord: ersätts inte (ett tillägg eller en borttagning kräver nya tider)'}
    changed = [i for i, (a, b) in enumerate(zip(old, new)) if core(a) != core(b)]
    if not changed:
        return None, {**record, 'decision': 'samma ord som nuvarande text'}
    if len(changed) > min(MAXIMUM_CHANGED, max(1, int(MAXIMUM_SHARE * len(old)))):
        return None, {**record, 'decision': 'för många ord skiljer: en annan replik, inte ett felhört ord'}
    if language == 'en' and any(english_negation(old[i]) != english_negation(new[i]) for i in changed):
        return None, {**record, 'decision': 'ändrad negation kräver separat ljudkontroll', 'negation_conflict': True}
    seen = Counter(core(word) for source in other_sources for word in str(source).split())
    for i in changed:
        _, body, _ = edges(old[i])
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
    return ' '.join(tokens), {**record, 'decision': 'ersatt (ordbyte)', 'changed': edits}
