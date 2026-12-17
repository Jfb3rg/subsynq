import hashlib
import json
import re

LEXICON_VERSION = 'sv-noun-0.8.545.1'
LEXICON_LICENSE = 'Egen sammanställning av allmänna substantiv för SubSynq, samma licens som projektet.'
# lemma: (genus, indefinite singular, definite singular, indefinite plural, definite plural). utr = en-ord, neu = ett-ord.
# Excluded on purpose: nouns with two genders, homographs of common adverbs/adjectives/verbs (hem, ljus, mitt, vår ...).
_NOUNS = {
    'barn': ('neu', 'barn', 'barnet', 'barn', 'barnen'),
    'berg': ('neu', 'berg', 'berget', 'berg', 'bergen'),
    'bil': ('utr', 'bil', 'bilen', 'bilar', 'bilarna'),
    'bok': ('utr', 'bok', 'boken', 'böcker', 'böckerna'),
    'bord': ('neu', 'bord', 'bordet', 'bord', 'borden'),
    'brev': ('neu', 'brev', 'brevet', 'brev', 'breven'),
    'berättelse': ('utr', 'berättelse', 'berättelsen', 'berättelser', 'berättelserna'),
    'båt': ('utr', 'båt', 'båten', 'båtar', 'båtarna'),
    'djur': ('neu', 'djur', 'djuret', 'djur', 'djuren'),
    'dörr': ('utr', 'dörr', 'dörren', 'dörrar', 'dörrarna'),
    'flicka': ('utr', 'flicka', 'flickan', 'flickor', 'flickorna'),
    'fönster': ('neu', 'fönster', 'fönstret', 'fönster', 'fönstren'),
    'hav': ('neu', 'hav', 'havet', 'hav', 'haven'),
    'hund': ('utr', 'hund', 'hunden', 'hundar', 'hundarna'),
    'hus': ('neu', 'hus', 'huset', 'hus', 'husen'),
    'katt': ('utr', 'katt', 'katten', 'katter', 'katterna'),
    'monster': ('neu', 'monster', 'monstret', 'monster', 'monstren'),
    'namn': ('neu', 'namn', 'namnet', 'namn', 'namnen'),
    'pojke': ('utr', 'pojke', 'pojken', 'pojkar', 'pojkarna'),
    'problem': ('neu', 'problem', 'problemet', 'problem', 'problemen'),
    'rum': ('neu', 'rum', 'rummet', 'rum', 'rummen'),
    'skepp': ('neu', 'skepp', 'skeppet', 'skepp', 'skeppen'),
    'skog': ('utr', 'skog', 'skogen', 'skogar', 'skogarna'),
    'stad': ('utr', 'stad', 'staden', 'städer', 'städerna'),
    'stol': ('utr', 'stol', 'stolen', 'stolar', 'stolarna'),
    'sång': ('utr', 'sång', 'sången', 'sånger', 'sångerna'),
    'troll': ('neu', 'troll', 'trollet', 'troll', 'trollen'),
    'träd': ('neu', 'träd', 'trädet', 'träd', 'träden'),
    'väg': ('utr', 'väg', 'vägen', 'vägar', 'vägarna'),
    'äpple': ('neu', 'äpple', 'äpplet', 'äpplen', 'äpplena'),
}
LEXICON_SHA256 = hashlib.sha256(json.dumps(_NOUNS, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()

# form -> (genus, kind, plural_identical). A form that belongs to two lemmas or two kinds is dropped (flertydigt).
_FORMS = {}
_AMBIGUOUS = set()
for _gender, _sg, _def, _pl, _defpl in _NOUNS.values():
    for _form, _kind in ((_sg, 'indef'), (_def, 'def')):
        _entry = (_gender, _kind, _sg == _pl)
        if _form in _FORMS and _FORMS[_form] != _entry or _form in (_pl, _defpl) and _form != _sg:
            _AMBIGUOUS.add(_form)
        _FORMS[_form] = _entry
for _form in _AMBIGUOUS:
    _FORMS.pop(_form, None)

# determiner -> (kind of noun form it takes, genus, partner with the other genus)
_DETERMINERS = {
    'en': ('indef', 'utr', 'ett'), 'ett': ('indef', 'neu', 'en'),
    'den': ('def', 'utr', 'det'), 'det': ('def', 'neu', 'den'),
    'min': ('indef', 'utr', 'mitt'), 'mitt': ('indef', 'neu', 'min'),
    'din': ('indef', 'utr', 'ditt'), 'ditt': ('indef', 'neu', 'din'),
    'sin': ('indef', 'utr', 'sitt'), 'sitt': ('indef', 'neu', 'sin'),
    'vår': ('indef', 'utr', 'vårt'), 'vårt': ('indef', 'neu', 'vår'),
}
_POSSESSIVES = {'min', 'mitt', 'din', 'ditt', 'sin', 'sitt', 'vår', 'vårt'}
_PREPOSITIONS = {'i', 'på', 'med', 'till', 'från', 'om', 'för', 'av', 'under', 'över', 'mot', 'hos', 'efter', 'utan', 'vid', 'bakom'}
_QUOTES = set('"\'”“„«»‘’`')
_WORD = re.compile(r'^([^\wÅÄÖåäö]*)([A-Za-zÅÄÖåäöÉéÜü]+)([^\wÅÄÖåäö]*)$')
_PROTECTED_KEYS = ('protected', 'locked', 'sv_protected')


def _tokens(text):
    return re.split(r'(\s+)', text)


def _propose(text):
    if not isinstance(text, str) or not text.strip() or any(ch in _QUOTES for ch in text) or re.search(r'[<>{}\[\]\d]', text):
        return None
    parts = _tokens(text)
    words = [(index, part) for index, part in enumerate(parts) if part and not part.isspace()]
    findings = []
    for position, (index, word) in enumerate(words[:-1]):
        match = _WORD.match(word)
        following = _WORD.match(words[position + 1][1])
        if not match or not following or match.group(3) or following.group(1):
            continue  # punctuation between determiner and noun: not one noun phrase
        determiner = match.group(2).lower()
        noun = following.group(2)
        if determiner not in _DETERMINERS:
            continue
        form = _FORMS.get(noun.lower())
        if form is None:
            continue
        clause_start = position == 0 or re.search(r'[.!?…:;,–—-]$', words[position - 1][1])
        if noun[0].isupper():
            return None  # capitalised noun after a determiner: name or title, keep original
        kind, gender, partner = _DETERMINERS[determiner]
        noun_gender, noun_kind, plural_identical = form
        if noun_kind != kind:
            continue  # other construction (e.g. "den" + indefinite); out of scope
        if gender == noun_gender:
            continue
        if determiner in _POSSESSIVES and plural_identical:
            return None
        if determiner == 'det':
            return None  # "Det boken säger ..." (det = that which) is grammatical: never det -> den
        if determiner == 'den':
            previous = words[position - 1][1].lower().strip('.,!?…:;–—-') if position else ''
            if not (clause_start or previous in _PREPOSITIONS):
                return None
        if match.group(1):
            return None
        original = match.group(2)
        replacement = partner.upper() if original.isupper() and len(original) > 1 else (
            partner[0].upper() + partner[1:] if original[0].isupper() else partner)
        findings.append((index, original, replacement))
    if len(findings) != 1:
        return None  # nothing found, or more than one suspect: no automatic rewrite
    index, original, replacement = findings[0]
    parts[index] = parts[index].replace(original, replacement, 1)
    return ''.join(parts)


def proposals(rows, target_key='sv'):
    result = {}
    for index, row in enumerate(rows or []):
        if not isinstance(row, dict) or any(row.get(key) for key in _PROTECTED_KEYS):
            continue
        proposed = _propose(row.get(target_key)) or (definite_proposal(row) if target_key=='sv' else None)
        if proposed is not None and proposed != row.get(target_key):
            result[index] = proposed
    return result


def safe(before, after, row=None):
    if not isinstance(before, str) or not isinstance(after, str) or before == after:
        return False
    return _propose(before) == after or bool(row and row.get("sv")==before and definite_proposal(row)==after)


def definite_proposal(row):
    if row.get('source_language') not in ('no','nb','nn') or row.get('source_unclear'):
        return None
    text, source = row.get('sv'), row.get('source')
    if not isinstance(text,str) or not isinstance(source,str) or any(c in _QUOTES for c in text) or re.search(r'[<>{}\[\]\d]',text):
        return None
    changes = []
    for gender, _, singular, _, plural in _NOUNS.values():
        if gender != 'neu' or singular == plural:
            continue
        if not re.search(r'\b[Dd]et\s+' + singular + r'\b',source) or re.search(r'\b'+plural+r'\b',source):
            continue
        for match in re.finditer(r'\b([Dd])en(\s+)'+plural+r'\b',text):
            if match.start() and not re.search(r'\b(att|om|när)\s+$',text[:match.start()]):
                continue
            changes.append(text[:match.start()]+match[1]+'et'+match[2]+singular+text[match.end():])
    return changes[0] if len(changes)==1 else None


def preserve_short_reply(before, after):
    words = re.findall(r'\w+',before.casefold())
    return bool(len(words)<=3 and words and words[0] in {
        'hej','hallå','oj','aj','usch','ojdå','åh','aha','hoppsan','jaså','tja','tack','hurra','jaha'
    } and re.findall(r'\w+',after.casefold()) != words)


def agreement_facts(text):
    facts = []
    for word in re.findall(r'\w+',text):
        for gender, base, definite, _, definite_plural in _NOUNS.values():
            if word in (base,definite,definite_plural):
                facts.append(('ett' if gender=='neu' else 'en')+' '+base+' / '+definite+' / '+definite_plural)
    return list(dict.fromkeys(facts))
