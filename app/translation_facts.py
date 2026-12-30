import re
from collections import Counter

ROLES = ('actor', 'recipient', 'person', 'number', 'reference', 'owner', 'relation',
         'negation', 'condition', 'term', 'address')
FACT_SCHEMA = {'type': 'object', 'properties': {
    'role': {'type': 'string', 'enum': list(ROLES)},
    'source': {'type': 'string', 'minLength': 1, 'maxLength': 100},
    'target': {'type': 'string', 'minLength': 1, 'maxLength': 100}},
    'required': ['role', 'source', 'target'], 'additionalProperties': False}
FACT_RULE = (
    ' Check who does what to whom, reference, person and number (including implicit subjects), '
    'ownership, relation, generation, side, gender, conditions and negation. Do not infer missing '
    'details or confuse courtesy with a change of referent. For an affected flag include fact '
    'with the specific role and exact, unique source and target spans inside the two quotes. '
    'Use address only for the same addressee and unchanged facts. Omit fact if not applicable '
    'or if the spans cannot be established. Never repeat boilerplate.')

def valid_fact(flag, source, target):
    fact = flag.get('fact')
    if not isinstance(fact, dict) or set(fact) != {'role','source','target'} or fact['role'] not in ROLES:
        return False
    for side, text in (('source',source), ('target',target)):
        quote, span = flag.get(side + '_quote'), fact[side]
        if (not isinstance(span,str) or not span.strip() or len(span)>100
                or not isinstance(quote,str) or span not in quote or quote not in text or text.count(span)!=1):
            return False
    return True


def words(text):
    return re.findall(r'[^\W\d_]+', text.casefold())


# Evidence of lateral kinship. Reuse across languages only where morphology is
# known. Unknown or compound relations still need both semantic comparisons.
_LATERAL = re.compile(r'\b(?:(great|grande?|gross|gammel|bis)[ -]?)?'
                      r'(aunt|uncle|tante|onkel|moster|faster|morbror|farbror|tía|tío|oncle|zia|zio)(?:n|s)?\b')
_SISTER = {'syster','sister','schwester'}
_BROTHER = {'bror','broder','brother','bruder'}
_GRANDPARENT = {'mormors','morfars','farfars','farmors','grandmother','grandfather',
                'grandparent','grandparents','morföräldrars','farföräldrars','morföräldrar','farföräldrar'}
_PARENT = {'mammas','mors','pappas','fars','mother','father','förälders','parent'}
_OWNERS = ({'min','mitt','mina','my','mein','meiner','meine','meinen','meinem'},
           {'din','ditt','dina','your','dein','deine','deiner','deinem'},
           {'hans','his','sein','seiner','seine','seinem'},
           {'hennes','her','ihr','ihrer','ihre','ihrem'},
           {'vår','våra','vårt','our','unser','unsere','unserer'},
           {'deras','their'})
_SIDES = {'moster':'mother','morbror':'mother','faster':'father','farbror':'father',
          'mors':'mother','mammas':'mother','mother':'mother','fars':'father','pappas':'father','father':'father'}


_OPEN_SIDE = re.compile(r'\b(gammel)?(moster|faster|morbror|farbror)(n|s)?\s+eller\s+(?(1)gammel)(moster|faster|morbror|farbror)(?(3)\3)\b', re.I)
_OPEN_SIDE_FORMS = {('faster', 'moster'): 'syster', ('farbror', 'morbror'): 'bror'}


def _open_side(text):
    def neutral(match):
        pair = tuple(sorted((match.group(2).casefold(), match.group(4).casefold())))
        noun = _OPEN_SIDE_FORMS.get(pair)
        if not noun:
            return match.group()
        ancestor = 'mor- eller farförälders' if match.group(1) else 'förälders'
        return f'{ancestor} {noun}{match.group(3) or ""}'
    return _OPEN_SIDE.sub(neutral, str(text))


def lateral(text):
    text = _open_side(text)
    tokens = words(re.sub(r'\b(?:mor- eller far|far- eller mor)förälders\b','grandparent',text,flags=re.I))
    found = _LATERAL.findall(text.casefold())
    if len(found)==1:
        prefix, noun = found[0]
        generation = 2 if prefix else 1
        side = _SIDES.get(noun)
        # A possessive ancestor shifts the reference by one or two generations.
        lead = text.casefold()[:_LATERAL.search(text.casefold()).start()].strip()
        possessive = re.search(r"\b(\w+?)(?:['’]s)?$", lead)
        if possessive and possessive[1] in _PARENT | _GRANDPARENT:
            ancestor = possessive[1]
            generation += 2 if ancestor in _GRANDPARENT else 1
            side = _SIDES.get(ancestor)
        return (generation, 'f' if noun in {'aunt','tante','moster','faster','tía','zia'} else 'm',
                side)
    siblings = [w for w in tokens if w in _SISTER | _BROTHER]
    ancestors = [w for w in tokens if w in _GRANDPARENT | _PARENT]
    if not found and len(siblings)==len(ancestors)==1:
        ancestor = ancestors[0]
        return (2 if ancestor in _GRANDPARENT else 1, 'f' if siblings[0] in _SISTER else 'm',
                _SIDES.get(ancestor) or ('mother' if ancestor.startswith('mor') else
                                        'father' if ancestor.startswith('far') else None))
    return None


def local_relation(flag, row, key):
    source, target = flag['source_quote'], flag['target_quote']
    if (row['source'].count(source)!=1 or row[key].count(target)!=1
            or not lateral(source) or not lateral(target)
            or lateral(source)!=lateral(row['source']) or lateral(target)!=lateral(row[key])):
        return None
    a,b = lateral(source), lateral(target)
    return (a,b) if a != b else None


def owner_tokens(text):
    return Counter(i for w in words(text) for i, forms in enumerate(_OWNERS) if w in forms)


SPECIAL_TERM = 'BUD/S'
SPECIAL_PLACE = re.compile(r"\b(since|through|after|from|during)\s+bud['’]?s\b", re.I)
_SEAL_CONTEXT = re.compile(r"\bBUD/S\b|\b(?i:navy\s+seals?)\b|\bSEAL\s+(?i:teams?|training|candidates?|course)\b|\bSEALs\b|\bHell\s+Week\b"
                           r"|\b(?i:underwater\s+demolition)\b|\b(?i:frogm[ae]n)\b")
_OTHER_BUD = re.compile(r"\bBud\b(?!['’/])|\bBud['’]s\s+(?i:here|coming|going|gone|not|a|an|the|my|our)\b"
                        r"|\b(?i:flowers?|taste|rose|spring|trees?|plants?|ear|cotton)\b[^.!?]*\b(?i:buds)\b|\b(?i:buds)\b[^.!?]*\b(?i:flowers?|spring|trees?|plants?)\b")
_AFTER_TERM = frozenset(('and but or so when while until then now that if because for in on at with together we i you he she they it '
                         'is was has have had to there here').split())


def special_term(source, context=()):
    source = str(source)
    place = SPECIAL_PLACE.search(source)
    if not place:
        return None
    around = [source, *map(str, context)]
    following = re.match(r"\s+([^\W\d_]+)", source[place.end():])
    owned = bool(following and following[1].casefold() not in _AFTER_TERM)
    if any(_OTHER_BUD.search(text) for text in around):
        return 'other'
    proved = any(_SEAL_CONTEXT.search(text) for text in around)
    if owned:
        return 'unknown' if proved else 'other'
    return 'term' if proved else 'unknown'


def explicit_relation(text):
    text = _open_side(text)
    if re.search(r'\bgreat\s+(?:aunt|uncle)', text, re.I):
        return False
    return bool(_descendant(text) or len(_LATERAL.findall(text.casefold()))==1 or re.search(
        r"\b(?:mother|father|parent|grandmother|grandfather)['’]s\s+(?:sister|brother)\b|\b(?:mors|mammas|fars|pappas|förälders|"
        r"mormors|morfars|farmors|farfars)\s+(?:syster|bror)\b", text, re.I))


_PROPOSAL_CODES = {'amount': 'quantity_changed', 'participants': 'participant_changed', 'direction': 'scope_changed',
                   'relation': 'relation_changed'}


def risk_class(source, target, target_key='sv', source_language=None, neighbours=()):
    from sentence_facts import source_check
    return source_check(source, target, target_key, source_language, neighbours=neighbours)['risk']


def _new_contradiction(source, original, candidate, target_key, source_language, context):
    from sentence_facts import source_check
    def proved(text):
        return {f['fact']: f['reason'] for f in source_check(source, text, target_key, source_language, neighbours=context)['facts']
                if f['status']=='contradiction'}
    new = proved(candidate)
    if new:
        old = proved(original)
        for fact, reason in new.items():
            if fact not in old:
                return _PROPOSAL_CODES.get(fact, reason)
    return None


def proposal_issue(source, original, candidate, flags=(), *, trusted=(), shortening=False, target_key='sv', source_language=None, context=()):
    if candidate == original:
        return None
    old, new = words(original), words(candidate)
    if shortening:
        from sentence_facts import references_kept
        personal = ({'jag','du','han','hon','hen','vi','ni','dem','dig','mig','oss','honom','henne','dom'}
                    if target_key=='sv' else {'i','you','he','she','we','they','him','them','us','me','if','unless'})
        if target_key=='sv' and (('de' in old and old[0]=='de') or ('de' in new and new[0]=='de')):
            personal.add('de')
        def participants(seq):
            # A Swedish reflexive can be implicit in a shorter verb. Keep
            # ordered subjects and any object introducing a distinct person.
            out=[]
            for w in seq:
                if w not in personal:
                    continue
                if out and (out[-1],w) in {('vi','oss'),('jag','mig'),('du','dig')}:
                    continue
                out.append(w)
            return out
        if (lateral(candidate)!=lateral(original)
                or (owner_tokens(candidate)!=owner_tokens(original) or participants(new)!=participants(old))
                and not references_kept(source, original, candidate, target_key=target_key, source_language=source_language)):
            return 'reference_changed'
    relation = lateral(source)
    if relation and (lateral(original) or any(lateral(f.get('source_quote','')) for f in flags)):
        result = lateral(candidate)
        if not result:
            return 'novel_unverified'
        if result != relation and result != lateral(original):
            return 'relation_changed'
        if owner_tokens(original) and owner_tokens(original)!=owner_tokens(candidate):
            return 'owner_changed'
        if owner_tokens(source) and not owner_tokens(candidate):
            return 'owner_lost'
        if owner_tokens(candidate) != owner_tokens(original) and owner_tokens(source) != owner_tokens(candidate):
            return 'owner_changed'
    # Only a positively identified technical term gets the stricter support
    # requirement. A multiword explanation goes to the ordinary semantic judge.
    for f in flags:
        fact = f.get('fact') or {}
        if fact.get('role') not in ('term','relation') or not valid_fact(f,source,original):
            continue
        newly = list((Counter(new)-Counter(old)).elements())
        known = set(words(source)) | set(old) | {w for text in trusted for w in words(text)}
        if not relation and len(newly)==1 and newly[0] not in known:
            term = newly[0]
            supported = any(term.startswith(w) and term[len(w):] in ('s','en','et','er','ar','or','ing','ed')
                            for w in known if len(w)>=4)
            if not supported and not any(term[:i] in known and term[i:] in known for i in range(3,len(term)-2)):
                return 'novel_unverified'

    from sentence_facts import semantic_risk
    return (fact_change(source, original, candidate, target_key=target_key, source_language=source_language)
            or semantic_risk(source, original, candidate, target_key=target_key, source_language=source_language, context=context)
            or _new_contradiction(source, original, candidate, target_key, source_language, context))


# Measured by the row's own words: the source says something else than the candidate.
_MEASURED = frozenset(('relation_changed', 'owner_changed', 'negation_added', 'condition_lost', 'value_judgement_added'))


def proposal_evidence(source, original, candidate, flags=(), *, trusted=(), shortening=False, target_key='sv', source_language=None, context=()):
    if candidate == original:
        return dict(issue=None, status='unchanged', facts=[])
    from sentence_facts import amounts, fact_outcomes
    issue = proposal_issue(source, original, candidate, flags, trusted=trusted, shortening=shortening,
                           target_key=target_key, source_language=source_language, context=context)
    facts = fact_outcomes(source, original, candidate, target_key=target_key, source_language=source_language, context=context)
    old, new, said = amounts(original, target_key), amounts(candidate, target_key), amounts(source, source_language)
    if old != new:
        outcome, reason = (('restored', 'stated_by_source') if new and new == said else
                           ('contradicted', 'source_states_current') if old and old == said else
                           ('undetermined', 'source_differs' if said else 'not_read_in_source'))
        facts.insert(0, dict(fact='quantity', risk=None if outcome == 'restored' else 'quantity_changed',
                             outcome=outcome, reason=reason))
    outcomes = {f['outcome'] for f in facts}
    if issue and not any(f['risk'] == issue for f in facts):
        # Found by a rule of proposal_issue or fact_change, not by the fact readers.
        outcome = 'contradicted' if issue in _MEASURED else 'undetermined'
        if not (issue == 'number_added' and 'contradicted' in outcomes):
            facts.append(dict(fact='rule', risk=issue, outcome=outcome, reason=issue))
            outcomes.add(outcome)
    status = next((s for s in ('contradicted', 'undetermined', 'restored') if s in outcomes), 'no_known_change')
    return dict(issue=issue, status=status, facts=facts)


# Deterministic evidence only. A recognised contradiction is a defect; an unrecognised word is never one. Address,
# names and metaphors are not family relations, so a relation used as a title or a call is left to the reviewer.
FACT_CHECK_VERSION = 'facts-578-v1'

# Swedish kinship word formation: ascending, lateral and descending elements, optional linking -s, one final inflection.
_KIN_ELEMENTS = (
    ('gammel', 'G'), ('morbröder', 'L'), ('farbröder', 'L'), ('morbror', 'L'), ('farbror', 'L'), ('mostrar', 'L'),
    ('fastrar', 'L'), ('moster', 'L'), ('faster', 'L'), ('föräldrar', 'A'), ('förälder', 'A'), ('mödrar', 'A'),
    ('fäder', 'A'), ('systrar', 'L'), ('syster', 'L'), ('bröder', 'L'), ('bror', 'L'), ('broder', 'L'), ('kusiner', 'L'),
    ('kusin', 'L'), ('döttrar', 'D'), ('dotter', 'D'), ('söner', 'D'), ('barn', 'D'), ('son', 'D'), ('mor', 'A'),
    ('far', 'A'), ('moder', 'A'), ('fader', 'A'))
_KIN_ENDINGS = ('', 's', 'n', 'ns', 'en', 'ens', 'na', 'nas', 'er', 'ers', 'erna', 'ernas', 'ar', 'ars', 'arna', 'arnas')
_PHASE = {'A': 0, 'L': 1, 'D': 2}


def _kin_parses(word, limit=16):
    parses = []

    def walk(position, seen):
        if len(parses) >= limit:
            return
        rest = word[position:]
        if seen and rest in _KIN_ENDINGS:
            parses.append(list(seen))
        for element, kind in _KIN_ELEMENTS:
            if word.startswith(element, position):
                after = position + len(element)
                walk(after, seen + [(element, kind, linked)])
                if word.startswith('s', after) and after + 1 < len(word):
                    walk_linked(after + 1, seen + [(element, kind, linked)])

    linked = False

    def walk_linked(position, seen):
        nonlocal linked
        linked = True
        try:
            walk(position, seen)
        finally:
            linked = False
    walk(0, [])
    return parses


def _well_formed(parse):
    kinds = [kind for _element, kind, _linked in parse]
    if 'G' in kinds[1:]:
        return False
    if kinds[0] == 'G':
        rest = parse[1:]
        if not rest or rest[0][1] == 'D' or (rest[0][1] == 'L' and rest[0][0] not in
                                              ('moster', 'faster', 'morbror', 'farbror', 'mostrar', 'fastrar', 'morbröder', 'farbröder')):
            return False
        kinds = kinds[1:]
    links = [linked for _element, _kind, linked in parse][len(parse) - len(kinds):]
    phases = [_PHASE[kind] for kind in kinds]
    # A genitive link ('fasters' + 'mor') can be read as a possessive phrase written together: not provably malformed.
    if any(b < a and not link for a, b, link in zip(phases, phases[1:], links[1:])):
        return False
    return kinds.count('L') <= 1


def kinship_form_issue(word):
    word = str(word).casefold().replace('-', '')
    parses = [p for p in _kin_parses(word) if len(p) >= 2]
    if not parses:
        return None
    return None if any(_well_formed(p) for p in parses) else 'malformed'


_WORD_SPAN = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*-?")


def malformed_kinship(text, following=''):
    found = []
    spans = list(_WORD_SPAN.finditer(str(text)))
    for index, match in enumerate(spans):
        word = match.group()
        if word.endswith('-'):
            if index != len(spans) - 1 or str(text)[match.end():].strip():
                continue
            nxt = re.match(r'\s*([^\W\d_]+)', str(following))
            if not nxt or not nxt.group(1)[:1].islower():
                continue
            word = word + nxt.group(1)
        if kinship_form_issue(word):
            found.append(match.group())
    return found


_EN_KIN = re.compile(r"\b(?:aunt|uncle|auntie|grand(?:mother|father|parent)s?|mother|father|sister|brother|parent|niece|nephew|"
                     r"tante|onkel|schwester|bruder|tía|tío|tia|tio|oncle|zia|zio|moster|faster|morbror|farbror|syster|bror|"
                     r"mormor|morfar|farmor|farfar)\b", re.I)


def has_kinship(text):
    return bool(_EN_KIN.search(str(text))) or bool(lateral(str(text)))


_POSSESSIVE = {
    **dict.fromkeys(('my', 'min', 'mitt', 'mina', 'mein', 'meine', 'meiner', 'meinen', 'meinem', 'mon', 'ma', 'mes', 'mi', 'mis',
                     'mio', 'mia', 'miei', 'mie', 'min', 'mine'), '1s'),
    **dict.fromkeys(('your', 'din', 'ditt', 'dina', 'dein', 'deine', 'deiner', 'deinen', 'deinem', 'ton', 'ta', 'tes', 'tu', 'tus',
                     'er', 'ert', 'era', 'dine'), '2'),
    **dict.fromkeys(('his', 'hans', 'sein', 'seine', 'seiner', 'seinen', 'seinem'), '3m'),
    **dict.fromkeys(('her', 'hennes'), '3f'),
    **dict.fromkeys(('sin', 'sitt', 'sina'), '3r'),
    **dict.fromkeys(('our', 'vår', 'vårt', 'våra', 'unser', 'unsere', 'unserer', 'unseren', 'unserem', 'notre', 'nos', 'vores'), '1p'),
    **dict.fromkeys(('their', 'deras', 'leur', 'leurs'), '3p'),
}


_ANCESTOR_LEAD = re.compile(r"([^\W\d_]+?)(?:['’]s)?\s*$")


# Descendants of a sibling. Only a single unambiguous noun phrase is
# evidence. Swedish can express a neutral branch with "syskonbarn".
_NIBLING = re.compile(
    r"\b(?:(?P<girl>niece|nichte|sobrina|nièce)|(?P<boy>nephew|neffe|sobrino|neveu)|"
    r"(?P<side>bror|brors|syster|systers|syskon|broder|broders)(?P<child>dotter|son|barn)|"
    r"(?P<owner>brother|sister)['’]s\s+(?P<english>daughter|son|child))\b", re.I)


def _descendant(text):
    matches = list(_NIBLING.finditer(str(text)))
    if len(matches) != 1:
        return None
    match = matches[0]
    child = (match['child'] or match['english'] or '').casefold()
    gender = ('f' if match['girl'] or child in ('dotter','daughter') else
              'm' if match['boy'] or child=='son' else None)
    parent = (match['side'] or match['owner'] or '').casefold()
    branch = 'brother' if parent.startswith('bro') else 'sister' if parent.startswith(('syst','sist')) else None
    return -1,gender,branch


def _relation_span(text):
    low = str(text).casefold()
    if _descendant(low):
        return _NIBLING.search(low).span()
    found = list(_LATERAL.finditer(low))
    if len(found) == 1:
        start, end = found[0].span()
        lead = _ANCESTOR_LEAD.search(low[:start])
        if lead and lead.group(1) in _PARENT | _GRANDPARENT:
            start = lead.start()
        return start, end
    tokens = [m for m in re.finditer(r"[^\W\d_]+", low) if m.group() in _SISTER | _BROTHER | _GRANDPARENT | _PARENT]
    return (tokens[0].start(), tokens[-1].end()) if tokens else None


def relation_owner(text):
    text = _open_side(text)
    span = _relation_span(text)
    if span is None:
        return None
    lead = re.findall(r"[^\W\d_]+", str(text)[:span[0]].casefold())
    return _POSSESSIVE.get(lead[-1]) if lead else None


def _owners_agree(a, b):
    if a is None or b is None or a == b:
        return True
    return '3r' in (a, b) and {a, b} - {'3r'} <= {'3m', '3f', '3p'}


def bound_relation(text):
    relation = _descendant(text) or lateral(text)
    text = _open_side(text)
    span = _relation_span(text) if relation else None
    if not span:
        return relation
    text = str(text)
    after, lead = text[span[1]:], text[:span[0]]
    if re.match(r"\s+[^\W\d_]", after) and re.match(r"\s+([^\W\d_])", after).group(1).isupper() and not relation_owner(text):
        return None
    if (not lead.strip() or re.search(r'[,!?:;.]\s*$', lead)) and re.match(r"\s*(?:[,!?]|$)", after):
        return None
    return relation


_SIDE_NAMES = {'mother': 'mors sida', 'father': 'fars sida', 'sister': 'systers barn', 'brother': 'brors barn'}


def relation_fact(source, target, neighbours=()):
    a, b = bound_relation(source), bound_relation(target)
    if not a or not b:
        return None
    if a[0]!=b[0] or (a[1] and b[1] and a[1]!=b[1]):
        return {'status': 'contradiction', 'role': 'relation', 'aspect': 'generation' if a[0] != b[0] else 'gender',
                'source': a, 'target': b}
    if a[2] and b[2] and a[2] != b[2]:
        return {'status': 'contradiction', 'role': 'relation', 'aspect': 'side', 'source': a, 'target': b}
    if not _owners_agree(relation_owner(source), relation_owner(target)):
        return {'status': 'contradiction', 'role': 'owner', 'aspect': 'owner', 'source': a, 'target': b}
    if b[2] and not a[2]:
        sides = {r[2] for r in (bound_relation(n) for n in neighbours) if r and r[:2] == a[:2] and r[2]}
        if sides != {b[2]}:
            return {'status': 'unsupported_precision', 'role': 'relation', 'aspect': 'side', 'source': a, 'target': b}
    return None


def _kin_quote(text):
    text = str(text)
    span = _relation_span(text)
    quote = text[span[0]:span[1]] if span else text
    return quote if quote.strip() and text.count(quote) == 1 else text


def _describe(relation):
    generation, gender, side = relation
    if generation == -1:
        return _SIDE_NAMES.get(side,'syskonbarn') + {'f':', flicka eller kvinna','m':', pojke eller man'}.get(gender,'')
    kind = {1: 'förälders syskon', 2: 'mor- eller farförälders syskon'}.get(generation, f'syskon {generation} generationer upp')
    return f"{kind}, {'kvinna' if gender == 'f' else 'man'}" + (f", {_SIDE_NAMES[side]}" if side else '')


def _unrelated_parent(target):
    return re.search(r'\b(?:min|din|sin|hans|hennes|deras|vår)\s+((?:brud|brudgum|make|maka)s?(?:dotter|son|barn))\b',target,re.I)


_FACT_TEXT = {'amount': ('number', 'Beloppet, enheten eller valutan skiljer sig från källan.'),
              'negation': ('negation', 'Källan och översättningen säger motsatsen: en nekning har fallit bort eller lagts till.'),
              'participants': ('actor', 'Personerna är utbytta eller har bytt roll jämfört med källan.'),
              'direction': ('reference', 'Riktningen är den motsatta mot källans.')}


def _source_flags(row, source, target, target_key, neighbours):
    from sentence_facts import source_check
    if not row.get('source_language'):
        return []
    return [{'id': row['id'], 'category': 'meaning', 'source_quote': source, 'target_quote': target, 'reason': _FACT_TEXT[f['fact']][1],
             'fact': {'role': _FACT_TEXT[f['fact']][0], 'source': source, 'target': target}, 'check': FACT_CHECK_VERSION}
            for f in source_check(source, target, target_key, row['source_language'], neighbours=neighbours)['facts']
            if f['status']=='contradiction' and f['fact'] in _FACT_TEXT]


def fact_flags(rows, target_key='sv'):
    flags = []
    for index, row in enumerate(rows):
        source, target = str(row.get('source') or ''), str(row.get(target_key) or '')
        if not source.strip() or not target.strip() or source == target:
            continue
        if not row.get('source_unclear'):
            neighbours = [str(rows[j].get('source') or '') for j in (index - 1, index + 1) if 0 <= j < len(rows)]
            fact = relation_fact(source, target, neighbours)
            if fact and fact['status'] == 'contradiction':
                source_quote, target_quote = _kin_quote(source), _kin_quote(target)
                what = 'ägaren' if fact['role'] == 'owner' else {'generation': 'generationen', 'gender': 'könet',
                                                                 'side': 'släktgrenen'}[fact['aspect']]
                flags.append({'id': row['id'], 'category': 'meaning', 'source_quote': source_quote, 'target_quote': target_quote,
                              'reason': f'Släktskapet har ändrats: {what} skiljer sig. Källan anger {_describe(fact["source"])}, '
                                        f'översättningen {_describe(fact["target"])}.',
                              'fact': {'role': fact['role'], 'source': source_quote, 'target': target_quote},
                              'check': FACT_CHECK_VERSION})
            flags.extend(_source_flags(row, source, target, target_key, neighbours))
        if target_key == 'sv' and has_kinship(source):
            following = str(rows[index + 1].get(target_key) or '') if index + 1 < len(rows) else ''
            # A wedding role as the parent changes the relationship. Require
            # positive source evidence and a possessive, never an unknown word alone.
            if _descendant(source) and bound_relation(source):
                error = _unrelated_parent(target)
                if error:
                    flags.append(dict(id=row['id'],category='meaning',source_quote=source,target_quote=error[1],
                        reason='Källan anger ett syskons barn. Ordet anger en annan relation. Bevara ägare och kön utan att gissa vilket syskon som avses.',
                        fact=dict(role='relation',source=_kin_quote(source),target=error[1]),
                        check=FACT_CHECK_VERSION))
            for word in malformed_kinship(target, following):
                flags.append({'id': row['id'], 'category': 'grammar', 'source_quote': source, 'target_quote': word,
                              'reason': f'Släktskapsordet "{word}" är felbildat: ingen svensk släktrelation byggs i den ordningen. '
                                        'Uttryck relationen med ord som källan stöder, utan att välja en släktgren källan inte anger.',
                              'check': FACT_CHECK_VERSION})
    return flags


def fact_notes(source, target, target_key='sv'):
    notes = {}
    fact = relation_fact(source, target)
    if fact:
        notes['relation'] = {'status': fact['status'] if fact['status'] == 'contradiction' else 'side_not_in_this_source_row',
                             'aspect': fact['aspect'], 'source': _describe(fact['source']), 'target': _describe(fact['target'])}
    elif bound_relation(source) and not bound_relation(target) and has_kinship(source):
        notes['relation'] = {'status': 'target_relation_not_recognised', 'source': _describe(bound_relation(source))}
    if target_key == 'sv' and has_kinship(source):
        malformed = malformed_kinship(target)
        if malformed:
            notes['word_formation'] = {'malformed_kinship': malformed}
    if notes:
        notes['note'] = 'Lexical evidence only. Check the actual dialogue; unknown is not a contradiction.'
    return notes


# Evaluative words with local resources. A proposal may not add a value judgement its source lacks. The target lists
# hold only words that are evaluative in that target; the source list covers every language with a local lexicon.
_TARGET_EVALUATIVE = {
    'sv': frozenset(('tyvärr lyckligtvis dum dumma dumt idiot idioten idiotisk idiotiskt fantastisk fantastiskt underbar underbart '
                     'underbara hemsk hemskt hemska fruktansvärd fruktansvärt jävla jäkla förbannad förbannade stackars äcklig äckligt '
                     'ful fult härlig härligt tråkig tråkigt galen galet löjlig löjligt patetisk patetiskt usel uselt perfekt grym '
                     'grymt korkad korkat dumbom skitbra toppen äntligen otrolig jättebra superbra snygg snyggt vacker vackert').split()),
    'en': frozenset(('unfortunately sadly luckily fortunately stupid idiot idiotic fantastic wonderful terrible awful horrible '
                     'damn damned fucking bloody disgusting ugly lovely boring crazy ridiculous pathetic lousy perfect amazing '
                     'awesome finally beautiful').split()),
}
_SOURCE_EVALUATIVE = frozenset(set().union(*_TARGET_EVALUATIVE.values()) | set((
    'poor good bad nice great pretty fine '
    'leider glücklicherweise dumm blöd toll wunderbar schrecklich furchtbar verdammt scheiße hässlich schön gut schlecht endlich '
    'malheureusement heureusement stupide magnifique merveilleux terrible horrible putain merde pauvre moche beau belle bon mauvais '
    'desafortunadamente afortunadamente estúpido idiota maravilloso mierda pobre feo hermoso bueno malo '
    'dessverre desværre heldigvis dumme forferdelig forfærdelig jævla jævlig stakkars stygg grim vakker smuk '
    'bra dårlig god godt flott fin fint').split()))
_NEGATION_WORDS = frozenset(('inte icke ej aldrig ingen inget inga ingenting not never no nobody nothing none neither nor nicht '
                             'kein keine keinen keiner nie niemals jamais nunca nada nadie ikke aldri').split())
_CONDITION_WORDS = frozenset(('om ifall såvida if unless provided wenn falls sofern si hvis dersom').split())
_NUMBER_WORDS = {w: str(i) for i, group in enumerate((
    'zero noll null', 'one en ett eins', 'two två zwei', 'three tre drei', 'four fyra vier', 'five fem fünf', 'six sex sechs',
    'seven sju sieben', 'eight åtta acht', 'nine nio neun', 'ten tio zehn', 'eleven elva elf', 'twelve tolv zwölf')) for w in group.split()}


def _latin_share(text):
    letters = [c for c in str(text) if c.isalpha()]
    return sum(c.isascii() or 'À' <= c <= 'ɏ' for c in letters) / len(letters) if letters else 0.0


def _negated(text, language=None):
    from meaning_guard import negations
    import source_facts
    return bool(set(words(text)) & _NEGATION_WORDS or negations(text, language) or any(
        n[1] for l in source_facts.languages(text, language) for n in source_facts.read(text, l).negations))


def fact_change(source, original, candidate, *, target_key='sv', source_language=None):
    if candidate == original:
        return None
    old, new, src = Counter(words(original)), Counter(words(candidate)), set(words(source))
    added = set(new) - set(old)
    readable = _latin_share(source) >= .8
    if readable and added & _TARGET_EVALUATIVE.get(target_key, frozenset()) and not src & _SOURCE_EVALUATIVE:
        return 'value_judgement_added'
    if readable and added & _NEGATION_WORDS and not set(old) & _NEGATION_WORDS and not _negated(source, source_language):
        return 'negation_added'
    def numbers(text):
        return set(re.findall(r'\d+(?:[.,]\d+)?', str(text))) | {_NUMBER_WORDS[w] for w in words(text) if w in _NUMBER_WORDS}
    from sentence_facts import amounts
    old_values, proposed = amounts(original,target_key), amounts(candidate,target_key)
    if old_values != proposed and (old_values or proposed):
        if proposed != amounts(source, source_language) or not proposed:
            if set(re.findall(r'\d+(?:[.,]\d+)?', str(candidate))) - numbers(original) - numbers(source):
                return 'number_added'
            if old_values:
                return 'quantity_changed'
    if (readable and src & _CONDITION_WORDS and set(old) & _CONDITION_WORDS and not set(new) & _CONDITION_WORDS):
        return 'condition_lost'
    if target_key=='sv' and _descendant(source) and bound_relation(source):
        if _unrelated_parent(candidate):
            return 'malformed_term'
        if _descendant(original) and not _descendant(candidate):
            return 'relation_changed'
    before, after = relation_fact(source, original), relation_fact(source, candidate)
    if after and after['status'] == 'contradiction' and not (before and before['status'] == 'contradiction'):
        return 'relation_changed' if after['role'] == 'relation' else 'owner_changed'
    if after and after['status']=='unsupported_precision' and (not before or before['target']!=after['target']):
        return 'side_invented'
    if target_key == 'sv' and has_kinship(source) and malformed_kinship(candidate) and not malformed_kinship(original):
        return 'malformed_term'
    return None


def fact_defects(source, target, target_key='sv'):
    fact = relation_fact(source, target)
    count = int(bool(fact and fact['status'] == 'contradiction'))
    if target_key == 'sv' and has_kinship(source):
        count += len(malformed_kinship(target))
    return count


_LOCAL_GRAMMAR = frozenset(('sv',))


def grammar_support(target_key):
    if target_key in _LOCAL_GRAMMAR:
        return {'target': target_key, 'grammar': 'local', 'meaning': 'local'}
    return {'target': target_key, 'grammar': 'unsupported', 'reason': 'no_local_grammar_resource', 'meaning': 'local'}


def final_fact_check(rows, target_key='sv'):
    flags = fact_flags(rows, target_key)
    counts = Counter('malformed_kinship' if f['category'] == 'grammar' else f'contradiction_{f["fact"]["role"]}' for f in flags)
    unsupported = 0
    from sentence_facts import source_check
    uncertain, languages = Counter(), Counter()
    for index, row in enumerate(rows):
        if row.get('source_unclear'):
            continue
        neighbours = [str(rows[j].get('source') or '') for j in (index - 1, index + 1) if 0 <= j < len(rows)]
        fact = relation_fact(str(row.get('source') or ''), str(row.get(target_key) or ''), neighbours)
        unsupported += bool(fact and fact['status'] == 'unsupported_precision')
        source, target = str(row.get('source') or ''), str(row.get(target_key) or '')
        if source.strip() and target.strip() and source != target:

            check = source_check(source, target, target_key, row.get('source_language'), neighbours=neighbours)
            uncertain.update(f['reason'] for f in check['facts'] if f['status']=='unknown')
            languages.update(filter(None, (check.get('unsupported'),)))
    result = {'version': FACT_CHECK_VERSION, **grammar_support(target_key), 'checked_rows': len(rows),
              'findings': len(flags), 'unsupported_precision': unsupported, **dict(sorted(counts.items())),
              'uncertain': dict(sorted(uncertain.items())), 'language_unsupported': languages['language_unsupported'],
              'language_missing': languages['language_missing'], 'supported': not languages}
    return result
