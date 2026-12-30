from collections import Counter
from decimal import Decimal, InvalidOperation
import hashlib
import re
import unicodedata

import meaning_guard
from meaning_guard import quantities
import source_facts

_SCALE = {'km': ('meter',1000), 'cm':('meter',Decimal('.01')), 'mm':('meter',Decimal('.001')),
          'kg':('g',1000), 'mg':('g',Decimal('.001')), 'hour':('second',3600), 'minute':('second',60)}
_GROUPS = re.compile(r'(?<![\d.,])\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?!\d)')
_CLOCK = re.compile(r'(?<!\d)([01]?\d|2[0-3]):([0-5]\d)\s*([ap]\.?m\.?)?(?!\w)',re.I)
_AMBIGUOUS = re.compile(r'\d[.,]\d{3}(?!\d)|\d\s*[/–—]\s*\d|[~≈]')


def _clock(m):
    hour = int(m[1])
    if m[3]:
        if not 1 <= hour <= 12:
            return m[0]
        hour = hour % 12 + 12 * (m[3][0].lower() == 'p')
    return f'{hour:02}:{m[2]} '


# Written durations and fractions the number reader does not know, as digits with a unit it does know.
_FRACTIONS = [(re.compile(p,re.I),r) for p,r in (
    (r"\b(?:three[- ]quarters of an hour|trois quarts d['’]heure|tres cuartos de hora|tre quarti d['’]ora|dreiviertelstunden?|(?<!i )tre kvart(?!s| i | över))\b", '45 min'),
    (r"\b(?:a |one )?quarter of an hour\b|\bun quart d['’]heure\b|\bun cuarto de hora\b|\bun quarto d['’]ora\b|\b(?:eine )?viertelstunde\b"
     r"|\ben kvart(?! i | över| på| av)\b|\bet kvarter(?! (?:over|på|i))\b", '15 min'),
    (r"\bhalf an hour\b|\bhalf[- ]hour\b|\b(?:en )?halvtimme\b|\b(?:en )?halvtime\b|\b(?:una )?mezz['’]ora\b", '0.5 hour'),
    (r"\bhalf a (minute|kilo|kilometer|kilometre)\b", r'0.5 \1'),
    (r'\b(?:anderthalb|eineinhalb|halvannan|halvannen|halvanden)\b', '1.5'), (r'\bzweieinhalb\b','2.5'), (r'\bdreieinhalb\b','3.5'),
    (r"\bun['’]ora\b", '1 ora'))]
_ARTICLE = re.compile(r'\b(?:an(?= hour\b)|a(?= (?:minute|kilo|kilometer|kilometre)\b))',re.I)
_AND_HALF = [tuple(p.split()) for p in ('and a half','och en halv','och ett halvt','og en halv','og et halvt','und eine halbe',
                                       'et demie','et demi','y media','y medio','e mezza','e mezzo')]
_BASE_WORD = {'second':'seconds','meter':'meter','g':'gram'}
_SUBUNIT = {('euro','cent'):'euro',('dollar','cent'):'dollar',('pound','penny'):'gbp',('krona','ore'):'kronor'}


def _written(value):
    value = Decimal(value)
    # Four decimals: three would read as a thousands group.
    return str(int(value)) if value==value.to_integral_value() else f'{value:.4f}'


def _compose(text, language=None):
    code = meaning_guard._language_code(language)
    changed = text
    for pattern, digits in _FRACTIONS:
        changed = pattern.sub(digits,changed)
    if code in (None,'en'):
        changed = _ARTICLE.sub('1',changed)
    reset = meaning_guard._LANGUAGE.set(code)
    try:
        tokens = meaning_guard._tokens(changed)
        def half(i):
            for words in _AND_HALF:
                if tuple(t.text for t in tokens[i:i+len(words)])==words and all(t.spaced for t in tokens[i:i+len(words)]):
                    return len(words)
            return 0
        parts, i = [], 0
        while i < len(tokens):
            found = meaning_guard._number_at(tokens,i,allow_weak=True) if tokens[i].kind in ('num','word') else None
            if not found or not isinstance(found[0],Decimal):
                i += 1
                continue
            value, end = found
            extra = half(end)
            value, end, rewritten = value + Decimal('.5') * bool(extra), end + extra, bool(extra)
            unit = meaning_guard._unit_at(tokens,end) if end < len(tokens) and tokens[end].spaced else None
            if not unit:
                i += 1
                continue
            end += unit[2]
            extra = 0 if rewritten else half(end)
            if extra and unit[0] in _SCALE:
                value, end, rewritten = value + Decimal('.5'), end + extra, True
            parts.append([i,end,value,unit[0],rewritten])
            i = end
        merged = []
        for part in parts:
            start,end,value,unit,_rewritten = part
            if merged:
                last = merged[-1]
                gap = tokens[last[1]:start]
                near = (not gap or len(gap)==1 and gap[0].text in meaning_guard._JOINERS and gap[0].spaced) and tokens[start].gap.strip() in ('',',')
                base, factor = _SCALE.get(last[3],(last[3],1))
                small, share = _SCALE.get(unit,(unit,1))
                if near and base==small and share<factor and 0<=value*share<factor:
                    last[1:] = [end, (last[2]*factor+value*share)/factor, last[3], True]
                    continue
                if near and (last[3],unit) in _SUBUNIT and 0<=value<100 and last[2]==last[2].to_integral_value():
                    last[1:] = [end, last[2]+value/100, last[3], True]
                    continue
            merged.append(list(part))
        if not any(p[4] for p in merged):
            return changed
        out, at = [], 0
        for start,end,value,unit,rewritten in merged:
            if not rewritten:
                continue
            out += [t.gap+t.text for t in tokens[at:start]]
            base, factor = _SCALE.get(unit,(unit,1))
            word = _BASE_WORD.get(base) or next((w for (big,_),w in _SUBUNIT.items() if big==unit),unit)
            out.append(f'{tokens[start].gap}{_written(value*factor)} {word}')
            at = end
        return ''.join(out + [t.gap+t.text for t in tokens[at:]])
    finally:
        meaning_guard._LANGUAGE.reset(reset)


def amounts(text, language=None):
    text = _GROUPS.sub(lambda m: ''.join(m[0].split()), str(text))
    text = _compose(_CLOCK.sub(_clock, text), language)
    result = []
    for q in quantities(text,language):
        if q[0]=='n' and not q[3]:
            unit, factor = _SCALE.get(q[2], (q[2],1))
            try:
                q = ('n',Decimal(q[1]) * factor,unit,False)
            except InvalidOperation:
                pass
        result.append(q)
    return tuple(result)


# Rounding, limits, comparisons and parts, in every language the stop is used for. With one of them the digits in the row
# are not the whole amount, so a difference proves nothing.
_INEXACT = re.compile(r"(?<!\w)(?:about|around|circa|ca|roughly|approximately|almost|nearly|over|under|above|below|more|less|least|most|than|up to|"
    r"half|halves|quarters?|double|twice|triple|couple|few|several|dozens?|hundreds?|extra|another|plus|minus|"
    r"ungefär|cirka|runt|omkring|nästan|drygt|knappt|kring|mer|mera|mindre|minst|högst|än|till|halv[at]?|kvart|dubbel[lt]?|dubbla|par|några|fler|tusentals|hundratals|dussin|ytterligare|"
    r"omtrent|nesten|næsten|rundt|over|mindst|højst|høyst|enn|end|dobbelt|noen|nogle|"
    r"etwa|ungefähr|rund|fast|knapp|über|unter|mehr|weniger|mindestens|höchstens|als|halb\w*|viertel|doppelt|paar|einige|noch|"
    r"environ|presque|près|plus|moins|demi\w*|quart|double|quelques|encore|"
    r"casi|unos|unas|alrededor|aproximadamente|más|menos|medi[oa]|cuarto|doble|algunos|otros|otras|"
    r"quasi|più|meno|mezz\w*|quarto|doppio|altri|altre|qualche|"
    r"около|почти|примерно|больше|меньше|более|менее|полтор\w*|пол\w*|ещё|еще|"
    r"लगभग|करीब|आधा|आधे|डेढ़|ढाई|साढ़े|சுமார்|அரை|ஏறக்குறைய)(?!\w)|[約约半余餘강±<>≤≥+]|ほど|くらい|ぐらい|以上|以下|未満|左右|大概|大約|差不多|多",re.I)


# Denials in languages without a reader of their own here.
_OTHER_DENIAL = re.compile(r'नहीं|नही|(?<!\S)(?:मत|न|ना|बिना)(?!\S)|இல்லை|இல்லாமல்|வேண்டாம்|唔|冇|(?<!\w)(?:без|ни|нету)(?!\w)')
AMOUNT_LANGUAGES = frozenset('sv no da de en fr it es ja hi ru zh yue ta'.split())


_KINDS = tuple(frozenset(words.split()) for words in (
    'dollar euro pound yen yuan rupee ruble franc krona sek nok dkk cad aud nzd won lira peso', 'second minute hour day week month year',
    'meter km cm mm mile foot inch yard', 'g kg pound lb oz ton'))
_SAME_NAME = tuple(frozenset(words.split()) for words in ('krona sek', 'krona nok', 'krona dkk', 'dollar cad', 'dollar aud', 'dollar nzd', 'pound lb'))
_SLANG = re.compile(r'(?<!\w)(?:bucks?|quid|spänn|pix)(?!\w)', re.I)


def _unit_change(a, b, source, target):
    if a[3] != b[3] or a[2] == b[2] or frozenset((a[2], b[2])) in _SAME_NAME or _SLANG.search(f'{source} {target}'):
        return None
    kind = next((n for n, kind in enumerate(_KINDS) if {a[2], b[2]} <= kind), None)
    return None if kind is None else 'unit_contradiction' if kind else 'currency_contradiction'


def _number_spans(tokens):
    spans, i = [], 0
    while i < len(tokens):
        found = meaning_guard._number_at(tokens, i) if tokens[i].kind in ('num', 'word') else None
        if not found or found[1] <= i:
            i += 1
            continue
        spans.append((i, found[1], found[0]))
        i = found[1]
    return spans


def _digits_for_words(plain):
    tokens = meaning_guard._tokens(plain)
    spans = _number_spans(tokens)
    if len(spans) != 1:
        return None
    start, end, value = spans[0]
    if (not isinstance(value, Decimal) or value < 2 or end >= len(tokens) or not tokens[end].spaced
            or not meaning_guard._unit_at(tokens, end)):
        return None
    return ''.join([*(t.gap + t.text for t in tokens[:start]), tokens[start].gap, _written(value), *(t.gap + t.text for t in tokens[end:])])


def _amount_reading(text, language):
    reset = meaning_guard._LANGUAGE.set(meaning_guard._language_code(language))
    try:
        return _read_amount(text, language)
    finally:
        meaning_guard._LANGUAGE.reset(reset)


def _read_amount(text, language):
    text = str(text)
    plain = _GROUPS.sub(lambda m: ''.join(m[0].split()),text)
    if re.search(r'[?？؟]',text):
        return None, 'question'
    if _AMBIGUOUS.search(text) or meaning_guard._numeric_symbols(text):
        return None, 'ambiguous_notation'
    if _INEXACT.search(plain):
        return None, 'inexact_amount'
    count = len(re.findall(r'\d+(?:[.,]\d+)?',plain))
    if not count:
        spelled = _digits_for_words(plain)
        if spelled:
            plain, count = spelled, 1
    if count!=1:
        return None, 'several_numbers' if count else 'no_written_number'
    state = meaning_guard.negation_state(text,language)
    if state!='absent' or _OTHER_DENIAL.search(text):
        return None, 'negation_unclear' if state=='unclear' else 'negated'
    code = source_facts.language_code(language)
    if code in source_facts.LANGUAGES and any(n[1] for n in source_facts.read(text,code).negations):
        return None, 'negated'
    # An amount in parts or with a written fraction is compared by amounts(), never used as proof.
    if _compose(plain,language)!=plain:
        return None, 'composed_amount'
    found = amounts(plain,language)
    if len(found)!=1 or found[0][0]!='n' or not isinstance(found[0][1],Decimal) or not found[0][1].is_finite():
        return None, 'unreadable_amount'
    if found[0][1]<0:
        return None, 'signed_amount'
    if re.search(r'(?<!\w)billions?(?!\w)',text,re.I) and code!='en':
        return None, 'ambiguous_scale'
    tokens = meaning_guard._tokens(plain)

    whole = next(((a,b) for a,b,_value in _number_spans(tokens) if tokens[a].kind=='num'), (0,0))
    units, i = 0, 0
    while i < len(tokens):
        if whole[0] < i < whole[1]:
            i += 1
            continue
        if tokens[i].kind=='dash' and i+1<len(tokens) and tokens[i+1].kind=='num':
            return None, 'signed_amount'                 # a sign or the dash of a new speaker
        unit = meaning_guard._unit_at(tokens,i)
        after_number = i>0 and (tokens[i-1].kind=='num' or i==whole[1])
        if unit and (after_number or tokens[i].text not in meaning_guard._ATTACHED_ONLY):
            units += 1
            i += unit[2]
            continue
        if tokens[i].kind=='word' and tokens[i].text not in meaning_guard._WEAK and (
                meaning_guard._word_value(tokens[i].text) is not None or tokens[i].text in meaning_guard._MULTIPLIERS):
            return None, 'several_numbers'
        i += 1
    if units!=1:
        return None, 'several_units' if units else 'unit_missing'
    written = quantities(plain,language)[0]
    return (found[0][1], found[0][2], written[2], written[1]), None


def amount_check(source, target, target_key='sv', language=None, *, original=None):
    def unknown(reason, side=None):
        return dict(status='unknown', reason=reason, side=side)
    language = source_facts.language_code(language)
    if language not in AMOUNT_LANGUAGES:
        return unknown('language_unsupported' if language else 'language_missing', 'source')
    if target_key not in ('sv','en'):
        return unknown('language_unsupported', 'target')
    if not source or not target:
        return unknown('empty_text', 'target' if source else 'source')
    a, reason = _amount_reading(source,language)
    if not a:
        return unknown(reason, 'source')
    if original is not None and original != source:
        heard, reason = _amount_reading(original,language)
        if not heard:
            return unknown(reason, 'original')
        if heard != a:
            return unknown('presentation_changed_amount', 'original')
    b, reason = _amount_reading(target,target_key)
    if not b:
        return unknown(reason, 'target')
    if a[1]!=b[1]:
        change = _unit_change(a,b,source,target)
        return dict(status='contradiction', reason=change, side=None) if change else unknown('different_units')
    if a[0]==b[0]:
        return dict(status='consistent', reason=None, side=None)
    if a[1] not in {'euro','meter','g','second','percent','dollar','krona'}:
        return unknown('unit_not_supported')
    if a[1] in ('dollar','krona') and not any(
            code in source.upper() and code in target.upper() for code in ('USD','SEK','NOK','DKK')):
        return unknown('currency_unclear')
    low, high = sorted((a[0],b[0]))
    if a[2]!=b[2] and high<=low*Decimal('1.1'):
        return unknown('possible_rounding')
    if (low!=low.to_integral_value()) != (high!=high.to_integral_value()) and high-low<1:
        return unknown('possible_rounding')              # 14.99 and 15
    return dict(status='contradiction', reason='amount_contradiction', side=None)


def critical_contradiction(source, target, target_key='sv', language=None, *, original=None):
    check = amount_check(source,target,target_key,language,original=original)
    return check['reason'] if check['status']=='contradiction' else None


def canonical(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize('NFC',text.casefold().replace('’',"'").replace("n't"," not")))


def term_words(text):
    text = unicodedata.normalize('NFKD',text.casefold().replace('ø','o').replace('æ','ae'))
    return set(re.findall(r'[^\W\d_]{4,}', ''.join(c for c in text if not unicodedata.combining(c))))


def _target_language(target_key, original, candidate):
    if target_key in source_facts.LANGUAGES:
        return target_key
    found = [l for l in source_facts.languages(f'{original} {candidate}') if l in ('sv','en')]
    return found[0] if found else 'sv'


def readings(source, original, candidate, *, target_key=None, source_language=None):
    target = _target_language(target_key, original, candidate)
    spoken = source_facts.languages(source,source_language)
    if target == 'sv' and spoken == ('en',):
        # Compare known place spellings in the same language, only in a
        # location phrase. A person addressed by a place name stays distinct.
        from translation_qa import ENGLISH_EXONYMS
        def places(text):
            return re.sub(r'\b((?:[Ii]n|[Ii]|[Ff]rom|[Ff]rån|[Tt]o|[Tt]ill) )([A-Z]\w+)\b',
                          lambda m: m[1]+ENGLISH_EXONYMS.get(m[2],m[2]),text)
        source, original, candidate = map(places,(source, original, candidate))
    names = source_facts.find_names(source, original, candidate, known={target,*spoken})
    if target == 'sv' and spoken == ('en',):
        for owner in re.findall(r"\b([A-ZÅÄÖ]\w+)['’]s\b",source):
            base = owner.casefold()
            if base+'s' in names and not re.search(r'\b'+re.escape(owner)+r's\b',source):
                names = (names - {base+'s'}) | {base}
    return ([source_facts.read(source,l,names) for l in spoken],
            source_facts.read(original,target,names), source_facts.read(candidate,target,names))


def references_kept(source, original, candidate, *, target_key=None, source_language=None):
    sources, old, new = readings(source, original, candidate, target_key=target_key, source_language=source_language)
    if not old.complete or not new.complete or len(old.owners)!=len(new.owners):
        return False
    stated = lambda check: bool(sources) and all(check(s,new) for s in sources)
    same = (set(old.persons)==set(new.persons) and source_facts.role_change(old,new) is None
            and (not old.persons or source_facts.roles_supported(old,new)))
    return ((same or stated(source_facts.roles_supported))
            and (source_facts.owner_change(old,new) is None or stated(source_facts.owners_supported)))


_DESIGNATION = re.compile(r'(?<![\w/&-])(?=[\d/&-]*[A-ZÅÄÖ][\d/&-]*[A-ZÅÄÖ])[A-ZÅÄÖ\d]+(?:[/&-][A-ZÅÄÖ\d]+)*(?!\w)')
_PLACE = 'Xdesignation'
_WORD = re.compile(r"[^\W_]+(?:[/&'’-][^\W_]+)*")


def _designation_place(source, designation, context):
    source = re.sub(r'\b(?:[A-Z]\.){2,}', lambda m: m[0].replace('.',''), str(source))
    same = [m for m in _DESIGNATION.finditer(source) if m[0]==designation]
    if len(same)==1:
        return source[:same[0].start()] + _PLACE + source[same[0].end():]
    if same:
        return None
    if designation=='BUD/S':
        from translation_facts import special_term, SPECIAL_PLACE
        return SPECIAL_PLACE.sub(lambda m: m[1]+' '+_PLACE,source,count=1) if special_term(source,context)=='term' else None
    if len(designation)>=3 and designation.isalpha():

        for m in re.finditer(r'\b[A-Z]\w+(?: (?:(?:of|the|and|for) )*[A-Z]\w+)+',source):
            names = [w for w in m[0].split() if w[0].isupper()]
            if ''.join(w[0] for w in names)==designation:
                return source[:m.start()] + _PLACE + source[m.end():]
    return None


def designation_restored(source, original, candidate, *, target_key=None, source_language=None, context=()):
    old, new = list(_WORD.finditer(str(original))), list(_WORD.finditer(str(candidate)))
    a, b = [m[0] for m in old], [m[0] for m in new]
    first = 0
    while first < min(len(a),len(b)) and a[first]==b[first]:
        first += 1
    last = 0
    while last < min(len(a),len(b))-first and a[-1-last]==b[-1-last]:
        last += 1
    gone, came = a[first:len(a)-last], b[first:len(b)-last]
    if len(came)!=1 or not 1<=len(gone)<=3 or not _DESIGNATION.fullmatch(came[0]):
        return False
    target = _target_language(target_key, original, candidate)
    tables = source_facts._PRONOUNS[target].values()
    letters = lambda word: re.sub(r'[\W_]','',word).casefold()
    spoken = {letters(w) for m in _WORD.findall(str(source)) for w in (m, re.sub(r"['’]s$",'',m))}
    for word in gone:
        low = word.casefold()
        if (any(low in table for table in tables) or low in source_facts._NEGATION[target] or re.search(r'\d',low)
                or letters(word) in spoken and letters(word)!=letters(came[0])):
            return False
    placed = _designation_place(source, came[0], context)
    if placed is None:
        return False

    placed = re.sub(r"\b(?:the|der|die|das|dem|den|la|le|el|il|lo)\s+(?="+_PLACE+')','',placed,flags=re.I)
    match = new[first]
    wording = str(candidate)[:match.start()] + _PLACE + str(candidate)[match.end():]
    languages = source_facts.languages(source,source_language)
    if not languages:
        return False
    key = _PLACE.casefold()
    names = source_facts.find_names(placed, wording, known={target,*languages}) | {key}
    result = source_facts.read(wording,target,names)
    for language in languages:
        stated = source_facts.read(placed,language,names)
        x, y = source_facts._acts(stated,key), source_facts._acts(result,key)
        if x and y:
            if x!=y:
                return False
            continue
        shared = [n for n in names if n in stated.words and n in result.words]
        order = lambda facts: [w for w in facts.words if w in shared]
        others = {p for p in stated.persons if p not in ('3n',key)}
        if order(stated)!=order(result) or bool(x)!=bool(y) and others:
            return False
    return True


def _source_gap(sources, source_language):
    if sources:
        return None
    return 'source_language_unsupported' if source_language else 'source_language_unknown'


def _role_gap(source, new):
    if not source.complete:
        return 'source_roles_incomplete'
    if not source.persons:
        return 'source_participants_missing'
    if not new.complete:
        return 'candidate_roles_incomplete'
    return 'participants_differ' if set(source.persons)!=set(new.persons) else 'relation_not_established'


def _fact_outcomes(source, original, candidate, target_key, source_language, context=()):
    sources, old, new = readings(source, original, candidate, target_key=target_key, source_language=source_language)

    def judge(fact, risk, check, gap):
        # Every language the source can be in must give the same support.
        gives = lambda facts: [bool(check(s,facts)) for s in sources]
        support = gives(new)
        if sources and all(support):
            return dict(fact=fact, risk=None, outcome='restored', reason='stated_by_source')
        if sources and all(gives(old)):
            return dict(fact=fact, risk=risk, outcome='contradicted', reason='source_states_current')
        reason = _source_gap(sources,source_language) or (
            'source_language_ambiguous' if any(support) else next(gap(s) for s,ok in zip(sources,support) if not ok))
        return dict(fact=fact, risk=risk, outcome='undetermined', reason=reason)

    from translation_facts import SPECIAL_TERM, special_term
    if SPECIAL_TERM in original and SPECIAL_TERM not in candidate and special_term(source,context)=='term':
        yield dict(fact='term', risk='reference_changed', outcome='contradicted', reason='source_states_current')
    kinds = lambda facts: tuple('S' if k=='-' else k for k in facts.questions)
    if ('Q' in kinds(old)) != ('Q' in kinds(new)) or (kinds(old)!=kinds(new) and len(old.words)==len(new.words)):
        yield judge('question', 'question_changed', source_facts.question_supported,
                    lambda s: 'source_mark_missing' if '-' in s.questions else 'source_differs')
    if canonical(original)==canonical(candidate):
        return
    for dim in source_facts.DIMENSIONS:
        changed = source_facts.tense_change(old,new) if dim=='tense' else not source_facts.same_cues(old,new,dim)
        if changed:
            check = source_facts.tense_supported if dim=='tense' else lambda s,facts,dim=dim: source_facts.cues_supported(s,facts,dim)
            yield judge(dim, 'scope_changed', check,
                        lambda s,dim=dim: 'source_differs' if s.cues[dim] else 'not_read_in_source')
    change = source_facts.role_change(old,new)
    if change:
        outcome = judge('roles', change, source_facts.roles_supported, lambda s: _role_gap(s,new))
        if outcome['risk'] and designation_restored(source, original, candidate, target_key=target_key,
                                                    source_language=source_language, context=context):
            outcome = dict(fact='roles', risk=None, outcome='restored', reason='designation_stated_by_source')
        yield outcome
    change = source_facts.owner_change(old,new)
    if change:
        yield judge('owner', change, source_facts.owners_supported,
                    lambda s: 'owners_differ' if s.owners else 'source_owner_missing')
    if set(old.answers)!=set(new.answers) and ('NO' in {*old.answers,*new.answers}):
        yield judge('answer', 'negation_lost' if 'NO' in old.answers else 'negation_added',
                    lambda s,facts: set(s.answers)==set(facts.answers), lambda s: 'source_differs')
    change = source_facts.negation_change(old,new)
    if change:
        yield judge('negation', change, source_facts.negation_supported,
                    lambda s: 'negation_unclear' if 'negation' in s.vague else 'source_differs')


def fact_outcomes(source, original, candidate, *, target_key=None, source_language=None, context=()):
    if original == candidate:
        return []
    return list(_fact_outcomes(source, original, candidate, target_key, source_language, context))


def semantic_risk(source, original, candidate, *, target_key=None, source_language=None, context=()):
    if original == candidate:
        return None
    return next((f['risk'] for f in _fact_outcomes(source, original, candidate, target_key, source_language, context) if f['risk']), None)


SOURCE_CHECK_VERSION = 'source-590-v1'
CONTRADICTION, CONSISTENT, UNKNOWN = 'contradiction', 'consistent', 'unknown'


_CONCEPTS = {}
for _line in '''
    know | know knows knew known | vet veta visste vetat känner känna kände | vet vite visste kjenner kjente | ved vide vidste kender kendte | weiss wissen wusste weisst kenne kennt kannte kennen
    see | see sees saw seen | ser se såg sett | ser se så sett | ser se så set | sehe sieht sehen sah gesehen siehst
    hear | hear hears heard | hör höra hörde hört | hører høre hørte hørt | hører høre hørte hørt | höre hört hören hörte gehört
    want | want wants wanted | vill ville | vil ville | vil ville | will wollen wollte willst
    come | come comes came coming | kommer komma kom kommit | kommer komme kom kommet | kommer komme kom kommet | komme kommt kommen kam gekommen kommst
    go | go goes went gone going | går gå gick gått åker åka åkte åkt | går gå gikk gått drar dra dro | går gå gik gået | gehe geht gehen ging gegangen gehst
    love | love loves loved | älskar älska älskade älskat | elsker elske elsket | elsker elske elskede elsket | liebe liebt lieben liebte geliebt liebst
    hate | hate hates hated | hatar hata hatade hatat | hater hate hatet | hader hade hadede hadet | hasse hasst hassen hasste gehasst
    save | save saves saved | räddar rädda räddade räddat | redder redde reddet | redder redde reddede reddet | rette rettet retten gerettet
    kill | kill kills killed | dödar döda dödade dödat | dreper drepe drepte drept | dræber dræbe dræbte dræbt | töte tötet töten tötete getötet
    hit | hit hits | slår slå slog slagit | slår slå slo slått | slår slå slog slået | schlage schlägt schlagen schlug geschlagen
    trust | trust trusts trusted | litar lita litade litat | stoler stole stolte stolt | stoler stole stolede stolet | vertraue vertraut vertrauen vertraute
    believe | believe believes believed | tror tro trodde trott | tror tro trodde trodd | tror tro troede troet | glaube glaubt glauben glaubte geglaubt glaubst
    remember | remember remembers remembered | minns minnas mindes | husker huske husket | husker huske huskede husket | erinnere erinnert erinnern
    understand | understand understands understood | förstår förstå förstod förstått | forstår forstå forsto forstått | forstår forstå forstod forstået | verstehe versteht verstehen verstand verstanden
    smoke | smoke smokes smoked | röker röka rökte rökt | røyker røyke røykte røykt | ryger ryge røg røget | rauche raucht rauchen rauchte geraucht
    drink | drink drinks drank | dricker dricka drack druckit | drikker drikke drakk drukket | drikker drikke drak drukket | trinke trinkt trinken trank getrunken
    eat | eat eats ate eaten | äter äta åt ätit | spiser spise spiste spist | spiser spise spiste spist | esse isst essen ass gegessen
    sleep | sleep sleeps slept | sover sova sov sovit | sover sove sov sovet | sover sove sov sovet | schlafe schläft schlafen schlief geschlafen
    work | work works worked | jobbar jobba jobbade jobbat arbetar arbeta arbetade arbetat fungerar fungera fungerade fungerat | jobber jobbe jobbet arbeider arbeide virker | arbejder arbejde arbejdede virker | arbeite arbeitet arbeiten gearbeitet
    call | call calls called | ringer ringa ringde ringt | ringer ringe ringte ringt | ringer ringe ringede ringet | anrufen angerufen
    pay | pay pays paid | betalar betala betalade betalat | betaler betale betalte betalt | betaler betale betalte betalt | bezahle bezahlt bezahlen bezahlte
    here | here | här hit | her hit | her hertil | hier
    home | home | hem hemma | hjem hjemme | hjem hjemme | hause heim daheim
    dead | dead | död dött döda | død | død døde | tot
    guilty | guilty | skyldig skyldiga | skyldig | skyldig | schuldig
'''.strip().splitlines():
    _name, *_forms = (part.strip() for part in _line.split('|'))
    for _code, _list in zip(('en','sv','no','da','de'), _forms):
        for _form in _list.split():
            _CONCEPTS.setdefault(_code, {}).setdefault(_form, _name)

_UNSETTLED = frozenset('''until till before unless without either too than any anyone anything why how what when where who else yet
    förrän innan före heller varför hur vad när var vem vilken man inden førend før hvorfor hvordan hva hvad når hvor hvem heller
    bis bevor warum wie was wann wo wer auch mal'''.split())
_GRAMMAR = {'en': frozenset('a an the am is are was were be been do does did have has had will would can could may allowed to of by in on at'.split()),
            'sv': frozenset('en ett är var vara varit har hade ska skulle kan kunde får fick att av i på det den'.split()),
            'no': frozenset('en et ei er var vært har hadde skal skulle kan kunne får fikk å av i på det den'.split()),
            'da': frozenset('en et er var været har havde skal skulle kan kunne får fik at af i på det den'.split()),
            'de': frozenset('ein eine der die das den dem ist war bin sind habe hat hatte kann konnte darf zu von in es'.split())}


def _literal(facts):
    table = _CONCEPTS.get(facts.language)
    if (not table or len(facts.clauses)!=1 or not facts.complete or facts.answers or 'Q' in facts.questions
            or facts.vague & {'negation'} or 'FREE' in source_facts._values(facts,'modality') or any(n[3] for n in facts.negations)):
        return None
    clause, words = facts.clauses[0], facts.words
    if clause.agents and words and (words[0] in source_facts._DO or words[0] in source_facts._COPULA or words[0] in table
                                    or words[0] in _GRAMMAR[facts.language] - {'det','den','der','die','das','es','the','a','an'}):
        return None
    pronouns = {w for case in source_facts._PRONOUNS[facts.language].values() for w in case}
    concepts = []
    for word in words:
        if word in _UNSETTLED or word[0].isdigit():
            return None
        if word in table:
            concepts.append(table[word])
        elif not (word in pronouns or word in facts.persons or word in _GRAMMAR[facts.language]
                  or word in source_facts._NEGATION[facts.language] or word[0]=="'"):
            return None
    return concepts, clause


_TOLD_APART = frozenset(('1s','2','3m','3f'))


def _polarity_and_persons(spoken, written):
    denied, denies = sum(n[1] for n in spoken.negations), sum(n[1] for n in written.negations)
    a, b = _literal(spoken), _literal(written)
    same = bool(a and b and a[0] and sorted(a[0])==sorted(b[0]))
    who = lambda clause: (clause.agents, tuple(p for p in clause.objects if p!='3n'))
    x, y = (who(a[1]), who(b[1])) if same else (None, None)
    if denied or denies:
        if same and x==y and {denied,denies} <= {0,1}:
            yield dict(fact='negation', status=CONSISTENT, reason=None) if denied==denies else dict(
                fact='negation', status=CONTRADICTION, reason='negation_lost' if denied else 'negation_added')
        elif bool(denied)!=bool(denies) and 'negation' not in (written if denied else spoken).vague:
            yield dict(fact='negation', status=UNKNOWN, reason='negation_unconfirmed')

    if same and denied==denies and spoken.language!='de' and x[0] and y[0]:
        if x==y:
            yield dict(fact='participants', status=CONSISTENT, reason=None)
        elif (len(x[0])==len(y[0])==1 and len(x[1])==len(y[1])<=1 and {*x[0],*x[1],*y[0],*y[1]} <= _TOLD_APART):
            yield dict(fact='participants', status=CONTRADICTION, reason='participants_changed')
    elif (not same and spoken.complete and written.complete and len(spoken.clauses)==len(written.clauses)==1
          and source_facts.role_change(spoken,written)=='roles_changed'):
        yield dict(fact='participants', status=UNKNOWN, reason='roles_unconfirmed')


def _side_and_condition(spoken, written):
    a, b = source_facts._values(spoken,'direction'), source_facts._values(written,'direction')
    sides = {'LEFT','RIGHT'}
    if any(sides <= set(values) or (f.language == 'en' and {'left', 'right'} <= set(f.words))
           for f, values in ((spoken, a), (written, b))):
        yield dict(fact='direction', status=UNKNOWN, reason='direction_ambiguous')
    elif len(a)==len(b)==1 and {*a,*b} <= sides and not any(n[1] for f in (spoken,written) for n in f.negations):

        if spoken.language!='en' or not re.search(r'\b(?:and|or|then|he|she|they|we|i|has|had|have) left\b',' '.join(spoken.words)):
            yield dict(fact='direction', **(dict(status=CONSISTENT, reason=None) if a==b else
                                            dict(status=CONTRADICTION, reason='direction_changed')))
    if source_facts._values(spoken,'condition') and not source_facts._values(written,'condition'):
        yield dict(fact='condition', status=UNKNOWN, reason='condition_unconfirmed')


def _relation_check(source, target, neighbours):
    from translation_facts import explicit_relation, relation_fact
    fact = relation_fact(source, target, neighbours)
    if not fact:
        return
    if fact['status']!='contradiction':
        yield dict(fact='relation', status=UNKNOWN, reason='side_unsupported')
    elif fact['role']=='relation' and explicit_relation(source) and explicit_relation(target):
        yield dict(fact='relation', status=CONTRADICTION, reason=fact['aspect']+'_changed')
    else:
        yield dict(fact='relation', status=UNKNOWN, reason=fact['aspect']+'_unconfirmed')


def source_check(source, target, target_key='sv', language=None, *, original=None, neighbours=()):
    source, target = str(source or ''), str(target or '')
    code = source_facts.language_code(language)
    def result(facts, reason=None, side=None):
        first = next((f for s in (CONTRADICTION,UNKNOWN,CONSISTENT) for f in facts if f['status']==s), None)
        status = first['status'] if first else UNKNOWN
        return dict(status=status, reason=first['reason'] if first else reason, side=side, facts=facts,
                    risk={CONTRADICTION:'stop',UNKNOWN:'uncertain' if first else None}.get(status))
    if not source.strip() or not target.strip():
        return result([], 'empty_text')
    facts = []
    amount = amount_check(source,target,target_key,language,original=original)
    if amount['status']!=UNKNOWN or any(q[0]=='n' and q[2] for q in amounts(source,language)) and code in AMOUNT_LANGUAGES:
        facts.append(dict(fact='amount', status=amount['status'], reason=amount['reason']))
    if code not in source_facts.LANGUAGES or target_key not in source_facts.LANGUAGES:
        missing = 'language_missing' if not language else 'language_unsupported'
        return dict(result(facts, missing, 'target' if code in source_facts.LANGUAGES else 'source'), unsupported=missing)
    def others(text):
        names = source_facts.find_names(text, target, known={target_key,code})
        spoken, written = source_facts.read(text,code,names), source_facts.read(target,target_key,names)
        return [*_polarity_and_persons(spoken,written), *_side_and_condition(spoken,written), *_relation_check(text,target,neighbours)]
    found = others(source)
    if original is not None and original!=source:
        heard = {(f['fact'],f['status'],f['reason']) for f in others(original)}
        found = [f if (f['fact'],f['status'],f['reason']) in heard else dict(f,status=UNKNOWN,reason='presentation_changed') for f in found]
    return result(facts + found, 'nothing_to_compare')


def owner_texts(rows, key, parsed, owners):
    from subtitle_layout import join_lines, units
    def unclear(reason):
        return [dict(id=i, text=None, parts=[], reason=reason) for i in dict.fromkeys(r.get('id') for r in rows)]
    if not parsed or len(parsed)!=len(owners):
        return unclear('cue_count')
    wording, reasons, moved = [], {}, {}
    for row in rows:
        wording.append(units(str(row.get(key) or '')))
    for n, (left, right) in enumerate(zip(rows, rows[1:])):
        trace = left.get('redivided')
        if not isinstance(trace,dict) or trace.get('pair')!=[left.get('id'),right.get('id')]:
            continue
        before = [units(str(part.get('text') or '')) for part in trace.get('before') or ()]
        if right.get('redivided')==trace and len(before)==2 and before[0]+before[1]==wording[n]+wording[n+1]:
            wording[n:n+2] = before
            moved.update({left['id']: {right['id']}, right['id']: {left['id']}})
        else:
            reasons.update(dict.fromkeys((left.get('id'),right.get('id')), 'moved_words'))
    for row in rows:
        trace = row.get('redivided')
        if trace and row.get('id') not in moved:
            reasons.setdefault(row.get('id'), 'moved_words')
    shown, places = [], []
    for number, (start, end, text) in enumerate(parsed, 1):
        at = 0
        for index, unit in enumerate(units(text)):
            at = text.index(unit, at)
            shown.append(unit)
            places.append((number, index, at, at+len(unit)))
            at += len(unit)
    if shown != [unit for part in wording for unit in part]:
        return unclear('text_changed')
    result, position, seen = [], 0, set()
    for row, part in zip(rows, wording):
        i, parts, texts = row.get('id'), [], []
        for number, index, a, b in places[position:position+len(part)]:
            if parts and parts[-1]['cue']==number:
                parts[-1]['last'], texts[-1] = index, (texts[-1][0], b)
            else:
                start, end, _text = parsed[number-1]
                parts.append(dict(cue=number, start=start, end=end, first=index, last=index))
                texts.append((a, b))
        position += len(part)
        allowed = {i} | moved.get(i,set())
        reason = reasons.get(i) or ('duplicate_row' if i in seen else None if part else 'empty_text')
        if not reason and any(not allowed & set(owners[p['cue']-1]) for p in parts):
            reason = 'owner_mismatch'
        seen.add(i)
        result.append(dict(id=i, reason=reason, parts=[] if reason else parts,
                           text=None if reason else join_lines(parsed[p['cue']-1][2][a:b] for p,(a,b) in zip(parts,texts))))
    twice = {r['id'] for r in result if r['reason']=='duplicate_row'}
    return [dict(r, text=None, parts=[], reason='duplicate_row') if r['id'] in twice else r for r in result]


def finding(flag, row, key):
    result = dict(flag)
    quote = flag.get('source_quote','')
    identity = (key,flag.get('id'),flag.get('category'),quote,flag.get('target_quote'),flag.get('reason'))
    result.update(finding_id=hashlib.sha256(repr(identity).encode()).hexdigest()[:20],
                  source_ids=[flag['id']],expected=flag.get('required_fact') or quote,
                  rule=(flag.get('fact') or {}).get('role') or flag.get('category'))
    if row:
        result.update(source_start=row.get('start'),source_end=row.get('end'))
    return result
