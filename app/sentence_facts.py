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


def _amount_reading(text, language):
    text = str(text)
    plain = _GROUPS.sub(lambda m: ''.join(m[0].split()),text)
    if re.search(r'[?？؟]',text):
        return None, 'question'
    if _AMBIGUOUS.search(text) or meaning_guard._numeric_symbols(text):
        return None, 'ambiguous_notation'
    if _INEXACT.search(plain):
        return None, 'inexact_amount'
    count = len(re.findall(r'\d+(?:[.,]\d+)?',plain))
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
    tokens = meaning_guard._tokens(plain)
    units, i = 0, 0
    while i < len(tokens):
        if tokens[i].kind=='dash' and i+1<len(tokens) and tokens[i+1].kind=='num':
            return None, 'signed_amount'                 # a sign or the dash of a new speaker
        unit = meaning_guard._unit_at(tokens,i)
        after_number = i>0 and tokens[i-1].kind=='num'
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
    return (found[0][1], found[0][2], quantities(plain,language)[0][2]), None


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
        return unknown('different_units')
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


def _fact_outcomes(source, original, candidate, target_key, source_language):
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
        yield judge('roles', change, source_facts.roles_supported, lambda s: _role_gap(s,new))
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


def fact_outcomes(source, original, candidate, *, target_key=None, source_language=None):
    if original == candidate:
        return []
    return list(_fact_outcomes(source, original, candidate, target_key, source_language))


def semantic_risk(source, original, candidate, *, target_key=None, source_language=None):
    if original == candidate:
        return None
    return next((f['risk'] for f in _fact_outcomes(source, original, candidate, target_key, source_language) if f['risk']), None)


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
