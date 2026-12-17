from language_map import LANGUAGE_CODES, MIN_LANGUAGE_PROBABILITY, number
from language_gaps import QWEN_TO_WHISPER

METHOD = 'checked-language-regions-v1'
QWEN_LANGUAGES = frozenset(QWEN_TO_WHISPER.values())
UNVERIFIED_DIALOGUE = 'no_verified_dialogue_language'


def native_conflict(unit, language):
    return any(o.get('language') and o['language'] != language
               and (o.get('language_probability') or 0) >= MIN_LANGUAGE_PROBABILITY
               for o in unit.get('native_observations') or [])


def needs_dialogue_evidence(unit):
    whisper = unit.get('whisper') or {}
    third = unit.get('third') or {}
    return (unit.get('vad_speech') is False and unit.get('strict_vad_speech') is False
            and whisper.get('language') == 'en'
            and (whisper.get('probability') or 0) < MIN_LANGUAGE_PROBABILITY
            and not any(o.get('language') == 'en' and (o.get('language_probability') or 0) >= MIN_LANGUAGE_PROBABILITY
                        for o in unit.get('native_observations') or [])
            and not (third.get('language') == 'en'
                     and (third.get('probability') or 0) >= THIRD_ABSTAINS_BELOW))


def observation(start, end, language, probability, total):
    start, end, probability = number(start), number(end), number(probability)
    language = {'nb':'no','nob':'no','nno':'nn'}.get(language, language)
    if start is None or end is None or not 0 <= start < end <= total+.00001:
        raise ValueError('Språkavläsningen gav ogiltiga ljudintervall.')
    return {'start':start, 'end':min(end,total),
            'language':language if language in LANGUAGE_CODES else None,
            'language_probability':probability if probability is not None and 0 <= probability <= 1 else None}


def units(inventory, speech, strict_speech, maximum_seconds=12):
    from language_inventory import METHOD as INVENTORY
    total = number(inventory.get('duration_seconds'))
    if (inventory.get('method') != INVENTORY or inventory.get('status') != 'complete'
            or inventory.get('generator_exhausted') is not True
            or inventory.get('transcribe_calls') != 1
            or inventory.get('input_scope') != 'entire_selected_audio_track'
            or total is None or total <= 0 or maximum_seconds <= 0):
        raise ValueError('Språkfördelning kräver hela Whispers ljudavläsning till EOF.')
    native = [observation(r.get('start'),r.get('end'),r.get('language'),r.get('language_probability'),total)
              for r in inventory.get('language_observations',[])]
    spans=[]
    for item in [*native,*speech,*strict_speech]:
        a,b=number(item.get('start')),number(item.get('end'))
        if a is None or b is None or not 0 <= a < b <= total+.00001:
            raise ValueError('Talkontrollen gav ogiltiga ljudintervall.')
    # A faint native observation must still be checked when VAD misses it.
    for a,b in sorted((r['start'],r['end']) for r in [*native,*speech,*strict_speech]):
        if spans and a <= spans[-1][1]+.35:
            spans[-1][1]=max(spans[-1][1],b)
        else:spans.append([a,b])
    ordered=sorted((r for r in native if r['language']),key=lambda r:(r['start'],r['end']))
    changes=[(a['end']+b['start'])/2 for a,b in zip(ordered,ordered[1:])
             if a['language']!=b['language'] and a['end']<=b['start']]
    result=[]
    for start,end in spans:
        cuts=sorted({start,end,*(c for c in changes if start<c<end)})
        for left,right in zip(cuts,cuts[1:]):
            while left<right:
                stop=min(right,left+maximum_seconds)
                overlap=lambda r:r['start']<stop and r['end']>left
                result.append({'start':left,'end':stop,
                               'context_start':max(0.,left-.5),'context_end':min(total,stop+.5),
                               'vad_speech':any(overlap(r) for r in speech),
                               'strict_vad_speech':any(overlap(r) for r in strict_speech),
                               'native_observations':[r for r in native if overlap(r)]})
                left=stop
    return result


def uncovered_intervals(decisions, total):
    end = 0.
    gaps = []
    for item in sorted(decisions, key=lambda item: item['start']):
        if item['start'] - end >= .5:
            gaps.append((end, item['start']))
        end = max(end, item['end'])
    if total - end >= .5:
        gaps.append((end, total))
    return gaps


def gap_units(gaps, spans):
    result = []
    hits = sorted((span['start'], span['end']) for span in spans)
    index = 0
    for left, right in gaps:
        merged = []
        while index < len(hits) and hits[index][1] <= left:
            index += 1
        cursor = index
        while cursor < len(hits) and hits[cursor][0] < right:
            a, b = hits[cursor]
            a, b = max(a, left), min(b, right)
            if b - a >= .25:
                if merged and a - merged[-1][1] <= 1.5 and b - merged[-1][0] <= 12:
                    merged[-1] = (merged[-1][0], b)
                else:
                    merged.append((a, b))
            cursor += 1
        for i, (a, b) in enumerate(merged):
            # Include quiet word edges, with exclusive ownership even if decode context overlaps.
            first = max(left, a-.65, (merged[i-1][1]+a)/2 if i else left)
            last = min(right, b+.65, (b+merged[i+1][0])/2 if i+1 < len(merged) else right)
            result.append({'start': round(first*16000)/16000, 'end': round(last*16000)/16000,
                           'context_start': max(left, a-1.5),
                           'context_end': min(right, b+1.5), 'vad_speech': False,
                           'strict_vad_speech': False, 'gap_speech_candidate': True})
    return result


def admit_gap(unit):
    from language_readers import reader_for
    whisper, qwen, third = (unit.get(key) or {} for key in ('whisper', 'qwen', 'third'))
    language = whisper.get('language')
    strong = (whisper.get('probability') or 0) >= MIN_LANGUAGE_PROBABILITY
    probability = whisper.get('probability') or 0
    third_probability = third.get('probability')
    third_agrees = third.get('language') == language and (third.get('probability') or 0) >= THIRD_ABSTAINS_BELOW
    third_abstains = isinstance(third_probability, (int, float)) and 0 <= third_probability < THIRD_ABSTAINS_BELOW
    qwen_agrees = qwen.get('language') == language
    if language in QWEN_LANGUAGES:
        confirmed = qwen_agrees and (strong or (probability >= .5 and third_agrees)
                                     or (probability >= .7 and third_abstains))
    else:
        confirmed = strong and third_agrees
    if language and reader_for(language) and confirmed:
        return {**unit, 'status': 'candidate', 'language': language, 'basis': 'confirmed_gap_dialogue',
                'vad_missed': True}
    return {**unit, 'status': 'unconfirmed_gap', 'language': None, 'basis': 'gap_language_not_confirmed'}


def decide(unit, qwen, whisper):
    probability=number(whisper.get('probability'))
    language=whisper.get('language')
    qlanguage=qwen.get('language')
    if language not in LANGUAGE_CODES or probability is None or not 0<=probability<=1:
        raise ValueError('Språkgranskningen gav ett ogiltigt modellbesked.')
    result={**unit,'qwen':qwen,'whisper':whisper,'language':None,
            'status':'unresolved','confirmed_source_words':False}
    if (language in LANGUAGE_CODES and probability is not None
            and MIN_LANGUAGE_PROBABILITY <= probability <= 1):
        if qlanguage==language and (language != 'en' or not native_conflict(unit, language)):
            result.update(status='candidate',language=language,basis='independent_language_agreement')
        elif language not in QWEN_LANGUAGES:
            # Whisper alone may name a language Qwen cannot, but only on a stretch the strict detector heard speech in: three music clips were
            if unit.get('strict_vad_speech'):
                result.update(status='candidate',language=language,basis='whisper_language_not_supported_by_qwen')
            else:
                result.update(basis='whisper_alone_without_strict_speech')
    elif (not qlanguage and not unit['strict_vad_speech']):
        # 0.7 s "Yeah", Whisper large-v2's own no-speech estimate 0.28). It now only sends the clip on: the evidence step (app/language_evidence.py) reads it with Whisper large-v2
        result.update(basis=WEAK_NO_SPEECH_BASIS)
    return result


WEAK_NO_SPEECH_BASIS = 'empty_qwen_weak_whisper_negative_strict_vad'
THIRD_ABSTAINS_BELOW = .5      # a third answer under this certainty is no evidence either way


def decide_third(unit, third):
    from language_readers import reader_for

    if unit.get('status') != 'unresolved':
        return unit
    result = {**unit, 'third': third}
    language = (third or {}).get('language')
    agreed = (unit.get('qwen') or {}).get('language')
    if not agreed or agreed not in LANGUAGE_CODES or agreed != (unit.get('whisper') or {}).get('language'):
        return result
    if native_conflict(unit, agreed) or needs_dialogue_evidence(result):
        return result
    certainty = number((third or {}).get('probability'))
    has_reader = reader_for(agreed) is not None
    if language == agreed and (has_reader or (certainty is not None and THIRD_ABSTAINS_BELOW <= certainty <= 1)):
        result.update(status='candidate', language=agreed, basis='three_independent_language_agreement')
    elif has_reader and certainty is not None and 0 <= certainty < THIRD_ABSTAINS_BELOW:
        result.update(status='candidate', language=agreed, basis='two_agree_third_abstains')
    # Without a specialist, weak evidence goes to the existing word checks.
    # A missing reader can still be reported when the evidence confirms that language.
    return result


def expanded(unit, decisions, total):
    a,b=max(0.,unit['start']-4),min(total,unit['end']+4)
    expected=unit.get('qwen',{}).get('language') or unit.get('whisper',{}).get('language')
    for other in decisions:
        if other['status']!='candidate' or other['language']==expected:continue
        if other['end']<=unit['start']:a=max(a,other['end'])
        elif other['start']>=unit['end']:b=min(b,other['start'])
    return {**unit,'context_start':a,'context_end':b}


GENERALIST_MAXIMUM_SHARE = .08     # unresolved clips lasting more than this share of the audio are a language problem the fallback must not hide ...
GENERALIST_MINIMUM_SECONDS = 15.   # ... but a short file (a trailer) may always have this many seconds read by the generalist


def generalist_fallback(decisions, total):
    pending = [i for i, unit in enumerate(decisions)
               if unit['status'] == 'unresolved' and not needs_dialogue_evidence(unit)]
    info = {'clips': len(pending), 'seconds': round(sum(decisions[i]['end'] - decisions[i]['start'] for i in pending), 1)}
    if not pending:
        return decisions, info
    decided = [unit for unit in decisions if unit['status'] == 'candidate']
    if not decided:
        info['refused'] = 'no_verified_language'
        return decisions, info
    if info['seconds'] > max(GENERALIST_MAXIMUM_SHARE * total, GENERALIST_MINIMUM_SECONDS):
        info['refused'] = 'too_much_audio'
        return decisions, info
    result = list(decisions)
    for i in pending:
        unit = decisions[i]
        near = min(decided, key=lambda other: max(other['start'] - unit['end'], unit['start'] - other['end'], 0.))
        result[i] = {**unit, 'status': 'generalist', 'language': near['language'], 'basis': 'generalist_fallback'}
    return result, info


UNREAD_MINIMUM_SECONDS = .4     # a stretch shorter than this is no word
UNREAD_COVERED_SHARE = .25      # a stretch with at least this share of its time inside a row has its text
UNREAD_MERGE_GAP = .6           # neighbours closer than this are read as one
UNREAD_MAXIMUM_SECONDS = 30.
UNREAD_MAXIMUM_REGIONS = 150
ENGLISH_RETRY_WINDOW_SECONDS = 9.


def unread_speech_regions(units, rows, total, fallback_by_language=None):
    from language_readers import GENERALIST, reader_for
    spans = [(float(row['start']) - .15, float(row['end']) + .15) for row in rows]
    ordered = sorted(units, key=lambda item: item['start'])
    allowed = sorted({unit['language'] for unit in ordered if unit.get('status') == 'candidate' and unit.get('language')})

    def key(unit):
        return unit.get('status'), unit.get('language')

    bare = []
    for unit in ordered:
        status, language = key(unit)
        if status not in ('candidate', 'generalist'):
            continue
        start, end = float(unit['start']), float(unit['end'])
        if end - start < UNREAD_MINIMUM_SECONDS:
            continue
        covered = sum(max(0., min(end, last) - max(start, first)) for first, last in spans)
        if covered >= UNREAD_COVERED_SHARE * (end - start):
            continue
        if (bare and key(bare[-1]) == key(unit) and start - bare[-1]['end'] <= UNREAD_MERGE_GAP
                and end - bare[-1]['start'] <= UNREAD_MAXIMUM_SECONDS
                and not any(other['start'] < start and other['end'] > bare[-1]['end'] and key(other) != key(unit)
                            for other in ordered)):
            bare[-1]['end'] = end
        else:
            bare.append({'start': start, 'end': end, 'status': status, 'language': language})

    def sample_time(seconds):
        return round(min(max(0., seconds), total) * 16000) / 16000

    result = []
    for item in bare[:UNREAD_MAXIMUM_REGIONS]:
        a, b = map(sample_time, (item['start'], item['end']))
        if b <= a:
            continue
        language = item['language']
        region = {'start': a, 'end': b, 'language': language, 'owner_start': a, 'owner_end': b,
                  'status': 'candidate', 'allow_empty_specialist': True, 'independent_languages': False,
                  'align_language': False, 'language_basis': 'second_reading_of_unread_speech', 'source_words_approved': False}
        if item['status'] == 'generalist':
            region.update(reader=dict(GENERALIST), generalist=True, allowed_languages=allowed,
                          language=language or (allowed[0] if allowed else None))
        elif language in (fallback_by_language or {}):
            region.update(fallback_by_language[language])
        else:
            reader = reader_for(language)
            if reader is None:
                raise ValueError(f'Språkspecialist saknas för omläsning: {language}.')
            barriers = [other for other in ordered if key(other) != key(item)]
            first = max((other['end'] for other in barriers if other['end'] <= item['start']), default=0.)
            last = min((other['start'] for other in barriers if other['start'] >= item['end']), default=total)
            region.update(start=sample_time(max(first, a-.5)), end=sample_time(min(last, b+.5)),
                          reader=dict(reader))
            if language == 'en' and region['end'] - region['start'] < ENGLISH_RETRY_WINDOW_SECONDS:
                length = min(ENGLISH_RETRY_WINDOW_SECONDS, last-first)
                lead = (length-(b-a))/3
                longer_start = max(first, min(a-lead, last-length))
                longer = [sample_time(longer_start), sample_time(longer_start + length)]
                if longer[1] - longer[0] > region['end'] - region['start'] + 1/16000:
                    region['long_context'] = longer
        result.append(region)
    return result


def fitting_rows(new_rows, rows, tolerance=.001):
    kept, dropped = [], []
    taken = [(float(row['start']), float(row['end'])) for row in rows]
    for row in sorted(new_rows, key=lambda item: (item['start'], item['end'])):
        start, end = float(row['start']), float(row['end'])
        if any(min(end, last) - max(start, first) > tolerance for first, last in taken):
            dropped.append(row)
            continue
        kept.append(row)
        taken.append((start, end))
    return kept, dropped


def regions(decisions, total, pack_ready=None, *, allow_empty=False):
    from language_readers import reader_for, SPANISH_MEXICAN, GENERALIST
    from forced_alignment import LANGUAGES
    from specialist_translation import language_code
    pending=[r for r in decisions if r['status']=='unresolved']
    if pending:
        raise ValueError('Språket behöver mer ljudkontroll vid '+', '.join(f"{r['start']:.1f}s" for r in pending[:5])
                         +f' ({len(pending)} av {len(decisions)} klipp). Redan gjorda kontroller sparas och används när jobbet körs om. Ingen specialist gissas.')
    groups=[];keys=[]
    withheld = [unit for unit in decisions if unit.get('basis') == UNVERIFIED_DIALOGUE
                or unit.get('status') == 'unconfirmed_gap']
    for item in decisions:
        if item['status']=='generalist':
            # A clip no evidence could settle: its own region, never merged with a specialist's, read tightly (the generalist adds its own context).
            groups.append({'start':item['start'],'end':item['end'],'language':item['language'],'reader':dict(GENERALIST),'generalist':True,
                           'allowed_languages':sorted({d['language'] for d in decisions if d['status']=='candidate'})})
            keys.append('generalist:'+item['language'])
            continue
        if item['status']!='candidate':continue
        language = item['language']
        reader = reader_for(language)
        pack_unavailable = reader is not None and pack_ready is not None and pack_ready(reader) is False
        if reader is None and (language not in LANGUAGE_CODES or not language_code(language)):
            raise ValueError('Språkspecialist saknas för: '+str(language))
        if reader is None or pack_unavailable:
            reason = 'missing_specialist' if reader is None else 'missing_pack'
            key = 'fallback:' + language
            if (groups and keys[-1]==key and item['start']-groups[-1]['end']<=8 and item['end']-groups[-1]['start']<=90
                    and not any(u['start'] < item['start'] and u['end'] > groups[-1]['end'] for u in withheld)):
                groups[-1]['end']=item['end']
            else:
                groups.append({'start':item['start'],'end':item['end'],'language':item['language'],'reader':dict(GENERALIST),'generalist':True,
                               reason: language, 'allowed_languages': [language]})
                keys.append(key)
            continue
        if item.get('vad_missed') or item.get('specialist_context'):
            # Keep separately verified bounds. Only speech missed by the filter needs to run without it.
            groups.append({'start':item['start'],'end':item['end'],'language':item['language'],'reader':dict(reader),
                           **({'no_vad': True} if item.get('vad_missed') else {}),
                           **({'gap_speech_candidate': True, 'context_start':item['context_start'],
                               'context_end':item['context_end']} if item.get('gap_speech_candidate') else {}),
                           **({'specialist_context': item['specialist_context']} if item.get('specialist_context') else {})})
            keys.append(f'novad:{len(groups)}')
            continue
        # Limit silence bridging, and never bridge an unresolved/other-language interval.
        if (groups and keys[-1]==item['language']
                and item['start']-groups[-1]['end']<=8
                and not any(u['start'] < item['start'] and u['end'] > groups[-1]['end']
                            for u in withheld)
                and item['end']-groups[-1]['start']<=90):
            groups[-1]['end']=item['end']
        else:
            groups.append({'start':item['start'],'end':item['end'],'language':item['language'],'reader':dict(reader)})
            keys.append(item['language'])
    result=[]
    for i,group in enumerate(groups):
        if group.get('gap_speech_candidate'):
            a,b=group['context_start'],group['context_end']
            owner_a,owner_b=group['start'],group['end']
        elif group.get('specialist_context'):
            a,b=group['specialist_context']
            owner_a,owner_b=group['start'],group['end']
        elif group.get('generalist'):
            a,b=group['start'],group['end']
            owner_a,owner_b=a,b
        else:
            a,b=max(0.,group['start']-2),min(total,group['end']+2)
            if i and keys[i-1]!=keys[i]:
                a=max(a,(groups[i-1]['end']+group['start'])/2)
            if i+1<len(groups) and keys[i+1]!=keys[i]:
                b=min(b,(group['end']+groups[i+1]['start'])/2)
            # Same-language neighbors share ownership but can retain decode context.
            owner_a=a if not i or keys[i-1]!=keys[i] else max(a,(groups[i-1]['end']+group['start'])/2)
            owner_b=b if i+1==len(groups) or keys[i+1]!=keys[i] else min(b,(group['end']+groups[i+1]['start'])/2)
            for item in withheld:
                if item['end'] <= group['start']:
                    a,owner_a=max(a,item['end']),max(owner_a,item['end'])
                if item['start'] >= group['end']:
                    b,owner_b=min(b,item['start']),min(owner_b,item['start'])
        if group.get('gap_speech_candidate') or group.get('specialist_context'):
            if i and (groups[i-1]['language'] != group['language'] or groups[i-1].get('generalist')):
                a = max(a, min(owner_a, groups[i-1]['end']))
            if i+1 < len(groups) and (groups[i+1]['language'] != group['language'] or groups[i+1].get('generalist')):
                b = min(b, max(owner_b, groups[i+1]['start']))
        base={**group,'start':a,'end':b,'owner_start':owner_a,'owner_end':owner_b,
              'status':'candidate','allow_empty_specialist':True,'independent_languages':False,
              'align_language':(not group.get('generalist')) and (group['language'] in LANGUAGES or group['language']=='ta'),
              'language_basis':METHOD,'source_words_approved':False}
        for key in ('start','end','owner_start','owner_end'):
            base[key]=round(base[key]*16000)/16000
        result.append(base)
        if group['language']=='es' and not group.get('generalist'):result.append({**base,'reader':dict(SPANISH_MEXICAN),'alternative_only':True})
    if not result and allow_empty:
        return []
    if not result or all(r.get('generalist') and not (r.get('missing_pack') or r.get('missing_specialist')) for r in result):
        raise ValueError('Ingen språkspecialist fick verifierat språkunderlag.')
    return result
