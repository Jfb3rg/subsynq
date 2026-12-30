from language_map import LANGUAGE_CODES, MIN_LANGUAGE_PROBABILITY, number
from language_gaps import QWEN_TO_WHISPER
from language_registry import ALIASES as _ALIASES, canonical, macro, raw_evidence, same_language

METHOD = 'checked-language-regions-v1'
QWEN_LANGUAGES = frozenset(QWEN_TO_WHISPER.values())
UNVERIFIED_DIALOGUE = 'no_verified_dialogue_language'


AUDIO_GRID = 16000
CONFLICT_MINIMUM_SECONDS = .18     # the same audio limit the switch routing uses (language_switch_report.MIN_LOCAL_SPEECH_SECONDS)


def language_conflict(unit, language, start=None, end=None):
    from speech_intervals import speaker, union
    language = _ALIASES.get(language, language)
    start = unit.get('start') if start is None else start
    end = unit.get('end') if end is None else end
    stretches = {}
    for o in unit.get('native_observations') or []:
        other = _ALIASES.get(o.get('language'), o.get('language'))
        if (not other or other == language or same_language(other, language)
                or (o.get('language_probability') or 0) < MIN_LANGUAGE_PROBABILITY):
            continue
        a, b = number(o.get('start')), number(o.get('end'))
        if None in (start, end, a, b):
            return True
        first, last = max(round(start*AUDIO_GRID), round(a*AUDIO_GRID)), min(round(end*AUDIO_GRID), round(b*AUDIO_GRID))
        if last >= first and round(end*AUDIO_GRID) <= round(start*AUDIO_GRID):
            return True
        stretches.setdefault((macro(other) or other, speaker(o)), []).append((first, last))
    if not stretches:
        return False
    needed = min(round(CONFLICT_MINIMUM_SECONDS*AUDIO_GRID), round(end*AUDIO_GRID)-round(start*AUDIO_GRID))
    return any(b - a >= needed for spans in stretches.values() for a, b in union(spans))


def needs_dialogue_evidence(unit):
    whisper = unit.get('whisper') or {}
    language = _ALIASES.get(whisper.get('language'), whisper.get('language'))
    third = unit.get('third') or {}
    return (unit.get('vad_speech') is False and unit.get('strict_vad_speech') is False
            and bool(language) and (whisper.get('probability') or 0) < MIN_LANGUAGE_PROBABILITY
            and not any(_ALIASES.get(o.get('language'), o.get('language')) == language
                        and (o.get('language_probability') or 0) >= MIN_LANGUAGE_PROBABILITY
                        for o in unit.get('native_observations') or [])
            and not (_ALIASES.get(third.get('language'), third.get('language')) == language
                     and (third.get('probability') or 0) >= THIRD_ABSTAINS_BELOW))


def observation(start, end, language, probability, total):
    start, end, probability = number(start), number(end), number(probability)
    raw, language = language, canonical(language)
    if start is None or end is None or not 0 <= start < end <= total+.00001:
        raise ValueError('Språkavläsningen gav ogiltiga ljudintervall.')
    return {'start':start, 'end':min(end,total),
            'language':language, **raw_evidence(raw),
            'language_probability':probability if probability is not None and 0 <= probability <= 1 else None}


def on_grid(spans, total, name, stats=None):
    from speech_intervals import quantized
    result = []
    for span in spans:
        found = quantized(number(span.get('start')), number(span.get('end')), total)
        if found:
            result.append({**span, 'start': found[0], 'end': found[1]})
        elif stats is not None:
            counts = stats.setdefault('empty_after_rounding', {})
            counts[name] = counts.get(name, 0) + 1
    return result


def units(inventory, speech, strict_speech, maximum_seconds=12, *, stats=None):
    from language_inventory import METHOD as INVENTORY
    total = number(inventory.get('duration_seconds'))
    if (inventory.get('method') != INVENTORY or inventory.get('status') != 'complete'
            or inventory.get('generator_exhausted') is not True
            or inventory.get('transcribe_calls') != 1
            or inventory.get('input_scope') != 'entire_selected_audio_track'
            or total is None or total <= 0 or maximum_seconds <= 0):
        raise ValueError('Språkfördelning kräver hela Whispers ljudavläsning till EOF.')
    native = [observation(r.get('start'),r.get('end'),r.get('raw_language') or r.get('language'),r.get('language_probability'),total)
              for r in inventory.get('language_observations',[])]
    native, speech, strict_speech = (on_grid(items, total, name, stats) for name, items in (
        ('native', native), ('speech', speech), ('strict_speech', strict_speech)))
    grid = lambda seconds: round(seconds*AUDIO_GRID)/AUDIO_GRID
    spans=[]
    # A faint native observation must still be checked when VAD misses it.
    for a,b in sorted((r['start'],r['end']) for r in [*native,*speech,*strict_speech]):
        if spans and round(a*AUDIO_GRID) <= round(spans[-1][1]*AUDIO_GRID)+round(.35*AUDIO_GRID):
            spans[-1][1]=max(spans[-1][1],b)
        else:spans.append([a,b])
    ordered=sorted((r for r in native if r['language']),key=lambda r:(r['start'],r['end']))
    changes=[grid((a['end']+b['start'])/2) for a,b in zip(ordered,ordered[1:])
             if not same_language(a['language'],b['language']) and a['end']<=b['start']]
    result=[]
    for start,end in spans:
        cuts=sorted({start,end,*(c for c in changes if start<c<end)})
        for left,right in zip(cuts,cuts[1:]):
            while left<right:
                stop=min(right,grid(left+maximum_seconds))
                overlap=lambda r:r['start']<stop and r['end']>left
                result.append({'start':left,'end':stop,
                               'context_start':max(0.,grid(left-.5)),'context_end':min(total,grid(stop+.5)),
                               'vad_speech':any(overlap(r) for r in speech),
                               'strict_vad_speech':any(overlap(r) for r in strict_speech),
                               'native_observations':[r for r in native if overlap(r)]})
                left=stop
    return result


def whole_track_decision(unit):
    observed = unit.get('native_observations') or []
    confident = [o for o in observed if (o.get('language_probability') or 0.) >= MIN_LANGUAGE_PROBABILITY]
    languages = {o['language'] for o in confident if o.get('language')}
    distinct = {macro(code) for code in languages}
    unknown = [o for o in confident if not o.get('language') and o.get('raw_language')]
    if len(distinct) == 1 and not unknown:
        return {'status': 'candidate', 'language': next(iter(languages if len(languages) == 1 else distinct))}
    reason = ('unknown_language_code' if unknown else 'conflicting_languages' if distinct
              else 'below_language_probability' if any(o.get('language') or o.get('raw_language') for o in observed)
              else 'no_language_observed')
    return {'status': 'unconfirmed_gap', 'language': None, 'basis': 'whole_track_language_unconfirmed', 'unconfirmed_reason': reason}


def uncovered_intervals(decisions, total, minimum=.5):
    end = 0
    gaps = []
    needed = max(1, round(minimum*AUDIO_GRID))
    for item in [*sorted(decisions, key=lambda item: item['start']), {'start': total, 'end': total}]:
        start = round(item['start']*AUDIO_GRID)
        if start - end >= needed:
            gaps.append((end/AUDIO_GRID, start/AUDIO_GRID))
        end = max(end, round(item['end']*AUDIO_GRID))
    return gaps


INSIDE_MINIMUM_SECONDS = .25
INSIDE_CONTEXT_SECONDS = .3
INSIDE_MAXIMUM_CHECKS = 60


def inside_units(units, regions, strict, total, *, stats=None):
    from speech_intervals import distribute, subtract, union
    grid = lambda seconds: round(seconds*AUDIO_GRID)
    spans = lambda items: union((grid(i['start']), grid(i['end'])) for i in items)
    known, speech = spans(units), spans(strict)
    pieces = []
    for region in regions:
        if region.get('alternative_only') or region.get('generalist') and not (region.get('missing_pack') or region.get('missing_specialist')):
            continue
        first, last = (grid(region['owner_'+k] if 'owner_'+k in region else region[k]) for k in ('start', 'end'))
        heard = [(max(a, first), min(b, last)) for a, b in speech if min(b, last) > max(a, first)]
        for start, stop in subtract(heard, known):
            count = -(-(stop-start) // round(RETRY_WINDOW_SECONDS*AUDIO_GRID))
            cuts = [start + (stop-start)*k//count for k in range(count+1)]
            low = max([first, *(b for a, b in known if b <= start)])
            high = min([last, *(a for a, b in known if a >= stop)])
            for a, b in zip(cuts, cuts[1:]):
                if b - a < round(INSIDE_MINIMUM_SECONDS*AUDIO_GRID):
                    continue
                pad = round(INSIDE_CONTEXT_SECONDS*AUDIO_GRID)
                pieces.append({'start': a/AUDIO_GRID, 'end': b/AUDIO_GRID, 'forced_language': region['language'],
                               'context_start': max(low, a-pad)/AUDIO_GRID, 'context_end': min(high, b+pad)/AUDIO_GRID,
                               'vad_speech': True, 'strict_vad_speech': True, 'native_observations': []})
    return distribute(pieces, INSIDE_MAXIMUM_CHECKS, stats if stats is not None else {}, risk=lambda i: i['end']-i['start'], total=total)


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
                           'context_start': round(max(left, a-1.5)*16000)/16000,
                           'context_end': round(min(right, b+1.5)*16000)/16000, 'vad_speech': False,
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
        # E4/A12: one conflict rule for every language, with and without Qwen support; the clip goes on to the later checks.
        conflict = language_conflict(unit, language)
        if conflict:
            result.update(basis='native_language_conflict')
        elif qlanguage==language:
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


def answer_support(answer, language):
    probability = number((answer or {}).get('probability'))
    if probability is None or not 0 <= probability <= 1:
        return 'missing'
    if probability < THIRD_ABSTAINS_BELOW:
        return 'weak'
    if not answer.get('language'):
        return 'missing'
    return 'confident' if same_language(answer['language'], language) else 'other_language'


def local_support(unit, language):
    own = unit.get('previous_evidence') or unit
    whisper = answer_support(own.get('whisper'), language)
    heard = (own.get('qwen') or {}).get('language')
    if whisper == 'other_language':
        return 'disputed'
    if whisper == 'confident' or heard and same_language(heard, language):
        return 'supported'
    return 'disputed' if heard else 'missing'


def settle_context(earlier, new):
    result = {**new, 'previous_evidence': earlier}
    if new['status'] == 'candidate' and local_support(result, new['language']) == 'disputed':
        result.update(status='unresolved', language=None, basis='local_language_disputed', context_language=new['language'])
    return result


def decide_third(unit, third):
    from language_readers import reader_for

    if unit.get('status') != 'unresolved':
        return unit
    result = {**unit, 'third': third}
    language = (third or {}).get('language')
    agreed = (unit.get('qwen') or {}).get('language')
    if not agreed or agreed not in LANGUAGE_CODES or agreed != (unit.get('whisper') or {}).get('language'):
        return result
    support = result['language_support'] = {'whisper': answer_support(unit.get('whisper'), agreed), 'third': answer_support(third, agreed),
                                            'local': local_support(unit, agreed)}
    if any(o.get('language') and same_language(o['language'], agreed) for o in unit.get('native_observations') or []):
        support['shared_family'] = ['whole_track', 'whisper']
    if (language_conflict(unit, agreed) or needs_dialogue_evidence(result)
            or support['whisper'] != 'confident' or support['local'] != 'supported'):
        return result
    if language == agreed and support['third'] == 'confident':
        result.update(status='candidate', language=agreed, basis='three_independent_language_agreement')
    elif reader_for(agreed) is not None and support['third'] == 'weak':
        result.update(status='candidate', language=agreed, basis='two_agree_third_abstains')
    # Without a specialist, weak evidence goes to the existing word checks.
    # A missing reader can still be reported when the evidence confirms that language.
    return result


def expanded(unit, decisions, total):
    a,b=max(0.,unit['start']-4),min(total,unit['end']+4)
    expected=unit.get('qwen',{}).get('language') or unit.get('whisper',{}).get('language')
    for other in decisions:
        if other['status']!='candidate' or other['language']==expected or same_language(other['language'],expected):continue
        if other['end']<=unit['start']:a=max(a,other['end'])
        elif other['start']>=unit['end']:b=min(b,other['start'])
    return {**unit,'context_start':a,'context_end':b}


GENERALIST_MAXIMUM_SHARE = .08     # unresolved clips lasting more than this share of the audio are a language problem the fallback must not hide ...
GENERALIST_MINIMUM_SECONDS = 15.   # ... but a short file (a trailer) may always have this many seconds read by the generalist


def generalist_fallback(decisions, total):
    pending = [i for i, unit in enumerate(decisions)
               if unit['status'] == 'unresolved' and not needs_dialogue_evidence(unit)]
    from speech_intervals import union
    seconds = sum(b-a for a,b in union((decisions[i]['start'], decisions[i]['end']) for i in pending))
    info = {'clips': len(pending), 'seconds': round(seconds, 5)}
    if not pending:
        return decisions, info
    decided = [unit for unit in decisions if unit['status'] == 'candidate']
    if not decided:
        info['refused'] = 'no_verified_language'
        return decisions, info
    if seconds > max(GENERALIST_MAXIMUM_SHARE * total, GENERALIST_MINIMUM_SECONDS) + 1e-8:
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
RETRY_WINDOW_SECONDS = 9.       # E4/A12: the one longer attempt, the same for every specialist language (was English only)
ENGLISH_RETRY_WINDOW_SECONDS = RETRY_WINDOW_SECONDS     # old name, kept for readers of saved reports


def unread_speech_regions(units, rows, total, fallback_by_language=None, *, stats=None, index_cache=None):
    from language_readers import GENERALIST, reader_for
    from speech_intervals import Index, compatible, distribute, skip_selected, speaker_origin, union, word_spans
    index = (index_cache.index(rows, 'rows') if index_cache is not None else None) or Index(rows)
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
        spans = union((max(start, a-.15), min(end, b+.15))
                      for row in index.overlapping(start-.15, end+.15) if compatible(unit, row)
                      for a,b in word_spans(row))
        covered = sum(b-a for a,b in spans)
        if covered >= UNREAD_COVERED_SHARE * (end - start):
            continue
        if (bare and key(bare[-1]) == key(unit) and speaker_origin(bare[-1]) == speaker_origin(unit) and start - bare[-1]['end'] <= UNREAD_MERGE_GAP
                and end - bare[-1]['start'] <= UNREAD_MAXIMUM_SECONDS
                and not any(other['start'] < start and other['end'] > bare[-1]['end'] and key(other) != key(unit)
                            for other in ordered)):
            bare[-1]['end'] = max(end, bare[-1]['end'])
        else:
            bare.append({'start': start, 'end': end, 'status': status, 'language': language,
                         **speaker_origin(unit), 'risk': (bool(unit.get('strict_vad_speech')), 1-covered/(end-start))})

    def sample_time(seconds):
        return round(min(max(0., seconds), total) * 16000) / 16000

    result = []
    stats = {} if stats is None else stats
    for item in distribute(bare, UNREAD_MAXIMUM_REGIONS, stats, risk=lambda i: i['risk'], total=total):
        a, b = map(sample_time, (item['start'], item['end']))
        if b <= a:
            skip_selected(stats, item, 'empty_after_rounding')
            continue
        language = item['language']
        region = {'start': a, 'end': b, 'language': language, 'owner_start': a, 'owner_end': b,
                  'status': 'candidate', 'allow_empty_specialist': True, 'independent_languages': False,
                  'align_language': False, 'language_basis': 'second_reading_of_unread_speech', 'source_words_approved': False}
        region.update(speaker_origin(item))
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
            # Common condition: a short clip gets one longer attempt only where the same-language audio around it allows one.
            if region['end'] - region['start'] < RETRY_WINDOW_SECONDS:
                length = min(RETRY_WINDOW_SECONDS, last-first)
                lead = (length-(b-a))/3
                longer_start = max(first, min(a-lead, last-length))
                longer = [sample_time(longer_start), sample_time(longer_start + length)]
                if longer[1] - longer[0] > region['end'] - region['start'] + 1/16000:
                    region['long_context'] = longer
        result.append(region)
    return result


OVERLAP_TOLERANCE = .001           # the global tolerance; never widened
QUANTIZATION_MAXIMUM_SECONDS = .010


def time_quantization(item):
    q = item.get('time_quantization') if isinstance(item, dict) else None
    if not isinstance(q, dict):
        return None
    step, origin, base = q.get('step'), q.get('origin'), q.get('base')
    if (type(step) not in (int, float) or type(origin) not in (int, float) or step != step or origin != origin
            or not 0 < step <= 1 or abs(origin) == float('inf') or base is None or isinstance(base, (dict, list))):
        return None
    return float(step), float(origin), base


def _exceeds(seconds, limit):
    return round(seconds * 1e9) > round(limit * 1e9)


def _on_grid(value, quantization):
    step, origin, _ = quantization
    units = (value - origin) / step
    return abs(units - round(units)) * step <= 1e-6


def _words(row):
    words = row.get('asr_words') if isinstance(row, dict) else None
    if not isinstance(words, list) or not words:
        return None
    out = []
    for w in words:
        if (not isinstance(w, dict) or type(w.get('start')) not in (int, float) or type(w.get('end')) not in (int, float)
                or not w['end'] > w['start'] >= 0):
            return None                   # positive, measured words only
        out.append(w)
    if any(b['start'] < a['end'] - OVERLAP_TOLERANCE for a, b in zip(out, out[1:])):
        return None                       # separated words within the row
    return out


def overlap_recheck(row, other, tolerance=OVERLAP_TOLERANCE):
    from source_units import comparison
    start, end, first, last = float(row['start']), float(row['end']), float(other['start']), float(other['end'])
    overlap = min(end, last) - max(start, first)
    if not _exceeds(overlap, tolerance):
        return 'fits', None
    mine, theirs = time_quantization(row), time_quantization(other)
    if mine is None or theirs is None:
        return 'unknown_resolution', {'overlap_ms': round(overlap * 1000, 3)}
    if mine[2] != theirs[2]:
        return 'no_common_time_base', {'overlap_ms': round(overlap * 1000, 3)}
    limit = min(QUANTIZATION_MAXIMUM_SECONDS, max(mine[0], theirs[0]) / 2)
    detail = {'overlap_ms': round(overlap * 1000, 3), 'limit_ms': round(limit * 1000, 3)}
    if _exceeds(overlap, limit):
        return 'overlap_exceeds_quantization', detail
    own, neighbour = _words(row), _words(other)
    if own is None or neighbour is None:
        return 'invalid_words', detail
    if first < start and last < end:
        mine_word, their_word, edge = own[0], neighbour[-1], 'start'       # the neighbour ends inside our first word
    elif first > start and last > end:
        mine_word, their_word, edge = own[-1], neighbour[0], 'end'
    else:
        return 'remaining_overlap', detail                                   # containment is never a quantization effect
    touching = [(w, v) for w in own for v in neighbour if _exceeds(min(w['end'], v['end']) - max(w['start'], v['start']), tolerance)]
    if any(comparison(w.get('text') or '') and comparison(w.get('text') or '') == comparison(v.get('text') or '')
           for w, v in touching):
        return 'duplicate_word', detail
    if [(id(w), id(v)) for w, v in touching] not in ([], [(id(mine_word), id(their_word))]):
        return 'remaining_overlap', detail
    if edge == 'start':
        if not (_on_grid(mine_word['start'], mine) and _on_grid(their_word['end'], theirs)):
            return 'off_grid', detail
        moved = last - mine_word['start']
        target = last
        positive = mine_word['end'] - target > 0
    else:
        if not (_on_grid(mine_word['end'], mine) and _on_grid(their_word['start'], theirs)):
            return 'off_grid', detail
        moved = mine_word['end'] - first
        target = first
        positive = target - mine_word['start'] > 0
    if _exceeds(moved, mine[0] / 2) or not positive:
        return 'remaining_overlap', detail           # only the neighbour could make room: never moved
    return 'recheck_ok', {**detail, edge: target, 'moved_ms': round(max(moved, 0.) * 1000, 3), 'step_ms': round(mine[0] * 1000, 3)}


def _rechecked(row, edge, target, details):
    words = [dict(w) for w in row['asr_words']]
    word = words[0] if edge == 'start' else words[-1]
    word.setdefault('measured_' + edge, word[edge])
    word[edge] = target
    out = {**row, 'asr_words': words, 'overlap_recheck': details}
    if edge == 'start':
        out['start'] = max(float(row['start']), target)
    else:
        out['end'] = min(float(row['end']), target)
    return out


def fitting_rows(new_rows, rows, tolerance=OVERLAP_TOLERANCE, *, decisions=None):
    kept, dropped = [], []
    taken = list(rows)
    for row in sorted(new_rows, key=lambda item: (item['start'], item['end'])):
        start, end = float(row['start']), float(row['end'])
        hits = [other for other in taken if _exceeds(min(end, float(other['end'])) - max(start, float(other['start'])), tolerance)]
        if hits and decisions is None:
            # Only callers with a subsequent independent acoustic check can request proposals.
            dropped.append(row)
            continue
        if hits:
            candidate, verdict, detail = row, None, None
            for other in sorted(hits, key=lambda item: (item['start'], item['end'])):
                verdict, detail = overlap_recheck(candidate, other, tolerance)
                if verdict == 'fits':             # an earlier recheck already made room against this one
                    verdict = 'recheck_ok'
                    continue
                if verdict != 'recheck_ok':
                    break
                edge = 'start' if 'start' in detail else 'end'
                candidate = _rechecked(candidate, edge, detail[edge], {'reason': 'quantization', **detail})
            if verdict == 'recheck_ok':
                a, b = float(candidate['start']), float(candidate['end'])
                if not b > a or any(_exceeds(min(b, float(o['end'])) - max(a, float(o['start'])), tolerance) for o in taken):
                    verdict = 'remaining_overlap'
            if decisions is not None:
                decisions.append({'start': start, 'end': end, 'verdict': verdict,
                                  **({k: detail[k] for k in ('overlap_ms', 'limit_ms', 'moved_ms', 'step_ms') if k in detail}
                                     if detail else {})})
            if verdict != 'recheck_ok':
                dropped.append(row)
                continue
            row = candidate
        kept.append(row)
        taken.append(row)
    return kept, dropped


def regions(decisions, total, pack_ready=None, *, allow_empty=False):
    from language_readers import reader_for, SPANISH_MEXICAN, GENERALIST
    from forced_alignment import LANGUAGES
    pending=[r for r in decisions if r['status']=='unresolved']
    if pending:
        raise ValueError('Språket behöver mer ljudkontroll vid '+', '.join(f"{r['start']:.1f}s" for r in pending[:5])
                         +f' ({len(pending)} av {len(decisions)} klipp). Redan gjorda kontroller sparas och används när jobbet körs om. Ingen specialist gissas.')
    from speech_intervals import speaker_origin
    groups=[];keys=[]
    withheld = [unit for unit in decisions if unit.get('basis') == UNVERIFIED_DIALOGUE
                or unit.get('status') == 'unconfirmed_gap']
    for item in decisions:
        identity = speaker_origin(item)
        if item['status']=='generalist':
            # A clip no evidence could settle: its own region, never merged with a specialist's, read tightly (the generalist adds its own context).
            groups.append({**identity,'start':item['start'],'end':item['end'],'language':item['language'],'reader':dict(GENERALIST),'generalist':True,
                           'allowed_languages':sorted({d['language'] for d in decisions if d['status']=='candidate'})})
            keys.append('generalist:'+item['language'])
            continue
        if item['status']!='candidate':continue
        language = item['language']
        reader = reader_for(language)
        pack_unavailable = reader is not None and pack_ready is not None and pack_ready(reader) is False
        if reader is None and language not in LANGUAGE_CODES:
            raise ValueError('Språkspecialist saknas för: '+str(language))
        if reader is None or pack_unavailable:
            reason = 'missing_specialist' if reader is None else 'missing_pack'
            key = 'fallback:' + language
            if (groups and speaker_origin(groups[-1]) == identity and keys[-1]==key and item['start']-groups[-1]['end']<=8 and item['end']-groups[-1]['start']<=90
                    and not any(u['start'] < item['start'] and u['end'] > groups[-1]['end'] for u in withheld)):
                groups[-1]['end']=item['end']
            else:
                groups.append({**identity,'start':item['start'],'end':item['end'],'language':item['language'],'reader':dict(GENERALIST),'generalist':True,
                               reason: language, 'allowed_languages': [language]})
                keys.append(key)
            continue
        if item.get('vad_missed') or item.get('specialist_context'):
            # Keep separately verified bounds. Only speech missed by the filter needs to run without it.
            groups.append({**identity,'start':item['start'],'end':item['end'],'language':item['language'],'reader':dict(reader),
                           **({'no_vad': True} if item.get('vad_missed') else {}),
                           **({'gap_speech_candidate': True, 'context_start':item['context_start'],
                               'context_end':item['context_end']} if item.get('gap_speech_candidate') else {}),
                           **({'specialist_context': item['specialist_context']} if item.get('specialist_context') else {})})
            keys.append(f'novad:{len(groups)}')
            continue
        # Limit silence bridging, and never bridge an unresolved/other-language interval.
        if (groups and speaker_origin(groups[-1]) == identity and keys[-1]==item['language']
                and item['start']-groups[-1]['end']<=8
                and not any(u['start'] < item['start'] and u['end'] > groups[-1]['end']
                            for u in withheld)
                and item['end']-groups[-1]['start']<=90):
            groups[-1]['end']=item['end']
        else:
            groups.append({**identity,'start':item['start'],'end':item['end'],'language':item['language'],'reader':dict(reader)})
            keys.append(item['language'])
    result=[]
    # Two names of one language are no language switch: the audio is still owned once, but the reader keeps its context across the edge.
    keys=[macro(key) or key for key in keys]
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
            if i and (not same_language(groups[i-1]['language'], group['language']) or groups[i-1].get('generalist')):
                a = max(a, min(owner_a, groups[i-1]['end']))
            if i+1 < len(groups) and (not same_language(groups[i+1]['language'], group['language']) or groups[i+1].get('generalist')):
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


# Pure helpers (no model, no audio). The worker side is ai/gap_ledger.py. Nothing here changes which regions
# are read, in which order, or which rows are kept.
AUDIO_CLASSES = ('identical', 'same_audio_other_task', 'partial_overlap', 'extended', 'new')


def audio_span(item):
    try:
        a, b = item['start'], item['end']
    except (KeyError, TypeError):
        return None
    if type(a) not in (int, float) or type(b) not in (int, float) or a != a or b != b or a in (float('inf'), float('-inf')) \
            or b in (float('inf'), float('-inf')):
        return None
    a, b = round(a * AUDIO_GRID), round(b * AUDIO_GRID)
    return (a, b) if 0 <= a < b else None


def audio_class(span, task, source, seen, *, extended=False):
    same_source = [s for s, _, src in seen if source is not None and src == source]
    overlap = sum(max(0, min(span[1], b) - max(span[0], a)) for a, b in _merged(same_source))
    if source is not None and any(s == span and t == task and src == source for s, t, src in seen):
        return 'identical', overlap
    if extended:
        return 'extended', overlap
    if source is not None and any(s == span and src == source for s, _, src in seen):
        return 'same_audio_other_task', overlap
    return ('partial_overlap' if overlap else 'new'), overlap


def _merged(spans):
    result = []
    for a, b in sorted(spans):
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], b))
        else:
            result.append((a, b))
    return result


def selection_report(regions, readings, source=None):
    seen = [(s, 'reading', source) for s in (audio_span(r) for r in readings or () if isinstance(r, dict)) if s]
    report = {code: 0 for code in AUDIO_CLASSES}
    report.update(regions=0, region_ms=0, overlap_ms=0, long_context=0, invalid=0)
    for region in regions or ():
        s = audio_span(region) if isinstance(region, dict) else None
        if not s:
            report['invalid'] += 1
            continue
        code, overlap = audio_class(s, 'unread', source, seen)
        report[code] += 1
        report['regions'] += 1
        report['region_ms'] += (s[1] - s[0]) // 16
        report['overlap_ms'] += overlap // 16
        report['long_context'] += bool(region.get('long_context'))
    return report


class IntervalCache:

    FIELDS = ('start', 'end', 'status', 'language', 'source_language', 'speaker', 'vad_speech', 'strict_vad_speech',
              'reader', 'owner_start', 'owner_end')
    LIMIT = 8

    def __init__(self, context=None):
        self.context = context
        self.entries = {}
        self.builds = self.hits = self.unkeyed = 0

    def key(self, items, kind):
        import hashlib
        import json
        from speech_intervals import bounds, word_spans
        payload = []
        for item in items:
            if not isinstance(item, dict) or not bounds(item):
                return None
            fields = {k: item.get(k) for k in self.FIELDS if k in item}
            if isinstance(fields.get('reader'), dict):
                fields['reader'] = (fields['reader'].get('id'), fields['reader'].get('revision'))
            words = [[a, b] for a, b in word_spans(item)] if item.get('asr_words') else []
            text = hashlib.sha256(str(item.get('source', item.get('text', ''))).encode('utf-8')).hexdigest()
            payload.append([fields, words, text, id(item)])
        try:
            raw = json.dumps([kind, self.context, payload], sort_keys=True, allow_nan=False, default=_no_default)
        except (TypeError, ValueError):
            return None
        return hashlib.sha256(raw.encode('utf-8')).hexdigest()

    def index(self, items, kind):
        from speech_intervals import Index
        items = list(items)
        key = self.key(items, kind)
        if key is None:
            self.unkeyed += 1
            return None
        found = self.entries.get(key)
        if found is not None:
            self.hits += 1
            return found
        if len(self.entries) >= self.LIMIT:
            self.entries.pop(next(iter(self.entries)))
        self.builds += 1
        found = self.entries[key] = Index(items)
        return found

    def clear(self):
        self.entries.clear()


def _no_default(value):
    raise TypeError('unkeyed')
