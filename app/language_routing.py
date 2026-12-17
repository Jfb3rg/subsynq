from language_map import METHOD, number
from language_gaps import whisper_language

METHOD_ID = 'whole-track-speech-routing-v1'


def merged(spans):
    result = []
    for start, end in sorted(spans):
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def speech_units(mapped, speech, maximum_seconds=90):
    total = number(mapped.get('duration_seconds'))
    if (mapped.get('status') != 'complete' or mapped.get('method') != METHOD
            or mapped.get('generator_exhausted') is not True
            or mapped.get('input_scope') != 'entire_selected_audio_track'
            or mapped.get('transcribe_calls') != 1 or total is None or total <= 0):
        raise ValueError('Språkroutning kräver att Whispers hela ljudspår är färdigavläst.')
    native = mapped.get('readings', [])
    for item in [*native, *speech]:
        a, b = number(item.get('start')), number(item.get('end'))
        if a is None or b is None or not 0 <= a < b <= total+.00001:
            raise ValueError('Språkroutningen fick ogiltiga ljudtider.')
    text = [r for r in native if str(r.get('text') or '').strip()]
    spans = merged([(r['start'], min(total, r['end'])) for r in [*speech, *text]])
    # Split only at observed language changes, not an application LID grid.
    candidates = sorted((r for r in text if r.get('status') == 'candidate'), key=lambda r: r['start'])
    switches = [(a['end']+b['start'])/2 for a, b in zip(candidates, candidates[1:])
                if a.get('language') != b.get('language') and a['end'] <= b['start']]
    units = []
    for a, b in spans:
        cuts = sorted({a, b, *(c for c in switches if a < c < b)})
        for left, right in zip(cuts, cuts[1:]):
            while left < right:
                end = min(right, left+maximum_seconds)
                observed = [r for r in text if r['start'] < end and r['end'] > left]
                voice = any(s['start'] < end and s['end'] > left for s in speech)
                languages = {r.get('language') for r in observed}
                consistent = voice and bool(observed) and len(languages) == 1 and None not in languages \
                    and all(r.get('status') == 'candidate' for r in observed)
                units.append({'start': left, 'end': end, 'vad_speech': voice,
                              'native_text': bool(observed), 'native_languages': sorted(l for l in languages if l),
                              'language': next(iter(languages)) if consistent else None,
                              'status': 'candidate' if consistent else 'uncertain',
                              'basis': 'native_language' if consistent else 'needs_audio_identification',
                              'confirmed': False})
                left = end
    for index, unit in enumerate(units):
        unit['context_start'] = max(units[index-1]['end'] if index else 0., unit['start']-2)
        unit['context_end'] = min(units[index+1]['start'] if index+1 < len(units) else total, unit['end']+2)
    return units


def apply_identification(unit, answer):
    unit['identification'] = answer
    text = str(answer.get('text') or '').strip()
    language = whisper_language(answer.get('language'))
    if not text and not unit['vad_speech']:
        unit.update(language=None, status='no_detected_speech', basis='empty_unhinted_reading_and_vad')
    elif text and language and not any(l != language for l in unit['native_languages']):
        unit.update(language=language, status='candidate', basis='unhinted_audio_language')
    else:
        unit.update(language=None, status='uncertain', basis='unresolved_audio_language')


def boundary_indices(units):
    indices = set()
    for index, (a, b) in enumerate(zip(units, units[1:])):
        if a.get('language') and b.get('language') and a['language'] != b['language']:
            indices.update((index, index+1))
    return sorted(i for i in indices if 'identification' not in units[i])


def routed_map(mapped, units, speech):
    total = mapped['duration_seconds']
    regions, cursor = [], 0.
    for unit in units:
        if unit['start'] > cursor:
            regions.append({'start': cursor, 'end': unit['start'], 'language': None,
                            'status': 'no_detected_speech', 'confirmed': False,
                            'basis': 'no_native_text_and_no_vad_speech'})
        regions.append(dict(unit))
        cursor = unit['end']
    if cursor < total:
        regions.append({'start': cursor, 'end': total, 'language': None,
                        'status': 'no_detected_speech', 'confirmed': False,
                        'basis': 'no_native_text_and_no_vad_speech'})
    # Batch nearby same-language utterances without turning silence into speech.
    grouped = []
    for region in regions:
        if region['status'] == 'candidate':
            region['speech_spans'] = [{'start': region['start'], 'end': region['end']}]
            previous = len(grouped)-1
            if previous >= 0 and grouped[previous]['status'] == 'no_detected_speech':
                previous -= 1
            if (previous >= 0 and grouped[previous]['status'] == 'candidate'
                    and grouped[previous]['language'] == region['language']
                    and region['end']-grouped[previous]['start'] <= 90):
                left = grouped[previous]
                left.update(end=region['end'], context_end=region['context_end'],
                            speech_spans=left['speech_spans']+region['speech_spans'])
                del grouped[previous+1:]
                continue
        grouped.append(region)
    return {'status': 'complete', 'method': METHOD_ID, 'duration_seconds': total,
            'whole_track_exhausted': True, 'vad_complete': True, 'speech': speech,
            'native_readings': mapped['readings'],
            'units': units, 'regions': grouped, 'confirmed': False}


def checked_nonspeech(mapped, region):
    if (mapped.get('method') != METHOD_ID or mapped.get('whole_track_exhausted') is not True
            or mapped.get('vad_complete') is not True or region.get('language') is not None):
        return False
    overlap = lambda s: s['start'] < region['end'] and s['end'] > region['start']
    if any(overlap(s) for s in mapped['speech']):
        return False
    if region.get('basis') == 'no_native_text_and_no_vad_speech':
        return not any(overlap(r) and str(r.get('text') or '').strip() for r in mapped['native_readings'])
    return (region.get('basis') == 'empty_unhinted_reading_and_vad'
            and isinstance(region.get('identification'), dict)
            and not str(region['identification'].get('text') or '').strip())


WHISPER_ONLY_METHOD = 'whole-track-whisper-only-routing-v1'


def whisper_only_map(mapped):
    speech_units(mapped, [])  # validate full-input/EOF and native times only
    from language_map import LANGUAGE_CODES, MIN_LANGUAGE_PROBABILITY
    anchors = []
    for item in mapped.get('readings', []):
        language = item.get('detected_language') or item.get('language')
        probability = number(item.get('language_probability'))
        if language not in LANGUAGE_CODES or probability is None or probability < MIN_LANGUAGE_PROBABILITY:
            continue
        anchors.append({'start': item['start'], 'end': item['end'], 'language': language})
    anchors.sort(key=lambda item: (item['start'], item['end']))
    if not anchors:
        raise ValueError('Whisper v3 identifierade inget språk för specialistvalet i hela ljudspåret.')
    total = mapped['duration_seconds']
    regions = []
    for anchor in anchors:
        if not regions:
            regions.append({'start': 0., 'end': total, 'language': anchor['language']})
        elif regions[-1]['language'] != anchor['language']:
            boundary = (previous['end']+anchor['start'])/2
            if not regions[-1]['start'] < boundary < total:
                raise ValueError('Whisper v3 gav språkbyten utan användbar tidsordning.')
            regions[-1]['end'] = boundary
            regions.append({'start': boundary, 'end': total, 'language': anchor['language']})
        previous = anchor
    for region in regions:
        region.update(status='candidate', confirmed=False, basis='whisper_language_assignment',
                      context_start=max(0., region['start']-2), context_end=min(total, region['end']+2),
                      allow_empty_specialist=True)
    return {'status': 'complete', 'method': WHISPER_ONLY_METHOD, 'duration_seconds': total,
            'whole_track_exhausted': True, 'language_models': ['Whisper large-v3'],
            'regions': regions, 'confirmed': False,
            'limitation': 'Språkval och ungefärliga gränser från v3; specialisterna läser ljudet på nytt.'}
