import math
import hashlib
import re

PARAKEET = {
    'id': 'parakeet-en-v2', 'kind': 'parakeet', 'language': 'en',
    'name': 'nvidia/parakeet-tdt-0.6b-v2', 'label': 'Parakeet TDT v2 (engelska)',
    'revision': 'ae9ad07059c7c739ffaf932226a8fe64ae2620b0',
    'file': 'parakeet-tdt-0.6b-v2.nemo', 'bytes': 2472222720,
    'sha256': 'd99e39955c9d3d0350d8fb7c75e40c64a2b2eaeb003883d7c941fd2e8747b28c',
}
READERS = {
    'en': PARAKEET,
    'sv': {'id': 'kb-swedish', 'kind': 'whisper', 'language': 'sv',
           'name': 'KBLab/kb-whisper-large', 'label': 'KB-Whisper large (svenska)'},
    'no': {'id': 'nb-norwegian', 'kind': 'whisper', 'language': 'no',
           'name': 'NbAiLab/nb-whisper-large', 'label': 'NB-Whisper large (norska)'},
    'fr': {'id': 'whisper-french', 'kind': 'whisper', 'language': 'fr',
           'name': 'bofenghuang/whisper-large-v3-french', 'label': 'Whisper large-v3 French (franska)',
           'local_path': '/models/hf-files/bofenghuang--whisper-large-v3-french/ctranslate2',
           'revision': '90a7cd1fea9cd69f80f5a0fc49738418dba96083', 'cloud_reader': True},
    'it': {'id': 'whisper-italian', 'kind': 'whisper', 'language': 'it',
           'name': 'fuzziness/whisper-large-v3-it-cv16-ct2', 'label': 'Whisper large-v3 Italian (italienska)',
           'local_path': '/models/hf-files/fuzziness--whisper-large-v3-it-cv16-ct2',
           'revision': '047b96e72fe643592c715cf95bfaa88fa06b8703', 'cloud_reader': True},
    'de': {'id': 'whisper-german', 'kind': 'whisper', 'language': 'de',
           'name': 'primeline/whisper-large-v3-german', 'label': 'Whisper large-v3 German (tyska)',
           'local_path': '/models/hf-files/primeline--whisper-large-v3-german/ctranslate2',
           'revision': '361f11341446497fa2acf351bf63780060922a16', 'cloud_reader': True},
    'es': {'id': 'whisper-spanish', 'kind': 'whisper', 'language': 'es',
           'name': 'HiTZ/whisper-large-v3-es', 'label': 'HiTZ Whisper large-v3 (spanska)',
           'local_path': '/models/hf-files/HiTZ--whisper-large-v3-es/ctranslate2',
           'revision': 'e26ad7fbe88fd92db14f093394d2c51815123a87', 'cloud_reader': True},
    'ja': {'id':'kotoba-japanese','kind':'whisper','language':'ja',
           'name':'kotoba-tech/kotoba-whisper-v2.0-faster','label':'Kotoba Whisper v2 (japanska)',
           'local_path':'/models/hf-files/kotoba-tech--kotoba-whisper-v2.0-faster',
           'revision':'f44edd35eaeb2274e85ac7b31fb2c6f59ff1c4bc','cloud_reader':True,
           'timing':'qwen3-forced-aligner'},
    'da': {'id':'whisper-danish','kind':'whisper','language':'da','name':'pluttodk/roest-v3-whisper-1.5b-ct2','label':'Røst v3 (danska)','local_path':'/models/hf-files/pluttodk--roest-v3-whisper-1.5b-ct2','revision':'4ddeb1a4fb829260da60088303832e0b947f3114','cloud_reader':True},
    'ru': {'id':'whisper-russian','kind':'whisper','language':'ru','name':'Ash8181/whisper-large-v3-russian-ct2','label':'Whisper large-v3 Russian (ryska)','local_path':'/models/hf-files/Ash8181--whisper-large-v3-russian-ct2','revision':'88374b1e039837e5255d314694b9b890207f8171','cloud_reader':True},
    'hi': {'id':'whisper-hindi','kind':'whisper','language':'hi',
           'name':'vasista22/whisper-hindi-large-v2','label':'Whisper Hindi large-v2 (hindi)',
           'local_path':'/models/hf-files/vasista22--whisper-hindi-large-v2/ctranslate2',
           'revision':'f98540cee2b8cba5b3f7d1b123608dda0a5f5a95','cloud_reader':True},
    **{code:{'id':'sensevoice-chinese','kind':'sensevoice','language':code,
           'name':'FunAudioLLM/SenseVoiceSmall','label':'SenseVoiceSmall (mandarin/kantonesiska)',
           'revision':'3847d57b6bdf2dd8875cb1508d2af43d80a16bf7'} for code in ('zh','yue')},
    'ta': {'id': 'qwen-tamil', 'kind': 'qwen', 'language': 'ta',
           'name': 'lemuralabs/tamil-asr-qwen3', 'label': 'Qwen3-ASR för tamil'},
}


# Nynorsk is read by the same NB-Whisper model as Bokmål (it was trained on both); Whisper names the two 'nn' and 'no'. Same id and model, so one reader is loaded.
READERS['nn'] = {**READERS['no'], 'language': 'nn'}


# The generalist: Whisper large-v3, used ONLY for the few clips whose language no evidence could settle (language_regions.generalist_fallback). Never in READERS:
GENERALIST = {'id': 'whisper-large-v3-generalist', 'kind': 'generalist', 'name': 'large-v3', 'language': None,
              'label': 'Whisper large-v3 (generalist, språket osäkert)'}


SPANISH_MEXICAN = {'id':'ctc-spanish-mx','kind':'ctc','language':'es',
    'name':'carlosdanielhernandezmena/wav2vec2-large-xlsr-53-spanish-ep5-944h',
    'label':'CIEMPIESS/UNAM (mexikansk spanska)'}


def reader_for(language, reader_id=None):
    choices = [READERS[language]] if language in READERS else []
    if language=='es':choices.append(SPANISH_MEXICAN)
    if reader_id is not None:
        return next((reader for reader in choices if reader['id']==reader_id),None)
    return READERS.get(language)


def validate_reader(region):
    reader = region['reader']
    if region.get('probe_only'):
        if reader.get('kind') == 'speech_probe' and reader.get('id') == 'qwen3-asr':
            return
    elif region.get('generalist'):
        if reader == GENERALIST:
            return
    else:
        expected = reader_for(region.get('language'), reader.get('id'))
        if expected is not None and reader == expected:
            return
    raise ValueError(f"Modellen {reader.get('id') or reader.get('name')} stämmer inte med språkplanen ({region.get('language')}).")


class IncompleteLanguageEvidence(ValueError):
    def __init__(self, rows, pending):
        self.partial_rows = rows
        self.pending_regions = pending
        super().__init__(f'Samlade {len(rows)} källrader men {len(pending)} ljudområden är olösta; ingen fullständig avskrift godkänns.')


def plan(language_map, *, collect_unresolved=False):
    from language_routing import METHOD_ID
    if language_map.get('status') != 'complete':
        raise ValueError('Språkkartan är inte komplett; specialistvalet avbryts.')
    result, previous = [], 0.
    regions = language_map.get('regions', [])
    for position, region in enumerate(regions):
        start, end = region.get('start'), region.get('end')
        if (not isinstance(start, (int, float)) or not isinstance(end, (int, float))
                or not math.isfinite(start) or not math.isfinite(end)
                or abs(start-previous) > .00001 or end <= start):
            raise ValueError('Språkavsnitten täcker inte ljudspåret sammanhängande.')
        language = region.get('language')
        if region.get('status') == 'no_detected_speech':
            from language_routing import checked_nonspeech
            if not checked_nonspeech(language_map, region):
                raise ValueError('Ljudområdet saknar oberoende kontroll av möjlig taltext.')
            result.append({**region, 'reader': None, 'skip_nonspeech': True})
            previous = end
            continue
        if (language is None and region.get('status') == 'uncertain'
                and language_map.get('method') != METHOD_ID
                and position == len(regions)-1 and result and end-start <= 20
                and result[-1].get('reader') and not result[-1].get('probe_only')):
            # Never accept words under an inferred language here. A short
            # unresolved tail may only be cleared by an empty unhinted
            # reading and the existing strict VAD finding no speech.
            result.append({**region, 'reader': {'id': 'qwen3-asr', 'kind': 'speech_probe',
                                                'name': 'Qwen/Qwen3-ASR-1.7B',
                                                'label': 'Qwen3-ASR · talkontroll'}, 'probe_only': True})
            previous = end
            continue
        if region.get('status') != 'candidate' or language not in READERS:
            if collect_unresolved:
                result.append({**region, 'reader': None, 'unresolved': True})
                previous = end
                continue
            raise ValueError(f"Specialistval saknas eller språkgränsen är osäker vid {start:.2f}s ({language or region.get('status')}).")
        result.append({**region, 'reader': dict(READERS[language])})
        previous = end
    if not result or abs(previous-language_map['duration_seconds']) > .00001:
        raise ValueError('Specialistplanen täcker inte hela ljudspåret.')
    return result


# presume?". Only these abbreviations (any capitalisation); a long pause after one still ends the row (the gap rule below).
TITLE_ABBREVIATIONS = frozenset({'mr.', 'mrs.', 'ms.', 'dr.', 'prof.', 'sgt.', 'capt.', 'lt.', 'col.', 'gen.', 'maj.', 'mme.', 'mlle.'})


ZERO_LENGTH_SHARE = .2            # words with a measured instant but no length: at most this share of the words a region owns (one word in five)


def timed_rows(reading, region):
    items = reading.get('items') or []
    if not items and not str(reading.get('text') or '').strip() and region.get('allow_empty_specialist'):
        return []  # A whole assigned audio interval can contain no specialist speech.
    if not items:
        raise ValueError('Primärläsaren gav inga tidsatta ord; språkområdet kräver ytterligare ljudkontroll.')
    words, previous, cursor, positions = [], 0., 0, {}
    preserve = (reading.get('preserve_word_boundaries') is True and region.get('language') in ('ja','zh','yue')
                and reading.get('alignment') == 'qwen3-forced-aligner')
    full_text = str(reading.get('text') or '')
    duration = region['end']-region['start']
    for item in items:
        start, end = item.get('start'), item.get('end')
        text = str(item.get('text') or '').strip()
        if (not text or isinstance(start, bool) or isinstance(end, bool)
                or not isinstance(start, (int, float)) or not isinstance(end, (int, float))
                or not math.isfinite(start) or not math.isfinite(end)
                or start < 0 or start < previous-.00001 or end < start or end > duration+.00001):
            raise ValueError('Specialisten gav ogiltiga eller överlappande ordtider.')
        if not preserve and words:
            # word before it, exactly where the full text has it; no time and no letter changes, and a token that does not match the text is refused as before.
            lead = re.match(r'^[.,;:!?…]+', text)
            at = cursor
            while at < len(full_text) and full_text[at].isspace():
                at += 1
            if lead and not full_text.startswith(text, at) and full_text.startswith(lead.group(), cursor):
                words[-1] = {**words[-1], 'text': words[-1]['text']+lead.group()}
                cursor += len(lead.group())
                text = text[len(lead.group()):]
                if not text:
                    previous = max(previous, end)
                    continue
        piece = {'text': text, 'start': start, 'end': end}
        if reading.get('native_language_items'):
            if item.get('language') not in ('zh','yue'):raise ValueError('Kinesiska specialistens ord saknar eget språkbesked.')
            piece['language']=item['language']
        elif reading.get('generalist_language_items'):
            if not isinstance(item.get('language'),str) or not item['language']:raise ValueError('Generalistens ord saknar eget språkbesked.')
            piece['language']=item['language']
        next_cursor = cursor
        while next_cursor < len(full_text) and full_text[next_cursor].isspace():
            next_cursor += 1
        if not full_text.startswith(text, next_cursor):
            raise ValueError('Specialistens ordfragment motsvarar inte dess hela avskrift.')
        # Some native tokenizers split contractions/hyphens into timed pieces,
        # including zero-duration pieces. Join ONLY where the original text
        # has no whitespace. An ordinary zero-duration word remains invalid.
        positions[id(piece)] = (next_cursor,next_cursor+len(text))
        if words and next_cursor == cursor and not preserve:
            previous_word = words[-1]
            pieces = previous_word.get('native_pieces') or [dict(previous_word)]
            words[-1] = {'text': previous_word['text']+text, 'start': previous_word['start'],
                         'end': end, 'native_pieces': [*pieces, piece]}
        else:
            words.append(piece)
        cursor = next_cursor+len(text)
        previous = end
    owner_start, owner_end = region.get('owner_start',region['start']), region.get('owner_end',region['end'])
    owned = lambda word: owner_start <= region['start']+(word['start']+word['end'])/2 < owner_end
    # Only words that enter the transcript need a measured duration. A word in the shared lead-in of a neighbouring region
    # (outside the owned interval) is discarded below and cannot make the owned words untimed; every owned word still needs one.
    # length. That is allowed for a few words only: at most one in five of the words a region owns, and
    # every row made of the words must still have a measured duration. Negative lengths and overlaps were refused above. More words without a length than that is a failed timing, not a few tiny words.
    owned_words = [word for word in words if owned(word)]
    unlengthened = [word for word in owned_words if word['end'] <= word['start']]
    if full_text[cursor:].strip() or len(unlengthened) > ZERO_LENGTH_SHARE * len(owned_words) + 1e-9:
        raise ValueError('Specialistens avskrift har otidsatta eller saknade ord.')
    tokens = lambda text: re.findall(r'[^\W_]+', str(text).casefold())
    if not preserve and tokens(' '.join(w['text'] for w in words)) != tokens(reading.get('text', '')):
        raise ValueError('Specialistens ordtider motsvarar inte hela dess avskrift.')
    words = [w for w in words if owned(w)]
    if not words:
        raise ValueError('Primärläsaren gav bara ord utanför eget ljudområde; ytterligare ljudkontroll krävs.')
    if region.get('speech_spans') and any(not any(
            max(span['start'], region['start']+w['start']) < min(span['end'], region['start']+w['end'])
            for span in region['speech_spans']) for w in words):
        raise ValueError('Primärläsaren gav text i ett negativt talkontrollerat ljudområde; ytterligare ljudkontroll krävs.')
    def render(group):
        if preserve:
            return full_text[positions[id(group[0])][0]:positions[id(group[-1])][1]].strip()
        return re.sub(r'\s+([,.;:!?…])', r'\1', ' '.join(w['text'] for w in group))
    groups, group = [], []
    for word in words:
        if group and (word.get('language')!=group[-1].get('language') or word['start']-group[-1]['end'] >= 1.2
                      or word['end']-group[0]['start'] > 7
                      or len(render(group+[word]) if preserve else ' '.join(w['text'] for w in group+[word])) > 84):
            groups.append(group);group=[]
        group.append(word)
        punctuation = ('.','?','!','…','。','？','！') if preserve else ('.','?','!','…')
        if word['text'].endswith(punctuation) and word['text'].casefold() not in TITLE_ABBREVIATIONS:
            groups.append(group);group=[]
    if group:groups.append(group)
    rows = []
    for group in groups:
        text = render(group)
        if region['language'] == 'es' and re.fullmatch(r'[¡¿\s]+', text):
            continue  # An opening mark on its own cannot be a subtitle cue.
        rows.append({'start': round(region['start']+group[0]['start'], 3),
                     'end': round(region['start']+group[-1]['end'], 3), 'source': text,
                     'source_reader': region['reader']['id'], 'source_language': group[0].get('language',region['language']),
                     **({'source_alignment':reading['alignment']} if reading.get('alignment') else {}),
                     **({'language_pack_missing': region['missing_pack']} if region.get('missing_pack') else {}),
                     **({'language_specialist_missing': region['missing_specialist']} if region.get('missing_specialist') else {}),
                     'asr_source_sha256': hashlib.sha256(text.encode()).hexdigest(),
                     'asr_words': [{**w, 'start': region['start']+w['start'],
                                     'end': region['start']+w['end']} for w in group]})
    if any(row['end'] <= row['start'] for row in rows):
        raise ValueError('Specialistens avskrift har otidsatta eller saknade ord.')       # a row of words without any measured length has no time
    return rows


def reading_windows(regions, maximum_seconds=90, context_seconds=2):
    result = []
    for region in regions:
        if region.get('unresolved') or region.get('skip_nonspeech'):
            result.append({**region, 'owner_start': region['start'], 'owner_end': region['end']})
            continue
        start = region['start']
        while start < region['end']:
            end = min(region['end'],start+maximum_seconds)
            result.append({**region, 'start':max(region.get('context_start',region['start']),start-context_seconds),
                           'end':min(region.get('context_end',region['end']),end+context_seconds), 'owner_start':start,'owner_end':end})
            start = end
    return result


def boundary_windows(region, total):
    start, end = region['start'], region['end']
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           for v in (start, end, total)) or not 0 <= start < end <= total or end-start > 94.00001:
        raise ValueError('Gränsprovet kräver ett giltigt avgränsat originalljudfönster.')
    base = {k: region[k] for k in ('language', 'reader', 'status', 'confirmed') if k in region}
    result = []
    for seconds in (2, 4):
        a, b = max(0., start-seconds), min(total, end+seconds)
        if (a, b) == (start, end) or any((r['start'], r['end']) == (a, b) for r in result):
            continue
        result.append({**base, 'start': a, 'end': b, 'context_seconds': seconds,
                       'owner_start': region.get('owner_start', start),
                       'owner_end': region.get('owner_end', end), 'diagnostic_only': True})
    return result


def boundary_evidence(reading, window):
    record = {**window, 'reading': reading, 'can_replace_source': False}
    try:
        # Diagnostic rows describe the entire expanded clip. Keeping old owner
        # bounds here would silently discard the very words being investigated.
        context = {k: v for k, v in window.items() if k not in ('owner_start', 'owner_end')}
        rows = timed_rows(reading, context)
    except ValueError as error:
        record.update(native_validation='rejected', reason=str(error))
    else:
        words = [word for row in rows for word in row['asr_words']]
        record.update(native_validation='valid', candidate_rows=rows,
                      outside_owner_words=[word for word in words
                          if word['start'] < window['owner_start'] or word['end'] > window['owner_end']])
    return record


def boundary_comparison(probes):
    words = [[w for row in p.get('candidate_rows', []) for w in row['asr_words']] for p in probes]
    tokens = lambda items: re.findall(r'[^\W_]+', ' '.join(w['text'] for w in items).casefold())
    agrees = (len(probes) == 2 and all(p['native_validation'] == 'valid' for p in probes)
              and bool(tokens(words[0])) and tokens(words[0]) == tokens(words[1]))
    delta = (max(abs(a[key]-b[key]) for a, b in zip(words[0], words[1]) for key in ('start', 'end'))
             if agrees and len(words[0]) == len(words[1]) else None)
    return {'status': 'diagnostic_only', 'can_replace_source': False, 'variants': len(probes),
            'wordings_agree': agrees, 'max_word_time_difference_seconds': delta}


def choose_full_audio_track(tracks, manual=None):
    from audio_tracks import usable_audio_tracks
    tracks = list(tracks)
    if not tracks:
        return None
    selected = next((track for track in tracks if track['index'] == manual), None) if manual is not None else None
    stale_manual = manual is not None and selected is None
    candidates = tracks if selected is not None else usable_audio_tracks(tracks)
    if selected is not None:
        method = 'manual'
    else:
        selected = min(candidates, key=lambda track:(not track.get('default'), -(track.get('channels') or 0), track['index']))
        method = 'only' if len(candidates) == 1 else 'default' if selected.get('default') else 'first'
    return {'index':selected['index'], 'language':None, 'metadata_language':selected.get('language'),
            'method':method, 'stale_manual':stale_manual, 'readings':{},
            'selection_scope':'metadata_without_language_probes',
            'considered':[{'index':track['index'],'tag':track.get('language') or 'und',
                           'heard':None,'title':track.get('title') or ''} for track in candidates]}
