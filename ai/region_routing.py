import hashlib
import re
from pathlib import Path
import wave
from language_regions import (METHOD, MIN_LANGUAGE_PROBABILITY, QWEN_LANGUAGES, units, decide, decide_third, expanded, regions,
                              uncovered_intervals, gap_units, admit_gap, whole_track_decision)
from language_unit_cache import LanguageUnitCache
import reader_reuse as model_reuse
from model_checks import guard

WHISPER_BATCH = 48
LID_MODEL = 'speechbrain/lang-id-voxlingua107-ecapa'
DIRECT_METHOD = 'whole-track-whisper-to-specialists-v1'


def pcm_clip(source, target, start, end):
    with wave.open(str(source)) as audio:
        if (audio.getnchannels(),audio.getsampwidth(),audio.getframerate())!=(1,2,16000):
            raise ValueError('Språkfördelningen kräver oförändrad PCM16/16000 Hz.')
        a,b=round(start*16000),round(end*16000)
        if not 0<=a<b<=audio.getnframes():raise ValueError('Ogiltig ljudgräns för specialist.')
        audio.setpos(a);data=audio.readframes(b-a)
        if len(data)!=(b-a)*2:raise ValueError('Ljudspåret är avbrutet.')
    with wave.open(str(target),'wb') as output:
        output.setparams((1,2,16000,0,'NONE','not compressed'));output.writeframes(data)
    return a/16000,b/16000


def clip_sha256(path):
    with open(path,'rb') as source:
        return hashlib.file_digest(source,'sha256').hexdigest()


def selected_pcm(worker, job, media, device, inventory, folder):
    from language_inventory import METHOD as INVENTORY
    if (inventory.get('method')!=INVENTORY or inventory.get('status')!='complete'
            or inventory.get('generator_exhausted') is not True or inventory.get('transcribe_calls')!=1):
        raise ValueError('Språkfördelningen får börja först efter hela V3-avläsningens EOF.')
    worker.require_standard_device(device)
    folder=Path(folder);audio=folder/'whole-selected-track.wav';total=inventory['duration_seconds']
    if not audio.exists():
        from selected_audio import decode_command
        worker.subprocess.run(decode_command(media,worker.audio_map(job),audio),check=True,timeout=600)
    with wave.open(str(audio)) as wav:
        if ((wav.getnchannels(),wav.getsampwidth(),wav.getframerate())!=(1,2,16000)
                or wav.getnframes()!=round(total*16000)):
            raise ValueError('Språkfördelningen fick inte hela originalspårets PCM.')
    with audio.open('rb') as source:digest=hashlib.file_digest(source,'sha256').hexdigest()
    if digest!=inventory.get('audio_sha256'):
        raise ValueError('Språkkartans ljudhash stämmer inte med det valda originalspåret.')
    from selected_audio import keep
    keep(job,audio,digest)
    return audio, total, digest


def specialist_regions(worker, device, decisions, total, *, allow_empty=False):
    import language_packs

    status = language_packs.load(str(getattr(worker, 'CONFIG', '/config')))
    return regions(decisions, total, pack_ready=lambda reader: language_packs.reader_ready(reader, status, device),
                   allow_empty=allow_empty)


def cache_conditions(worker, job, device):
    import json
    from language_unit_cache import DEFAULT_CONDITIONS, primary_revision, reader_revisions
    try:
        from language_readers import READERS
        readers = hashlib.sha256(json.dumps(READERS, sort_keys=True, default=str).encode()).hexdigest()
    except Exception:  # an unknown reader set never matches a saved one
        readers = None
    try:
        from language_evidence import RULE
    except Exception:
        RULE = None
    return {**DEFAULT_CONDITIONS, 'track': str(worker.audio_map(job)), 'whisper_revision': primary_revision(),
            'revisions': reader_revisions(device, bool(getattr(worker, 'WORD_EVIDENCE_ENABLED', False))),
            'readers': readers, 'decoding': 'unhinted-language-batch-v1', 'evidence_rule': RULE,
            'evidence_models': {'qwen_asr': 'Qwen/Qwen3-ASR-1.7B', 'witness': 'large-v2', 'third': LID_MODEL}}


def direct_route(worker, job, media, models, device, inventory, folder):
    audio, total, digest = selected_pcm(worker, job, media, device, inventory, folder)
    decisions = units(inventory, [], [])
    for item in decisions:
        item.update({'basis': DIRECT_METHOD, **whole_track_decision(item)})
    primary = specialist_regions(worker, device, decisions, total, allow_empty=True)
    for region in primary:
        region['language_basis'] = DIRECT_METHOD
    job['language_routing'] = {'status': 'complete', 'method': DIRECT_METHOD, 'execution_device': device,
                               'duration_seconds': total, 'whole_track_exhausted': True,
                               'audio_sha256': digest, 'source_words_approved': False, 'units': decisions,
                               'regions': primary, 'languages': sorted({r['language'] for r in primary})}
    if 'pause_map' in inventory:
        job['language_routing']['strict_speech'] = inventory['pause_map']['strict_speech']
        job['language_routing']['no_speech_detected'] = inventory['pause_map']['no_speech_detected']
    worker.save_asr_trace(job, {'device': device, 'language_map': inventory,
                               'language_routing': job['language_routing']})
    models.release_whisper()
    model_reuse.release_cloud(worker, models)
    return primary, audio


def route(worker, job, media, models, device, inventory, folder, *, primary=None):
    audio, total, digest = selected_pcm(worker, job, media, device, inventory, folder)
    folder = Path(folder)
    # A primary reader has already received its origin audio. Independent
    # model checks in the recovery pass may only see the audio outside it.
    covered = [{'start': r['owner_start'], 'end': r['owner_end'], 'status': 'unconfirmed_gap'}
               for r in primary or () if not r.get('alternative_only')]
    recoverable = uncovered_intervals(covered, total, minimum=.4) if primary is not None else [(0., total)]

    def outside_primary(spans):
        return [{**span, 'start': start, 'end': end} for span in spans for left, right in recoverable
                if (start := max(left, span['start'])) < (end := min(right, span['end']))]

    models.release_whisper();models.release_qwen();model_reuse.release_cloud(worker, models)
    cache=LanguageUnitCache(getattr(worker,'LANGUAGE_UNIT_CACHE_DIR',None),digest,device,conditions=cache_conditions(worker,job,device))
    state=job['language_routing']={'status':'running','method':METHOD,'execution_device':device,
          'duration_seconds':total,'whole_track_exhausted':True,'audio_sha256':digest,
          'source_words_approved':False,'units':[]}

    def save():
        worker.save_asr_trace(job,{'device':device,'language_map':inventory,'language_routing':state})

    def groups(indexes, size):
        return [indexes[start:start+size] for start in range(0,len(indexes),size)]

    def cut(items, label):
        paths=[]
        for i,item in enumerate(items):
            path=folder/f'language-{label}-{i}.wav'
            a,b=pcm_clip(audio,path,item['context_start'],item['context_end'])
            item.update(context_start=a,context_end=b)
            paths.append(path)
        return paths

    def check(items, label):
        paths=cut(items,label)
        # Answers already saved for this audio (an earlier run of the same file) are reused; only missing ones are asked.
        # A07: a saved verdict must name the very clip bytes cut now (source_sha256), else it is asked again.
        sums=[clip_sha256(path) for path in paths]
        if items:
            guard(worker, model_id='qwen3-asr')
            guard(worker, model_id='whisper-large-v3')
        qwen=[cache.get(item,'qwen',source_sha256=s) for item,s in zip(items,sums)]
        whisper=[cache.get(item,'whisper',source_sha256=s) for item,s in zip(items,sums)]
        missing=[i for i,answer in enumerate(qwen) if answer is None]
        try:
            import pair_client
            with pair_client.series(worker, job, device, 'languages'):
                for group in groups(missing,8):
                    worker.check_cancelled(job['id'])
                    done=len(missing)-len([i for i in missing if qwen[i] is None])
                    worker.update_job(job['id'],'transcribing',9,
                        f'Kontrollerar språk i ljudpartier · {min(done+len(group),len(missing))} av {len(missing)}',model='Qwen3-ASR 1.7B · språkstöd')
                    model_reuse.release_held(models,'qwen')  # SUBSYNQ_REUSE_MODELS: never beside Qwen
                    answers=models.qwen(worker.qwen_language_batch,[paths[i] for i in group],device)
                    if len(answers)!=len(group):raise RuntimeError('Språkgranskningen lämnade ofullständiga svar.')
                    for i,answer in zip(group,answers):
                        qwen[i]=answer;cache.put(items[i],'qwen',answer)
                    cache.save()
        finally:
            pair_client.release_after_series(models,lambda: model_reuse.release_cloud(worker, models))
        missing=[i for i,answer in enumerate(whisper) if answer is None]
        try:
            for group in groups(missing,WHISPER_BATCH):
                worker.check_cancelled(job['id'])
                model_reuse.release_held(models,'language_check')  # before another Whisper start
                answers=worker.whisper_language_batch(models,device,[paths[i] for i in group],job_id=job['id'])
                if len(answers)!=len(group):raise RuntimeError('Språkgranskningen lämnade ofullständiga svar.')
                for i,answer in zip(group,answers):
                    whisper[i]=answer;cache.put(items[i],'whisper',answer)
                cache.save()
        finally:
            model_reuse.finish_language_check(models, missing)
            model_reuse.release_cloud(worker, models)
        if len(qwen)!=len(items) or len(whisper)!=len(items) or None in qwen or None in whisper:
            raise RuntimeError('Språkgranskningen lämnade ofullständiga svar.')
        return [decide(item,q,w) for item,q,w in zip(items,qwen,whisper)]

    def third_answers(items, label):
        paths=cut(items,label)
        if items:
            guard(worker, model_id='voxlingua107-lid')
        answers=[cache.get(item,'third',source_sha256=clip_sha256(path)) for item,path in zip(items,paths)]
        missing=[k for k,answer in enumerate(answers) if answer is None]
        try:
            for group in groups(missing,8):
                worker.check_cancelled(job['id'])
                done=len(missing)-len([k for k in missing if answers[k] is None])
                worker.update_job(job['id'],'transcribing',9,
                    f'Tredje språkkontrollen i osäkra ljudpartier · {min(done+len(group),len(missing))} av {len(missing)}',
                    model='VoxLingua107 · språkkontroll')
                model_reuse.release_held(models,'lid')  # before the third language model
                got=models.qwen(worker.lid_language_batch,[paths[k] for k in group],device)
                if len(got)!=len(group):raise RuntimeError('Den tredje språkkontrollen lämnade ofullständiga svar.')
                for k,answer in zip(group,got):
                    answers[k]=answer;cache.put(items[k],'third',answer)
                cache.save()
        finally:
            models.release_qwen();model_reuse.release_cloud(worker, models)
        return answers

    def check_gap_candidates(candidates, label):
        checked = check(candidates, label) if candidates else []
        other = []
        for item in checked:
            language, probability = item['whisper']['language'], item['whisper']['probability']
            if language not in QWEN_LANGUAGES and probability >= MIN_LANGUAGE_PROBABILITY:
                other.append(item)
            elif .5 <= probability < MIN_LANGUAGE_PROBABILITY and item['qwen'].get('language') == language:
                other.append(item)
        if other:
            if label in ('switch-report', 'switch-routing'):
                from model_pause import require
                require('/config', model_id='voxlingua107-lid')
            for item, answer in zip(other, third_answers(other, f'{label}-third')):
                item['third'] = answer
        return [admit_gap(item) for item in checked]

    def third_check(indexes):
        items=[state['units'][i] for i in indexes]
        answers=third_answers(items,'third')
        confirmed=0
        for i,item,answer in zip(indexes,items,answers):
            state['units'][i]=decide_third(item,answer)
            confirmed+=state['units'][i]['status']=='candidate'
        state['third_check']={'model':LID_MODEL,'checked':len(indexes),'confirmed':confirmed,
                              'rule':'qwen, whisper and the third model must name the same language'}

    try:
        # The permissive pass still runs here. Reuse the strict pass from the same PCM.
        speech=worker.routing_speech_spans(job,media,total,folder,options=worker.VadOptions(
            threshold=.5,min_speech_duration_ms=250,min_silence_duration_ms=350,speech_pad_ms=200,max_speech_duration_s=12))
        strict=(inventory['pause_map']['strict_speech'] if 'pause_map' in inventory
                else worker.routing_speech_spans(job,media,total,folder))
        if device==worker.native_whisper.DEVICE_ID:worker.qwen_unload()
        state.update(speech=speech,strict_speech=strict)
        candidates=units({**inventory, 'language_observations': outside_primary(inventory.get('language_observations', []))},
                         outside_primary(speech), outside_primary(strict))
        if covered:
            # The existing unit builder bridges very short pauses. Split on
            # owned audio as well, including that builder's decode context.
            candidates = [{**item, 'context_start': max(left, item['context_start']),
                           'context_end': min(right, item['context_end']), 'start': start, 'end': end}
                          for item in candidates for left, right in recoverable
                          if (start := max(left, item['start'])) < (end := min(right, item['end']))]
        state['units']=check(candidates,'initial');save()
        pending=[i for i,r in enumerate(state['units']) if r['status']=='unresolved']
        if pending:
            retry=[expanded(state['units'][i],state['units'] + covered,total) for i in pending]
            if covered:
                for item in retry:
                    left, right = next((a,b) for a,b in recoverable if a <= item['start'] < item['end'] <= b)
                    item.update(context_start=max(left, item['context_start']), context_end=min(right, item['context_end']))
            checked=check(retry,'context')
            for i,new in zip(pending,checked):
                new['previous_evidence']=state['units'][i]
                state['units'][i]=new
            save()
        stillunresolved=[i for i,r in enumerate(state['units']) if r['status']=='unresolved']
        if stillunresolved:
            third_check(stillunresolved);save()
            remaining=[i for i,r in enumerate(state['units']) if r['status']=='unresolved']
            if remaining:
                # Language GUESSES scatter on short or noisy clips: the specialist and two witnesses hearing the same words settle a clip, and a clip the
                # strict detector heard no speech in, where no reader hears the same words, is no speech (never a language).
                from reader_language_evidence import resolve
                resolve(worker,job,media,models,device,audio,state,remaining,cache,folder,pcm_clip,save);save()
            ran=state.get('word_evidence') and 'skipped' not in state['word_evidence']
            left=[i for i,r in enumerate(state['units']) if r['status']=='unresolved']
            if left and ran:
                from language_regions import generalist_fallback
                reviewed = state['units']
                fallback_enabled = getattr(worker, 'GENERALIST_FALLBACK_ENABLED', False)
                if fallback_enabled and (device in ('cpu', 'nvidia-cuda') or device.startswith('cloud-')):
                    _, budget = generalist_fallback(reviewed, total)
                    if budget.get('refused') == 'too_much_audio':
                        from music_check import check as check_music
                        if device.startswith('cloud-') and models.remote is None:
                            raise RuntimeError('Molnets musikkontroll saknar molnanslutning.')
                        checked_music, music = check_music(worker, job, audio, reviewed, device=device,
                                                           remote=models.remote if device.startswith('cloud-') else None)
                        state['music_evidence'] = music
                        if music['recognized']:
                            reviewed = checked_music
                if getattr(worker, 'STANDARD_PIPELINE', False) is True:
                    from specialist_retry import review as retry_specialist
                    reviewed = retry_specialist(worker, job, media, models, device, audio, reviewed, folder)
                if fallback_enabled:
                    reviewed, state['generalist'] = generalist_fallback(reviewed, total)
                state['units'][:] = reviewed
                save()
        gaps = uncovered_intervals(state['units'] + covered, total)
        if gaps:
            # Use bounded whole-track VAD requests, then filter the signals to gaps.
            # A separate cloud request for every tiny pause would add hundreds of calls.
            hits = worker.routing_speech_spans(job, media, total, folder, options=worker.VadOptions(
                threshold=.32, min_speech_duration_ms=250, min_silence_duration_ms=350, speech_pad_ms=150,
                max_speech_duration_s=8))
            candidates = gap_units(gaps, hits)
            reviewed = check_gap_candidates(candidates, 'gap')
            state['gap_check'] = {'scanned_intervals': len(gaps), 'candidates': len(reviewed),
                                  'confirmed': sum(item['status']=='candidate' for item in reviewed),
                                  'units': reviewed}
            state['units'].extend(reviewed)
            state['units'].sort(key=lambda item: item['start'])
        cache.save()
        if primary is None and getattr(worker, 'STANDARD_PIPELINE', False) is True:
            from time import monotonic
            from language_switch_report import collect, route_confirmed_pauses
            from language_switch_words import route_continuous, word_reader
            started = monotonic()
            try:
                report = collect(worker, job, audio, state['units'], total, check_gap_candidates)
                state['switch_report'] = report
                state['units'] = route_confirmed_pauses(state['units'], report, strict, check_gap_candidates)
                read_words = word_reader(worker, job, media, models, device, audio, folder)
                try:
                    state['units'] = route_continuous(state['units'], report, strict, read_words, check_gap_candidates)
                except worker.JobCancelled:
                    raise
                except Exception as error:
                    print(f'Ordtidskontrollen av språkbyten kunde inte slutföras: {type(error).__name__}', flush=True)
                    report['continuous_unavailable'] = True
                report['elapsed_seconds'] = round(monotonic()-started, 2)
            except worker.JobCancelled:
                raise
            except Exception as error:
                print(f'Språkbytesrapporten kunde inte slutföras: {type(error).__name__}', flush=True)
                state['switch_report'] = {'status': 'unavailable', 'checks': [],
                                          'elapsed_seconds': round(monotonic()-started, 2)}
        if covered and state.get('word_evidence') and getattr(worker, 'STANDARD_PIPELINE', False) is True:
            from language_evidence import withhold_dialogue_gaps
            readings = (job.get('language_reader_plan') or {}).get('readings', ())
            state['units'][:] = withhold_dialogue_gaps(state['units'], total, state['word_evidence'], readings)
        result=specialist_regions(worker, device, sorted(state['units'] + covered, key=lambda item:item['start']),
                                  total, allow_empty=primary is not None)
        state.update(status='complete',regions=result,
                     languages=sorted({r['language'] for r in result}))
        save()
        return result,audio
    except BaseException as error:
        state.update(status='incomplete',error_type=type(error).__name__)
        save();raise


SEAM_MATCH = .25          # E3/A08: the most two readings' midpoints of ONE spoken word may differ (s)
_SEAM_EPS = 1e-6


def _seam_key(text):
    import unicodedata
    text = str(text).casefold()
    text = re.sub(r'(?<=\d)[.,](?=(?:\d{1,2}|\d{4,})(?!\d))', '.', text)
    out = []
    for i, c in enumerate(text):
        before, after = text[i-1:i], text[i+1:i+2]
        if unicodedata.category(c)[0] in 'LMN' or unicodedata.category(c) == 'Sc' or c in '%‰°':
            out.append(c)
        elif c in '-−–+' and not before.isalnum() and re.match(r'[-−–+]\W?\d', text[i:i+3]):
            out.append('+' if c == '+' else '-')
        elif before.isdigit() and after.isdigit():
            out.append('-' if c in '−–' else c)
    return ''.join(out)


def _quantity(word):
    from sentence_facts import amounts
    if re.search(r'\d[.,]\d{3}(?!\d)', str(word['text'])):
        return None                                    # thousands or decimals: never guessed
    return amounts(str(word['text']), word.get('language')) or None


def _compatible(a, b):
    return ((not a.get('language') or not b.get('language') or a['language'] == b['language'])
            and (a.get('speaker') is None or b.get('speaker') is None or a['speaker'] == b['speaker']))


def _value_rivals(left, right):
    pairs, used = [], set()
    for a in left:
        for b in right:
            overlap = min(a['end'], b['end']) - max(a['start'], b['start'])
            if (id(b) not in used and _compatible(a, b) and abs(_mid(a) - _mid(b)) <= SEAM_MATCH
                    and overlap >= .5 * min(a['end'] - a['start'], b['end'] - b['start']) and overlap > 0
                    and all(any(c.isdigit() for c in str(w['text'])) or _quantity(w) for w in (a, b))):
                pairs.append((a, b))
                used.add(id(b))
                break
    return pairs


def _seam_words(record):
    reading = record.get('timed_reading') or record.get('reading') or {}
    base, words = record['start'], []
    for item in reading.get('items') or []:
        start, end, text = item.get('start'), item.get('end'), str(item.get('text') or '').strip()
        if (not text or isinstance(start, bool) or isinstance(end, bool)
                or not isinstance(start, (int, float)) or not isinstance(end, (int, float))):
            continue
        words.append({'text': text, 'start': base + start, 'end': base + end,
                      'language': item.get('language') or record.get('language'),
                      **({'speaker': item['speaker']} if item.get('speaker') is not None else {})})
    return words


def _render(words):
    return re.sub(r'\s+([,.;:!?…])', r'\1', ' '.join(word['text'] for word in words))


def _refresh(row):
    words = row['asr_words']
    row['source'] = _render(words)
    row['start'], row['end'] = round(words[0]['start'], 3), round(words[-1]['end'], 3)
    row['asr_source_sha256'] = hashlib.sha256(row['source'].encode()).hexdigest()


def _same_word(a, b):
    if not _compatible(a, b) or not _seam_key(a['text']):
        return False
    return _seam_key(a['text']) == _seam_key(b['text']) or (_quantity(a) is not None and _quantity(a) == _quantity(b))


def _mid(word):
    return (word['start'] + word['end']) / 2


def _pair(left, right):
    pairs, first = [], 0
    for word in left:
        options = [j for j in range(first, len(right)) if _same_word(word, right[j])
                   and abs(_mid(word) - _mid(right[j])) <= SEAM_MATCH]
        if options:
            j = min(options, key=lambda j: abs(_mid(word) - _mid(right[j])))
            pairs.append((word, right[j]))
            first = j + 1
    return pairs


def _find(rows, word):
    for row in rows:
        for index, item in enumerate(row.get('asr_words') or []):
            if (_seam_key(item.get('text')) == _seam_key(word['text']) and abs(item['start'] - word['start']) < 1e-3
                    and abs(item['end'] - word['end']) < 1e-3):
                return row, index
    return None, None


def _insert(record, rows, word, after_boundary):
    own = record.get('rows') or []
    piece = {'text': word['text'], 'start': word['start'], 'end': word['end'],
             **({'language': word['language']} if any('language' in w for row in own for w in row.get('asr_words') or []) else {})}
    target, front = None, False
    if after_boundary:
        later = [row for row in own if row['start'] >= word['end'] - .0005]
        if later:
            row = min(later, key=lambda row: row['start'])
            if row['start'] - word['end'] < 1.2 and not re.search(r'[.!?…]$', word['text']):
                target, front = row, True
    else:
        earlier = [row for row in own if row['end'] <= word['start'] + .0005]
        if earlier:
            row = max(earlier, key=lambda row: row['end'])
            if word['start'] - row['end'] < 1.2 and not re.search(r'[.!?…]["\'”’»)\]]*$', row['source']):
                target = row
    span = (word['start'], word['end'])
    if any(other is not target and other['start'] < span[1] - .0005 and span[0] + .0005 < other['end'] for other in rows):
        return 'ordet överlappar en annan replik'
    if target is None:
        if word['end'] <= word['start']:
            return 'ordet saknar mätbar längd för en egen replik'
        template = own[0] if own else {}
        row = {key: value for key, value in template.items() if key not in ('asr_words', 'source', 'start', 'end', 'asr_source_sha256', 'id')}
        row.setdefault('source_reader', record['reader']['id'])
        row['source_language'] = word.get('language') or record.get('language')
        row['asr_words'] = [piece]
        _refresh(row)
        own.append(row)
        rows.append(row)
        record['rows'] = own
        return None
    target['asr_words'] = [piece, *target['asr_words']] if front else [*target['asr_words'], piece]
    _refresh(target)
    return None


def _remove(record, rows, word):
    row, index = _find(record.get('rows') or [], word)
    if row is None:
        return 'förekomsten fanns inte i läsningens rader'
    del row['asr_words'][index]
    if row['asr_words']:
        _refresh(row)
    else:
        record['rows'].remove(row)
        if row in rows:
            rows.remove(row)
    return None


def _value_conflict(outcomes, seam, owner, word, rival, action='kept', reason=None):
    row, _ = _find(owner.get('rows') or [], word)
    if row is not None:
        row['source_unclear'] = True
    outcomes.append({**seam, 'text': word['text'], 'status': 'seam_conflict', 'kind': 'value', 'action': action,
                     'owner': owner['reader']['id'], 'start': word['start'], 'end': word['end'], 'rival': [rival['text']],
                     'rival_span': [rival['start'], rival['end']], 'reread': True, **({'reason': reason} if reason else {})})


def join_seams(records, rows):
    outcomes = []
    timed = [record for record in records if record.get('status') == 'timed' and not record.get('alternative_only')
             and 'owner_start' in record and 'owner_end' in record]
    for left in timed:
        for right in timed:
            if left is right or abs(left['owner_end'] - right['owner_start']) > _SEAM_EPS:
                continue
            boundary = left['owner_end']
            a, b = max(left['start'], right['start']), min(left['end'], right['end'])
            if b <= a:
                continue
            lw = [w for w in _seam_words(left) if a <= _mid(w) < b]
            rw = [w for w in _seam_words(right) if a <= _mid(w) < b]
            pairs = _pair(lw, rw)
            taken = {id(w) for pair in pairs for w in pair}
            rivals = _value_rivals([w for w in lw if id(w) not in taken], [w for w in rw if id(w) not in taken])
            values = {id(l) for l, _ in rivals}
            pairs += rivals
            matched_left = {id(l) for l, _ in pairs}
            matched_right = {id(r) for _, r in pairs}
            seam = {'boundary': boundary, 'left_reader': left['reader']['id'], 'right_reader': right['reader']['id']}
            for l, r in pairs:
                kept_left, kept_right = _mid(l) < boundary, _mid(r) >= boundary
                if kept_left != kept_right:                    # exactly one side kept it: already once
                    if id(l) in values:
                        _value_conflict(outcomes, seam, *((left, l, r) if kept_left else (right, r, l)))
                    continue
                joint = (_mid(l) + _mid(r)) / 2
                owner_right = joint >= boundary
                owner, word = (right, r) if owner_right else (left, l)
                other, duplicate = (left, l) if owner_right else (right, r)
                if kept_left:                                  # both kept it: remove the other occurrence
                    reason = _remove(other, rows, duplicate)
                    status = 'duplicate_removed'
                else:                                          # both dropped it: the owner keeps its own reading
                    reason = _insert(owner, rows, word, owner_right)
                    status = 'lost_word_kept'
                if id(l) in values:
                    _value_conflict(outcomes, seam, owner, word, r if word is l else l, status, reason)
                    continue
                outcomes.append({**seam, 'text': word['text'], 'status': 'seam_conflict' if reason else status,
                                 'owner': owner['reader']['id'], 'start': word['start'], 'end': word['end'],
                                 'left': [l['start'], l['end']], 'right': [r['start'], r['end']],
                                 **({'reason': reason} if reason else {})})
            dropped_left = [w for w in lw if id(w) not in matched_left and _mid(w) >= boundary]
            dropped_right = [w for w in rw if id(w) not in matched_right and _mid(w) < boundary]
            for word in dropped_left + dropped_right:
                rival = [w for w in (dropped_right if word in dropped_left else dropped_left)
                         if w['start'] < word['end'] and word['start'] < w['end']]
                outcomes.append({**seam, 'text': word['text'], 'start': word['start'], 'end': word['end'],
                                 'reader': (left if word in dropped_left else right)['reader']['id'],
                                 'status': 'seam_conflict' if rival else 'seam_unmatched',
                                 **({'rival': [w['text'] for w in rival]} if rival else {}),
                                 'reread': True})
    return outcomes


def _measured_pair(record, a, b, boundary):
    """Both adjacent tokens must occur exactly once at these times, in this order."""
    from boundary_words import _pair_matches
    from speech_intervals import speaker
    reading = record.get('timed_reading') or {}
    items = reading.get('items') or []
    words = _seam_words(record)
    if len(words) != len(items):
        return None
    indices = []
    for expected in (a, b):
        matches = [i for i, word in enumerate(words) if _pair_matches(word, expected)]
        if len(matches) != 1 or words[matches[0]]['text'] != expected['text']:
            return None
        indices.append(matches[0])
    i, j = indices
    if j != i + 1 or words[i]['end'] > words[j]['start'] + _SEAM_EPS or not _mid(words[i]) < boundary <= _mid(words[j]):
        return None
    if any(words[k]['language'] != record['language'] or items[k].get('time_conflict')
           or speaker(items[k]) not in (None, speaker(record)) for k in indices):
        return None
    return words[i], words[j]


def reconcile_seam_times(records, rows, plan):
    """Resolve a split timing decision using one complete measured pair. Never trim a word.

    Each reader can have a valid A followed by B, yet the selected A from the left
    window overlaps B from the right. Only reuse a measurement wholly inside the
    selected word. This cannot extend a row into a neighbour or add text evidence.
    """
    from boundary_words import DUPLICATE_SECONDS, is_control_clip
    from speech_intervals import speaker

    ordered = sorted(rows, key=lambda row: (row['start'], row['end']))
    overlaps = [(x, y) for x, y in zip(ordered, ordered[1:]) if y['start'] < x['end'] - .001]
    if not overlaps:
        return
    owners = {id(row): r for r in records if r.get('status') == 'timed' and not is_control_clip(r)
              and not r.get('timing_error') for row in r.get('rows', ())}
    for x, y in overlaps:
        overlap = x['end'] - y['start']
        event = dict(left_end=x['end'], right_start=y['start'], overlap_ms=round(overlap*1000), status='unresolved')
        plan.setdefault('seam_timing', []).append(event)
        left, right = owners.get(id(x)), owners.get(id(y))
        if not left or not right or left is right or overlap > DUPLICATE_SECONDS + _SEAM_EPS:
            continue
        boundary = left.get('owner_end')
        if boundary is None or boundary != right.get('owner_start'):
            continue
        event.update(boundary=boundary, left_readings=x.get('reading_parents', []),
                     right_readings=y.get('reading_parents', []))
        if any(s.get('boundary') == boundary for s in plan.get('seam_joins', ())):
            continue
        first, second = left.get('timed_reading') or {}, right.get('timed_reading') or {}
        if (first.get('alignment') == 'native-prefix-aligned-suffix'
                or any(first.get(k) != second.get(k) for k in ('alignment', 'time_source'))
                or any(row.get('source_alignment') != first.get('alignment') for row in (x, y))):
            continue
        reader, language = left['reader'], left['language']
        # Some readers have no separate revision field. Require the complete
        # model descriptors from this one selected track to be identical.
        if (not reader.get('id') or not reader.get('name') or not language or reader != right['reader']
                or right['language'] != language or any(speaker(r) != speaker(left) for r in (right, x, y))
                or any(not r.get('asr_words') or r.get('source_language') != language
                       or r.get('source_reader') != reader['id'] or r.get('source_unclear') for r in (x, y))):
            continue
        a, b = x['asr_words'][-1], y['asr_words'][0]
        if (_seam_key(a['text']) == _seam_key(b['text']) or round(a['end'], 3) != x['end']
                or round(b['start'], 3) != y['start']):
            continue
        pair_l = _measured_pair(left, a, b, boundary)
        pair_r = _measured_pair(right, a, b, boundary)
        if not pair_l or not pair_r:
            continue

        def span(word):
            return word['start'], word['end']

        if span(pair_l[0]) != span(a) or span(pair_r[1]) != span(b):
            continue
        event.update(reader=reader['id'], left=list(map(span, pair_l)), right=list(map(span, pair_r)))
        # Retain row identity, offsets, hashes and the original timed readings.
        for row, index, candidate, side in ((y, 0, pair_l[1], 'left'), (x, -1, pair_r[0], 'right')):
            words = row['asr_words']
            start, end = span(candidate)
            if (start < words[index]['start'] - _SEAM_EPS or end > words[index]['end'] + _SEAM_EPS
                    or round(start, 3) >= round(end, 3)):
                continue
            words[index] = {**words[index], 'start': start, 'end': end}
            if index == 0 or len(words) == 1:
                row['start'] = round(start, 3)
            if index == -1 or len(words) == 1:
                row['end'] = round(end, 3)
            event.update(status='measured_pair', selected=side)
            break
