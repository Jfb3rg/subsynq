import hashlib
from pathlib import Path
import wave
from language_regions import (METHOD, MIN_LANGUAGE_PROBABILITY, QWEN_LANGUAGES, units, decide, decide_third, expanded, regions,
                              uncovered_intervals, gap_units, admit_gap)
from language_unit_cache import LanguageUnitCache
import reader_reuse as nb_reuse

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


def selected_pcm(worker, job, media, device, inventory, folder):
    from language_inventory import METHOD as INVENTORY
    if (inventory.get('method')!=INVENTORY or inventory.get('status')!='complete'
            or inventory.get('generator_exhausted') is not True or inventory.get('transcribe_calls')!=1):
        raise ValueError('Språkfördelningen får börja först efter hela V3-avläsningens EOF.')
    worker.require_standard_device(device)
    folder=Path(folder);audio=folder/'whole-selected-track.wav';total=inventory['duration_seconds']
    if not audio.exists():
        worker.subprocess.run(['ffmpeg','-v','error','-i',str(media),'-map',worker.audio_map(job),
                               '-ac','1','-ar','16000','-c:a','pcm_s16le','-y',str(audio)],check=True,timeout=600)
    with wave.open(str(audio)) as wav:
        if ((wav.getnchannels(),wav.getsampwidth(),wav.getframerate())!=(1,2,16000)
                or wav.getnframes()!=round(total*16000)):
            raise ValueError('Språkfördelningen fick inte hela originalspårets PCM.')
    with audio.open('rb') as source:digest=hashlib.file_digest(source,'sha256').hexdigest()
    if digest!=inventory.get('audio_sha256'):
        raise ValueError('Språkkartans ljudhash stämmer inte med det valda originalspåret.')
    return audio, total, digest


def specialist_regions(worker, device, decisions, total, *, allow_empty=False):
    import language_packs

    status = language_packs.load(str(getattr(worker, 'CONFIG', '/config')))
    return regions(decisions, total, pack_ready=lambda reader: language_packs.reader_ready(reader, status, device),
                   allow_empty=allow_empty)


def direct_route(worker, job, media, models, device, inventory, folder):
    from specialist_translation import language_code

    audio, total, digest = selected_pcm(worker, job, media, device, inventory, folder)
    decisions = units(inventory, [], [])
    for item in decisions:
        languages = {obs['language'] for obs in item['native_observations']
                     if obs['language'] and (obs['language_probability'] or 0.) >= MIN_LANGUAGE_PROBABILITY}
        language = next(iter(languages)) if len(languages) == 1 else None
        if language and language_code(language):
            item.update(status='candidate', language=language, basis=DIRECT_METHOD)
        else:
            item.update(status='unconfirmed_gap', language=None, basis='whole_track_language_unconfirmed')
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
    worker.release_cloud_gpu_memory()
    return primary, audio


def route(worker, job, media, models, device, inventory, folder, *, primary=None):
    audio, total, digest = selected_pcm(worker, job, media, device, inventory, folder)
    folder = Path(folder)
    # A primary reader has already received its origin audio. Independent
    # model checks in the recovery pass may only see the audio outside it.
    covered = [{'start': r['owner_start'], 'end': r['owner_end'], 'status': 'unconfirmed_gap'}
               for r in primary or () if not r.get('alternative_only')]
    recoverable = uncovered_intervals(covered, total) if primary is not None else [(0., total)]

    def outside_primary(spans):
        return [{**span, 'start': start, 'end': end} for span in spans for left, right in recoverable
                if (start := max(left, span['start'])) < (end := min(right, span['end']))]

    models.release_whisper();models.release_qwen();worker.release_cloud_gpu_memory()
    cache=LanguageUnitCache(getattr(worker,'LANGUAGE_UNIT_CACHE_DIR',None),digest,device)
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
        qwen=[cache.get(item,'qwen') for item in items]
        whisper=[cache.get(item,'whisper') for item in items]
        missing=[i for i,answer in enumerate(qwen) if answer is None]
        try:
            for group in groups(missing,8):
                worker.check_cancelled(job['id'])
                done=len(missing)-len([i for i in missing if qwen[i] is None])
                worker.update_job(job['id'],'transcribing',9,
                    f'Kontrollerar språk i ljudpartier · {min(done+len(group),len(missing))} av {len(missing)}',model='Qwen3-ASR 1.7B · språkstöd')
                nb_reuse.release_held(models,'qwen')
                answers=models.qwen(worker.qwen_language_batch,[paths[i] for i in group],device)
                if len(answers)!=len(group):raise RuntimeError('Språkgranskningen lämnade ofullständiga svar.')
                for i,answer in zip(group,answers):
                    qwen[i]=answer;cache.put(items[i],'qwen',answer)
                cache.save()
        finally:
            models.release_qwen();worker.release_cloud_gpu_memory()
        missing=[i for i,answer in enumerate(whisper) if answer is None]
        try:
            for group in groups(missing,WHISPER_BATCH):
                worker.check_cancelled(job['id'])
                nb_reuse.release_held(models,'language_check')  # before another Whisper start
                answers=worker.whisper_language_batch(models,device,[paths[i] for i in group],job_id=job['id'])
                if len(answers)!=len(group):raise RuntimeError('Språkgranskningen lämnade ofullständiga svar.')
                for i,answer in zip(group,answers):
                    whisper[i]=answer;cache.put(items[i],'whisper',answer)
                cache.save()
        finally:
            nb_reuse.finish_language_check(models, missing)
            worker.release_cloud_gpu_memory()
        if len(qwen)!=len(items) or len(whisper)!=len(items) or None in qwen or None in whisper:
            raise RuntimeError('Språkgranskningen lämnade ofullständiga svar.')
        return [decide(item,q,w) for item,q,w in zip(items,qwen,whisper)]

    def third_answers(items, label):
        paths=cut(items,label)
        answers=[cache.get(item,'third') for item in items]
        missing=[k for k,answer in enumerate(answers) if answer is None]
        try:
            for group in groups(missing,8):
                worker.check_cancelled(job['id'])
                done=len(missing)-len([k for k in missing if answers[k] is None])
                worker.update_job(job['id'],'transcribing',9,
                    f'Tredje språkkontrollen i osäkra ljudpartier · {min(done+len(group),len(missing))} av {len(missing)}',
                    model='VoxLingua107 · språkkontroll')
                nb_reuse.release_held(models,'lid')  # before the third language model
                got=models.qwen(worker.lid_language_batch,[paths[k] for k in group],device)
                if len(got)!=len(group):raise RuntimeError('Den tredje språkkontrollen lämnade ofullständiga svar.')
                for k,answer in zip(group,got):
                    answers[k]=answer;cache.put(items[k],'third',answer)
                cache.save()
        finally:
            models.release_qwen();worker.release_cloud_gpu_memory()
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
            if not ran:
                from language_regions import WEAK_NO_SPEECH_BASIS
                for i,r in enumerate(state['units']):
                    if r['status']=='unresolved' and r.get('basis')==WEAK_NO_SPEECH_BASIS:
                        state['units'][i]={**r,'status':'no_identified_speech'}
            left=[i for i,r in enumerate(state['units']) if r['status']=='unresolved']
            if left and ran:
                from language_regions import generalist_fallback
                reviewed = state['units']
                fallback_enabled = getattr(worker, 'GENERALIST_FALLBACK_ENABLED', False)
                if fallback_enabled and (device == 'cpu' or device.startswith('cloud-')):
                    _, budget = generalist_fallback(reviewed, total)
                    if budget.get('refused') == 'too_much_audio':
                        from music_check import check as check_music
                        if device.startswith('cloud-') and models.remote is None:
                            raise RuntimeError('Molnets musikkontroll saknar molnanslutning.')
                        checked_music, music = check_music(worker, job, audio, reviewed,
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
        result=specialist_regions(worker, device, sorted(state['units'] + covered, key=lambda item:item['start']),
                                  total, allow_empty=primary is not None)
        state.update(status='complete',regions=result,
                     languages=sorted({r['language'] for r in result}))
        save()
        return result,audio
    except BaseException as error:
        state.update(status='incomplete',error_type=type(error).__name__)
        save();raise
