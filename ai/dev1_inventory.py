from pathlib import Path
from time import monotonic
import hashlib
import cpu_performance as performance
import dev1_reuse as nb_reuse
from dev1_readers import reader_for, timed_rows
from dev1_region_routing import DIRECT_METHOD, direct_route as route, route as recover_routing
from forced_alignment import LANGUAGES
from language_map import MIN_LANGUAGE_PROBABILITY
from language_regions import QWEN_LANGUAGES, admit_gap, fitting_rows
from model_pause import ModelPaused


def recheck_timing_language(worker, job, media, models, device, audio, region, clip, record, rows, progress):
    start, end = region['start'], region['end']
    if (region.get('alternative_only') or region.get('generalist')
            or start != region['owner_start'] or end != region['owner_end'] or not 0 < end-start <= 6):
        return None
    routing = job.get('language_routing') or {}
    if not all(any(min(end, span['end'])-max(start, span['start']) >= .25
                   for span in routing.get(key, ())) for key in ('speech', 'strict_speech')):
        return None
    recheck = record['language_recheck'] = {'status':'unconfirmed'}
    try:
        worker.check_cancelled(job['id'])
        worker.update_job(job['id'], 'transcribing', progress, 'Kontrollerar språket på exakt ljudklipp',
                          model='Whisper large-v3 · språkkontroll')
        try:
            whisper, = worker.whisper_language_batch(models, device, [clip], job_id=job['id'])
        finally:
            worker.release_cloud_gpu_memory()
        recheck['whisper'] = whisper
        language = whisper.get('language')
        reader = reader_for(language)
        if (reader is None or reader['id'] == region['reader']['id'] or language not in QWEN_LANGUAGES
                or whisper.get('probability', 0.) < MIN_LANGUAGE_PROBABILITY):
            return None
        try:
            qwen, = models.qwen(worker.qwen_language_batch, [clip], device)
        finally:
            models.release_qwen()
            worker.release_cloud_gpu_memory()
        recheck['qwen'] = qwen
        if admit_gap({'whisper':whisper,'qwen':qwen})['status'] != 'candidate':
            return None
        new_region = {**region, 'language':language, 'reader':dict(reader),
                      'align_language':language in LANGUAGES or language == 'ta',
                      'language_basis':'exact_clip_recheck'}
        recheck['region'] = new_region
        worker.check_cancelled(job['id'])
        worker.update_job(job['id'], 'transcribing', progress, reader['label']+' läser om originalklippet', model=reader['label'])
        retry_clip = clip.with_name(clip.stem+'-language-recheck.wav')
        try:
            reading = worker.read_language_region(job,media,models,device,new_region,retry_clip,pcm_source=audio)
        finally:
            models.release_whisper()
            models.release_qwen()
            worker.release_cloud_gpu_memory()
        if hashlib.sha256(retry_clip.read_bytes()).hexdigest() != record['audio_sha256']:
            raise ValueError('Språkomläsningen fick ett annat ljudklipp.')
        recheck['reading'] = reading
        decoded = timed_rows(reading,new_region)
        worker.validate_episode_segments(decoded)
        if any(row['source_language'] != language or row['start'] < start or row['end'] > end
               or any(word['end'] <= word['start'] for word in row['asr_words']) for row in decoded):
            raise ValueError('Språkomläsningen saknar giltiga ordtider inom klippet.')
        _, dropped = fitting_rows(decoded, rows, tolerance=0.)
        if dropped:
            raise ValueError('Språkomläsningen överlappar befintlig avskrift.')
        recheck.update(status='recovered', rows=decoded)
        return new_region, decoded
    except (ValueError, worker.SourceQualityError, ModelPaused) as error:
        recheck.update(status='rejected', error=str(error))
        return None


def read_inventory(worker, job, media, models, device, inventory, folder):
    started = monotonic()
    regions, audio = route(worker,job,media,models,device,inventory,folder)
    total=inventory['duration_seconds']
    plan=job['language_reader_plan']={'status':'running','execution_device':device,
          'regions':regions,'windows':list(regions),'readings':[],
          'language_source':(job.get('language_routing') or {}).get('method', DIRECT_METHOD),
          'audio_sha256':inventory['audio_sha256'],
          'stage_seconds':{'language_routing':round(monotonic()-started, 2)}}
    cloud = device.startswith('cloud-')
    primary_errors = []
    rows, alternatives = [], []
    stages = plan['stage_seconds']
    stages.update(specialist_reading=0., timing_validation=0.)
    primary_readings = {}
    import dev1_weak
    def empty(region, reason):
        if (getattr(worker,'DEV1_EXPERIMENT',False) is True and dev1_weak.GAP_GUARD
                and dev1_weak._primary(region)):
            dev1_weak.record_empty(plan, region.get('owner_start',region['start']),
                                   region.get('owner_end',region['end']),region.get('language'),
                                   region['reader'].get('id'),reason)

    def save():
        worker.save_asr_trace(job,{'device':device,'language_map':inventory,
                                'language_routing':job.get('language_routing'),'language_reader_plan':plan})

    def reject(region, record, status, error):
        record.update(status=status, error=str(error))
        if not region.get('alternative_only'):
            reader = region['reader'].get('label') or region['reader']['id']
            start = region.get('owner_start', region['start'])
            end = region.get('owner_end', region['end'])
            primary_errors.append(f"{reader}, {region['language']}, {start:.2f}–{end:.2f} s: {error}")

    def collect(region, record, clip):
        started = monotonic()
        try:
            worker.update_job(job['id'],'transcribing',10+int(35*(len(primary_readings)-1)/len(regions)),
                              region['reader']['label']+' läser sitt språkljud på nytt',model=region['reader']['label'])
            record['reading']=worker.read_language_region(job,media,models,device,region,clip,pcm_source=audio)
            record['audio_sha256']=hashlib.sha256(clip.read_bytes()).hexdigest()
            record['status']='collected'
        except (ValueError,worker.SourceQualityError) as error:
            empty(region, 'source_rejected')
            reject(region, record, 'source_rejected', error)
        except Exception as error:
            empty(region, 'interrupted' if isinstance(error,getattr(worker,'JobCancelled',())) else 'service_error')
            raise
        finally:
            stages['specialist_reading'] += monotonic()-started
            save()

    @performance.timed('timing')
    def validate(index, region, record, clip, progress):
        if 'reading' not in record:
            return
        started = monotonic()
        alignments = len(plan.get('alignments', ()))
        try:
            try:
                try:
                    from dev1_timing import align_result
                    timing_region = {**region, 'timing_progress': progress} if cloud else region
                    reading = align_result(worker,job,models,device,timing_region,clip,record['reading'])
                    record['timed_reading'] = reading
                    decoded = timed_rows(reading,region)
                    if decoded:
                        worker.validate_episode_segments(decoded)
                finally:
                    # The aligner adds a record before loading a model. Native
                    # timing only checks the dictionaries and needs no unload.
                    if len(plan.get('alignments', ())) != alignments:
                        models.release_whisper()
                        models.release_qwen()
                        worker.release_cloud_gpu_memory()
            except (ValueError, worker.SourceQualityError) as error:
                record['timing_error'] = str(error)
                recovery = None
                if not region.get('generalist') and sum('language_recheck' in item for item in plan['readings']) < 2:
                    recovery = recheck_timing_language(worker,job,media,models,device,audio,region,clip,record,rows,progress)
                if recovery is None:
                    reject(region, record, 'timing_rejected', error)
                    return
                plan['windows'][index], decoded = recovery
            if not decoded:
                empty(record,'empty_transcript')
            record.update(status='timed', rows=decoded)
            if region.get('alternative_only'):
                alternatives.extend(decoded)
            else:
                rows.extend(decoded)
        finally:
            stages['timing_validation'] += monotonic()-started
            save()

    def read_batch(first):
        groups = {}
        for index in range(first, len(regions)):
            groups.setdefault(regions[index]['reader']['name'], []).append(index)
        for group in groups.values():
            for index in group:
                region = regions[index]
                worker.check_cancelled(job['id'])
                record = primary_readings[index] = {**region}
                plan['readings'].append(record)
                clip = Path(folder)/f'specialist-{index}.wav'
                collect(region, record, clip)
                nb_reuse.received(models, record.get('status') == 'collected')
                if cloud and primary_errors:
                    break
            # Timing recovery may require a separate model. Finish collecting
            # all clips for this reader before doing any such work.
            models.release_whisper();models.release_qwen();worker.release_cloud_gpu_memory()
            if cloud and not primary_errors:
                progress = 10+int(35*len(primary_readings)/len(regions))
                for index in group:
                    validate(index, regions[index], primary_readings[index], Path(folder)/f'specialist-{index}.wav', progress)
                    if primary_errors:
                        break
            if cloud and primary_errors:
                plan['unread_regions_after_failure'] = len(regions)-len(primary_readings)
                break
        if not cloud:
            for index in range(first, len(regions)):
                validate(index, regions[index], primary_readings[index], Path(folder)/f'specialist-{index}.wav', 58)

    read_batch(0)
    routing = job.get('language_routing') or {}
    if not primary_errors and routing.get('method') == DIRECT_METHOD and getattr(worker,'UNREAD_SPEECH_ENABLED',False):
        started = monotonic()
        performance.change('gaps')
        first = len(regions)
        # from the specialist retry, also on errors and cancellation.
        with nb_reuse.window(models, 'retry', job, device, plan):
            try:
                extra, _ = recover_routing(worker, job, media, models, device, inventory, folder, primary=regions)
            finally:
                recovery = job.get('language_routing')
                if recovery is not routing:
                    job['language_routing'] = routing
                    routing['recovery'] = recovery
                    strict = recovery.get('strict_speech', [])
                    recovered_units = recovery.get('units', [])
                    # Only send an already assigned but empty part for another
                    # read when the later speech check corroborates it.
                    routing.update(speech=recovery.get('speech', []), strict_speech=strict,
                                   units=sorted([*recovered_units, *(
                                       item for item in routing['units'] if item['status'] == 'candidate'
                                       and any(s['start'] < item['end'] and item['start'] < s['end'] for s in strict)
                                   )], key=lambda item:item['start']))
                    for key in ('music_evidence', 'word_evidence', 'gap_check', 'generalist'):
                        if key in recovery:
                            routing[key] = recovery[key]
                stages['unmapped_language_recovery'] = monotonic()-started
                save()
            regions.extend(extra)
            plan['windows'].extend(extra)
            routing['languages'] = sorted({region['language'] for region in regions})
            nb_reuse.offer(models, 'retry', regions[first]['reader'] if first < len(regions) else None)
            read_batch(first)
    plan['stage_seconds'] = {key: round(value, 2) for key, value in stages.items()}
    plan['spanish_alternative_rows']=alternatives
    # A failed or conflicting primary is never replaced by a timing-only vote.
    for index,record in primary_readings.items():
        region = regions[index]
        if region.get('alternative_only') or record.get('status')!='timed' or record.get('rows'):continue
        rows.extend(r for r in alternatives if region['owner_start']<= (r['start']+r['end'])/2 <region['owner_end'])
    if primary_errors:
        plan['source_errors']=primary_errors;save()
        raise ValueError('Specialisternas källunderlag behöver kontroll: '+primary_errors[0])
    from contextlib import ExitStack
    with ExitStack() as reuse_scope:
        if getattr(worker,'UNREAD_SPEECH_ENABLED',False):
            # Recover speech the language check found and the first reader left uncovered.
            from dev1_short_gaps import recover_short_gaps, recover_unread_language
            from dev1_unread_speech import read_unread_speech
            routing = job.get('language_routing') or {}
            check_pause_words(worker, job, media, models, device, audio, primary_readings.values(),
                              routing, rows, plan, Path(folder))
            read_unread_speech(worker,job,media,models,device,audio,routing.get('units') or [],rows,plan,folder,total)
            recover_short_gaps(worker,job,media,models,device,audio,routing,rows,plan,folder)
            # check to the first check_gap_words read, with guaranteed release.
            reuse_scope.enter_context(nb_reuse.window(models, 'gap', job, device, plan))
            recover_unread_language(worker,job,media,models,device,audio,routing,rows,plan,folder)
            save()
        rows.sort(key=lambda row:(row['start'],row['end']))
        if not rows:raise ValueError('Specialisterna gav ingen tidsatt avskrift.')
        # No clipping, interpolation or silent selection of contradictory overlap.
        worker.validate_episode_segments(rows)
        from dev1_gap_words import check_gap_words
        check_gap_words(worker,job,media,models,device,audio,(job.get('language_routing') or {}).get('units') or [],plan,folder)
    if getattr(worker, 'DEV1_EXPERIMENT', False) is True and getattr(worker, 'UNREAD_SPEECH_ENABLED', False):
        import dev1_word_check
        if dev1_weak.MODE != 'off':
            reason = dev1_word_check.block_reason(worker, device)
            dev1_weak.recover(worker, job, media, models, device, audio, routing, rows, plan, folder, total,
                              unavailable=reason)
            rows.sort(key=lambda row:(row['start'],row['end']))
            worker.validate_episode_segments(rows)
    from dev1_timing_comparison import compare
    performance.change('timing')
    compare(worker, job, media, models, device, audio, job.get('language_routing') or {},
            rows, plan, folder, total)
    rows=[{**row,'id':i} for i,row in enumerate(rows)]
    plan.update(status='complete',timing_source='valid_specialist_native_first')
    from dev1_spanish import attach_alternatives
    rows=attach_alternatives(rows,plan)
    if job.get('_word_folder'):
        import dev1_word_check
        dev1_word_check.prepare(worker, job, device, audio, rows, plan, job['_word_folder'], total)
    job['reading_context'] = {'duration': total, 'spans': (job.get('language_routing') or {}).get('strict_speech') or (inventory.get('pause_map') or {}).get('strict_speech', [])}
    save()
    worker.save_asr_trace(job,{'device':device,'language_map':inventory,
                            'language_routing':job.get('language_routing'),'language_reader_plan':plan,'final':rows})
    return rows

@performance.timed('pauses')
def check_pause_words(worker, job, media, models, device, audio, records, routing, rows, plan, folder):
    import re
    def tokens(text):
        return re.findall(r"[^\W_]+", text.casefold())
    if not routing.get('speech') or not routing.get('strict_speech'):
        return
    spans = routing['speech'] + routing['strict_speech']
    last_reader = None
    try:
        for record in sorted(records, key=lambda item: item['reader']['id']):
            if record.get('alternative_only') or record.get('generalist'):
                continue
            original = record.get('rows', [])
            for idx, (early, later) in enumerate(zip(original, original[1:])):
                word = tokens(early['source'])
                gap = later['start'] - early['end']
                if (len(word) != 1 or len(early.get('asr_words', [])) != 1 or not 2 <= gap <= 10
                        or early['source'].rstrip().endswith(('.', '!', '?', '…'))
                        or early not in rows or later not in rows or later['end']-later['start'] > 15
                        or any(s['start'] < early['end'] and early['start'] < s['end'] for s in spans)
                        or not any(s['start'] < later['end'] and later['start'] < s['end'] for s in spans)):
                    continue
                bounds = [(max(record['owner_start'], original[idx-1]['end'] if idx else 0, early['start']-.4),
                           min(early['end']+.75,later['start'])),
                          (max(early['end']+.75,later['start']-2.7),
                           min(record['owner_end'],later['end']+2,original[idx+2]['start'] if idx+2<len(original) else record['end']))]
                if any(b <= a for a,b in bounds):
                    continue
                worker.check_cancelled(job['id'])
                if last_reader != record['reader']['id']:
                    models.release_whisper(); models.release_qwen(); worker.release_cloud_gpu_memory()
                    last_reader = record['reader']['id']
                entry = {'reader':last_reader,'windows':bounds,'status':'uncertain'}
                plan.setdefault('pause_word_checks', []).append(entry)
                early['pause_word_uncertain'] = True
                results = []
                for index, (a, b) in enumerate(bounds):
                    a,b = round(a,3),round(b,3)
                    region = {**record,'start':a,'end':b,'owner_start':a,'owner_end':b,'allow_empty_specialist':True}
                    if index == 1 and record['reader'].get('kind') == 'whisper':
                        region['no_vad'] = True
                        entry['phrase_internal_vad'] = False
                    clip = folder/'pause-word.wav'
                    try:
                        reading = worker.read_language_region(job,media,models,device,region,clip,pcm_source=audio)
                        decoded = timed_rows(reading,region)
                    except (ValueError,worker.SourceQualityError) as error:
                        entry['error'] = str(error)
                        break
                    results.append(decoded)
                entry['reads'] = results
                if len(results)!=2 or results[0] or len(results[1])!=1:
                    continue
                phrase = results[1][0]
                measured = [w for w in phrase['asr_words'] if tokens(w['text'])==word and w['end']>w['start']]
                later_tokens = tokens(later['source'])
                phrase_tokens = tokens(phrase['source'])
                if (not later_tokens or not phrase_tokens or phrase_tokens[-1] != later_tokens[-1]
                        or len(measured)!=1 or measured[0]['start']<=early['end'] or
                        not (set(later_tokens) & set(phrase_tokens) - set(word)) or
                        phrase['start']>=later['end'] or phrase['end']<=later['start'] or
                        any(r is not early and r is not later and r['start']<phrase['end'] and phrase['start']<r['end'] for r in rows)):
                    continue
                replacement = dict(phrase)
                if tokens(phrase['source']) != word + tokens(later['source']):
                    replacement['pause_word_uncertain'] = True
                rows.remove(early)
                rows[rows.index(later)] = replacement
                entry['status'] = 'moved'
    finally:
        if last_reader is not None:
            models.release_whisper(); models.release_qwen(); worker.release_cloud_gpu_memory()
