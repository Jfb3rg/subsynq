from pathlib import Path
from time import monotonic
import hashlib
import cpu_performance as performance
import reader_reuse as model_reuse
from language_readers import reader_for, timed_rows
from region_routing import DIRECT_METHOD, direct_route as route, route as recover_routing
from forced_alignment import LANGUAGES
from language_map import MIN_LANGUAGE_PROBABILITY
from language_regions import QWEN_LANGUAGES, admit_gap, fitting_rows
from model_pause import ModelPaused, ModelStatusUnknown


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
        # E4/A12: every refusal keeps its reason; a language Qwen cannot name has no equivalent second check.
        reason = ('no_specialist' if reader is None else 'same_specialist' if reader['id'] == region['reader']['id']
                  else 'weak_language' if (whisper.get('probability') or 0.) < MIN_LANGUAGE_PROBABILITY
                  else 'equivalent_check_missing' if language not in QWEN_LANGUAGES else None)
        if reason:
            recheck['reason'] = reason
            return None
        try:
            qwen, = models.qwen(worker.qwen_language_batch, [clip], device)
        finally:
            models.release_qwen()
            worker.release_cloud_gpu_memory()
        recheck['qwen'] = qwen
        if admit_gap({'whisper':whisper,'qwen':qwen})['status'] != 'candidate':
            recheck['reason'] = 'qwen_disagrees'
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


def primary_boundaries(worker, records, rows, plan, routing):
    from unread_speech import resolve_boundaries
    from language_readers import timed_rows
    from boundary_words import is_control_clip
    proposals = []
    present = {id(r) for r in rows}
    for index, record in enumerate(records):
        if (record.get('status') != 'timed' or not record.get('rows') or is_control_clip(record)
                or record.get('generalist') or not record.get('timed_reading')
                or record.get('timing_error') or not all(id(r) in present for r in record['rows'])):
            continue
        if (record.get('owner_start',record['start']) == record['start']
                and record.get('owner_end',record['end']) == record['end']):
            continue
        edges = {}
        reading = record['timed_reading']
        ordinary = timed_rows(reading, record, edges=edges)
        # Seam repair or short-time recovery may already have remeasured or
        # redistributed these words. Never put the old measurement back.
        def measured(group):
            return [(w['text'], w['start'], w['end']) for row in group for w in row['asr_words']]
        if measured(ordinary) != measured(record['rows']):
            continue
        if edges.get('prefix') or edges.get('suffix'):
            proposals.append(dict(key=f'primary-{index}', reading=reading, edges=edges, region=record, rows=record['rows']))
    plan['boundary_forbidden'] = [(s['start'], s['end']) for s in plan.get('seam_joins', ())
                                   if s.get('status') in ('seam_conflict', 'seam_unmatched')]
    if proposals:
        report = resolve_boundaries(worker, proposals, routing.get('units', ()), rows, plan, plan)
        for proposal in proposals:
            proposal['region']['rows'] = report['rows_by_key'][proposal['key']]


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
    timing_inputs = []
    rows, alternatives = [], []
    stages = plan['stage_seconds']
    stages.update(specialist_reading=0., timing_validation=0.)
    primary_readings = {}
    import weak_speech
    def empty(region, reason):
        if (getattr(worker,'STANDARD_PIPELINE',False) is True and weak_speech.GAP_GUARD
                and weak_speech._primary(region)):
            weak_speech.record_empty(plan, region.get('owner_start',region['start']),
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
        except ModelStatusUnknown:
            empty(region, 'service_error')
            raise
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
                    from reader_timing import align_result
                    timing_region = {**region, 'timing_progress': progress} if cloud else region
                    reading = align_result(worker,job,models,device,timing_region,clip,record['reading'])
                    if region.get('generalist') and reading.get('retime_required'):
                        from generalist_reader import remeasure      # E3/A08: only conflicting generalist readings
                        reading = remeasure(worker,job,models,device,timing_region,clip,reading)
                    record['timed_reading'] = reading
                    decoded = timed_rows(reading,region)
                    if decoded:
                        from reader_timing import local_report
                        record['local_timing'] = local_report(decoded, reading)
                        worker.validate_episode_segments(decoded)
                        if not primary_errors:
                            from reader_timing import _identity
                            timing_inputs.append((timing_region, clip, reading, decoded,
                                                  _identity(decoded, 0, len(decoded)-1)))
                finally:
                    # The aligner adds a record before loading a model. Native
                    # timing only checks the dictionaries and needs no unload.
                    if len(plan.get('alignments', ())) != alignments:
                        models.release_whisper()
                        models.release_qwen()
                        worker.release_cloud_gpu_memory()
            except ModelStatusUnknown:
                raise
            except (ValueError, worker.SourceQualityError) as error:
                record['timing_error'] = str(error)
                if getattr(error, 'code', None):
                    record['timing_issue'] = error.code          # structural code, distinct from density
                recovery = None
                if not region.get('generalist') and sum('language_recheck' in item for item in plan['readings']) < 2:
                    recovery = recheck_timing_language(worker,job,media,models,device,audio,region,clip,record,rows,progress)
                if recovery is not None:
                    plan['windows'][index], decoded = recovery
                else:

                    from reader_timing import isolate_untimed
                    kept = (None if region.get('alternative_only')
                            else isolate_untimed(job, region, record['reading'], getattr(error, 'partial', None)))
                    if kept is None:
                        reject(region, record, 'timing_rejected', error)
                        return
                    reading = record['timed_reading'] = kept
                    decoded = timed_rows(kept, region)
            if not decoded:
                empty(record,'empty_transcript')
            record.update(status='timed', rows=decoded)
            if region.get('alternative_only'):
                for row in decoded:
                    row.setdefault('source_alignment', reading.get('time_source') or 'ctc:ctc-spanish-mx')
                alternatives.extend(decoded)
            else:
                rows.extend(decoded)
        finally:
            stages['timing_validation'] += monotonic()-started
            save()

    def read_batch(first):
        groups = {}
        for index in range(first, len(regions)):
            reader = regions[index]['reader']
            key = (reader['name'], reader.get('revision'), device, reader.get('kind'), reader.get('id'))
            groups.setdefault(key, []).append(index)
        for group in groups.values():
            for index in group:
                region = regions[index]
                worker.check_cancelled(job['id'])
                record = primary_readings[index] = {**region}
                plan['readings'].append(record)
                clip = Path(folder)/f'specialist-{index}.wav'
                collect(region, record, clip)
                model_reuse.received(models, record.get('status') == 'collected')
                if cloud and primary_errors:
                    break
            # Timing recovery may require a separate model. Finish collecting
            # all clips for this reader before doing any such work.
            models.release_whisper()
            models.release_qwen()
            model_reuse.finish_batch(worker, models)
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
        # SUBSYNQ_REUSE_MODELS=retry: the block releases any weights still held
        # from the specialist retry, also on errors and cancellation.
        with model_reuse.window(models, 'retry', job, device, plan):
            try:
                extra, _ = recover_routing(worker, job, media, models, device, inventory, folder, primary=regions)
            finally:
                recovery = job.get('language_routing')
                if recovery is not routing:
                    job['language_routing'] = routing
                    routing['recovery'] = recovery
                    routing['unconfirmed_observations'] = [r for r in routing['units'] if r['status'] == 'unconfirmed_gap']
                    strict = recovery.get('strict_speech', [])
                    recovered_units = recovery.get('units', [])
                    # Only send an already assigned but empty part for another
                    # read when the later speech check corroborates it.
                    routing.update(speech=recovery.get('speech', []), strict_speech=strict,
                                   units=sorted([*recovered_units, *(
                                       item for item in routing['units'] if item['status'] == 'candidate'
                                       and any(s['start'] < item['end'] and item['start'] < s['end'] for s in strict)
                                   )], key=lambda item:item['start']))
                    # Unmapped speech inside a merged window has no local language yet.
                    # The bounded residual pass checks it before assigning a reader.
                    # Keep the older pass when the experimental pipeline is disabled.
                    if getattr(worker,'STANDARD_PIPELINE',False) is not True:
                        from speech_coverage import internal_speech
                        routing['units'].extend(list(internal_speech(routing, regions)))
                        routing['units'].sort(key=lambda r:r['start'])
                    for key in ('music_evidence', 'word_evidence', 'gap_check', 'generalist', 'inside_check', 'empty_intervals'):
                        if key in recovery:
                            routing[key] = recovery[key]
                stages['unmapped_language_recovery'] = monotonic()-started
                save()
            regions.extend(extra)
            plan['windows'].extend(extra)
            routing['languages'] = sorted({region['language'] for region in regions})
            model_reuse.offer(models, 'retry', regions[first]['reader'] if first < len(regions) else None)
            read_batch(first)
    plan['stage_seconds'] = {key: round(value, 2) for key, value in stages.items()}
    plan['spanish_alternative_rows']=alternatives
    from spanish_reader import complete_uncovered
    from chinese_reader import observed_switches
    from speech_coverage import audit, recount_unread
    confirm = (independent_support(worker, job, models, device, audio, folder, total)
               if alternatives and getattr(worker, 'STANDARD_PIPELINE', False) is True else None)
    complete_uncovered(primary_readings.values(), rows, alternatives, plan, routing=routing, confirm=confirm)
    if switches := list(observed_switches(primary_readings.values())):
        routing['observed_switches'] = switches
    if primary_errors:
        plan['speech_coverage'] = audit(routing, plan, rows, track=job.get('audio_stream'))
        plan['source_errors']=primary_errors;save()
        if hasattr(worker, 'save_doubtful_report') and plan['speech_coverage']['gaps']:
            job['speech_coverage'] = {'source':plan['speech_coverage']}
            worker.save_doubtful_report(job, media, [])
        raise ValueError('Specialisternas källunderlag behöver kontroll: '+primary_errors[0])
    # E3/A08: one decision per shared seam, before the overlap check, so a word both readings left to the
    # other (or both kept) is kept exactly once; unresolved seams are reported, never guessed.
    from region_routing import join_seams, reconcile_seam_times
    plan['first_readings'] = first_readings(primary_readings.values(), job, inventory)
    plan['seam_joins'] = join_seams([primary_readings[i] for i in sorted(primary_readings)], rows)
    if any(s.get('reread') for s in plan['seam_joins']):
        import seam_reread
        seam_reread.settle(worker, job, media, models, device, audio, primary_readings.values(), rows, plan, folder, total)
    plan['boundary_forbidden'] = [(s['start'],s['end']) for s in plan['seam_joins']
                                  if s['status'] in ('seam_conflict','seam_unmatched')]
    if timing_inputs:
        from reader_timing import schedule_after_seams
        schedule_after_seams(worker, job, models, device, timing_inputs, rows, total)
    primary_boundaries(worker, [primary_readings[i] for i in sorted(primary_readings)], rows, plan, routing)
    reconcile_seam_times(primary_readings.values(), rows, plan)
    from contextlib import ExitStack
    with ExitStack() as reuse_scope:
        if getattr(worker,'UNREAD_SPEECH_ENABLED',False):
            # Recover speech the language check found and the first reader left uncovered.
            from short_gaps import recover_short_gaps, recover_unread_language
            from unread_speech import read_unread_speech
            routing = job.get('language_routing') or {}
            check_pause_words(worker, job, media, models, device, audio, primary_readings.values(),
                              routing, rows, plan, Path(folder), total=total)
            read_unread_speech(worker,job,media,models,device,audio,routing.get('units') or [],rows,plan,folder,total)
            recover_short_gaps(worker,job,media,models,device,audio,routing,rows,plan,folder)
            # SUBSYNQ_REUSE_MODELS=gap: bounded from the last unread-language
            # check to the first check_gap_words read, with guaranteed release.
            reuse_scope.enter_context(model_reuse.window(models, 'gap', job, device, plan))
            recover_unread_language(worker,job,media,models,device,audio,routing,rows,plan,folder)
            save()
        rows.sort(key=lambda row:(row['start'],row['end']))
        if not rows:
            plan['speech_coverage'] = audit(routing, plan, [], track=job.get('audio_stream'))
            save()
            if hasattr(worker, 'save_doubtful_report'):
                job['speech_coverage'] = {'source': plan['speech_coverage']}
                worker.save_doubtful_report(job, media, [])
            raise ValueError('Specialisterna gav ingen tidsatt avskrift.')
        # No clipping, interpolation or silent selection of contradictory overlap.
        worker.validate_episode_segments(rows)
        from gap_words import check_gap_words
        check_gap_words(worker,job,media,models,device,audio,(job.get('language_routing') or {}).get('units') or [],plan,folder)
    if getattr(worker, 'STANDARD_PIPELINE', False) is True and getattr(worker, 'UNREAD_SPEECH_ENABLED', False):
        import word_check
        if weak_speech.MODE != 'off':
            reason = word_check.block_reason(worker, device)
            weak_speech.recover(worker, job, media, models, device, audio, routing, rows, plan, folder, total,
                              unavailable=reason)
            rows.sort(key=lambda row:(row['start'],row['end']))
            worker.validate_episode_segments(rows)
    if (not primary_errors and routing.get('method') == DIRECT_METHOD and
            getattr(worker,'STANDARD_PIPELINE',False) is True and getattr(worker,'UNREAD_SPEECH_ENABLED',False) is True):
        import residual_speech
        from utterance_boundaries import split_rows
        changes = split_rows(rows,routing,plan)
        worker.validate_episode_segments(rows)
        performance.add('risk_schema',1)
        for key in ('split','uncertain'):
            performance.add('risk_'+key,changes.get(key,0))
        for key in ('conflicts','open_fragments'):
            performance.add('risk_'+key,plan.get('second_reading',{}).get(key,0))
        residual_speech.recover(worker,job,media,models,device,audio,routing,rows,plan,folder,total)
    from timing_comparison import compare
    performance.change('timing')
    compare(worker, job, media, models, device, audio, job.get('language_routing') or {},
            rows, plan, folder, total)
    from language_readers import refresh_text_offsets
    rows=[{**refresh_text_offsets(row),'id':i} for i,row in enumerate(rows)]
    if plan.get('residual_speech'):
        plan['residual_speech']['insertions'] = [
            dict(id=r['id'], window_id=r['risk_gap_578'], source_version=hashlib.sha256(r['source'].encode()).hexdigest(),
                 start=r['asr_words'][0]['start'],end=r['asr_words'][-1]['end']) for r in rows if r.get('risk_gap_578')]
    plan.update(status='complete',timing_source='valid_specialist_native_first')
    from spanish_reader import attach_alternatives
    rows=attach_alternatives(rows,plan)
    if job.get('_word_folder'):
        import word_check
        word_check.prepare(worker, job, device, audio, rows, plan, job['_word_folder'], total)
    if getattr(worker, 'STANDARD_PIPELINE', False) is True and len(rows)>1:
        import wave
        from voice_compare import track_preview
        try:
            job['_voice_preview'] = track_preview(rows, audio)
        except (OSError, EOFError, wave.Error, ImportError, ValueError, TypeError, KeyError):
            job['_voice_preview'] = dict(status='not_measured', reason='invalid_audio', published=False)
    job['_coverage_source'] = [dict(r) for r in rows]
    recount_unread(plan, rows)
    plan['speech_coverage'] = audit(routing, plan, rows, track=job.get('audio_stream'))
    job['reading_context'] = {'duration': total, 'spans': (job.get('language_routing') or {}).get('strict_speech') or (inventory.get('pause_map') or {}).get('strict_speech', [])}
    for data in (inventory, routing):
        if isinstance(data.get('scene_boundaries'), (tuple,list)):
            job['reading_context']['boundaries'] = list(data['scene_boundaries'])
            break
    risk = plan.get('residual_speech')
    if risk and not risk['omitted']:
        # A known gap or protected seam always blocks the preview. Scene
        # boundaries remain unknown unless supplied by the selected track.
        gaps = [(r['start'],r['end']) for r in risk['details'] if r['status']!='inserted']
        gaps.extend((r['start'],r['end']) for r in plan['speech_coverage']['gaps'])
        gaps.extend((r['start'],r['end']) for r in rows if r.get('source_unclear') or r.get('source_retry_fragment'))
        job['reading_context']['open_gaps']=gaps
        from standard_edges import blocked_spans
        job['reading_context']['known_edges'] = sorted({
            *[t for span in blocked_spans(plan) for t in span],
            *[r[k] for r in regions for k in ('owner_start','owner_end') if k in r]})
    save()
    worker.save_asr_trace(job,{'device':device,'language_map':inventory,
                            'language_routing':job.get('language_routing'),'language_reader_plan':plan,'final':rows})
    return rows

def first_readings(records, job, inventory):
    result = []
    for record_number, record in enumerate(records):
        reader = record.get('reader') or {}
        for row_number, row in enumerate(record.get('rows', ())):
            key = (record_number, row_number, reader.get('revision'), row.get('speaker'),
                   inventory.get('audio_sha256'), job.get('audio_stream'), job.get('_owner'),
                   reader.get('id'), record.get('audio_sha256'), row.get('start'), row.get('end'),
                   row.get('source'))
            ref = hashlib.sha256(repr(key).encode()).hexdigest()[:24]
            result.append(dict(reading_id=ref, reader=reader.get('id'), revision=reader.get('revision'),
                source=row.get('source'), language=row.get('source_language'), speaker=row.get('speaker'),
                start=row.get('start'), end=row.get('end'),
                words=[dict(id=f'{ref}-{n}', text=w.get('text'), start=w.get('start'), end=w.get('end'),
                            speaker=w.get('speaker')) for n,w in enumerate(row.get('asr_words') or ())]))
            row['reading_parents'] = [ref]
            if record.get('audio_sha256') and reader.get('id'):
                clip = (record_number, reader['id'], record['audio_sha256'], job.get('audio_stream'))
                row['reading_origin'] = [hashlib.sha256(repr(clip).encode()).hexdigest(), row_number, ref]
    return result


def independent_support(worker, job, models, device, audio, folder, total):
    from standard_edges import reserve_window
    from region_routing import pcm_clip
    from unread_speech import confirm_gap
    from residual_speech import CONTEXT_SECONDS

    def confirm(row, owner):
        from residual_speech import memory_ready
        if not memory_ready(device, models):
            return 'memory_margin'
        if not reserve_window(job, total, at=row['start']):
            return 'window_budget_reached'
        models.release_whisper(); models.release_qwen(); worker.release_cloud_gpu_memory()
        clip = Path(folder)/'independent-support.wav'
        try:
            a, b = pcm_clip(audio, clip, max(owner['owner_start'], row['start']-CONTEXT_SECONDS),
                            min(owner['owner_end'], row['end']+CONTEXT_SECONDS))
        except (OSError, ValueError):
            return 'missing_clip'
        region = {'start':a, 'end':b, 'owner_start':a, 'owner_end':b, 'language':row['source_language'],
                  'reader':{'id':row['source_reader']}}
        reason = confirm_gap(worker, job, device, clip, region, [row])
        if reason:
            job['_edge_window_misses'] = job.get('_edge_window_misses', 0) + 1
        return reason
    return confirm


@performance.timed('pauses')
def check_pause_words(worker, job, media, models, device, audio, records, routing, rows, plan, folder, *, total=None):
    import copy
    import re
    from standard_edges import reserve_window
    from unread_speech import confirm_gap
    from meaning_guard import meaning_change
    from optional_steps import FAILURES, failure_code
    failed = set()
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
                if record['reader']['id'] in failed:
                    continue                      # H5: this optional pass never loads a reader that failed again
                if last_reader != record['reader']['id']:
                    models.release_whisper(); models.release_qwen(); worker.release_cloud_gpu_memory()
                    last_reader = record['reader']['id']
                entry = {'reader':last_reader,'windows':bounds,'status':'uncertain',
                         'first_reading':[copy.deepcopy(early),copy.deepcopy(later)]}     # C4: before any change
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
                    except FAILURES as error:
                        entry.update(error=str(error), skipped=failure_code(worker, error))
                        failed.add(record['reader']['id'])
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
                    before = early['source'] + ' ' + later['source']
                    entry.update(alternatives=[before, phrase['source']],
                                 meaning=meaning_change(before, phrase['source'], record.get('language')))
                    if total is None or not reserve_window(job, total, at=phrase['start']):
                        reason = 'window_budget_reached'
                    else:
                        models.release_whisper(); models.release_qwen(); worker.release_cloud_gpu_memory()
                        last_reader = None
                        reason = confirm_gap(worker, job, device, clip, region, [phrase])
                        if reason:
                            job['_edge_window_misses'] = job.get('_edge_window_misses', 0) + 1
                    entry['confirmation'] = reason or 'verified'
                    if reason:
                        entry['status'] = 'kept_first_reading'
                        later['pause_word_uncertain'] = True
                        if entry['meaning']:
                            early['source_unclear'] = later['source_unclear'] = True
                        continue
                parents = early.get('reading_parents', []) + later.get('reading_parents', [])
                if parents:
                    replacement['reading_parents'] = list(dict.fromkeys(parents))
                rows.remove(early)
                rows[rows.index(later)] = replacement
                entry['status'] = 'moved'
    finally:
        if last_reader is not None:
            models.release_whisper(); models.release_qwen(); worker.release_cloud_gpu_memory()
