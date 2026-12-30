import hashlib
from collections import Counter
from pathlib import Path

import cpu_performance as performance
import standard_edges as edges
import specialist_reread as reread
import load_policy
from language_readers import reader_for, timed_rows
from reader_timing import align_result
from unread_speech import confirm_gap
from language_packs import LanguagePackOff
from language_map import LANGUAGE_CODES, MIN_LANGUAGE_PROBABILITY
from language_regions import answer_support, fitting_rows, UNREAD_MAXIMUM_REGIONS, RETRY_WINDOW_SECONDS
from language_registry import same_language
from model_families import family, FAMILIES
from model_pause import ModelPaused, ModelStatusUnknown
from optional_steps import FAILURES, failure_code
from speech_intervals import distribute, speaker_origin, speaker, track_parts
from speech_risks import residuals, samples, RATE
from translation_qa import source_is_cut_off


CONTEXT_SECONDS = 0.3


def capacity(job, plan, total):
    ceiling = edges.budget(total)
    protected = sum(e.get('status') == 'unresolved' for e in plan.get('boundary_findings', ()))
    old = plan.get('budgets', {}).get('unread', {}).get('selected', 0)
    return max(
        0,
        min(
            ceiling // 2, ceiling - job.get('_edge_windows_used', 0) - 2 * protected, UNREAD_MAXIMUM_REGIONS - old
        ),
    )


def memory_ready(device, models):
    import reader_reuse
    if str(device).startswith('cloud-'):
        proof = reader_reuse.remote_proof(models)
        measured = proof.get('measured')
        if type(measured) in (float, int) and 0 <= reader_reuse.monotonic() - measured <= 5:
            return load_policy.gpu_budget(proof.get('memory'))
        import cloud_runtime
        try:
            return load_policy.gpu_budget(models.remote.memory_snapshot())
        except (AttributeError, cloud_runtime.CloudRequestError):
            return False
    if device in ('cuda', 'nvidia-cuda'):
        from parakeet_process import whisper_cuda_memory, idle_cuda_memory
        if not load_policy.cuda_margin(whisper_cuda_memory() or idle_cuda_memory()):
            return False
    return reader_reuse.budget_ok()


def unavailable(worker, device, region, models=None):
    if worker.review_paused() or not worker.REREAD_ENABLED:
        return 'paused'
    reader = region['reader']['id']
    if reader not in FAMILIES or reread._blocked(reader):
        return 'reader_unavailable'
    if reread.witness_allowed(worker, device):
        return 'no_independent_witness'
    if bool(worker.cloud_base_url()) != str(device).startswith('cloud-'):
        return 'wrong_executor'
    language = region['language']
    v2 = reread.SECOND_READER['id']
    choices = []
    if worker.SECOND_READER_ENABLED:
        choices.append(v2)
    if (
        worker.SOURCE_VOTE_ENABLED
        and worker.QWEN_ASR_ENABLED
        and worker.QWEN_ASR_URL
        and language in worker.QWEN_TO_WHISPER.values()
    ):
        choices.append('qwen3-asr')
    allowed = []
    for model in choices:
        if family(reader) == family(model) or reread._blocked(model):
            continue
        try:
            worker.require_active_model(model_id=model)
        except (ModelPaused, ModelStatusUnknown):
            continue
        allowed.append(model)
    if not allowed:
        return 'no_independent_witness'
    region['witnesses'] = allowed
    try:
        worker.require_active_model(name=region['reader']['name'])
        worker.check_language_pack(region, device)
    except (LanguagePackOff, ModelPaused, ModelStatusUnknown):
        return 'reader_unavailable'
    if not memory_ready(device, models):
        return 'memory_margin'


def region_for(item, routing, plan, total, extended=False):
    a, b = item['start'], item['end']
    lang = item['language']
    if b - a > RETRY_WINDOW_SECONDS:
        return None, 'long_gap'
    reader = reader_for(lang)
    for r in plan.get('regions', ()):
        if (
            not r.get('alternative_only')
            and r.get('language') == lang
            and r.get('owner_start', r['start']) <= a
            and b <= r.get('owner_end', r['end'])
        ):
            if r.get('generalist') or r.get('missing_pack') or r.get('missing_specialist'):
                return None, 'reader_unavailable'
            reader = reader_for(lang, (r.get('reader') or {}).get('id'))
            break
    if not reader:
        return None, 'reader_unavailable'
    barriers = edges.blocked_spans(plan) + edges._barriers(routing.get('units', ()), lang, speaker(item))
    if edges._touches_blocked([(a, b)], barriers):
        return None, 'protected_boundary'
    lo = max([0.0] + [y for x, y in barriers if y <= a])
    hi = min([total] + [x for x, y in barriers if x >= b])
    pad = max(0, (RETRY_WINDOW_SECONDS - (b - a)) / 2)
    if not extended:
        pad = min(pad, CONTEXT_SECONDS)
    x, y = samples(max(lo, a - pad)) / RATE, samples(min(hi, b + pad)) / RATE
    if not 0 <= x <= a < b <= y <= total:
        return None, 'no_room'
    return dict(
        start=x,
        end=y,
        owner_start=a,
        owner_end=b,
        context=[round(a - x, 6), round(y - b, 6)],
        reader=dict(reader),
        language=lang,
        status='candidate',
        language_basis='partial_speech_578',
        source_words_approved=False,
        second_reading=True,
        risk_gap=True,
        allow_empty_specialist=True,
        independent_languages=False,
        align_language=False,
        **speaker_origin(item),
    ), None


def free(item, rows):
    return not any(row['start'] < item['end'] and item['start'] < row['end'] for row in rows)


def read(worker, job, media, models, device, audio, rows, plan, folder, region, number):
    support = region.pop('strict_intervals', ())
    maps = region.pop('voice_maps', None)
    record = {**region, 'status': 'reading', 'rows': [], 'window_id': number}
    plan.setdefault('readings', []).append(record)
    clip = Path(folder) / f'residual-{number}.wav'

    def finish(status):
        record.update(status='timed' if status == 'inserted' else 'rejected', risk_status=status)
        return status

    try:
        try:
            worker.check_cancelled(job['id'])
            raw = worker.read_language_region(job, media, models, device, region, clip, pcm_source=audio)
            record['reading'] = raw
            reading = align_result(worker, job, models, device, region, clip, raw)
            if reading is not raw:
                record['timed_reading'] = reading
            if not reading.get('text', '').strip():
                return finish('empty')
            decoded = timed_rows(reading, region)
            worker.validate_episode_segments(decoded)
        finally:
            models.release_whisper()
            models.release_qwen()
            worker.release_cloud_gpu_memory()
        if not decoded:
            return finish('empty')
        if any(source_is_cut_off(decoded, i) for i in range(len(decoded))):
            return finish('fragment')
        a, b = region['owner_start'], region['owner_end']
        if not all(
            a <= r['start'] < r['end'] <= b
            and r.get('asr_words')
            and all(a <= w['start'] < w['end'] <= b for w in r['asr_words'])
            for r in decoded
        ):
            return finish('protected_boundary')

        # to the independent reader; over measured music the strict signal is still required.
        weak = [
            row
            for row in decoded
            if not any(max(x, w['start']) < min(y, w['end']) for x, y in support for w in row['asr_words'])
        ]
        if weak:
            from spanish_reader import _speech_support

            if maps is None or any(_speech_support(row['asr_words'], maps, speaker(region)) for row in weak):
                return finish('insufficient_speech')
            record['weak_speech_rows'] = len(weak)
        kept, dropped = fitting_rows(decoded, rows)
        if dropped or not kept or any(r.get('overlap_recheck') for r in kept):
            return finish('occupied')
        if not clip.is_file() or clip.stat().st_size == 0:
            return finish('missing_clip')
        record['audio_sha256'] = hashlib.sha256(clip.read_bytes()).hexdigest()
        if region.get('expected_sha256', record['audio_sha256']) != record['audio_sha256']:
            return finish('wrong_source')
        receipt = raw.get('validation')
        if receipt is not None and (
            not isinstance(receipt, dict)
            or receipt.get('status') != 'valid'
            or receipt.get('audio_sha256', record['audio_sha256']) != record['audio_sha256']
        ):
            return finish('unverified_reader')
        if not memory_ready(device, models):
            return finish('memory_margin')
        reason = confirm_gap(worker, job, device, clip, region, kept)
        record['confirmed_by'] = list(region.get('confirmed_by', ()))
        if reason:
            return finish(reason)
        worker.check_cancelled(job['id'])
        if not clip.is_file() or hashlib.sha256(clip.read_bytes()).hexdigest() != record['audio_sha256']:
            return finish('wrong_source')
        if not free(dict(start=a, end=b), rows) or edges._touches_blocked([(a, b)], edges.blocked_spans(plan)):
            return finish('occupied')
        if worker.review_paused() or reread._blocked(region['reader']['id']):
            return finish('paused')
        new = [dict(r, risk_gap_578=number) for r in kept]
        proposed = sorted([*rows, *new], key=lambda r: (r['start'], r['end']))
        worker.validate_episode_segments(proposed)
        record['rows'] = new
        rows[:] = proposed
        return finish('inserted')
    except (LanguagePackOff, ModelPaused, ModelStatusUnknown):
        return finish('reader_unavailable')
    except (ValueError, worker.SourceQualityError):
        return finish('invalid_reading')
    except FAILURES as error:
        return finish(failure_code(worker, error))


def local_window(item, routing, plan, total):
    a, b = item['start'], item['end']
    barriers = edges.blocked_spans(plan) + edges._barriers(routing.get('units', ()), None, speaker(item))
    lo = max([0.0] + [y for x, y in barriers if y <= a])
    hi = min([total] + [x for x, y in barriers if x >= b])
    if any(x < b and a < y for x, y in barriers):
        return a, b
    return samples(max(lo, a - CONTEXT_SECONDS)) / RATE, samples(min(hi, b + CONTEXT_SECONDS)) / RATE


def local_language(worker, job, models, device, audio, item, folder):
    from region_routing import pcm_clip, clip_sha256
    from language_regions import admit_gap, QWEN_LANGUAGES

    clip = Path(folder) / 'residual-language.wav'
    try:
        pcm_clip(audio, clip, *item.get('language_window', (item['start'], item['end'])))
        digest = clip_sha256(clip)
    except (OSError, ValueError):
        return None
    try:
        try:
            worker.check_cancelled(job['id'])
            (whisper,) = worker.whisper_language_batch(models, device, [clip], job_id=job['id'])
        finally:
            models.release_whisper()
            worker.release_cloud_gpu_memory()
        if (whisper.get('probability') or 0) < 0.5:
            return None
        check = dict(whisper=whisper)
        try:
            worker.check_cancelled(job['id'])
            if whisper.get('language') in QWEN_LANGUAGES:
                (check['qwen'],) = models.qwen(worker.qwen_language_batch, [clip], device)
            if admit_gap(check)['status'] != 'candidate' and (
                not check.get('qwen') or check['qwen'].get('language') == whisper.get('language')
            ):
                worker.require_active_model(model_id='voxlingua107-lid')
                (check['third'],) = models.qwen(worker.lid_language_batch, [clip], device)
        finally:
            models.release_qwen()
            worker.release_cloud_gpu_memory()
        if clip.is_file() and clip_sha256(clip) == digest:
            item['language_sha256'] = digest
            return admit_gap(check)['language']
    except (ValueError, worker.SourceQualityError):
        return None
    except FAILURES as error:
        item['language_failure'] = failure_code(worker, error)
        return None


def heard_language(unit):
    if unit.get('status') == 'candidate':
        return unit.get('language')
    whisper = unit.get('whisper') or {}
    language = whisper.get('language')
    if language not in LANGUAGE_CODES or (whisper.get('probability') or 0) < MIN_LANGUAGE_PROBABILITY:
        return None

    qwen = (unit.get('qwen') or {}).get('language')
    agreed = (qwen and same_language(qwen, language)) or answer_support(unit.get('third'), language) == 'confident'
    return language if agreed and not reader_for(language) else None


def forced_conflicts(routing, rows, plan):
    check = routing.get('inside_check')
    if not check:
        return []
    record = plan['forced_language'] = dict(checked=0, confirmed=0, unconfirmed=0, conflict=0, replaced=[],
                                             skipped=len(check.get('skipped') or ()),
                                             **({'unavailable': check['unavailable']} if check.get('unavailable') else {}))
    found = []
    for unit in check.get('units') or ():
        a, b = unit['start'], unit['end']
        near = [r for r in rows if r['start'] < b and a < r['end']]
        touched = [r for r in near if any(w['start'] < b and a < w['end'] for w in r.get('asr_words') or [r])]
        if not touched:
            continue
        record['checked'] += 1
        language = heard_language(unit)
        if language is None:
            record['unconfirmed'] += 1
            continue
        wrong = [r for r in touched if not same_language(r.get('source_language') or '', language)]
        if not wrong:
            record['confirmed'] += 1
            continue
        record['conflict'] += 1
        for row in wrong:
            row.update(source_unclear=True, local_language_conflict=dict(
                start=a, end=b, language=language, forced_language=unit.get('forced_language')))
        low, high = unit.get('context_start', a), unit.get('context_end', b)
        whole = near == wrong and all(low <= r['start'] < r['end'] <= high for r in wrong)
        item = dict(start=a, end=b, first_sample=samples(a), stop_sample=samples(b), language=language, speaker=None,
                    strict_ms=round((b - a) * 1000), status='pending' if whole else 'mixed_row', hint=False,
                    forced_language=unit.get('forced_language'), owner=[low, high])
        found.append((item, wrong))
    return found


def covers(new, old):
    words = [w for r in new for w in r.get('asr_words') or ()]
    return all(any(n['start'] - .15 < w['end'] and w['start'] < n['end'] + .15 for n in words)
               for r in old for w in r.get('asr_words') or [r])


def priority(item):
    known = 1 if item.get('language') and not item.get('local_check') else 0
    return (3 if item['hint'] else 2 if item.get('forced_language') else known), item['strict_ms']


def recover(worker, job, media, models, device, audio, routing, rows, plan, folder, total):
    items = residuals(routing, rows, plan.get('readings', ()), total)
    limit = capacity(job, plan, total)
    stats = plan.setdefault('budgets', {})['residual'] = {}
    first_reading = len(plan.get('readings', ()))
    stale = plan.get('execution_device', device) != device or routing.get(
        'audio_sha256', plan.get('audio_sha256')
    ) != plan.get('audio_sha256')
    ready = []
    for item in items:
        if item['status'] != 'pending' and not item.get('local_check'):
            continue
        if stale:
            item['status'] = 'wrong_source'
            continue
        if item.get('local_check'):
            a, b = item['start'], item['end']
            if b - a <= RETRY_WINDOW_SECONDS and not edges._touches_blocked([(a, b)], edges.blocked_spans(plan)):
                item['status'] = 'pending'
                ready.append(item)
            continue
        region, reason = region_for(item, routing, plan, total)
        if reason:
            item['status'] = reason
        else:
            ready.append(item)
    forced = {}
    for item, replaced in [] if stale else forced_conflicts(routing, rows, plan):
        items.append(item)
        forced[id(item)] = replaced
        if item['status'] == 'pending':
            ready.append(item)
    items.sort(key=lambda i: (i['start'], i['end']))
    selected = distribute(ready, limit, stats, risk=priority, total=total)
    chosen = {id(i) for i in selected}

    queue = [*selected, *sorted((i for i in ready if id(i) not in chosen), key=priority, reverse=True)]
    used = 0

    def others(item):
        replaced = {id(r) for r in forced.get(id(item), ())}
        return [r for r in rows if id(r) not in replaced] if replaced else rows
    from spanish_reader import _speech_maps

    maps, failed = _speech_maps(routing), set()
    # Prefer first reads over expansions. Keep all existing requests and models on their selected route.
    for extended in (False, True):
        for item in queue:


            if (not extended and item['status'] != 'pending') or (
                    extended and item['status'] not in ('fragment', 'witness_window_edge')):
                continue
            if used >= limit or not free(item, others(item)):
                if not extended:
                    item['status'] = 'budget_exhausted' if used >= limit else 'occupied'
                continue
            reserved = False
            if item.get('local_check') and not item['language']:
                worker.check_cancelled(job['id'])
                if (
                    worker.review_paused()
                    or not worker.REREAD_ENABLED
                    or not worker.QWEN_ASR_ENABLED
                    or not worker.QWEN_ASR_URL
                    or reread.witness_allowed(worker, device)
                    or bool(worker.cloud_base_url()) != str(device).startswith('cloud-')
                    or not memory_ready(device, models)
                ):
                    item['status'] = 'language_check_unavailable'
                    continue
                try:
                    for name in ('whisper-large-v3', 'qwen3-asr'):
                        worker.require_active_model(model_id=name)
                except (ModelPaused, ModelStatusUnknown):
                    item['status'] = 'language_check_unavailable'
                    continue
                if not edges.reserve_window(job, total):
                    item['status'] = 'budget_exhausted'
                    continue
                used += 1
                reserved = True
                item['window_id'] = used
                item['language_window'] = list(local_window(item, routing, plan, total))
                item['language'] = local_language(worker, job, models, device, audio, item, folder)
                if not item['language']:
                    item['status'] = 'language_check_unavailable' if item.get('language_failure') else 'unknown_language'
                    job['_edge_window_misses'] = job.get('_edge_window_misses', 0) + 1
                    continue
            place = dict(item, start=item['owner'][0], end=item['owner'][1]) if item.get('owner') else item
            region, reason = region_for(place, routing, plan, total, extended)
            if region and item.get('local_check'):
                x, y = item['language_window']
                region.update(start=x, end=y, context=[round(item['start'] - x, 6), round(y - item['end'], 6)],
                              expected_sha256=item['language_sha256'])
            if extended and region and item.get('window') == [region['start'], region['end']]:
                continue
            worker.check_cancelled(job['id'])
            reason = reason or unavailable(worker, device, region, models)
            if not reason and region['reader']['id'] in failed:
                reason = 'reader_unavailable'  # H5: a reader that failed is not loaded again in this optional pass
            if reason:
                item['status'] = reason
                if reserved:
                    job['_edge_window_misses'] = job.get('_edge_window_misses', 0) + 1
                continue
            if not reserved:
                if not edges.reserve_window(job, total):
                    item['status'] = 'budget_exhausted'
                    continue
                used += 1
            item.update(window=[region['start'], region['end']], window_id=used)
            from speech_risks import strict_spans

            region['strict_intervals'] = [
                (x / RATE, y / RATE)
                for x, y in strict_spans(routing.get('strict_speech') or (), total)
                if x / RATE < item['end'] and item['start'] < y / RATE
            ]
            region['voice_maps'] = maps
            present = others(item)
            before = {id(r) for r in present}
            item['status'] = read(worker, job, media, models, device, audio, present, plan, folder, region, used)
            if present is not rows and item['status'] == 'inserted':
                replaced, new = forced[id(item)], [r for r in present if id(r) not in before]
                if covers(new, replaced):
                    plan['forced_language']['replaced'].extend(dict(r) for r in replaced)
                    rows[:] = present
                else:
                    item['status'] = 'partial_replacement'
                    for record in plan.get('readings', ())[-1:]:
                        record.update(status='rejected', risk_status='partial_replacement', rows=[])
            if item['status'] in ('model_error', 'model_timeout', 'model_memory', 'model_paused'):
                failed.add(region['reader']['id'])
            if item['status'] != 'inserted':
                job['_edge_window_misses'] = job.get('_edge_window_misses', 0) + 1
    for item in items:
        if item['status'] == 'pending':
            item['status'] = 'budget_exhausted'

    entry = lambda i, reason: dict(start=i['start'], end=i['end'], language=i['language'], speaker=speaker(i), reason=reason)
    stats.update(possible=len(items), selected=sum('window_id' in i for i in items), performed=used,
                 recovered=sum(i['status'] == 'inserted' for i in items),
                 skipped=[entry(i, 'budget') for i in items if i['status'] == 'budget_exhausted'],
                 excluded=[entry(i, i['status']) for i in items if 'window_id' not in i and i['status'] != 'budget_exhausted'],
                 parts=track_parts(items, {id(i) for i in items if 'window_id' in i}, total) if total else [])
    counts = Counter(i['status'] for i in items)
    details = sorted(items, key=lambda i: 'window_id' not in i)[: edges.DETAIL_LIMIT]
    attempts = plan.get('readings', ())[first_reading:]
    number = getattr(getattr(worker, 'MODEL_JOB', None), 'attempt', None)
    counters = dict(
        confirmed=sum(bool(r.get('confirmed_by')) for r in attempts if r.get('risk_status') == 'inserted'),
        reads=len(attempts),
        misses=used - counts['inserted'],
        unverified=sum(
            counts[k]
            for k in (
                'no_independent_witness',
                'invalid_witness',
                'unverified_witness',
                'invalid_witness_times',
                'witness_outside_gap',
                'witness_window_edge',
                'model_error',
                'model_timeout',
                'model_memory',
                'model_paused',
            )
        ),
        rejected=counts['disagreement'] + counts['unsupported_words'] + counts['wrong_source'],
        occupied=counts['occupied'],
        unknown=counts['unknown_language'],
        exhausted=counts['budget_exhausted'],
    )
    report = dict(
        version=1,
        sample_rate=RATE,
        track=job.get('audio_track'),
        attempt=number if type(number) is int else None,
        counters=counters,
        source_version=plan.get('audio_sha256'),
        found=len(items),
        selected=len(selected),
        windows=used,
        limit=limit,
        parts=stats['parts'],
        statuses=dict(counts),
        details=details,
        omitted=len(items) - len(details),
    )
    plan['residual_speech'] = report
    for key, value in dict(
        **counters,
        found=len(items),
        selected=len(selected),
        windows=used,
        inserted=counts['inserted'],
        open=len(items) - counts['inserted'],
        hints=sum(i['hint'] for i in items),
        omitted=report['omitted'],
    ).items():
        performance.add('risk_' + key, value)
    return report


def record_export(job, key, visible, owners, matched):
    report = (job.get('language_reader_plan') or {}).get('residual_speech')
    if not report:
        return
    shown = {i for ids in owners for i in ids}
    rows = {r['id']: r for r in visible}
    windows = {}
    for entry in report.get('insertions', ()):
        row = rows.get(entry['id'], {})
        words = row.get('asr_words') or ()
        good = bool(
            matched
            and words
            and entry['id'] in shown
            and row.get(key, '').strip()
            and row.get('risk_gap_578') == entry['window_id']
            and words[0]['start'] == entry['start']
            and words[-1]['end'] == entry['end']
            and hashlib.sha256(row['source'].encode()).hexdigest() == entry['source_version']
        )
        windows.setdefault(entry['window_id'], []).append(good)
    done = sorted(k for k, v in windows.items() if all(v))
    count = report['statuses'].get('inserted', 0)
    target = dict(exported=len(done), missing=max(0, count - len(done)), windows=done)
    report.setdefault('targets', {})[key] = target
    for name in ('exported', 'missing'):
        performance.add('risk_' + key + '_' + name, target[name])
