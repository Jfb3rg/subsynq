from pathlib import Path

import boundary_words
import gap_ledger
from language_readers import offsets_hold, refresh_text_offsets, timed_rows
from reader_timing import align_result, isolate_untimed
from language_regions import fitting_rows, unread_speech_regions
from source_judge import complete_cut_off_rows
from translation_qa import source_is_cut_off
import unread_reuse

SHARED_WORD_SECONDS = .25
MINIMUM_CLIP_SECONDS = .1


def timed_completion(fragment, candidates, rows):
    earlier = max((r for r in rows if r['end'] <= fragment['start']), key=lambda r: r['end'], default=None)
    later = min((r for r in rows if r['start'] >= fragment['end']), key=lambda r: r['start'], default=None)
    options = {r['source']: r for r in candidates if not source_is_cut_off([r], 0)}
    original = {**fragment, 'id': -1, 'alternatives': [
        {'text': text, 'completion_span': {'start': r['start'], 'end': r['end']}}
        for text, r in options.items()]}
    _, completed = complete_cut_off_rows([r for r in (earlier, original, later) if r is not None])
    return options[completed[0]['to']] if completed else None


def anchored_rows(dropped, taken):
    from source_units import comparison
    result, reasons = [], []
    for row in dropped:
        words, start, end = row.get('asr_words') or [], row['start'], row['end']
        near = [r for r in taken if r['end'] > start - SHARED_WORD_SECONDS and r['start'] < end + SHARED_WORD_SECONDS]
        if not words or not offsets_hold(row):
            reasons.append('unknown_text_position')
            continue
        if any(not r.get('asr_words') for r in near):
            reasons.append('neighbour_untimed')
            continue
        theirs = sorted((w for r in near for w in r['asr_words']), key=lambda w: (w['start'], w['end']))
        middle, used, runs, fresh, reason = (lambda w: (w['start'] + w['end']) / 2), set(), [], True, None
        for word in words:
            same = [w for w in theirs if id(w) not in used and comparison(w['text']) and comparison(w['text']) == comparison(word['text'])
                    and (max(w['start'], word['start']) < min(w['end'], word['end'])
                         or abs(middle(w) - middle(word)) <= SHARED_WORD_SECONDS)]
            if same:
                used.add(id(min(same, key=lambda w: abs(middle(w) - middle(word)))))
                fresh = True
            elif any(max(w['start'], word['start']) < min(w['end'], word['end']) for w in theirs):
                reason = 'neighbour_disagrees'
                break
            else:
                if fresh:
                    runs.append([])
                runs[-1].append(word)
                fresh = False
        if reason is None and not runs:
            reason = 'already_present'
        if reason is None and any(w['end'] <= w['start'] for run in runs for w in run):
            reason = 'no_own_anchor'
        new = [] if reason else [_part_of(row, run) for run in runs]
        if new:
            fit, crowded = fitting_rows(new, [*taken, *result])
            if crowded:
                new, reason = [], 'no_room'
        result.extend(new)
        if reason:
            reasons.append(reason)
    return result, reasons


def _part_of(row, words):
    import hashlib
    text = row['source'][words[0]['source_start']:words[-1]['source_end']]
    part = {**row, 'source': text, 'start': round(words[0]['start'], 3), 'end': round(words[-1]['end'], 3),
            'asr_words': [dict(w) for w in words], 'shared_words_left_to_neighbour': len(row['asr_words']) - len(words)}
    part['asr_source_sha256'] = hashlib.sha256(text.encode('utf-8')).hexdigest()
    return refresh_text_offsets(part)


def read_unread_speech(worker, job, media, models, device, audio, units, rows, plan, folder, total):
    fallback_by_language = {
        region['language']: {key: region[key] for key in ('reader', 'generalist', 'allowed_languages', 'missing_specialist', 'missing_pack')
                             if key in region}
        for region in plan.get('regions', []) if region.get('missing_specialist') or region.get('missing_pack')
    }
    stats = plan.setdefault('budgets', {})['unread'] = {}
    ledger = gap_ledger.Ledger(plan)
    with gap_ledger.phase((gap_ledger.source_identity(plan), 'unread_selection')) as cache:
        regions = unread_speech_regions(units, rows, total, fallback_by_language, stats=stats, index_cache=cache)
    ledger.selection(regions)
    summary = {'regions': len(regions), 'seconds': round(sum(region['end'] - region['start'] for region in regions), 1),
               'rows': 0, 'empty': 0, 'rejected': 0, 'dropped_overlapping': 0,
               'english_unread': [], 'specialist_unread': [],
               'long_retries': 0, 'long_recovered': 0}
    plan['second_reading'] = summary
    proposals = []

    with unread_reuse.unread_pass(worker, models, job, device, plan, units, regions) as run:
        for index, region in enumerate(regions):
            stats['performed'] += 1
            attempts = [region]
            if region.get('long_context'):
                start, end = region['long_context']
                attempts.append({**region, 'start': start, 'end': end, 'extended_context': True})
            run.plan_region(attempts)
            kept = []
            open_reason = None
            fragment = None
            proposal = None
            for position, attempt in enumerate(attempts):
                worker.check_cancelled(job['id'])
                extended = attempt.get('extended_context', False)
                if extended:
                    summary['long_retries'] += 1
                entry = run.predict(index, region, attempt, rows)      # never steers the run
                record = {**attempt, 'second_reading': True}
                plan['readings'].append(record)
                clip = Path(folder) / (f'unread-{index}-context.wav' if extended else f'unread-{index}.wav')
                label = attempt['reader']['label']
                action = 'läser med längre sammanhang' if extended else 'läser tal som saknar text'
                ok = False
                measured = ledger.begin('unread', attempt, extended=extended)
                try:
                    worker.update_job(job['id'], 'transcribing', 46 + int(10 * index / len(regions)),
                                      f'{label} {action} · stycke {index + 1} av {len(regions)}', model=label)
                    run.begin()
                    record['reading'] = worker.read_language_region(job, media, models, device, attempt, clip, pcm_source=audio)
                    run.read_done(attempt)
                    edges = {}
                    try:
                        reading = align_result(worker, job, models, device, attempt, clip, record['reading'])
                        decoded = timed_rows(reading, attempt, edges=edges)
                    except ValueError as error:

                        reading = isolate_untimed(job, attempt, record['reading'], getattr(error, 'partial', None))
                        if reading is None:
                            raise
                        decoded = timed_rows(reading, attempt, edges=edges)
                    if decoded:
                        worker.validate_episode_segments(decoded)
                    ok = True
                except (ValueError, worker.SourceQualityError) as error:
                    record.update(status='rejected', error=str(error))
                    ledger.end(measured, outcome='rejected')
                    summary['rejected'] += 1
                    run.observe(entry, 'rejected')
                    continue
                finally:
                    run.after(ok)       # off, or any failure: release Whisper, Qwen and cloud memory now
                decisions = []
                candidates, dropped = fitting_rows(decoded, rows, decisions=decisions)
                if decisions:
                    record['overlap_rechecks'] = decisions[:64]
                rechecking = any(c.get('overlap_recheck') for c in candidates)
                if rechecking:
                    import standard_edges
                    # End a possible reuse sequence before loading any independent reader.
                    run.settle(attempt, False, None)
                    if dropped or not standard_edges.reserve_window(job, total, at=attempt['owner_start']):
                        reason = 'partial_overlap' if dropped else 'window_budget_reached'
                    else:
                        reason = confirm_gap(worker, job, device, clip, attempt, candidates)
                        if reason:
                            job['_edge_window_misses'] = job.get('_edge_window_misses', 0) + 1
                    record['overlap_confirmation'] = reason or 'verified'
                    if reason:
                        candidates, dropped = [], list(decoded)
                elif dropped:
                    anchored, reasons = anchored_rows(dropped, [*rows, *candidates])
                    record['gap_anchors'] = dict(dropped=len(dropped), added=len(anchored), reasons=reasons)
                    candidates = sorted([*candidates, *anchored], key=lambda r: (r['start'], r['end']))
                    if reasons:
                        open_reason = reasons[0]
                summary['dropped_overlapping'] += len(dropped)
                if not decoded:
                    summary['empty'] += 1
                record.update(status='timed', rows=candidates, timed_reading=reading)
                ledger.end(measured, outcome='timed' if decoded else 'empty')
                if fragment is not None:
                    from source_judge import fragment_comparison
                    verdict = fragment_comparison(fragment,candidates)
                    record['fragment_verdict'] = verdict
                    if verdict == 'conflict':
                        fragment.update(source_context_conflict=True, source_unclear=True)
                        summary['conflicts'] = summary.get('conflicts',0) + 1
                    completion = timed_completion(fragment,candidates,rows) if verdict=='possible_completion' else None
                    kept = [completion] if completion else []
                    record['fragment_completed'] = bool(completion)
                elif (not extended and not region.get('generalist') and len(candidates) == 1
                      and source_is_cut_off(candidates, 0)):
                    fragment = {**candidates[0], 'source_retry_fragment': candidates[0]['source']}
                    record['fragment_held'] = True
                else:
                    kept = candidates
                if edges.get('prefix') or edges.get('suffix'):
                    # Only a reading whose own rows were kept unchanged and whole can widen them; any other path is reported, never extended.
                    reason = ('fragment_path' if fragment is not None or kept is not candidates
                              else 'rows_dropped_on_overlap' if dropped else None)
                    proposal = {'key': f'unread-{index}', 'region': attempt, 'reading': reading, 'edges': edges,
                                'rows': kept if reason is None else [], 'extendable': reason is None,
                                **({'not_extendable_reason': reason} if reason else {})}
                else:
                    proposal = None
                run.observe(entry, 'timed', decoded=decoded, kept=kept, dropped=dropped, edges=edges,
                            fragment=bool(record.get('fragment_held')), reading=reading)
                # Part 5: only now is the next permitted attempt known; offer the weights to exactly that one or release.
                if not kept and position + 1 < len(attempts):
                    follow = attempts[position + 1]
                else:
                    follow = regions[index + 1] if index + 1 < len(regions) else None
                if not rechecking:
                    run.settle(attempt, reading is record['reading'], follow)
                if kept:
                    if extended:
                        summary['long_recovered'] += 1
                    break
            if fragment is not None and not kept:
                fragment['source_unclear'] = True
                kept = [fragment]
                summary['open_fragments'] = summary.get('open_fragments',0) + 1
            if proposal is not None and (kept or not proposal['extendable']):
                proposals.append(proposal)
            rows.extend(kept)
            ledger.added('unread', sum(len(row.get('asr_words') or ()) or 1 for row in kept))
            summary['rows'] += len(kept)
            stats['recovered'] += bool(kept) and not any(r.get('source_retry_fragment') for r in kept)
            if not kept:
                language = region['language']
                kind = 'english_unread' if language == 'en' else 'specialist_unread'
                summary[kind].append({'start': region['owner_start'], 'end': region['owner_end'], 'kind': kind,
                                      **({'language': language, 'reader': region['reader']['label']} if language != 'en' else {}),
                                      **({'reason': open_reason} if open_reason else {})})
        if proposals:
            resolve_boundaries(worker, proposals, units, rows, plan, summary, regions)

    summary['edge_gaps'] = read_edge_gaps(worker, job, media, models, device, audio, units, rows, plan, folder, total)
    rows.sort(key=lambda row: (row['start'], row['end']))
    ledger.findings('unread', len(summary['english_unread']) + len(summary['specialist_unread'])
                    + (summary.get('boundary') or {}).get('unresolved', 0))
    ledger.publish('unread')
    return summary


def resolve_boundaries(worker, proposals, units, rows, plan, summary, regions=()):
    owners = [window for window in (plan.get('windows') or plan.get('regions') or [])
              if isinstance(window, dict) and not window.get('alternative_only')]
    owners += [{**region, '_key': f'unread-{i}'} for i, region in enumerate(regions)]
    new_rows, report = boundary_words.resolve(proposals, rows, units=units, owners=owners,
                                              forbidden=plan.get('boundary_forbidden') or (),
                                              validate=worker.validate_episode_segments)
    rows[:] = new_rows
    added = report['recovered_words']
    summary['boundary'] = {'method': report['method'], 'proposals': len(proposals), 'extended': report['extended'],
                           'recovered_words': added, 'unresolved': len(report['findings']),
                           'decisions': report['decisions']}
    plan['boundary_findings'] = boundary_words.merge_findings(plan.get('boundary_findings') or [], report['findings'])
    return report


def confirm_gap(worker, job, device, clip, region, candidates):
    import hashlib
    import tempfile
    import standard_edges as edges
    import specialist_reread as reread
    from model_families import family
    selected = region['reader']['id']
    language = region['language']
    if worker.review_paused() or reread._blocked(selected):
        return 'reader_paused'
    a, b = region['start'], region['end']
    blocked = edges.blocked_spans(job.get('language_reader_plan') or {})
    words = [w for row in candidates for w in row.get('asr_words') or ()]
    seq = edges._tokens(' '.join(row['source'] for row in candidates))
    if (not seq or not words or not edges._valid_words(words)
            or any(row.get('source_language') != language or row.get('source_reader') != selected for row in candidates)
            or edges._tokens(' '.join(w['text'] for w in words)) != seq
            or any(x['end'] > y['start'] for x, y in zip(words, words[1:]))
            or any(not (region.get('owner_start', a) <= w['start'] < w['end'] <= region.get('owner_end', b)) for w in words)
            or edges._touches_blocked([(w['start'], w['end']) for w in words], blocked)):
        return 'unsupported_words'
    if not clip.is_file():
        return 'missing_clip'
    if b-a < MINIMUM_CLIP_SECONDS:
        return 'too_short_clip'             # B4: too little audio is not a missing file
    # The witness gets exactly the clip that was read; its length never decides whether the file exists.
    row = dict(id=None, start=a, end=b, source='', source_language=language)
    row.update(_require_witness_times=True, _exact_clip=True)
    from optional_steps import FAILURES, failure_code
    proof, failed, state = False, [], {}

    def technical(name, reason):
        # B5: a reader that failed technically has said nothing. The next allowed reader answers within the same window.
        failed.append(reason)
        region.setdefault('witness_failures', []).append(dict(reader=name, reason=reason))

    try:
        with tempfile.TemporaryDirectory(prefix='subsynq-gap-') as folder:
            digest = hashlib.sha256(clip.read_bytes()).hexdigest()
            reread.clip_path(job, row, folder).symlink_to(clip.resolve())
            for name in (reread.SECOND_READER['id'], 'qwen3-asr'):
                if family(name) == family(selected):
                    continue
                if region.get('risk_gap') and (name not in region.get('witnesses',()) or reread._blocked(name)):
                    continue
                worker.check_cancelled(job['id'])
                try:
                    if region.get('risk_gap'):
                        worker.require_active_model(model_id=name)
                    try:
                        result = (reread.qwen_reading(worker, job, row, device, folder, timed=True) if name == 'qwen3-asr'
                                  else reread.second_reading(worker, job, row, device, folder, state))
                    finally:
                        if state.get('model') is not None:
                            reread.unload_witness(state.pop('model'), device)
                except FAILURES as error:
                    technical(name, failure_code(worker, error))
                    continue
                if not result or result.get('skip_status'):
                    continue
                witness = edges._witness(name, result, digest, language)
                if witness.get('error') == 'language_mismatch' and witness.get('text'):
                    return 'invalid_witness'            # heard as another language: a contradiction, not a failure
                if region.get('risk_gap') and (not result.get('language') or reread._blocked(name)):
                    technical(name, 'unverified_witness')
                    continue
                if not witness['valid'] or result.get('name') != name:
                    technical(name, 'invalid_witness')
                    continue
                heard = edges._count(edges._tokens(witness['text']), seq)
                if not heard:
                    return 'disagreement'
                # The same sequence elsewhere in the context must not confirm words in this gap.
                items = result.get('items')
                measured = [(token, w) for w in items or () if isinstance(w, dict)
                            for token in edges._tokens(str(w.get('text') or ''))]
                tokens = [t for t,w in measured]
                actual = [w for w in words for token in edges._tokens(w['text'])]
                if (not items or not edges._valid_words(items) or items[-1]['end'] > b-a
                        or any(x['end'] > y['start'] for x,y in zip(items,items[1:]))
                        or tokens != edges._tokens(witness['text']) or len(actual) != len(seq)):
                    if heard > 1:
                        return 'disagreement'
                    technical(name, 'invalid_witness_times')
                    continue


                low, high = region.get('owner_start',a), region.get('owner_end',b)
                inside, at_words, over_edge = 0, False, False
                for pos in range(len(tokens)-len(seq)+1):
                    if tokens[pos:pos+len(seq)] != seq:
                        continue
                    spans = [(a+timed['start'], a+timed['end']) for _, timed in measured[pos:pos+len(seq)]]
                    if edges._touches_blocked(spans, blocked):
                        continue
                    meets = all(max(x,own['start']) < min(y,own['end']) for own,(x,y) in zip(actual, spans))
                    if all(low <= x < y <= high for x,y in spans):
                        inside += 1
                        at_words = at_words or meets
                    else:
                        over_edge = over_edge or meets
                if inside > 1:
                    return 'disagreement'
                if not at_words:
                    return 'witness_window_edge' if over_edge and not inside else 'witness_outside_gap'
                if region.get('risk_gap'):
                    try:
                        worker.require_active_model(model_id=name)
                    except FAILURES as error:
                        technical(name, failure_code(worker, error))
                        continue
                    region.setdefault('confirmed_by',[]).append(name)
                proof = True
            worker.check_cancelled(job['id'])
            if worker.review_paused() or reread._blocked(selected):
                return 'reader_paused'
            return None if proof else failed[0] if failed else 'no_independent_witness'
    except FileNotFoundError:
        return 'missing_clip'
    finally:
        worker.release_cloud_gpu_memory()


def read_edge_gaps(worker, job, media, models, device, audio, units, rows, plan, folder, total):
    import standard_edges
    from specialist_reread import _blocked
    from optional_steps import FAILURES, failure_code
    failed = set()              # a reader that failed is not loaded again in this optional pass
    summary = {'method': standard_edges.METHOD, 'requests': 0, 'reads': 0, 'misses': 0, 'rows': 0, 'rendered': 0,
               'statuses': {}, 'overlap_rechecks': []}
    groups = standard_edges.gap_requests(job, plan, rows, units, total,
                                     readings=[r for r in plan.get('readings') or () if r.get('second_reading')])
    summary['requests'] = len(groups)
    blocked = standard_edges.blocked_spans(plan)

    order = list(enumerate(groups))
    left = max(0, standard_edges.budget(total) - job.get('_edge_windows_used', 0))
    if len(order) > left:
        from speech_intervals import distribute
        spread = distribute([dict(start=g['region']['start'], end=g['region']['end'], index=i) for i, g in order
                             if not _blocked(g['region']['reader']['id'])], left, {}, total=total)
        first = {item['index'] for item in spread}
        order.sort(key=lambda pair: (pair[0] not in first, pair[0]))
    for index, group in order:
        region = group['region']
        reader = region['reader']
        state = _blocked(reader['id']) or ('error' if reader['id'] in failed else None)
        if state:
            standard_edges.settle_gap(group, [], 'model_' + state)
            continue
        if not standard_edges.reserve_window(job, total):
            standard_edges.settle_gap(group, [], 'window_budget_reached')
            continue
        job.setdefault('_edge_gap_reads', []).append(list(group['request']))
        summary['reads'] += 1
        record = {**region, 'second_reading': True}
        plan.setdefault('readings', []).append(record)
        clip = Path(folder) / f'edge-gap-{index}.wav'
        decoded, status = [], 'timed'
        try:
            worker.check_cancelled(job['id'])
            worker.update_job(job['id'], 'transcribing', 56,
                              f"{reader['label']} läser tal vid avklippt gräns · {index + 1} av {len(groups)}", model=reader['label'])
            record['reading'] = worker.read_language_region(job, media, models, device, region, clip, pcm_source=audio)
            reading = align_result(worker, job, models, device, region, clip, record['reading'])
            decoded = timed_rows(reading, region)
            if decoded:
                worker.validate_episode_segments(decoded)
        except (ValueError, worker.SourceQualityError):
            status, decoded = 'rejected', []
        except FAILURES as error:
            status, decoded = failure_code(worker, error), []       # H5: the finding stays open, finished rows are kept
            failed.add(reader['id'])
        finally:
            models.release_whisper()
            models.release_qwen()
            worker.release_cloud_gpu_memory()
        record['status'] = 'timed' if status == 'timed' else 'rejected'
        clean = [row for row in decoded
                 if not standard_edges._touches_blocked([(w['start'], w['end']) for w in row.get('asr_words') or ()]
                                                    + [(row['start'], row['end'])], blocked)]
        if status == 'timed' and len(clean) != len(decoded):
            status = 'blocked_words'          # a reading that puts words over a seam delivers nothing from that gap
            clean = []
        decisions = []
        kept, dropped = fitting_rows(clean, rows, decisions=decisions)
        summary['overlap_rechecks'].extend(decisions[:8])
        if status == 'timed' and not decoded:
            status = 'empty'
        elif status == 'timed' and dropped:
            status, kept = 'dropped_overlap', []          # placement must be unambiguous: nothing of a partly fitting read
        if kept and status == 'timed':
            reason = confirm_gap(worker, job, device, clip, region, kept)
            if reason:
                status, kept = reason, []
        record['rows'] = kept
        if status != 'timed' or not kept:
            summary['misses'] += 1
            job['_edge_window_misses'] = job.get('_edge_window_misses', 0) + 1
        rows.extend(kept)
        summary['rows'] += len(kept)
        standard_edges.settle_gap(group, kept, status)
    for finding in plan.get('boundary_findings') or ():
        check = finding.get('gap_check') if isinstance(finding, dict) else None
        if isinstance(check, dict) and check.get('status'):
            summary['statuses'][check['status']] = summary['statuses'].get(check['status'], 0) + 1
    summary['rendered'] = summary['statuses'].get('rendered', 0)
    summary['overlap_rechecks'] = summary['overlap_rechecks'][:standard_edges.DETAIL_LIMIT]
    return summary
