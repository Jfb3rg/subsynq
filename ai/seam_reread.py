import copy
from pathlib import Path

CONTEXT_SECONDS = 2.0
SAMPLE_RATE = 16000
OPEN = ('seam_conflict', 'seam_unmatched')
MOVED_SECONDS = .6
OUTCOME_KEYS = ('status', 'rows', 'reading', 'timed_reading', 'audio_sha256', 'local_timing', 'error', 'reading_id')


def allowed(worker):
    return getattr(worker, 'STANDARD_PIPELINE', False) is True and getattr(worker, 'UNREAD_SPEECH_ENABLED', False) is True


def blocked_reader(name):
    from specialist_reread import _blocked
    return _blocked(name)


def _sides(records, event):
    boundary = event['boundary']
    timed = [r for r in records if r.get('status') == 'timed' and not r.get('alternative_only')]
    left = next((r for r in timed if abs(r.get('owner_end', -1) - boundary) < 1e-6 and r['reader']['id'] == event['left_reader']), None)
    right = next((r for r in timed if r is not left and abs(r.get('owner_start', -1) - boundary) < 1e-6
                  and r['reader']['id'] == event['right_reader']), None)
    return left, right


def versions(records, events):
    from region_routing import _mid, _seam_words
    left, right = _sides(records, events[0])
    if left is None or right is None:
        return None
    spans = [(e['start'], e['end']) for e in events] + [tuple(e['rival_span']) for e in events if e.get('rival_span')]
    a, b = min(s[0] for s in spans), max(s[1] for s in spans)
    everything = _seam_words(left), _seam_words(right)
    for _ in range(2):
        heard = [[w for w in words if a <= _mid(w) <= b] for words in everything]
        found = [w for words in heard for w in words]
        a, b = min([a, *(w['start'] for w in found)]), max([b, *(w['end'] for w in found)])
    return left, right, heard[0], heard[1], (a, b)


def same_words(first, second):
    from region_routing import _written_same
    return len(first) == len(second) and all(_written_same(a, b) for a, b in zip(first, second))


def apply(records, rows, events, winner):
    import region_routing as routing
    found = versions(records, events)
    if found is None:
        return 'readings_missing'
    left, right, lw, rw, _ = found
    saved = [(r, list(r['rows'])) for r in records if r.get('rows') is not None]
    contents = [(row, copy.deepcopy(row)) for row in {id(x): x for x in [*rows, *(x for _, own in saved for x in own)]}.values()]
    order = list(rows)
    owner, words = (left, lw) if winner == 'left' else (right, rw)
    other, losing = (right, rw) if winner == 'left' else (left, lw)
    reason = None
    for word in losing:
        if routing._find(other.get('rows') or [], word)[0] is not None:
            reason = reason or routing._remove(other, rows, word)

    for word in (words if winner == 'left' else reversed(words)):
        if routing._find(owner.get('rows') or [], word)[0] is None:
            reason = reason or routing._insert(owner, rows, word, winner == 'right')
    if reason:
        rows[:] = order
        for record, own in saved:
            record['rows'] = own
        for row, before in contents:
            row.clear()
            row.update(before)
        return reason
    if any(e.get('kind') == 'value' for e in events):
        for word in words:
            row, _ = routing._find(owner.get('rows') or [], word)
            if row is not None:
                row.pop('source_unclear', None)
    return None


def _moved(records, event):
    from region_routing import _mid, _seam_words, _written_same
    left, right = _sides(records, event)
    owner = right if event.get('side') == 'left' else left
    middle = (event['start'] + event['end']) / 2
    return owner is not None and any(_written_same(w, {**event, 'language': w.get('language')}) and abs(_mid(w) - middle) <= MOVED_SECONDS
                                     for w in _seam_words(owner))


def _cut(records, event):
    left, right = _sides(records, event)
    own = left if event.get('side') == 'left' else right
    return own is None or event['start'] < own['start'] + .1 or event['end'] > own['end'] - .1


def _read(worker, job, media, models, device, audio, records, events, plan, folder, index):
    from language_readers import timed_rows
    from region_routing import _voices
    from reader_timing import align_result
    import unread_speech
    from speech_intervals import SPEAKER_CARRIED, speaker, speaker_scope
    left, right, lw, rw, (a, b) = versions(records, events)
    region = {k: v for k, v in left.items() if k not in OUTCOME_KEYS}
    voices = [{'speaker': speaker(r), '_scope': speaker_scope(r), 'track': r.get('track'), 'channel': r.get('channel')} for r in (left, right)]
    if _voices(*voices) not in ('same', 'unlabelled'):
        for key in SPEAKER_CARRIED:
            region.pop(key, None)
    region.update(start=max(left['start'], round((a - CONTEXT_SECONDS) * SAMPLE_RATE) / SAMPLE_RATE),
                  end=min(right['end'], round((b + CONTEXT_SECONDS) * SAMPLE_RATE) / SAMPLE_RATE),
                  owner_start=a, owner_end=b, allow_empty_specialist=True)
    clip = Path(folder) / f'seam-{index}.wav'
    record = {**region, 'second_reading': True, 'status': 'rejected', 'rows': []}
    plan.setdefault('seam_rereads', []).append(record)
    try:
        record['reading'] = worker.read_language_region(job, media, models, device, region, clip, pcm_source=audio)
        reading = record['timed_reading'] = align_result(worker, job, models, device, region, clip, record['reading'], isolate=False)
        heard = timed_rows(reading, region)
    finally:
        models.release_whisper()
        models.release_qwen()
        worker.release_cloud_gpu_memory()
    record['status'] = 'timed'
    words = [w for row in heard for w in row['asr_words']]
    if not words:
        return None, 'not_heard'
    winner = next((side for side, version in (('left', lw), ('right', rw)) if same_words(words, version)), None)
    if winner is None:
        return None, 'third_reading'
    region.update(owner_start=min(a, words[0]['start']), owner_end=max(b, words[-1]['end']))
    reason = unread_speech.confirm_gap(worker, job, device, clip, region, heard)
    if reason:
        return None, reason
    record['rows'] = heard
    return winner, 'confirmed'


def settle(worker, job, media, models, device, audio, records, rows, plan, folder, total):
    import standard_edges
    from optional_steps import FAILURES, failure_code
    records = list(records)
    everything = plan.get('seam_joins') or []
    groups = {}
    for event in everything:
        if event.get('status') in OPEN and event.get('reread'):
            if event['status'] == 'seam_unmatched':
                event['reread_status'] = 'moved' if _moved(records, event) else 'cut_by_clip' if _cut(records, event) else None
                if event['reread_status']:
                    continue
            groups.setdefault((event['boundary'], event['left_reader'], event['right_reader']), []).append(event)

    ordered = sorted(groups.values(), key=lambda g: (all(e['status'] == 'seam_unmatched' for e in g), g[0]['boundary']))
    limit, reads = max(1, standard_edges.budget(total) // 2), 0
    failed = set()
    for index, events in enumerate(ordered):
        left, right = _sides(records, events[0])
        winner = None
        if left is None or right is None:
            status = 'readings_missing'
        elif left.get('language') != right.get('language'):
            status = 'language_differs'
        elif left['reader'].get('id') != right['reader'].get('id') or left.get('generalist') or right.get('generalist'):
            status = 'reader_differs'
        elif not allowed(worker):
            status = 'reread_off'
        elif blocked_reader(left['reader']['id']) or left['reader']['id'] in failed:
            status = 'model_unavailable'
        elif reads >= limit or not standard_edges.reserve_window(job, total):
            status = 'window_budget_reached'
        else:
            reads += 1

            mine = {id(e) for e in events}
            forbidden = plan.get('boundary_forbidden')
            plan['seam_joins'] = [e for e in everything if id(e) not in mine]
            plan['boundary_forbidden'] = []
            try:
                worker.check_cancelled(job['id'])
                winner, status = _read(worker, job, media, models, device, audio, records, events, plan, folder, index)
            except (ValueError, worker.SourceQualityError):
                status = 'rejected'
            except FAILURES as error:
                status = failure_code(worker, error)
                failed.add(left['reader']['id'])
            finally:
                plan['seam_joins'] = everything
                if forbidden is None:
                    plan.pop('boundary_forbidden', None)
                else:
                    plan['boundary_forbidden'] = forbidden
            if winner:
                reason = apply(records, rows, events, winner)
                if reason:
                    winner, status = None, 'placement_unverified'
            if not winner:
                job['_edge_window_misses'] = job.get('_edge_window_misses', 0) + 1
        for event in events:
            event['reread_status'] = status
            if winner:
                event.update(status='seam_resolved', resolved=winner)
                event.pop('reread', None)
    return everything


def open_conflicts(job, rows):
    plan = job.get('language_reader_plan') or {}
    groups = {}
    for event in plan.get('seam_joins') or []:
        if not isinstance(event, dict) or event.get('status') not in OPEN or not event.get('reread'):
            continue
        if event['status'] == 'seam_unmatched' and event.get('reread_status') in ('moved', 'cut_by_clip', 'not_heard'):
            continue
        groups.setdefault((event['boundary'], event.get('left_reader'), event.get('right_reader')), []).append(event)
    result = []
    for events in groups.values():
        start, end = min(e['start'] for e in events), max(e['end'] for e in events)
        near = [r for r in rows if r['start'] < end and start < r['end']]
        if not near:
            before = max((r for r in rows if r['end'] <= start), key=lambda r: r['end'], default=None)
            after = min((r for r in rows if r['start'] >= end), key=lambda r: r['start'], default=None)
            near = [r for r in (before, after) if r is not None]
        if not near:
            continue
        said = list(dict.fromkeys(t for e in sorted(events, key=lambda e: e['start']) for t in (e['text'], *e.get('rival', ()))))
        quoted = ' / '.join(f'”{t}”' for t in said)
        if any(e['status'] == 'seam_conflict' for e in events):
            reason = f'Två avlyssningar av repliken skiljer sig på ett ord där två ljudfönster möts: {quoted}. Skillnaden kunde inte avgöras.'
        else:
            reason = f'Två avlyssningar av repliken skiljer sig på ett ord där två ljudfönster möts: bara den ena hörde {quoted}. Ordet lades inte till.'
        result.append({'ids': list(dict.fromkeys(r['id'] for r in near)), 'start': start, 'end': end, 'reason': reason})
    return result


def add_entries(job, rows, doubtful, confirmed=()):
    by_id = {}
    for row in rows:
        by_id.setdefault(row['id'], row)
    for conflict in open_conflicts(job, rows):
        if any(by_id[i]['start'] <= conflict['start'] and conflict['end'] <= by_id[i]['end'] for i in conflict['ids'] if i in confirmed):
            continue
        entry = next((e for e in doubtful if e['id'] in conflict['ids']), None)
        if entry is None:
            row = by_id[conflict['ids'][0]]
            entry = {'id': row['id'], 'start': row['start'], 'end': row['end'], 'source': row['source'], 'sv': row.get('sv', '')}
            doubtful.append(entry)
        entry['reason'] = ' '.join(filter(None, (entry.get('reason'), conflict['reason'])))
        entry['seam_rows'] = sorted({*entry.get('seam_rows', ()), *conflict['ids']})
    return doubtful
