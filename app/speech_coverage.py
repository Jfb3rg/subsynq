from collections import defaultdict
from speech_intervals import Index, bounds, compatible, speaker, subtract, union, word_spans


def detections(routing):
    # Preserve the original language map even if the second pass replaces an uncertain clip.
    units = [*routing.get('units', []), *routing.get('observed_switches', [])]
    evidence = Index(units)
    groups = defaultdict(list)
    detected = [
        routing.get(key) or []
        for key in ('speech', 'strict_speech', 'unconfirmed_observations', 'observed_switches')
    ]
    detected.append((routing.get('gap_check') or {}).get('units') or [])
    detected.append([r for r in units if r.get('vad_missed')])
    if not routing.get('strict_speech') and not routing.get('speech'):
        detected.append([r for r in units if r.get('strict_vad_speech') or r.get('vad_speech')])
    for records in detected:
        for item in records:
            if not (span := bounds(item)):
                continue
            start, end = span
            labels = list(evidence.overlapping(start, end))
            cuts = sorted({start, end, *(t for r in labels for t in bounds(r) if start < t < end)})
            for a, b in zip(cuts, cuts[1:]):
                active = [r for r in labels if r['start'] < b and r['end'] > a
                          and (speaker(item) is None or speaker(r) in (None, speaker(item)))]
                switches = [r for r in active if r.get('origin') == 'sensevoice-chinese']
                # Replace only the label of the speaker and language that
                # supplied the observation. A concurrent track stays intact.
                for unit in active or [{}]:
                    native = unit.get('origin') == 'sensevoice-chinese'
                    if item.get('origin') == 'sensevoice-chinese' and unit is not item:
                        continue
                    if native and speaker(item) is not None and speaker(unit) != speaker(item):
                        continue
                    language = unit.get('language') if native else item.get('language') or unit.get('language')
                    who = speaker(item) if speaker(item) is not None else speaker(unit)
                    if not native and any(sw.get('previous_language') == language
                                          and speaker(sw) == who for sw in switches):
                        continue
                    fallback = (unit.get('status') or item.get('status')) == 'generalist'
                    groups[language, who, fallback].append((a, b))
    return sorted(
        (
            dict(start=a, end=b, language=language, speaker=who,
                 **({'status': 'generalist'} if fallback else {}))
            for (language, who, fallback), spans in groups.items()
            for a, b in union(spans)
        ),
        key=lambda r: r['start'],
    )


def internal_speech(routing, regions):
    units = routing.get('units', [])
    observed = union(bounds(u) for u in units if bounds(u))
    primary = Index(r for r in regions if not r.get('alternative_only'))
    actual = union(bounds(s) for s in routing.get('strict_speech', []) if bounds(s))
    for start, end in subtract(actual, observed):
        for r in primary.overlapping(start, end):
            a, b = max(start, r['owner_start']), min(end, r['owner_end'])
            if b - a < 0.4 - 1e-8:
                continue
            yield dict(
                start=a,
                end=b,
                language=r['language'],
                status='candidate',
                basis='unmapped_strict_speech',
                **({'speaker': speaker(r)} if speaker(r) is not None else {}),
                strict_vad_speech=True,
                vad_speech=True,
            )


def attempts(plan):
    for key in (
        'readings',
        'complement_checks',
        'short_gap_checks',
        'unread_language_checks',
        'gap_word_checks',
        'weak_checks',
    ):
        for record in plan.get(key) or ():
            reader = record.get('reader') or {}
            name = reader.get('id') if isinstance(reader, dict) else reader
            for window in record.get('window_checks', []):
                if window.get('sent'):
                    yield dict(
                        start=window['start'],
                        end=window['end'],
                        language=record.get('language'),
                        reader=name,
                        speaker=speaker(record),
                        stage=key,
                        sent=True,
                        status=window.get('status', record.get('status', 'unknown')),
                    )
            status = record.get('status') or 'unknown'
            if status == 'timed' and not record.get('rows'):
                status = 'empty' if not (record.get('reading') or {}).get('text') else 'no_accepted_words'
            sent = 'reading' in record or record.get('sent') is True
            span = (record.get('reading') or {}).get('audio_window') or record
            yield dict(
                start=span.get('start', record.get('owner_start')),
                end=span.get('end', record.get('owner_end')),
                language=record.get('language'),
                speaker=speaker(record),
                sent=sent,
                reader=name,
                stage='unread' if record.get('second_reading') else key,
                status=status,
                reason=record.get('reason'),
                owner_start=record.get('owner_start'),
                owner_end=record.get('owner_end'),
            )
    for stage, stats in plan.get('budgets', {}).items():
        for gap in stats.get('excluded', []):
            reason = gap.get('reason')
            yield dict(**gap, stage=stage, sent=False,
                       status=reason if reason in ('overlap', 'missing_speech_support') else 'unavailable')
        for gap in stats.get('skipped', []):
            yield dict(**gap, stage=stage, sent=False, status='skipped')


def measured(rows):
    return Index(
        dict(start=a, end=b, language=r.get('source_language'), speaker=speaker(r), row_id=r.get('id'),
             source_reader=r.get('source_reader'),
             **({'routed_language': r['routed_language']} if 'routed_language' in r else {}))
        for r in rows
        if r.get('source')
        for a, b in word_spans(r)
    )


def _switch_margin(index, left, right, who):
    # Only a short space *between* retained words on the same voice can
    # straddle a language boundary. A lone short detection is still a gap.
    nearby = [r for r in index.overlapping(left-.18, right+.18) if speaker(r) == who]
    return any(0 <= after['start'] - before['end'] < .18 - 1e-8
               and before['language'] and after['language'] and before['language'] != after['language']
               for before in nearby if before['end'] <= left
               for after in nearby if after['start'] >= right)


def _reason(relevant, original, target, unavailable):
    refusal = next((r.get('reason') for r in relevant if r['stage'] == 'complement_checks'
                    and r['status'] == 'rejected' and r.get('reason')), None)
    if unavailable:
        return unavailable
    if original and target:
        return 'target_missing'
    if refusal:
        return refusal
    if any(r['status'] == 'overlap' for r in relevant):
        return 'overlap'
    if any(r['status'] == 'missing_speech_support' for r in relevant):
        return 'missing_speech_support'
    if any(r.get('reason') == 'budget' for r in relevant):
        return 'budget'
    if any(r['status'] in ('model_paused', 'model_unavailable', 'witness_unavailable', 'unavailable') for r in relevant):
        return 'unavailable'
    if any(r['status'] in ('rejected', 'source_rejected', 'timing_rejected') for r in relevant):
        return 'rejected'
    if any(r['status'] == 'empty' for r in relevant):
        return 'empty'
    return 'no_timed_words' if any(r['sent'] for r in relevant) else 'not_read'


def _responsible(call):
    a, b = call.get('owner_start'), call.get('owner_end')
    return (max(a, call['start']), min(b, call['end'])) if a is not None and b is not None else (call['start'], call['end'])


def _pieces(left, right, calls):
    owned = [(*_responsible(r), r) for r in calls]
    cuts = sorted({left, right, *(t for a, b, _ in owned for t in (a, b) if left < t < right)})
    return [(a, b, [r for x, y, r in owned if x < b and a < y]) for a, b in zip(cuts, cuts[1:])]


def recount_unread(plan, rows):
    summary = plan.get('second_reading') or {}
    words = measured(rows)
    for kind in ('english_unread', 'specialist_unread'):
        remaining = []
        for item in summary.get(kind) or ():
            language = item.get('language') or 'en'
            found = union((r['start'], r['end']) for r in words.overlapping(item['start'], item['end'])
                          if r.get('language') in (None, language))
            if not found:
                remaining.append(item)
                continue
            left = [(a, b) for a, b in subtract([(item['start'], item['end'])], found) if b - a >= 0.4 - 1e-8]
            remaining.extend({**item, 'start': a, 'end': b} for a, b in left)
            summary.setdefault('found_later', []).append(dict(start=item['start'], end=item['end'], kind=kind, remaining=left))
        if kind in summary:
            summary[kind] = remaining


def audit(routing, plan, source, target=None, exported=None, *, unavailable=None, track=None):
    readings = Index(attempts(plan))
    call_ids = {id(r): i for i, r in enumerate(readings.items)}
    transcript = measured(source)
    final = measured(r for r in (exported or []) if str(r.get(target) or '').strip()) if target else transcript
    gaps, intervals = [], []
    for detected in detections(routing):
        a, b = bounds(detected)

        def covered(index):
            return union(
                (max(a, r['start']), min(b, r['end'])) for r in index.overlapping(a, b) if compatible(detected, r)
            )

        words, retained = covered(transcript), covered(final)
        calls = [r for r in readings.overlapping(a, b) if compatible(detected, r)]
        sent = union((max(a, r['start']), min(b, r['end'])) for r in calls if r['sent'])
        interval = dict(
            **detected, audio=sent, transcript=words, retained=retained, attempts=[call_ids[id(r)] for r in calls]
        )
        intervals.append(interval)
        for left, right in subtract([(a, b)], retained):
            relevant = [r for r in calls if r['start'] < right and r['end'] > left]
            original = any(x < right and y > left for x, y in words)
            # Keep short spaces between two actual words separate from potential
            # lost speech. The saved trace still contains the exact samples and calls.
            if (not original and right - left < 0.18 - 1e-8 and
                    (a < left and right < b or _switch_margin(final, left, right, detected['speaker']))):
                interval.setdefault('between_words', []).append((left, right))
                continue
            parts = []
            for x, y, own in _pieces(left, right, relevant):
                piece = dict(reason=_reason(own, original, target, unavailable), attempts=[call_ids[id(r)] for r in own])
                if parts and {k: parts[-1][k] for k in piece} == piece:
                    parts[-1]['end'] = y
                else:
                    parts.append(dict(start=x, end=y, **piece))
            gaps.extend({**detected, **part, **({} if track is None else {'track': track})} for part in parts)
    return dict(target=target, intervals=intervals, gaps=gaps, attempts=readings.items)


def for_target(job, key, rows, *, unavailable=None):
    routing = job.get('language_routing') or {}
    if not routing:
        return
    plan = job.get('language_reader_plan') or {}
    source = job.get('_coverage_source', rows)
    # Layout can split, join or pad visible cues. The layout validator checks the complete
    # sequence, so look up the rows that actually supplied text before padding.
    original = job.get('_coverage_before_layout', {}).get(key, {})
    visible = [{**original.get(r.get('id'), r), key: r.get(key)} for r in rows]
    result = audit(routing, plan, source, key, visible, unavailable=unavailable, track=job.get('audio_stream'))
    if result['intervals']:
        job.setdefault('speech_coverage', {})[key] = result
