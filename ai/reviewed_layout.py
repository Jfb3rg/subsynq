import hashlib
from collections import Counter

import cpu_performance as performance
from speech_timing import checked_layout, export_check
from subtitle_layout import format_srt
from utterance_boundaries import split_display


def signature(row, key):
    from translation_retry_evidence import identity
    return (
        identity(dict(row, end=row.get('reading_time_source_end', row.get('end'))), key),
        row.get('reading_time_source_end', row.get('end')),
        hashlib.sha256(str((row.get('source'), row.get(key))).encode()).hexdigest(),
    )


def remember(job, payload, rows, key):
    reviews = payload['reviews']
    flags = [f for step in reviews for f in step.get('flags', ())]
    unresolved = payload.get('open_findings', payload.get('doubtful', []))
    rejected = {f.get('id') for f in [*flags, *unresolved]}
    rejected.update(i for step in reviews for i in step.get('bad_ids', ()))
    current = {v['id'] for v in payload.get('review_versions', ()) if v.get('current')}
    approved = {
        r['id']: signature(r, key)
        for step in reviews
        for r in step.get('reviewed_rows', ())
        if r.get(key) and r['id'] not in rejected and ('review_versions' not in payload or r['id'] in current)
    }
    job.setdefault('_reviewed_578', {})[key] = {
        r['id']: approved[r['id']]
        for r in rows
        if approved.get(r['id']) == signature(r, key)
        and not r.get('source_unclear')
        and not payload.get('review_error')
    }
    grammar = {
        f.get('id') for f in flags + list(payload.get('deterministic_flags', ())) if f.get('category') == 'grammar'
    }
    performance.add('risk_' + key + '_grammar', len(grammar))
    performance.add('risk_' + key + '_unresolved', len(unresolved))


def layout(job, visible, key, duration, join, baseline):
    try:
        return _layout(job, visible, key, duration, join, baseline)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError):
        performance.add('risk_layout_unavailable')
        return baseline


def _layout(job, visible, key, duration, join, baseline):
    from reading_budget import compare, measure

    plan = job.get('language_reader_plan') or {}
    approved = job.get('_reviewed_578', {}).get(key, {})
    context = job.get('reading_context') or {}
    if not approved or not duration or not context.get('spans'):
        return baseline
    reviewed = {r['id'] for r in visible if approved.get(r['id']) == signature(r, key)}
    if not reviewed:
        return baseline
    proposal = list(visible)
    counts = split_display(
        proposal,
        job.get('language_routing') or {},
        plan,
        target_key=key,
        target_language=key,
        reviewed_ids=reviewed,
    )
    detail = plan.get('utterance_boundaries', {}).get('display', {}).get(key)
    if not isinstance(detail, dict):
        return baseline
    detail['applied'] = 0
    if not counts['split']:
        performance.add('risk_' + key + '_display', 0)
        return baseline
    owners = []
    before, old_ids, _, _, old_check = baseline
    try:
        # Keep the canonical id on both parts. Export validates against the
        # undivided rows, so no duplicate source ids enter publication or QA.
        cues, limits = checked_layout(proposal, key, duration, ownership=owners, rescue=True, join_short=join)
        text = format_srt(cues)
        check = export_check(text, visible, key, owners, duration, cues=cues, limits=limits)
        old, new = measure(before, old_ids), measure(text, owners)
        result = compare(old, new, blocked=(old_check['blocked'], check['blocked']))
        cuts = Counter(p['id'] for p in proposal if p.get('display_part_578'))
        if result['reasons'] or any(
            new['ids'][i]['minimum_ms'] or new['ids'][i]['characters_ms'] or new['ids'][i]['screens'] < n
            for i, n in cuts.items()
        ):
            detail['declined'] = 'reading_time_or_coverage'
            return baseline
    except (ValueError, OverflowError):
        detail['declined'] = 'invalid_layout'
        return baseline
    visible[:] = proposal
    detail['applied'] = counts['split']
    performance.add('risk_' + key + '_display', counts['split'])
    return text, owners, cues, limits, check
