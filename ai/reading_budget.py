from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
import re

from quality_notes import dialogue_only
from meaning_guard import meaning_change, protected_word
from specialist_translation import language_code, ORIGIN_VERSION, text_sha256
from speech_timing import (checked_layout, visible_text, _ms, _deficit, UNCERTAIN_SOURCE_KEYS, SAFE_JOIN_LEAD_MS,
                           READABLE_CHARACTERS_PER_SECOND as RATE)
from subtitle_layout import format_srt, is_wide, parse_srt, units


def _shown(worker, job, rows, key):
    context = job.get('reading_context') or {}
    if not worker.readable_display() or not context.get('spans') or not context.get('duration'):
        return None
    local = {k:job[k] for k in ('language_reader_plan','target_language','target_key') if k in job}
    shown, _ = worker.display_times(local, deepcopy(rows), context, key)
    if any(dialogue_only(r[key], r['source']) != r[key].strip() for r in shown):
        return None
    from reader_timing import display_evidence
    return display_evidence(shown)


def export_layout(shown, key, duration, *, ownership, same_id=None, notes=None, balance=None, safe_join=None, joins=None):
    return checked_layout(shown, key, duration, ownership=ownership, rescue=True,
                          join_short=os.getenv('SUBSYNQ_JOIN_SHORT') == '1', same_id=same_id, notes=notes,
                          balance=balance, safe_join=safe_join, joins=joins)


def preview(worker, job, rows, key):
    context = job.get('reading_context') or {}
    try:
        shown = _shown(worker, job, rows, key)
        if shown is None:
            return None
        owners = []
        cues, limits = export_layout(shown, key, context['duration'], ownership=owners)
        blocked = {i for row in shown if row.get('redivided') for i in row['redivided']['pair']}
        blocked.update(i for limit in limits if set(limit['kinds']) & {'long_line','overlap','media_end'}
                       for i in limit['ids'])
        uses = Counter(i for ids in owners for i in ids)
        result, every = {}, []
        for (start,end,text), ids in zip(cues, owners):
            ms = _ms(end)-_ms(start)
            every.append((len(visible_text(text)), ms, _deficit(_ms(start), _ms(end), text)))
            if len(ids) != 1 or uses[ids[0]] != 1 or ids[0] in blocked:
                continue
            result[ids[0]] = every[-1]
        return result, owners, limits, every
    except (ValueError, KeyError, TypeError, OverflowError):
        return None


def translated(row, key):
    origin = (row.get('translation_origins') or {}).get(key) or {}
    source = language_code(row.get('translation_source_language'))
    return (origin.get('version') == ORIGIN_VERSION and origin.get('kind') == 'model'
            and origin.get('source_id') == row['id'] and origin.get('target_key') == key
            and origin.get('target_language') == key and source and source != key
            and origin.get('source_language') == source == language_code(row.get('source_language'))
            and origin.get('source_sha256') == text_sha256(row['source'])
            and origin.get('target_sha256') == text_sha256(row[key])
            and type(origin.get('translation_calls')) is int and origin['translation_calls'] > 0
            and row[key].strip() != row['source'].strip()
            and not any(row.get(k) for k in ('locked','protected',key+'_protected',*UNCERTAIN_SOURCE_KEYS,
                                            'redivided','reading_time_source_end')))


def unresolved(job):
    evidence = job.get('source_reread') or {}
    return {i for k in ('still_unclear','unresolved_source_choices','unresolved_specialist_findings')
            for i in evidence.get(k) or () if type(i) is int}


_UNSPACED = re.compile('[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff]')


def possible_gain(text, ms):
    text = visible_text(text)
    words, count, space = text.split(), len(text), 1
    if is_wide(text) or len(words) < 2 and _UNSPACED.search(text):
        words, space = [c for c in text if not c.isspace()], 0

    kept = [w for n, w in enumerate(words) if protected_word(w if n else w[:1].lower() + w[1:])]
    floor = max(sum(map(len, kept)) + space * max(0, len(kept) - 1), min(map(len, words), default=0))
    chars = max(ms * RATE // 1000, floor)
    if len(words) < 2 or chars >= count:
        return count, 0
    return chars, max(0, need_ms(text) - max(ms, 1200, -(-chars * 1000 // RATE)))


def plan(worker, job, rows, key, report, protected):
    if (os.getenv('SUBSYNQ_SHORT_FORM') != '1' or not worker.STANDARD_PIPELINE
            or report.get('review_error') or worker.review_paused()):
        return {}
    checked = {r['id'] for review in report['reviews'] for r in review.get('reviewed_rows', [])}
    if not rows or checked != {r['id'] for r in rows} or len(checked) != len(rows):
        return {}
    layout = preview(worker, job, rows, key)
    if not layout:
        return {}
    unsafe = set(protected) | unresolved(job)

    unsafe.update(r['id'] for r in rows if any(r.get(k) for k in UNCERTAIN_SOURCE_KEYS))
    unsafe.update(flag['id'] for review in report['reviews'] for flag in review.get('flags', [])
                  if flag['category'] == 'source_uncertain')
    unsafe.update(r['id'] for r in job.get('doubtful_rows', ()) if 'id' in r)
    budgets, gains = {}, {}
    def excluded(i, reason):
        entry = dict(id=i, reason=reason)
        if entry not in report.setdefault('budget_excluded', []):
            report['budget_excluded'].append(entry)
    for row in rows:
        i = row['id']
        if i not in layout[0] or i in unsafe:
            continue
        chars, ms, missing = layout[0][i]
        budget = ms * RATE // 1000
        # A minimum-time problem alone cannot be solved with fewer words.
        if 0 < budget < chars and missing and ms + missing > 1200:
            attainable, gain = possible_gain(row[key], ms)
            if not gain:
                excluded(i, 'no_possible_gain')
                continue
            if not translated(row, key):
                excluded(i, 'origin_unverified')
                continue
            budgets[i], gains[i] = attainable, gain
    if budgets:
        report['budget_possible'] = dict(rows=len(gains), ms=sum(gains.values()))
    return budgets


SHORT_FORM_VERSION = 'short-form-0.8.590.1'


def _basis(worker, job, rows, index, key, budget, ms):
    near = [[r['id'], r.get('source'), r.get(key)] for r in rows[max(0, index-1):index+2]]
    row = rows[index]
    return hashlib.sha256(json.dumps(
        [SHORT_FORM_VERSION, worker.REVIEW_MODEL_NAME, job.get('model_revision'), job.get('video_version'), job.get('audio_track'), key,
         row.get('source_language'), row['start'], row.get('reading_time_source_end', row['end']), budget, ms, near],
        ensure_ascii=False, default=str).encode()).hexdigest()


def shortage(layout):
    return sum(missing for _, _, missing in layout[3])


def shorten(worker, job, rows, budgets, key, language, record):
    stats = dict(asked=0, questions=0, comparisons=0, reused=0, accepted=0, gained_ms=0)
    layout = preview(worker, job, rows, key)
    if not budgets or not layout:
        return rows, stats
    cache = job.setdefault('_short_form_cache', {})
    position = {r['id']: n for n, r in enumerate(rows)}
    basis = {i: _basis(worker, job, rows, position[i], key, n, layout[0].get(i, (0, 0))[1]) for i, n in budgets.items()}
    known = {i: cache[b] for i, b in basis.items() if b in cache}
    result = rows
    if known:
        stats['reused'] = len(known)
        reused = [{**r, key: known[r['id']]} if known.get(r['id']) else r for r in rows]
        result = guard(worker, job, rows, reused, key, set(known), record)
    fresh = {i: n for i, n in budgets.items() if i not in known}
    if fresh:
        steps = []
        def note(step):
            steps.append(step)
            if record:
                record(step)
        stats['asked'] = len(fresh)
        before = {r['id']: r[key] for r in result}
        result = worker.checked_translation_repair(job, result, [], target_key=key, target_language=language,
                                                   record=note, budgets=fresh)
        answered = [set(s['input'].get('requested_ids') or ()) for s in steps if s.get('stage') == 'meaning' and isinstance(s.get('input'), dict)]
        cut = [s for s in steps if s.get('stage') == 'truncated_split'
               or s.get('stage') == 'repair_failed' and set(s.get('ids') or ()) not in answered]
        stats['questions'] = len(answered) + len(cut)
        stats['comparisons'] = sum((s.get('traffic') or {}).get('questions', 0) for s in steps if s.get('stage') == 'repair_comparison')

        failed = {i for s in steps if s.get('stage') == 'repair_failed'
                  or s.get('stage') == 'repair_comparison' and s.get('status') in ('invalid', 'input_too_long') for i in s.get('ids') or ()}
        done = set().union(*answered) - failed if answered else set()
        for row in result:
            i = row['id']
            if i in fresh and i in done:
                cache[basis[i]] = row[key] if row[key] != before[i] else None
    changed = {a['id'] for a, b in zip(rows, result) if a[key] != b[key]}
    after = preview(worker, job, result, key) if changed else layout
    if after:
        stats.update(accepted=len(changed), gained_ms=shortage(layout) - shortage(after))
    return result, stats


def guard_mixed(rows, candidates, key, flags, mixed, record):
    if not mixed:
        return candidates
    result = []
    for a,b in zip(rows,candidates):
        if a['id'] not in mixed or a[key] == b[key]:
            result.append(b)
            continue
        changed = meaning_change(a[key], b[key], key)
        evidence = [f for f in flags if f['id'] == a['id'] and f['category'] == 'meaning'
                    and f.get('source_quote') and f['source_quote'] in a['source']
                    and f.get('target_quote') and f['target_quote'] in a[key] and f['target_quote'] not in b[key]]
        # A numeric replacement requires a literal source value, in addition to
        # the two independent orderings of the subsequent semantic comparison.
        digits = lambda s: re.findall(r'[-+]?\d+(?:[.,]\d+)?', s)
        from sentence_facts import amounts
        unsupported = ('number' in changed and (
            not amounts(b[key],key) or amounts(b[key],key)!=amounts(a['source'],a.get('source_language'))))
        # A fact correction cannot license an unrelated change (e.g. a
        # colour fix that also drops the negative). Only the changed value
        # can be exempted, never names, polarity or another number.
        if changed and (not evidence or unsupported or set(changed) != {'number'}
                        or not any(digits(f['target_quote']) and digits(f['source_quote']) for f in evidence)):
            if record:
                record(dict(stage='reading_budget', status='unsupported_fact', ids=[a['id']]))
            result.append(a)
        else:
            result.append(b)
    return result


def guard(worker, job, rows, candidates, key, shorter, record):
    pure = {a['id'] for a,b in zip(rows,candidates) if a[key]!=b[key] and a['id'] in shorter}
    if not pure:
        return candidates
    base = [a if a['id'] in pure else b for a,b in zip(rows,candidates)]
    old = preview(worker, job, base, key)
    rejected = {a['id'] for a,b in zip(rows,candidates) if a['id'] in pure
                and meaning_change(a[key], b[key], key)}
    reasons = dict.fromkeys(rejected, 'meaning')
    # Reject adjacent changes together, including an adjacent non-shortening
    # edit. Avoid O(n²) layout passes on films with many small corrections.
    from repair_comparison import keep_whole_groups
    def remaining():
        return keep_whole_groups(rows, candidates,
            [a if a['id'] in rejected else b for a,b in zip(rows,candidates)], key)
    for _ in range(2):
        result = remaining()
        pending = {a['id'] for a,b in zip(rows,result) if a['id'] in pure and a[key]!=b[key]}
        if not pending:
            break
        new = preview(worker, job, result, key)
        if not old or not new or old[1]!=new[1] or set(old[0])!=set(new[0]):
            rejected.update(pending)
            for i in pending:
                reasons.setdefault(i, 'layout_changed')
            break
        bad = pending - old[0].keys()
        for i,(ids,(chars,ms,missing),(c,d,m)) in enumerate(zip(old[1],old[3],new[3])):
            if m > missing or c*ms > chars*d or (pending.intersection(ids) and (m >= missing or c >= chars)):
                nearby = {v for group in old[1][max(0,i-1):i+2] for v in group}
                bad.update((pending.intersection(ids) or pending.intersection(nearby)) or pending)
        if not bad:
            break
        rejected.update(bad)
        for i in bad:
            reasons.setdefault(i, 'no_measured_gain')
    else:
        rejected.update(pure)
    if rejected and record:
        record(dict(stage='reading_budget', status='declined', ids=sorted(rejected),
                    reasons={str(i): reasons.get(i, 'no_measured_gain') for i in sorted(rejected)}))
    return remaining()


# characters / 16)); the minimum shortage and the further character shortage are reported separately, per original source ID
# even when the number of screens changes. Unpublished proposals (earlier start, acoustic comparison) have their own column and


# keeps the earlier start unpublished, with a separate comparison of the proposals that meet every requirement (`eligible`).
REPORT_VERSION = 'reading-0.8.590.1'
_SHORT_KINDS = frozenset(('short', 'under_one_second', 'fast', 'very_fast'))
REPORT_LIMIT = 64


def need_ms(text):
    return max(1200, -(-len(visible_text(text)) * 1000 // RATE))


def measure(text, owners):
    cues = parse_srt(text)
    if not cues or len(cues) != len(owners):
        raise ValueError('Ogiltig SRT för lästidsmätningen.')
    ids, totals = {}, dict(screens=len(cues), extreme=0, short=0, minimum_ms=0, characters_ms=0, worst_ms=0,
                           short_sequences=0, longest_short_sequence=0)
    words, run = [], 0
    for (a, b, line), owner in zip(cues, owners):
        ms = _ms(b) - _ms(a)
        minimum = max(0, 1200 - ms)
        characters = max(0, need_ms(line) - ms) - minimum
        words.extend(units(line))
        totals['extreme'] += ms < 200
        totals['short'] += ms < 1200
        run = run + 1 if ms < 1200 else 0
        totals['short_sequences'] += run == 2
        totals['longest_short_sequence'] = max(totals['longest_short_sequence'], run)
        count = len(visible_text(line))
        for field, yes in (('under_one_second', ms < 1000), ('fast', count*1000 > 16*ms),
                           ('very_fast', count*1000 > 20*ms)):
            totals[field] = totals.get(field, 0) + int(yes)
        totals['minimum_ms'] += minimum
        totals['characters_ms'] += characters
        totals['worst_ms'] = max(totals['worst_ms'], minimum + characters)
        for i in owner:
            entry = ids.setdefault(i, dict(screens=0, shared=0, extreme=0, minimum_ms=0, characters_ms=0,
                                           first_start_ms=_ms(a), last_end_ms=_ms(b)))
            entry['screens'] += 1
            entry['shared'] += len(owner) > 1
            entry['extreme'] += ms < 200
            entry['minimum_ms'] += minimum
            entry['characters_ms'] += characters
            entry['last_end_ms'] = _ms(b)
    return dict(words=words, totals=totals, ids=ids)


def compare(before, after, *, blocked=(False, False), allowed_shift_ms=0):
    reasons, worse = [], []
    if before['words'] != after['words'] or before['ids'].keys() != after['ids'].keys():
        reasons.append('coverage')
    if blocked[1] and not blocked[0]:
        reasons.append('new_stop')
    score = lambda m: (m['totals']['extreme'], m['totals']['under_one_second'], m['totals']['short'], m['totals']['worst_ms'],
                       m['totals']['minimum_ms'] + m['totals']['characters_ms'])
    for i, old in before['ids'].items():
        new = after['ids'].get(i)
        if new is None:
            continue
        if (new['minimum_ms'] + new['characters_ms'] > old['minimum_ms'] + old['characters_ms']
                or new['extreme'] > old['extreme']):
            worse.append(i)
        shift = old['first_start_ms'] - new['first_start_ms']
        joined = new['shared'] > old['shared']
        if (not 0 <= shift <= (max(allowed_shift_ms, SAFE_JOIN_LEAD_MS) if joined else allowed_shift_ms)
                or not (new['last_end_ms'] >= old['last_end_ms'] if joined else new['last_end_ms'] == old['last_end_ms'])):
            if 'sync' not in reasons:
                reasons.append('sync')
    if worse:
        reasons.append('worse_neighbour')
    old, new = score(before), score(after)
    if not reasons and (new > old or any(new[n] > old[n] for n in (0, 3, 4))):
        reasons.append('worse_measure')
    if not reasons and new != old:
        status = 'improved'
    elif reasons:
        status = 'rejected'
    else:
        status = 'unchanged'
    return dict(status=status, reasons=reasons, worse_ids=worse[:REPORT_LIMIT], omitted=max(0, len(worse) - REPORT_LIMIT),
                before=dict(before['totals']), after=dict(after['totals']))


def _checked(text, shown, key, owners, duration, cues, limits):
    from speech_timing import export_check
    try:
        return export_check(text, shown, key, owners, duration, cues=cues, limits=limits)
    except ValueError:
        return dict(blocked=1, reason='invalid_layout')


def report(worker, job, rows, key, *, audio=None, thresholds=None, boundaries=None, displayed=None, media=None):
    from speech_intervals import neighbour_relations
    from speech_timing import (BALANCE_VERSION, SAFE_JOIN_VERSION, balance_enabled, cue_speakers, earlier_start_preview,
                               limitation_counts, safe_join_enabled)
    context = job.get('reading_context') or {}
    try:
        shown = _shown(worker, job, rows, key) if displayed is None else displayed
    except (ValueError, KeyError, TypeError, OverflowError):
        shown = None
    if shown is None:
        return dict(version=REPORT_VERSION, target=key, status='skipped')
    duration = context['duration']
    try:
        reference_owners, division_owners, owners, notes, joins, plain_owners = [], [], [], [], [], []
        reference, reference_limits = export_layout(shown, key, duration, ownership=reference_owners, same_id=False, safe_join=False)
        divided, divided_limits = export_layout(shown, key, duration, ownership=division_owners, balance=False, safe_join=False)
        cues, limits = export_layout(shown, key, duration, ownership=owners, notes=notes, joins=joins)
        joined = sum(n['outcome'] == 'joined' for n in joins)
        plain = (export_layout(shown, key, duration, ownership=plain_owners, safe_join=False)[0] if joined else cues)
        reference_text, divided_text, text = format_srt(reference), format_srt(divided), format_srt(cues)
        stops = (_checked(reference_text, shown, key, reference_owners, duration, reference, reference_limits)['blocked'],
                 _checked(divided_text, shown, key, division_owners, duration, divided, divided_limits)['blocked'],
                 _checked(text, shown, key, owners, duration, cues, limits)['blocked'])
        before, middle, after = (measure(reference_text, reference_owners), measure(divided_text, division_owners),
                                 measure(text, owners))
        unjoined = measure(format_srt(plain), plain_owners) if joined else after
    except (ValueError, KeyError, TypeError, OverflowError):
        return dict(version=REPORT_VERSION, target=key, status='invalid_layout')
    division = compare(before, after, blocked=(bool(stops[0]), bool(stops[2])))
    balanced = [n for n in notes if n.get('balanced') and n['outcome'] == 'redivided']
    balance = dict(version=BALANCE_VERSION, enabled=balance_enabled(), screens=sum(n['screens'] for n in balanced),
                   rows=len(balanced), moved_ms=sum(n['moved_ms'] for n in balanced), divided_stop=bool(stops[1]),
                   comparison=compare(middle, unjoined, blocked=(bool(stops[1]), bool(stops[2]))))
    kept = Counter(n['reason'] for n in joins if n['outcome'] == 'kept')
    joining = dict(version=SAFE_JOIN_VERSION, enabled=safe_join_enabled(), considered=len(joins), joined=joined,
                   gained_ms=sum(n.get('gained_ms', 0) for n in joins), kept=dict(sorted(kept.items())),
                   comparison=compare(unjoined, after))
    earlier = earlier_start_preview(cues, owners, shown, context.get('spans'), duration,
                                    boundaries=context.get('boundaries') if boundaries is None else boundaries,
                                    target_key=key, open_gaps=context.get('open_gaps'),
                                    known_edges=context.get('known_edges') or ())

    if media is not None and boundaries is None and context.get('boundaries') is None:
        from scene_preview import measure as measure_scenes
        inspected, cuts = measure_scenes(media, earlier['proposals'])
        if inspected:
            earlier = earlier_start_preview(cues, owners, shown, context.get('spans'), duration,
                                            target_key=key, open_gaps=context.get('open_gaps'),
                                            known_edges=[*(context.get('known_edges') or ()), *cuts],
                                            inspected_starts=inspected)
        earlier['scene_check'] = dict(inspected=len(inspected), cuts=len(cuts), published=False)

    def moved_cues(only_eligible):
        moved = {p['cue']: p['proposed_start_ms'] for p in earlier['proposals']
                 if p['status'] == 'proposed' and (p.get('eligible') or not only_eligible)}
        return measure(format_srt([(moved[n] / 1000 if n in moved else a, b, t) for n, (a, b, t) in enumerate(cues, 1)]),
                       owners)
    unpublished = moved_cues(False)
    earlier['comparison'] = compare(after, unpublished, allowed_shift_ms=250)
    earlier['eligible_comparison'] = compare(after, moved_cues(True), allowed_shift_ms=250)
    remaining = {}
    for item in limits:
        if _SHORT_KINDS.intersection(item['kinds']):
            for i in item['ids']:
                remaining.setdefault(i, set()).add(item['reason'])
    if audio is not None:
        from voice_compare import measure_neighbours
        acoustic = measure_neighbours(shown, *audio, thresholds=thresholds)
    else:
        acoustic = job.get('_voice_preview') or dict(published=False, status='not_measured', reason='no_audio')
    table = []
    for i, entry in after['ids'].items():
        old, new = before['ids'].get(i, {}), unpublished['ids'].get(i, {})
        table.append(dict(id=i, screens=entry['screens'], minimum_ms=entry['minimum_ms'],
                          characters_ms=entry['characters_ms'], reference_screens=old.get('screens'),
                          reference_minimum_ms=old.get('minimum_ms'), reference_characters_ms=old.get('characters_ms'),
                          unpublished_minimum_ms=new.get('minimum_ms'), unpublished_characters_ms=new.get('characters_ms'),
                          divided_minimum_ms=middle['ids'].get(i, {}).get('minimum_ms'),
                          divided_characters_ms=middle['ids'].get(i, {}).get('characters_ms'),
                          reasons=sorted(remaining.get(i, ()))))
    relations = neighbour_relations(shown)
    return dict(version=REPORT_VERSION, target=key, status='measured', computed=dict(after['totals']),
                reference=dict(before['totals']), divided=dict(middle['totals']),
                stops=dict(reference=bool(stops[0]), computed=bool(stops[2])),
                balance=balance, joining=joining, remaining=limitation_counts(limits)['reasons'],
                same_id=dict(comparison=division, notes=notes[:REPORT_LIMIT], omitted=max(0, len(notes) - REPORT_LIMIT)),
                ids=table[:REPORT_LIMIT], ids_omitted=max(0, len(table) - REPORT_LIMIT),
                speakers=dict(rows=relations[:REPORT_LIMIT], rows_omitted=max(0, len(relations) - REPORT_LIMIT),
                              screens=cue_speakers(cues, owners, shown, REPORT_LIMIT)),
                unpublished=dict(earlier_start=earlier, acoustic=acoustic))
