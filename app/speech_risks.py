from math import isfinite

from language_regions import UNREAD_MINIMUM_SECONDS, UNREAD_COVERED_SHARE, admit_gap, language_conflict
from speech_intervals import Index, bounds, compatible, speaker, speaker_origin, subtract, union, word_spans

RATE = 16000
MIN_SUPPORT = 4000
PAD = 2400


def samples(t):
    return round(t * RATE)


def valid_span(item, total):
    return (
        isinstance(item, dict)
        and bounds(item) is not None
        and item['end'] <= total
        and samples(item['end']) <= samples(total)
    )


def strict_spans(items, total):
    return union((samples(s['start']), samples(s['end'])) for s in items if valid_span(s, total))


def hints(readings, total):
    for r in readings:
        if (
            r.get('status') != 'timed'
            or not valid_span(r, total)
            or r.get('alternative_only')
            or r.get('risk_gap')
        ):
            continue
        a, b = r.get('owner_start', r['start']), r.get('owner_end', r['end'])
        if not (r['start'] <= a < b <= r['end']):
            continue
        src = r.get('timed_reading') or r.get('reading') or {}
        if src.get('time_unit', 's') != 's':
            continue
        previous = 0
        found = []
        for w in src.get('items') or ():
            if (
                not valid_span(w, r['end'] - r['start'] + 1e-6)
                or w['start'] < previous
                or not str(w.get('text') or '').strip()
            ):
                break
            previous = w['end']
            x, y = bounds(w)
            x, y = x + r['start'], y + r['start']
            if y <= a or b <= x:
                found.append(dict(start=x, end=y, language=r.get('language'), **speaker_origin(r)))
        else:
            yield from found


def _coverage(unit, rows, total):
    start, end = samples(unit['start']), samples(unit['end'])
    covered = []
    for r in rows.overlapping(unit['start'] - 0.15, unit['end'] + 0.15):
        if not compatible(unit, r):
            continue
        words = r.get('asr_words') or r.get('words') or ()
        spans = word_spans(r)
        if (
            not words
            or not all(valid_span(w, total) for w in words)
            or any(x['end'] > y['start'] for x, y in zip(words, words[1:]))
        ):
            # Neither a fallback screen time nor a malformed word opens room for another row.
            if r['start'] < unit['end'] and unit['start'] < r['end']:
                return None
            continue
        covered.extend((max(start, samples(a) - PAD), min(end, samples(b) + PAD)) for a, b in spans)
    return union(covered)


def _candidate(unit, a, b, support, reason=None):
    return dict(
        start=a / RATE,
        end=b / RATE,
        first_sample=a,
        stop_sample=b,
        language=unit.get('language'),
        **speaker_origin(unit),
        strict_ms=round(support * 1000 / RATE),
        status=reason or 'pending',
        hint=False,
    )


def residuals(routing, rows, readings, total):
    if type(total) not in (int, float) or not isfinite(total) or total <= 0:
        return []
    support = strict_spans(routing.get('strict_speech') or (), total)
    if not support:
        return []
    strict = Index(dict(start=a / RATE, end=b / RATE) for a, b in support)
    units = [u for u in routing.get('units', ()) if valid_span(u, total)]
    units_index = Index([*units, *(u for u in routing.get('observed_switches', ()) if valid_span(u, total))])
    row_index = Index(rows)
    context = Index(hints(readings, total))
    result = []
    minimum = samples(UNREAD_MINIMUM_SECONDS)
    for unit in units:
        lo, hi = samples(unit['start']), samples(unit['end'])
        if hi - lo < minimum or not any(strict.overlapping(unit['start'], unit['end'])):
            continue
        if unit.get('basis') == 'unmapped_strict_speech':
            continue
        spans = _coverage(unit, row_index, total)
        if spans is None:
            result.append(_candidate(unit, lo, hi, 0, 'invalid_timing'))
            continue
        if sum(b - a for a, b in spans) < UNREAD_COVERED_SHARE * (hi - lo):
            continue  # the ordinary unread pass owns these
        for a, b in subtract([(lo, hi)], spans):
            if b - a < minimum:
                continue
            x, y = a / RATE, b / RATE
            signal = sum(min(b, samples(s['end'])) - max(a, samples(s['start'])) for s in strict.overlapping(x, y))
            if signal < MIN_SUPPORT:
                continue
            reason = None
            if (
                unit.get('status') != 'candidate'
                or not unit.get('language')
                or unit.get('basis') == 'unmapped_strict_speech'
            ):
                reason = 'unknown_language'
            elif language_conflict(unit, unit['language'], x, y) or any(
                r is not unit
                and (
                    r.get('status') != 'candidate'
                    or r.get('language') != unit['language']
                    or speaker(r) != speaker(unit)
                )
                for r in units_index.overlapping(x, y)
            ):
                reason = 'protected_boundary'
            elif any(row_index.overlapping(x, y)):
                reason = 'occupied'
            item = _candidate(unit, a, b, signal, reason)
            item['hint'] = any(
                w.get('language') == unit.get('language')
                and compatible(unit, w)
                and x <= w['start'] < w['end'] <= y
                for w in context.overlapping(x, y)
            )
            result.append(item)

    # A speech run may begin before its first labelled word. Preserve the unknown
    # portion even if a language boundary divides the detector's original hit.
    labelled = union(
        (samples(u['start']), samples(u['end'])) for u in units if u.get('basis') != 'unmapped_strict_speech'
    )
    evidence = Index(u for u in (routing.get('gap_check') or {}).get('units', ()) if valid_span(u, total))
    for start, stop in subtract(support, labelled):
        if stop - start < MIN_SUPPORT:
            continue
        existing = list(row_index.overlapping(start / RATE, stop / RATE))
        occupied = union(
            (samples(a) - PAD, samples(b) + PAD)
            for row in existing
            if row.get('asr_words') or row.get('words')
            for a, b in word_spans(row)
        )
        for a, b in subtract([(start, stop)], occupied):
            if b - a < MIN_SUPPORT:
                continue
            x, y = a / RATE, b / RATE
            if any(row_index.overlapping(x, y)):
                result.append(_candidate({}, a, b, b - a, 'occupied'))
                continue
            result.append(_outside(evidence, units_index, a, b, minimum))
    unique = {}
    for item in sorted(result, key=lambda r: (r['start'], r['end'])):
        key = item['start'], item['end'], item['language'], speaker(item)
        if key not in unique or item['status'] != 'pending':
            unique[key] = item
    return list(unique.values())


def _outside(evidence, units_index, a, b, minimum):
    x, y = a / RATE, b / RATE
    matches = [admit_gap(u) for u in evidence.overlapping(x, y) if u['start'] <= x and y <= u['end']]
    confirmed = len(matches) == 1 and matches[0]['status'] == 'candidate' and b - a >= minimum
    gap = _candidate(matches[0] if confirmed else {}, a, b, b - a, None if confirmed else 'unknown_language')
    if not matches and b - a >= minimum and not any(units_index.overlapping(x, y)):
        gap['local_check'] = True
    return gap
