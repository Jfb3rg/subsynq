from bisect import bisect_right
from itertools import accumulate
from math import isfinite


def bounds(item):
    a, b = item.get('start'), item.get('end')
    if all(type(t) in (float, int) and isfinite(t) for t in (a, b)) and 0 <= a < b:
        a, b = round(a * 16000) / 16000, round(b * 16000) / 16000
        if a < b:
            return a, b


def quantized(start, end, total=None):
    if (any(type(t) not in (float, int) or not isfinite(t) for t in (start, end)) or not 0 <= start <= end
            or total is not None and end > total + .00001):
        raise ValueError('Talkontrollen gav ogiltiga ljudintervall.')
    a, b = round(start * 16000), round(end * 16000)
    if total is not None:
        b = min(b, round(total * 16000))
    return (a / 16000, b / 16000) if a < b else None


def union(spans):
    result = []
    for a, b in sorted(spans):
        if b <= a:
            continue
        if result and result[-1][1] >= a:
            result[-1] = (result[-1][0], max(result[-1][1], b))
        else:
            result.append((a, b))
    return result


def subtract(spans, covered):
    cursor = 0
    for a, b in spans:
        while cursor < len(covered) and covered[cursor][1] <= a:
            cursor += 1
        for i in range(cursor, len(covered)):
            left, right = covered[i]
            if left >= b:
                break
            if left > a:
                yield a, left
            a = max(a, right)
            if a >= b:
                break
        if a < b:
            yield a, b


def speaker(item):
    return item.get('speaker_id') if item.get('speaker_id') is not None else item.get('speaker')


# track, executor and segmentation pass that produced it; ID 0 is a speaker. Nothing here infers a speaker from text, rhythm,
# pauses or acoustics, and no relation other than 'same' ever permits two rows to be merged.
SPEAKER_VERSION = 'speaker-support-0.8.576.1'
SPEAKER_SCOPE_KEYS = (('track', 'track_id', 'audio_track'), ('speaker_reader', 'source_reader'),
                      ('segmentation', 'speaker_pass'))
SPEAKER_CARRIED = ('speaker', 'speaker_id', 'track', 'track_id', 'audio_track', 'speaker_reader', 'source_reader',
                   'segmentation', 'speaker_pass', 'speaker_verified', 'speaker_conflict')
_NO_SPEAKER = {'', '?', 'unknown', 'unk', 'und', 'none', 'null', 'n/a', 'auto', 'mixed', 'mul'}


def speaker_label(value):
    if type(value) is int:
        return value if value >= 0 else None
    if isinstance(value, str) and value.strip() and value.strip().casefold() not in _NO_SPEAKER:
        return value.strip()
    return None


def speaker_scope(item):
    return tuple(next((item.get(k) for k in keys if item.get(k) is not None), None) for keys in SPEAKER_SCOPE_KEYS)


def speaker_origin(item):
    result = {k: item[k] for k in SPEAKER_CARRIED
              if k not in ('speaker_id', 'source_reader') and item.get(k) is not None}
    if speaker(item) is not None:
        result['speaker'] = speaker(item)
        if item.get('source_reader') is not None:
            result.setdefault('speaker_reader', item['source_reader'])
    return result


def _speaker_words(row):
    for key in ('display_words', 'words', 'asr_words'):
        if isinstance(row.get(key), list) and row[key]:
            return row[key]
    return []


def speaker_support(row):
    scope = speaker_scope(row)
    unknown = lambda reason: dict(speaker=None, scope=scope, basis=None, reason=reason)
    if row.get('speaker_conflict'):
        return unknown('conflict')
    raw = speaker(row)
    words = [w for w in _speaker_words(row) if isinstance(w, dict)]
    marked = [speaker(w) for w in words if speaker(w) is not None]
    if marked:
        labels = [speaker_label(value) for value in marked]
        if any(label is None for label in labels):
            return unknown('invalid_label')
        if len(marked) != len(words):
            return unknown('partial_words')
        if len({(type(label), label) for label in labels}) > 1:
            return unknown('two_voices')
        if raw is not None and (type(speaker_label(raw)), speaker_label(raw)) != (type(labels[0]), labels[0]):
            return unknown('conflict')
        return dict(speaker=labels[0], scope=scope, basis='words', reason=None)
    if raw is None:
        return unknown('missing')
    if speaker_label(raw) is None:
        return unknown('invalid_label')
    if row.get('speaker_verified') is False:
        return unknown('unverified')
    return dict(speaker=speaker_label(raw), scope=scope, basis='segment', reason=None)


def speaker_relation(first, second):
    a, b = speaker_support(first), speaker_support(second)
    if a['speaker'] is None or b['speaker'] is None:
        return 'unknown', a['reason'] or b['reason']
    if a['scope'] != b['scope']:
        return 'unknown', 'scope_differs'
    if type(a['speaker']) is not type(b['speaker']):
        return 'unknown', 'label_type'
    return ('same', None) if a['speaker'] == b['speaker'] else ('different', None)


def neighbour_relations(rows):
    result = []
    for first, second in zip(rows, rows[1:]):
        relation, reason = speaker_relation(first, second)
        result.append(dict(ids=[first.get('id'), second.get('id')], relation=relation, reason=reason))
    return result


def keep_speaker(before, after):
    origins = {}
    for row in before or ():
        if row.get('id') is not None:
            origins.setdefault(row['id'], row)
    result = []
    for row in after or ():
        origin = origins.get(row.get('id'))
        row = dict(row)
        if origin is not None:
            changed = speaker(row) is not None and speaker(origin) is not None and speaker(row) != speaker(origin)
            for key in SPEAKER_CARRIED:
                if origin.get(key) is not None and row.get(key) is None:
                    row[key] = origin[key]
            if changed or origin.get('speaker_conflict'):
                row['speaker_conflict'] = True
        result.append(row)
    return result


def compatible(unit, row):
    code = row.get('source_language') or row.get('language')
    if speaker(unit) is not None and speaker(unit) != speaker(row):
        return False
    expected = unit.get('language')
    if not expected or not code or expected == code:
        return True
    # A fallback's neighbouring language is a hint. Only its own validated
    # output may override it. Never alias two languages on other readers.
    reader = row.get('source_reader')
    if reader == 'whisper-large-v3-generalist' and unit.get('status') == 'generalist':
        return row.get('routed_language') == expected
    return (reader == 'sensevoice-chinese' and {expected, code} == {'zh', 'yue'}
            and row.get('routed_language') == expected)


def word_spans(row):
    words = row.get('asr_words') or row.get('words')
    if words or 'asr_words' in row or 'words' in row:
        return [s for w in words or [] if isinstance(w, dict) and (s := bounds(w))]
    # Older transcripts sometimes only have the original cue bounds.
    return [s] if (s := bounds({**row, 'end': row.get('reading_time_source_end', row.get('end'))})) else []


class Index:

    def __init__(self, items):
        self.items = sorted((i for i in items if bounds(i)), key=lambda i: i['start'])
        self.ends = list(accumulate((i['end'] for i in self.items), max))

    def overlapping(self, a, b):
        for index in range(bisect_right(self.ends, a), len(self.items)):
            item = self.items[index]
            if item['start'] >= b:
                break
            if item['end'] > a:
                yield item


def track_part(item, total):
    return min(2, max(0, int(3 * (item['start'] + item['end']) / 2 / total)))


def track_parts(items, chosen, total):
    parts = []
    for part in range(3):
        here = [i for i in items if track_part(i, total) == part]
        left = [i for i in here if id(i) not in chosen]
        parts.append(dict(start=round(total * part / 3, 3), end=round(total * (part + 1) / 3, 3), possible=len(here),
                          selected=len(here) - len(left), remaining=len(left),
                          remaining_seconds=round(sum(i['end'] - i['start'] for i in left), 3)))
    return parts


def distribute(candidates, limit, stats, *, risk=lambda item: 0, total=None):
    items = sorted(candidates, key=lambda x: (x['start'], x['end']))
    stats.update(
        possible=len(items), selected=min(limit, len(items)), performed=0, recovered=0, skipped=[], limit=limit
    )
    if total:
        stats['parts'] = track_parts(items, {id(i) for i in items}, total)
    if len(items) <= limit:
        return items
    spans = union((i['start'], i['end']) for i in items)
    ends = [b for a, b in spans]
    elapsed = [0.0, *accumulate(b - a for a, b in spans)]
    bins = [[], [], []]
    for index, item in enumerate(items):
        mid = (item['start'] + item['end']) / 2
        k = bisect_right(ends, mid)
        point = elapsed[k] + mid - spans[k][0]
        bins[track_part(item, total) if total else min(2, int(3 * point / elapsed[-1]))].append(index)
    for group in bins:
        # Break equal risk by distance to the middle of the section.
        center = (group[0] + group[-1]) / 2 if group else 0
        group.sort(key=lambda i: (risk(items[i]), -abs(i - center), -i))
    selected = set()
    while len(selected) < limit:
        active = [bins[i] for i in (0, 2, 1) if bins[i]]
        active.sort(key=lambda g: risk(items[g[-1]]), reverse=True)
        for group in active[: limit - len(selected)]:
            selected.add(group.pop())
    stats['skipped'] = [
        dict(start=r['start'], end=r['end'], language=r.get('language'), speaker=speaker(r), reason='budget')
        for i, r in enumerate(items)
        if i not in selected
    ]
    if total:
        stats['parts'] = track_parts(items, {id(items[i]) for i in selected}, total)
    return [items[i] for i in sorted(selected)]


def skip_selected(stats, item, reason):
    stats['selected'] -= 1
    stats['skipped'].append(dict(start=item['start'], end=item['end'], language=item.get('language'),
                                 speaker=speaker(item), reason=reason))
    if stats.get('parts'):
        part = stats['parts'][track_part(item, stats['parts'][-1]['end'])]
        part.update(selected=part['selected'] - 1, remaining=part['remaining'] + 1,
                    remaining_seconds=round(part['remaining_seconds'] + item['end'] - item['start'], 3))
