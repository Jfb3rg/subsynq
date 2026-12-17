"""Conservative subtitle timing helpers based on independently detected speech."""
import bisect
import math
import re

from subtitle_layout import MAX_LINE, MAX_LINES, MAXIMUM_JOIN_GAP, format_srt, layout_cues, parse_srt

READABLE_MINIMUM_SECONDS = 1.2
READABLE_CHARACTERS_PER_SECOND = 16
FAST_REPORT_CPS = (16, 20)
_FORMATTING = re.compile(r'<[^<>]*>|\{\\[^{}]*\}')
# Fixed reason codes, most specific bound first when two bounds tie.
_BOUND_ORDER = ('next_cue', 'next_voice', 'media_end', 'max_duration', 'hold_cap')


def visible_text(text):
    return ' '.join(_FORMATTING.sub('', str(text or '')).split())


def _ms(value):
    return int(round(float(value) * 1000))


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _merged_spans(spans, duration):
    merged = []
    for span in sorted(spans, key=lambda item: item['start']):
        if any(type(span[key]) not in (int, float) for key in ('start', 'end')):
            raise ValueError('Ogiltigt talstöd för undertextens lästid.')
        start, end = float(span['start']), float(span['end'])
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end <= duration:
            raise ValueError('Ogiltigt talstöd för undertextens lästid.')
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _pad_readable(result, spans, duration, target_key, maximum_hold, maximum_duration, gap):
    settings = (duration, maximum_hold, maximum_duration, gap)
    if not all(_finite_number(value) for value in settings) or duration <= 0 or min(maximum_hold, maximum_duration, gap) < 0:
        raise ValueError('Ogiltiga gränser för undertextens lästid.')
    if not result:
        return result, []
    merged = _merged_spans(spans or [], duration)
    voice_starts = [_ms(start) for start, _ in merged]
    hold, longest, pause, media_end = _ms(maximum_hold), _ms(maximum_duration), _ms(gap), _ms(duration)
    planned = []
    for row in result:
        start, end = float(row['start']), float(row['end'])
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end <= duration:
            raise ValueError('Ogiltig radtid för undertextens lästid.')
        source_end = float(row.get('reading_time_source_end', end))
        if not math.isfinite(source_end) or not start < source_end <= end:
            raise ValueError('Ogiltig ursprungstid för undertextens lästid.')
        planned.append((_ms(start), _ms(source_end), source_end))
    changes = []
    for index, row in enumerate(result):
        start, source_end, source_end_value = planned[index]
        characters = len(visible_text(row.get(target_key)))
        target = start + max(_ms(READABLE_MINIMUM_SECONDS), -(-characters * 1000 // READABLE_CHARACTERS_PER_SECOND))
        if target <= source_end:
            display_end, limit = source_end, None
        elif not merged:
            # No speech evidence: keep the times as they are and say why the row stays short.
            row['reading_time_limit'] = None if _ms(row['end']) >= target else 'no_speech_evidence'
            continue
        else:
            bounds = {'hold_cap': source_end + hold, 'max_duration': start + longest, 'media_end': media_end}
            if index + 1 < len(result):
                bounds['next_cue'] = planned[index + 1][0] - pause
            voice = bisect.bisect_left(voice_starts, source_end)
            if voice < len(voice_starts):
                bounds['next_voice'] = voice_starts[voice] - pause
            cap = min(bounds.values())
            display_end = max(source_end, min(target, cap))
            limit = None if display_end >= target else next(code for code in _BOUND_ORDER if bounds.get(code) == cap)
        row['reading_time_limit'] = limit
        if display_end > source_end:
            row['end'] = display_end / 1000
            row['reading_time_source_end'] = source_end_value
            changes.append({'id': row['id'], 'cue_end_before': source_end_value, 'display_end': row['end'],
                            'cps_before': round(characters * 1000 / max(1, source_end - start), 1),
                            'cps_after': round(characters * 1000 / (display_end - start), 1),
                            'target_end': target / 1000, 'limit': limit})
        else:
            row['end'] = source_end_value
            row.pop('reading_time_source_end', None)
    return result, changes


def pad_reading_time(rows, spans, duration, *, target_key='sv', characters_per_second=20,
                     maximum_hold=1.0, maximum_duration=7.0, gap=.08, readable=False):
    result = [dict(row) for row in rows]
    if readable:
        return _pad_readable(result, spans, duration, target_key, maximum_hold, maximum_duration, gap)
    if not spans or not result:
        return result, []
    settings = (duration, characters_per_second, maximum_hold, maximum_duration, gap)
    if (any(type(value) not in (int, float) or not math.isfinite(value) for value in settings)
            or duration <= 0 or characters_per_second <= 0 or min(maximum_hold, maximum_duration, gap) < 0):
        raise ValueError('Ogiltiga gränser för undertextens lästid.')
    merged = []
    for span in sorted(spans, key=lambda item: item['start']):
        if any(type(span[key]) not in (int, float) for key in ('start', 'end')):
            raise ValueError('Ogiltigt talstöd för undertextens lästid.')
        start, end = float(span['start']), float(span['end'])
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end <= duration:
            raise ValueError('Ogiltigt talstöd för undertextens lästid.')
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    starts = [span[0] for span in merged]
    changes = []
    for index, row in enumerate(result):
        start, end = float(row['start']), float(row['end'])
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end <= duration:
            raise ValueError('Ogiltig radtid för undertextens lästid.')
        text = ' '.join(str(row.get(target_key) or '').split())
        original_end = float(row.get('reading_time_source_end', end))
        if not math.isfinite(original_end) or not start < original_end <= end:
            raise ValueError('Ogiltig ursprungstid för undertextens lästid.')
        cap = min(original_end + maximum_hold, start + maximum_duration, duration)
        if index + 1 < len(result):
            cap = min(cap, float(result[index + 1]['start']) - gap)
        next_voice = bisect.bisect_left(starts, original_end)
        if next_voice < len(starts):
            cap = min(cap, starts[next_voice] - gap)
        display_end = math.floor(min(start + len(text) / characters_per_second, cap) * 1000 + 1e-7) / 1000
        if display_end - end < .1:
            continue
        row['end'] = display_end
        row['reading_time_source_end'] = original_end
        changes.append({'id': row['id'], 'cue_end_before': original_end, 'display_end': display_end,
                        'cps_before': round(len(text) / (original_end - start), 1),
                        'cps_after': round(len(text) / (display_end - start), 1)})
    return result, changes


def speech_span(words, *, minimum_probability=0.35, padding=0.08):
    """Return a tight cue span from trustworthy word timestamps, or None."""
    accepted = [word for word in words
                if word.get('start') is not None and word.get('end') is not None
                and word.get('probability', 0) >= minimum_probability
                and word['end'] > word['start']]
    if not accepted:
        return None
    return (round(max(0, accepted[0]['start'] - padding), 3),
            round(accepted[-1]['end'] + padding, 3))


def reject_long_bridge(segment, *, maximum_duration=12):
    """Reject ASR text spanning a long gap instead of silently exporting it."""
    return segment['end'] - segment['start'] > maximum_duration


def _layout_groups(rows, starts, source_ends):
    groups, current = [], []
    for index, row in enumerate(rows):
        current.append(index)
        if (index + 1 < len(rows) and 'reading_time_limit' in row and 'reading_time_source_end' in row
                and starts[index + 1] - source_ends[index] > _ms(MAXIMUM_JOIN_GAP)):
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    return groups


def _short_reason(last, split, whole_last, single_row, cue_start, cue_end, following_start, source_end, duration_ms, gap):
    if split:
        return 'layout_split'
    stored = last.get('reading_time_limit') if whole_last else None
    if stored:
        return stored
    if duration_ms is not None and cue_end >= duration_ms - gap:
        return 'media_end'
    if following_start is not None and following_start - cue_end <= gap:
        return 'next_cue'
    if cue_end - source_end >= 1000:
        return 'hold_cap'
    if cue_end - cue_start >= 7000:
        return 'max_duration'
    if not single_row:
        return 'joined_fragments'
    return 'unexplained' if 'reading_time_limit' in last else 'not_extended'


def checked_layout(rows, target_key='sv', duration=None, *, gap=.08):
    if duration is not None and (not _finite_number(duration) or duration <= 0):
        raise ValueError('Ogiltig medielängd för undertextkontrollen.')
    duration_ms = None if duration is None else _ms(duration)
    pause = _ms(gap)
    starts, ends, source_ends, word_bounds, expected, laid = [], [], [], [], [], []
    for row in rows:
        start, end = float(row['start']), float(row['end'])
        source_end = float(row.get('reading_time_source_end', end))
        if not all(map(math.isfinite, (start, end, source_end))) or not 0 <= start < end:
            raise ValueError('Ogiltig radtid i undertextkontrollen.')
        if not start < source_end <= end:
            source_end = end
        text = row.get(target_key, row.get('sv', ''))
        words = str(text).split()
        if not words:
            raise ValueError('Tom undertextrad i undertextkontrollen; ingen tom ruta får skrivas.')
        starts.append(_ms(start))
        ends.append(_ms(end))
        source_ends.append(_ms(source_end))
        word_bounds.append((len(expected), len(expected) + len(words)))
        expected.extend(words)
        laid.append((row['start'], row['end'], text))
    cues = [cue for group in _layout_groups(rows, starts, source_ends)
            for cue in layout_cues([laid[index] for index in group])]
    written = parse_srt(format_srt(cues)) if cues else []
    if written is None or len(written) != len(cues):
        raise ValueError('Den genererade SRT-texten går inte att läsa tillbaka.')
    if [word for _, _, text in written for word in text.split()] != expected:
        raise ValueError('Ord har tappats, dubblerats eller flyttats i den genererade SRT-texten.')
    times = [(_ms(start), _ms(end)) for start, end, _ in written]
    limitations, position, first_row = [], 0, 0
    for number, ((cue_start, cue_end), (_, _, text)) in enumerate(zip(times, cues), 1):
        lines = str(text).split('\n')
        if len(lines) > MAX_LINES:
            raise ValueError('En ruta i den genererade SRT-texten har fler än två rader.')
        count = len(text.split())
        low, high = position, position + count
        position = high
        while word_bounds[first_row][1] <= low:
            first_row += 1
        last_row = first_row
        while word_bounds[last_row][1] < high:
            last_row += 1
        covered = range(first_row, last_row + 1)
        if not cue_start < cue_end:
            raise ValueError('En ruta i den genererade SRT-texten slutar innan den börjar.')
        if number > 1 and cue_start < times[number - 2][0]:
            raise ValueError('Tiderna i den genererade SRT-texten är inte i ordning.')
        if low == word_bounds[first_row][0]:
            if cue_start != starts[first_row]:
                raise ValueError('En rutas start har flyttats i den genererade SRT-texten.')
        elif not starts[first_row] < cue_start < ends[first_row]:
            raise ValueError('En delad ruta börjar utanför sin rad i den genererade SRT-texten.')
        whole_last = high == word_bounds[last_row][1]
        if whole_last:
            if cue_end != ends[last_row]:
                raise ValueError('En rutas slut skiljer sig från radens visningstid i den genererade SRT-texten.')
        elif not starts[last_row] < cue_end < ends[last_row]:
            raise ValueError('En delad ruta slutar utanför sin rad i den genererade SRT-texten.')
        ids = [rows[index].get('id') for index in covered]
        base = {'start': cue_start / 1000, 'end': cue_end / 1000, 'cue': number, 'ids': ids}
        following = times[number] if number < len(times) else None
        if following is not None and cue_end > following[0]:
            nxt = last_row if not whole_last else last_row + 1
            if nxt == last_row or nxt >= len(rows) or source_ends[last_row] <= starts[nxt]:
                raise ValueError('Den genererade SRT-texten har ett nytt överlapp mellan två rutor.')
            limitations.append({**base, 'reason': 'source_overlap', 'kinds': ['overlap']})
        if duration_ms is not None and cue_end > duration_ms:
            if source_ends[last_row] <= duration_ms:
                raise ValueError('En ruta i den genererade SRT-texten visas efter mediets slut.')
            limitations.append({**base, 'reason': 'source_past_media_end', 'kinds': ['media_end']})
        if any(len(line) > MAX_LINE for line in lines):
            limitations.append({**base, 'reason': 'too_short_to_split', 'kinds': ['long_line']})
        length, characters = cue_end - cue_start, len(visible_text(text))
        kinds = [kind for kind, applies in (
            ('short', length < _ms(READABLE_MINIMUM_SECONDS)), ('under_one_second', length < 1000),
            ('fast', characters * 1000 > FAST_REPORT_CPS[0] * length), ('very_fast', characters * 1000 > FAST_REPORT_CPS[1] * length))
            if applies]
        if kinds:
            single = first_row == last_row
            split = single and (low != word_bounds[first_row][0] or not whole_last)
            reason = _short_reason(rows[last_row], split, whole_last, single, cue_start, cue_end,
                                   following[0] if following else None, source_ends[last_row], duration_ms, pause)
            limitations.append({**base, 'reason': reason, 'kinds': kinds, 'seconds': length / 1000, 'chars': characters,
                                'cps': round(characters * 1000 / length, 1)})
    return cues, limitations


def limitation_counts(limitations):
    counts = {kind: 0 for kind in ('short', 'under_one_second', 'fast', 'very_fast', 'long_line', 'overlap', 'media_end')}
    reasons = {}
    for item in limitations:
        for kind in item['kinds']:
            counts[kind] = counts.get(kind, 0) + 1
        if set(item['kinds']) & {'short', 'under_one_second', 'fast', 'very_fast'}:
            reasons[item['reason']] = reasons.get(item['reason'], 0) + 1
    return {**counts, 'reasons': dict(sorted(reasons.items()))}


REDIVIDE_VERSION = 'redivide-0.8.545.1'
_SENTENCE_END = re.compile(r'[.!?…]["”»’)]*$')
_CLAUSE_WORDS = {'och', 'men', 'som', 'att', 'när', 'för', 'eller', 'så', 'om', 'innan', 'medan', 'fast', 'eftersom'}
_REDIVIDE_PROTECTED = ('protected', 'locked', 'sv_protected')
_MAX_MOVED_WORDS = 3
_PROPORTION_TOLERANCE = .15


def _deficit(start_ms, end_ms, text):
    need = max(_ms(READABLE_MINIMUM_SECONDS), -(-len(visible_text(text)) * 1000 // READABLE_CHARACTERS_PER_SECOND))
    return max(0, need - (end_ms - start_ms))


def _safe_words(row):
    words = row.get('words') or row.get('asr_words')
    if not isinstance(words, list) or not words:
        return None
    start, end, previous = float(row['start']), float(row['end']), None
    for word in words:
        if not isinstance(word, dict) or not all(_finite_number(word.get(key)) for key in ('start', 'end')):
            return None
        if 'probability' in word and not (_finite_number(word['probability']) and word['probability'] >= .35):
            return None
        if not start <= word['start'] < word['end'] <= end or previous is not None and word['start'] < previous:
            return None
        previous = word['end']
    return words


def _pair_reason(first, second, target_key, merged, gap):
    for row in (first, second):
        if any(row.get(key) for key in _REDIVIDE_PROTECTED):
            return 'protected'
        if 'reading_time_source_end' in row:
            return 'already_padded'
        text = row.get(target_key)
        if not isinstance(text, str) or not text.split() or _FORMATTING.search(text):
            return 'text'
    if not first.get('speaker') or not second.get('speaker'):
        return 'speaker_unknown'
    for key in ('speaker', 'source_language', 'language', 'lang'):
        if first.get(key) != second.get(key):
            return 'speaker_change' if key == 'speaker' else 'language_change'
    if _SENTENCE_END.search(first[target_key].strip()) or second[target_key].lstrip().startswith(('-', '–', '—')):
        return 'sentence_end'
    if float(second['start']) - float(first['end']) > MAXIMUM_JOIN_GAP:
        return 'pause'
    if not any(start <= float(first['end']) and float(second['start']) <= end for start, end in merged):
        return 'pause'
    if _safe_words(first) is None or _safe_words(second) is None:
        return 'no_word_times'
    return None


def _clause_split(words, split):
    left = words[split - 1]
    if _SENTENCE_END.search(left):
        return False
    return left.endswith((',', ';', ':')) or words[split].lower().strip(',;:') in _CLAUSE_WORDS


def redivide_with_reasons(rows, spans, duration, target_key='sv', *, gap=.08):
    original = [dict(row) for row in rows or []]
    notes = []
    try:
        if not _finite_number(duration) or duration <= 0:
            return original, [{'ids': [], 'outcome': 'kept', 'reason': 'invalid_input'}]
        merged = _merged_spans(spans or [], duration)
        for row in original:
            start, end = float(row['start']), float(row['end'])
            if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end <= duration:
                return [dict(row) for row in rows], [{'ids': [], 'outcome': 'kept', 'reason': 'invalid_input'}]
    except (KeyError, TypeError, ValueError):
        return [dict(row) for row in rows or []], [{'ids': [], 'outcome': 'kept', 'reason': 'invalid_input'}]
    result = [dict(row) for row in original]
    touched = set()
    for index in range(len(result) - 1):
        first, second = result[index], result[index + 1]
        if index in touched or (first.get(target_key) is None):
            continue
        a_start, a_end, b_start, b_end = (_ms(first['start']), _ms(first['end']), _ms(second['start']), _ms(second['end']))
        before = (_deficit(a_start, a_end, first.get(target_key)), _deficit(b_start, b_end, second.get(target_key)))
        if not isinstance(first.get(target_key), str) or not isinstance(second.get(target_key), str) or max(before) == 0:
            continue
        ids = [first.get('id'), second.get('id')]
        reason = _pair_reason(first, second, target_key, merged, gap)
        if reason:
            notes.append({'ids': ids, 'outcome': 'kept', 'reason': reason})
            continue
        left_words, right_words = first[target_key].split(), second[target_key].split()
        swedish = left_words + right_words
        source = _safe_words(first) + _safe_words(second)
        total_chars = len(' '.join(swedish))
        span_ms = _ms(source[-1]['end']) - _ms(source[0]['start'])
        best = None
        for split in range(max(1, len(left_words) - _MAX_MOVED_WORDS), min(len(swedish) - 1, len(left_words) + _MAX_MOVED_WORDS) + 1):
            if split == len(left_words) or not _clause_split(swedish, split):
                continue
            moved_left = split > len(left_words)  # Swedish words and the time boundary must move the same way
            share = len(' '.join(swedish[:split])) / total_chars
            for boundary in range(1, len(source)):
                if boundary == len(_safe_words(first)) or (boundary > len(_safe_words(first))) != moved_left:
                    continue
                new_a_end, new_b_start = _ms(source[boundary - 1]['end']), _ms(source[boundary]['start'])
                if span_ms <= 0 or abs((new_a_end - _ms(source[0]['start'])) / span_ms - share) > _PROPORTION_TOLERANCE:
                    continue
                if not a_start < new_a_end <= new_b_start < b_end or new_b_start - new_a_end < _ms(gap):
                    continue
                left_text, right_text = ' '.join(swedish[:split]), ' '.join(swedish[split:])
                after = (_deficit(a_start, new_a_end, left_text), _deficit(new_b_start, b_end, right_text))
                if max(after) < max(before) and all(a <= b for a,b in zip(after,before)):
                    key = (max(after), sum(after), abs(split - len(left_words)))
                    if best is None or key < best[0]:
                        best = (key, split, boundary, new_a_end, new_b_start, left_text, right_text)
        if best is None:
            notes.append({'ids': ids, 'outcome': 'kept', 'reason': 'no_better_division'})
            continue
        _, split, boundary, new_a_end, new_b_start, left_text, right_text = best
        trace = {'version': REDIVIDE_VERSION, 'pair': ids,
                 'before': [{'start': first['start'], 'end': first['end'], 'text': first[target_key]},
                            {'start': second['start'], 'end': second['end'], 'text': second[target_key]}]}
        result[index] = {**first, target_key: left_text, 'end': new_a_end / 1000, 'words': source[:boundary], 'redivided': trace}
        result[index + 1] = {**second, target_key: right_text, 'start': new_b_start / 1000, 'words': source[boundary:],
                             'redivided': trace}
        for n in (index, index+1):
            if 'asr_words' in result[n]:
                # The ASR transcript and its checksums remain immutable. Store display evidence separately.
                result[n]['display_words'] = result[n].pop('words')
        touched.update((index, index + 1))
        notes.append({'ids': ids, 'outcome': 'redivided', 'reason': None, 'moved_words': split - len(left_words)})
    return result, notes


def redivide(rows, spans, duration, target_key='sv'):
    return redivide_with_reasons(rows, spans, duration, target_key)[0]


def written_metrics(text):
    cues = parse_srt(text)
    if not cues:
        return {'invalid':1}, []
    counts = dict(cues=len(cues), under_one_second=0, short=0, fast=0, very_fast=0, overlap=0)
    times = []
    for a,b,line in cues:
        ms = _ms(b)-_ms(a)
        counts['overlap'] += int(bool(times) and a < times[-1][1])
        counts['under_one_second'] += int(ms<1000)
        counts['short'] += int(ms<1200)
        for key,rate in zip(('fast','very_fast'), FAST_REPORT_CPS):
            counts[key] += int(len(visible_text(line))*1000 > ms*rate)
        times.append((a,b))
    return counts,times
