"""Conservative subtitle timing helpers based on independently detected speech."""
import bisect
from itertools import combinations
import math
import os
import re

from speech_intervals import speaker, speaker_relation, speaker_support
from subtitle_layout import (protected_cut, validate_cues, MAX_LINE, MAX_LINES, MAXIMUM_JOIN_GAP, _HOLDS_NEXT, _split_points, ends_sentence, format_srt, has_content, is_wide,
                             layout_cues, parse_srt, readable_pair, units, width, wrap_lines)


# language, source language, media type and execution path (CPU, local GPU, cloud); only visible characters and times are measured.
READABLE_MINIMUM_SECONDS = 1.2
READABLE_CHARACTERS_PER_SECOND = 16
FAST_REPORT_CPS = (16, 20)
# A cue or line of only sentence punctuation ("...", "-", "।") is never written on its own; a music note or other symbol is content.
_BARE_PUNCTUATION = re.compile(r'[\s.,!?…;:\-–—"\'”’»«।॥。、，！？「」]+')
_FORMATTING = re.compile(r'<[^<>]*>|\{\\[^{}]*\}')
# Fixed reason codes, most specific bound first when two bounds tie.
_BOUND_ORDER = ('next_cue', 'next_voice', 'media_end', 'max_duration', 'hold_cap')

# start (a held fragment from a short re-read, a conflict between a short and a longer reading, an uncertain pause word ...).
UNCERTAIN_SOURCE_KEYS = ('source_unclear', 'source_cut_off', 'source_retry_fragment', 'source_context_conflict', 'timing_disputed',
                         'seam_unmatched', 'pause_word_uncertain', 'source_uncertain', 'source_doubtful', 'boundary_uncertain')
_CUT_OFF_KEYS = ('source_cut_off', 'source_retry_fragment')

BREAK_KEY = 'break_before_578'

FREE_HOLD_SECONDS = 2.0


def _words(text):
    return frozenset(text.split())


GRAMMAR = {
    'sv': (_words('och men eller att som när om så än för utan en ett mr mrs ms dr'),
           _words('den det de dem i på av till från med under över vid mot hos min mitt mina din ditt dina sin sitt sina hans hennes '
                  'vår vårt våra er ert era deras herr fru')),
    'en': (_words('the a an and but or mr mrs ms dr'), _words('of to in on at for')),
    'no': (_words('og men eller at som når om så enn for en ei et hr dr'),
           _words('den det de dem i på av til fra med under over ved mot hos uten min mitt mine din ditt dine sin sitt sine hans hennes '
                  'vår vårt våre deres fru')),
    'da': (_words('og men eller at som når om så end for en et hr dr'),
           _words('den det de dem i på af til fra med under over ved mod hos uden min mit mine din dit dine sin sit sine hans hendes '
                  'vores deres fru')),
    'de': (_words('und aber oder dass weil wenn als ob ein eine einen einem einer eines hr fr dr'),
           _words('der die das den dem des in an auf aus bei mit von zu vor für um über unter nach durch ohne gegen mein meine dein '
                  'deine sein seine ihr ihre unser unsere herr frau')),
    'fr': (_words('et mais ou que qui si parce le la les un une des du de mon ma mes ton ta tes son sa ses mr mme dr'),
           _words('à en dans sur sous avec sans pour par chez vers contre')),
    'it': (_words('e ed o ma che se perché il lo la i gli le un uno una di del dello della dei degli delle dr sig'),
           _words('a in con su per tra fra da')),
    'es': (_words('y e o u pero que si porque el la los las un una unos unas mi tu su mis tus sus de del al dr sr sra'),
           _words('a en con por para sin sobre entre hasta desde')),
    'ru': (_words('и а но или что если когда чтобы в на с к у о из за по до от для без над под при'), frozenset()),
}

_PRONOUNS = _words('den det de dem hans hennes hendes deras deres')
GRAMMAR['nn'] = (GRAMMAR['no'][0] | _words('og når ikkje ein eit'), GRAMMAR['no'][1] | _words('dei frå dykk'))


def base_language(code):
    return str(code or '').replace('_', '-').split('-')[0].casefold()


def holds_next(word, language):
    binding, open_words = GRAMMAR.get(base_language(language), (_HOLDS_NEXT, frozenset()))
    return str(word).casefold() in binding | open_words


def target_text(row, target_key='sv'):
    return row.get(target_key, row.get('sv', ''))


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


def _pad_readable(result, spans, duration, target_key, maximum_hold, maximum_duration, gap, free_hold=None):
    settings = (duration, maximum_hold, maximum_duration, gap)
    if not all(_finite_number(value) for value in settings) or duration <= 0 or min(maximum_hold, maximum_duration, gap) < 0:
        raise ValueError('Ogiltiga gränser för undertextens lästid.')
    if not result:
        return result, []
    merged = _merged_spans(spans or [], duration)
    voice_starts = [_ms(start) for start, _ in merged]
    hold, longest, pause, media_end = _ms(maximum_hold), _ms(maximum_duration), _ms(gap), _ms(duration)
    if free_hold is not None and (not _finite_number(free_hold) or free_hold < 0):
        raise ValueError('Ogiltiga gränser för undertextens lästid.')
    longer = hold if free_hold is None else max(hold, _ms(free_hold))
    planned = []
    for row in result:
        start, end = float(row['start']), float(row['end'])
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start <= end <= duration:
            raise ValueError('Ogiltig radtid för undertextens lästid.')
        zero = row.get('reading_time_zero_length') is True or _ms(start) == _ms(end)
        source_end = float(row.get('reading_time_source_end', end))
        if not math.isfinite(source_end) or not (start < source_end or zero and _ms(source_end) == _ms(start)) or source_end > end:
            raise ValueError('Ogiltig ursprungstid för undertextens lästid.')
        if zero:
            # A recognised word without measurable length ("Nej" with start == end): never exported with zero time. It is shown
            # in the free space after it, bounded like any other row; the speech time itself is unchanged and kept in the row.
            row['reading_time_zero_length'] = True
        planned.append((_ms(start), _ms(source_end), source_end))
    changes = []
    for index, row in enumerate(result):
        start, source_end, source_end_value = planned[index]
        characters = len(visible_text(row.get(target_key)))
        target = start + max(_ms(READABLE_MINIMUM_SECONDS), -(-characters * 1000 // READABLE_CHARACTERS_PER_SECOND))
        zero = row.get('reading_time_zero_length') is True
        if target <= source_end:
            display_end, limit = source_end, None
        elif not merged and not zero:
            # No speech evidence: keep the times as they are and say why the row stays short.
            row['reading_time_limit'] = None if _ms(row['end']) >= target else 'no_speech_evidence'
            continue
        else:
            bounds = {'hold_cap': source_end + hold, 'max_duration': start + longest, 'media_end': media_end}
            if index + 1 < len(result):
                bounds['next_cue'] = planned[index + 1][0] - pause
            voice = bisect.bisect_left(voice_starts, source_end)

            if longer > hold and merged and (not voice or _ms(merged[voice - 1][1]) <= source_end + hold):
                bounds['hold_cap'] = source_end + longer
            if voice < len(voice_starts):
                bounds['next_voice'] = voice_starts[voice] - pause
            cap = min(bounds.values())
            display_end = max(source_end, min(target, cap))
            if zero and display_end <= start:
                raise ValueError(f"Rad {row.get('id')} saknar mätbar längd och har inget ledigt utrymme; ingen nolltid får skrivas.")
            limit = None if display_end >= target else next(code for code in _BOUND_ORDER if bounds.get(code) == cap)
        row['reading_time_limit'] = limit
        if display_end > source_end:
            row['end'] = display_end / 1000
            row['reading_time_source_end'] = source_end_value
            changes.append({'id': row['id'], 'cue_end_before': source_end_value, 'display_end': row['end'],
                            **({'zero_length': True} if zero else {}),
                            'cps_before': round(characters * 1000 / max(1, source_end - start), 1),
                            'cps_after': round(characters * 1000 / (display_end - start), 1),
                            'target_end': target / 1000, 'limit': limit})
        else:
            row['end'] = source_end_value
            row.pop('reading_time_source_end', None)
    return result, changes


def pad_reading_time(rows, spans, duration, *, target_key='sv', characters_per_second=20,
                     maximum_hold=1.0, maximum_duration=7.0, gap=.08, readable=False, free_hold=None):
    result = [dict(row) for row in rows]
    if readable:
        return _pad_readable(result, spans, duration, target_key, maximum_hold, maximum_duration, gap, free_hold)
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


_SPEAKER_KEYS = ('speaker', 'speaker_id')
_LANGUAGE_KEYS = ('source_language', 'translation_source_language', 'language', 'lang')
_UNKNOWN_LABELS = {'', '?', 'unknown', 'unk', 'und', 'none', 'auto', 'mul', 'mixed', 'n/a'}


def known_label(label):
    return (isinstance(label, str) and not re.fullmatch(r'speaker[ _-]*[0-9]*', label.strip(), re.I)
            and label.strip().casefold() not in _UNKNOWN_LABELS)


def boundary_between(first, second):
    who = [str(speaker(row)).strip().casefold() for row in (first, second)]
    if who[0] != who[1] and not _UNKNOWN_LABELS.intersection(who):
        return 'speaker_change'
    primary = [next((r[k] for k in _LANGUAGE_KEYS if known_label(r.get(k))), None) for r in (first, second)]
    if all(primary) and primary[0].strip().casefold() != primary[1].strip().casefold():
        return 'language_change'
    for key in _LANGUAGE_KEYS:
        a, b = first.get(key), second.get(key)
        if known_label(a) and known_label(b) and a.strip().casefold() != b.strip().casefold():
            return 'language_change'
    return None


def _layout_groups(rows, starts, source_ends, screen_ends=None):
    groups, current = [], []
    # Carry every known label across unlabeled rows, independently for speaker and language.
    known = {}
    for index, row in enumerate(rows):
        current.append(index)
        who = speaker(row)
        if str(who).strip().casefold() not in _UNKNOWN_LABELS:
            known['speaker_id'] = who
        for key in _LANGUAGE_KEYS:
            if known_label(row.get(key)):
                known[key] = row[key]
        if index + 1 < len(rows) and (rows[index + 1].get(BREAK_KEY)
                or speaker_relation(row, rows[index + 1])[0] == 'different'
                or any(speaker_support(r)['reason'] in _SAME_ID_BLOCKING for r in (row, rows[index+1]))
                or (screen_ends is not None and speaker_relation(row, rows[index + 1])[0] != 'same')):
            # An evidenced utterance boundary (part 4): never joined again, whatever the gap or the case of the next word.
            groups.append(current)
            current, known = [], {}
        elif (screen_ends is not None and index + 1 < len(rows)
                and any(screen_ends[i]-starts[i] < 200 for i in (index,index+1))):
            # Do not let the generic fragment join hide a flash before checking ownership.
            groups.append(current)
            current, known = [], {}
        elif index + 1 < len(rows) and (boundary_between(row, rows[index + 1])
                                      or boundary_between(known, rows[index + 1])):
            groups.append(current)
            current, known = [], {}
        elif (index + 1 < len(rows) and 'reading_time_limit' in row and 'reading_time_source_end' in row
                and starts[index + 1] - source_ends[index] > _ms(MAXIMUM_JOIN_GAP)):
            groups.append(current)
            current, known = [], {}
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


def _readable_layout(cues, rows, word_bounds, starts, ends, source_ends, join_short, target_key='sv'):
    floor = _ms(READABLE_MINIMUM_SECONDS)
    by_word = {lo: i for i,(lo,hi) in enumerate(word_bounds)}
    position = 0
    bounds = []
    for _, _, text in cues:
        end = position + len(units(text))
        bounds.append((position,end))
        position = end

    def rates(pair):
        return [len(visible_text(text))*1000/(_ms(b)-_ms(a)) for a,b,text in pair]

    def protected(i):
        row = rows[i]
        text = str(target_text(row, target_key) or '').strip()
        return (not text or 'reading_time_limit' not in row
                or (i > 0 and ends[i-1] > starts[i])
                or (i+1 < len(rows) and starts[i+1] < ends[i])
                or any(row.get(k) for k in _REDIVIDE_PROTECTED)
                or _FORMATTING.search(text) or text.startswith(('-', '–', '—', '♪'))
                or '\n' in text or 'no_speech_evidence' == row.get('reading_time_limit'))

    output = []
    n = 0
    while n < len(cues):
        a,b,text = cues[n]
        lo,hi = bounds[n]
        i = by_word.get(lo)
        if i is not None and not protected(i) and _ms(a) == starts[i] and n+1 < len(cues):
            c,d,tail = cues[n+1]
            # A single long source row split into exactly two screens. Never cross
            # a different source row or turn two independent replies into one.
            if (bounds[n+1][1] == word_bounds[i][1] and _ms(d) == ends[i] and _ms(b) == _ms(c)
                    and 0 < min(_ms(b)-_ms(a),_ms(d)-_ms(c)) < floor
                    and not _SENTENCE_END.search(text.strip())
                    and text.split()+tail.split() == str(target_text(rows[i], target_key)).split()
                    and units(text) == text.split()):
                pair = readable_pair(float(a), float(d), str(target_text(rows[i], target_key)), hi-lo, floor)
                if pair:
                    before, after = rates(cues[n:n+2]), rates(pair)
                    if all(sum(x>limit for x in after) <= sum(x>limit for x in before)
                           for limit in FAST_REPORT_CPS) and max(after) <= max(before)+.1:
                        output.extend(pair)
                        n += 2
                        continue


            # explicit speaker and language metadata, never infer them from text.
            if (join_short and hi == word_bounds[i][1] and known_label(speaker(rows[i]))
                    and known_label(rows[i].get('source_language')) and 0 < _ms(b)-_ms(a) < 500):
                previous_n = n
                joined = text
                for offset in (1,2):
                    j = i + offset
                    if j >= len(rows) or n+offset >= len(cues) or bounds[n+offset] != word_bounds[j]:
                        break
                    if (protected(j) or rows[j].get(BREAK_KEY) or starts[j]-starts[i] > 500 or ends[j-1] != starts[j]
                            or rows[j-1].get('reading_time_limit') != 'next_cue'
                            or rows[j].get('reading_time_limit') == 'next_voice'
                            or '?' in joined or '?' in cues[n+offset][2]
                            or starts[j] <= starts[j-1] or ends[j] != _ms(cues[n+offset][1])
                            or starts[j] != _ms(cues[n+offset][0])
                            or source_ends[j-1] != starts[j] or source_ends[j] <= starts[j]
                            or any(r.get('source_unclear') or r.get('source_cut_off') for r in rows[i:j+1])
                            or any(rows[i].get(k) != rows[j].get(k)
                                   for k in ('speaker','source_language','language','lang'))
                            or boundary_between(rows[j-1], rows[j])
                            or speaker_relation(rows[j-1], rows[j])[0] != 'same'):
                        break
                    joined = wrap_lines(joined+' '+cues[n+offset][2])
                    if not joined or ends[j]-starts[i] > 7000:
                        break
                    if not _deficit(starts[i],ends[j],joined):
                        output.append((a,cues[n+offset][1],joined))
                        n += offset+1
                        break
                if n != previous_n:
                    continue
        output.append(cues[n])
        n += 1
    return output


def _join_barrier(r, s, x, y, key):
    who = speaker(r)
    if (not (known_label(who) or type(who) is int and who >= 0) or speaker_relation(r, s)[0] != 'same'
            or any(r.get(k) != s.get(k) for k in _SPEAKER_KEYS)):
        return 'speaker_change' if speaker_relation(r, s)[0] == 'different' else 'speaker_unknown'
    if (not known_label(r.get('source_language')) or boundary_between(r, s)
            or any(r.get(k) != s.get(k) for k in _LANGUAGE_KEYS)):
        return 'language_change'
    if any(r.get(k) != s.get(k) for k in ('track', 'track_id', 'channel', 'source_reader')):
        return 'scope_differs'
    if any(row.get(k) for row in (r, s) for k in
           (*_REDIVIDE_PROTECTED, key+'_protected', 'source_unclear', 'source_cut_off',
            'redivided', 'seam_unmatched', 'boundary_findings', 'timing_disputed')):
        return 'protected'
    if r.get('reading_time_limit') in ('next_voice', 'no_speech_evidence'):
        return r['reading_time_limit']
    if any(t.lstrip().startswith(('-', '–', '—', '♪')) or _FORMATTING.search(t) or '?' in t for t in (x, y)):
        return 'dialogue_or_format'
    return None


def safe_join_enabled():
    return os.getenv('SUBSYNQ_SAFE_JOIN', '1') != '0'


SAFE_JOIN_VERSION = 'safe-join-0.8.590.1'
SAFE_JOIN_LEAD_MS = 500


def _safe_joins(cues, rows, word_bounds, starts, ends, source_ends, key, notes=None):
    whole = {bounds: i for i, bounds in enumerate(word_bounds)}
    mapping, position = [], 0
    for _, _, text in cues:
        high = position + len(units(text))
        mapping.append(whole.get((position, high)))
        position = high
    candidates = []
    for n, (left, right) in enumerate(zip(cues, cues[1:])):
        i, j = mapping[n:n+2]
        if i is None or j != i + 1:
            continue
        (a, b, x), (c, d, y) = left, right
        if [_ms(v) for v in (a, b, c, d)] != [starts[i], ends[i], starts[j], ends[j]]:
            continue
        missing = _deficit(starts[i], ends[i], x), _deficit(starts[j], ends[j], y)
        if not any(missing) or starts[j] - source_ends[i] > _ms(MAXIMUM_JOIN_GAP):
            continue
        r, s = rows[i], rows[j]
        joined, reason = None, None
        if min(ends[i]-starts[i], ends[j]-starts[j]) < 200:
            reason = 'extreme'
        elif s.get(BREAK_KEY):
            reason = 'utterance_boundary'
        elif any(row.get(k) for row in (r, s) for k in UNCERTAIN_SOURCE_KEYS):
            reason = 'protected'
        elif ends[i] > starts[j] or (i and ends[i-1] > starts[i]) or (j+1 < len(rows) and ends[j] > starts[j+1]):
            reason = 'overlap'
        else:
            reason = _join_barrier(r, s, x, y, key)
        if reason is None:
            last = x.split()[-1]
            if is_wide(x + y):
                reason = 'wide_script'
            elif _SENTENCE_END.search(x.strip()) or ends_sentence(last) or last[-1] in '؟۔':
                reason = 'sentence_end'
            elif not (last.endswith((',', ';', ':')) or next((c for c in y if c.isalpha()), '').islower()
                      or holds_next(last, key) and not (base_language(key) in ('sv', 'no', 'nn', 'da') and last.casefold() in _PRONOUNS)):
                reason = 'no_continuation'
            elif _safe_words(r) is None or _safe_words(s) is None:
                reason = 'no_word_times'
            elif starts[j] - starts[i] > SAFE_JOIN_LEAD_MS:
                reason = 'too_early'
            elif ends[j] - starts[i] > 7000:
                reason = 'max_duration'
            else:
                joined = wrap_lines(x + ' ' + y)
                if not joined:
                    reason = 'no_layout'
                elif _deficit(starts[i], ends[j], joined) > min(missing):
                    reason = 'no_better_reading_time'
        if notes is not None:
            notes.append(dict(ids=[r.get('id'), s.get('id')], cue=n+1, missing_ms=sum(missing), outcome='kept', reason=reason,
                              version=SAFE_JOIN_VERSION))
        if reason is None:
            candidates.append((_deficit(starts[i], ends[j], joined) - sum(missing), n, (a, d, joined),
                               None if notes is None else notes[-1]))
    chosen, used = {}, set()
    for gain, n, cue, note in sorted(candidates, key=lambda item: item[:2]):
        if used.intersection((n, n+1)):
            if note:
                note['reason'] = 'neighbour_joined'
            continue
        chosen[n] = cue
        used.update((n, n+1))
        if note:
            note.update(outcome='joined', gained_ms=-gain)
    return [chosen.get(n, cue) for n, cue in enumerate(cues) if n-1 not in chosen]


def _extreme_pairs(cues, rows, word_bounds, starts, ends, source_ends, key):
    boundaries = {bounds: i for i, bounds in enumerate(word_bounds)}
    mapping, candidates, pos = [], [], 0
    for a, b, text in cues:
        hi = pos + len(units(text))
        mapping.append(boundaries.get((pos, hi)))
        pos = hi
    for n, (left, right) in enumerate(zip(cues, cues[1:])):
        i, j = mapping[n:n+2]
        if i is None or j != i+1:
            continue
        a, b, x = left
        c, d, y = right
        lengths = (ends[i]-starts[i], ends[j]-starts[j])
        if (min(lengths) <= 0 or min(lengths) >= 200
                or [_ms(v) for v in (a,b,c,d)] != [starts[i],ends[i],starts[j],ends[j]]
                or not 0 <= starts[j]-ends[i] <= 80 or not 0 <= starts[j]-source_ends[i] <= 80
                or not 200 <= ends[j]-starts[i] <= 7000
                or (i and ends[i-1] > starts[i]) or (j+1 < len(rows) and ends[j] > starts[j+1])):
            continue
        r, s = rows[i], rows[j]
        if s.get(BREAK_KEY):
            continue
        if any(ms < 200 and not _supported_short(row) for row,ms in zip((r,s), lengths)):
            continue
        if _join_barrier(r, s, x, y, key):
            continue

        # honour the same anticipation limit.
        if starts[j]-starts[i] > 500:
            continue
        joined = wrap_lines(x+' '+y)
        if not joined:
            continue
        gain = (_deficit(starts[i],ends[i],x) + _deficit(starts[j],ends[j],y)
                - _deficit(starts[i],ends[j],joined))
        if gain > 0:
            candidates.append((-sum(ms < 200 for ms in lengths), -gain, n, (a,d,joined)))
    chosen, used = {}, set()
    for _, _, n, cue in sorted(candidates):
        if not used.intersection((n,n+1)):
            chosen[n] = cue
            used.update((n,n+1))
    return [chosen.get(n, cue) for n, cue in enumerate(cues) if n-1 not in chosen]


def _supported_short(row):
    from source_units import comparison
    if any(row.get(k) for k in ('source_unclear','source_cut_off','timing_disputed','redivided')):
        return False
    words = _safe_words(row)
    if not words or words[-1]['end'] > row.get('reading_time_source_end', row['end']):
        return False
    parts = [w.get('text') or w.get('word') for w in words]
    return (all(isinstance(t,str) and t.strip() for t in parts)
            and bool(comparison(row.get('source','')))
            and comparison(' '.join(parts)) == comparison(row['source']))


def display_parts_valid(rows):
    previous = None
    seen = set()
    for row in rows:
        i = row.get('id')
        part = row.get('display_part_578')
        if previous is not None and i == previous.get('id'):
            first = previous.get('display_part_578')
            if (not isinstance(part, dict) or not isinstance(first, dict) or part.get('id') != i or first.get('id') != i
                    or part.get('part') != first.get('part', -2) + 1 or not row.get(BREAK_KEY)):
                return False
        elif i in seen:
            return False
        seen.add(i)
        previous = row
    return True


def _row_word_bounds(rows, key):
    bounds, position = [], 0
    for row in rows:
        count = len(units(target_text(row, key)))
        bounds.append((position, position + count))
        position += count
    return bounds


def _cue_rows(texts, bounds):
    result, position, first = [], 0, 0
    for text in texts:
        low, high = position, position + len(units(text))
        position = high
        while first < len(bounds) and bounds[first][1] <= low:
            first += 1
        last = first
        while last < len(bounds) and bounds[last][1] < high:
            last += 1
        result.append((first, min(last, len(bounds) - 1)))
    return result


def export_check(text, rows, key, owners, duration, *, cues=None, limits=()):
    parsed = parse_srt(text)
    if not parsed or len(parsed) != len(owners) or (cues is not None and text != format_srt(cues)):
        raise ValueError('Ogiltigt antal visningar.')
    by_id = {row.get('id'): row for row in rows}
    if ((len(by_id) != len(rows) and not display_parts_valid(rows))
            or any(not ids or any(i not in by_id for i in ids) for ids in owners)
            or [w for _,_,t in parsed for w in units(t)] !=
               [w for row in rows for w in units(row[key])]):
        raise ValueError('Ogiltig koppling till källraderna.')
    covered = _cue_rows([t for _, _, t in parsed], _row_word_bounds(rows, key))
    times = [(_ms(a),_ms(b)) for a,b,_ in parsed]
    if cues is not None and times != [(_ms(a),_ms(b)) for a,b,_ in cues]:
        raise ValueError('Tiderna ändrades vid SRT-formatering.')
    validate_cues(parsed, _ms(duration) if duration is not None else None)
    summary = dict(blocked=0, extreme=0, rejected=0, minimum_ms=0, characters_ms=0,
                   events=[], omitted=0)
    for n, (a,b) in enumerate(times):
        ms = b-a
        minimum = max(0, 1200-ms)
        summary['minimum_ms'] += minimum
        summary['characters_ms'] += _deficit(a,b,parsed[n][2])-minimum
        if ms >= 200:
            continue
        summary['extreme'] += 1
        neighbours = [j for j in (n-1,n+1) if 0 <= j < len(times)]
        if any(times[j][1]-times[j][0] < 200 and
               max(a,times[j][0])-min(b,times[j][1]) <= 80 for j in neighbours):
            reason = 'extreme_sequence'
        elif (len(owners[n]) != 1 or any(set(owners[n]).intersection(owners[j]) for j in neighbours)
              or covered[n][0] != covered[n][1] or not _supported_short(rows[covered[n][0]])):
            reason = 'unsupported_time'
        else:
            reason = 'extrem_kort'
        if reason != 'extrem_kort':
            summary['blocked'] = 1
            summary['rejected'] += 1
        if len(summary['events']) < 64:
            summary['events'].append(dict(cue=n+1,start_ms=a,end_ms=b,reason=reason))
        else:
            summary['omitted'] += 1
    return summary


def checked_layout(rows, target_key='sv', duration=None, *, gap=.08, join_short=False, ownership=None, rescue=False,
                   same_id=None, notes=None, balance=None, safe_join=None, joins=None):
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
        text = target_text(row, target_key)
        words = units(text)
        if not words:
            raise ValueError('Tom undertextrad i undertextkontrollen; ingen tom ruta får skrivas.')
        if _BARE_PUNCTUATION.fullmatch(str(text)):
            raise ValueError('Fristående interpunktion utan ord i undertextkontrollen; ingen sådan ruta får skrivas.')
        starts.append(_ms(start))
        ends.append(_ms(end))
        source_ends.append(_ms(source_end))
        word_bounds.append((len(expected), len(expected) + len(words)))
        expected.extend(words)
        laid.append((row['start'], row['end'], text))
    cues = [cue for group in _layout_groups(rows, starts, source_ends, ends if rescue else None)
            for cue in layout_cues([laid[index] for index in group])]
    # The readable screen layout is a universal rule: the same for every target language.
    if rescue:
        cues = _extreme_pairs(cues, rows, word_bounds, starts, ends, source_ends, target_key)
    cues = _readable_layout(cues, rows, word_bounds, starts, ends, source_ends, join_short, target_key)
    if rescue and (same_id if same_id is not None else same_id_enabled()):
        cues = _same_id_division(cues, rows, word_bounds, target_key, notes,
                                 balance=balance_enabled() if balance is None else bool(balance))
    if rescue and (safe_join if safe_join is not None else safe_join_enabled()):
        cues = _safe_joins(cues, rows, word_bounds, starts, ends, source_ends, target_key, joins)
    written = parse_srt(format_srt(cues)) if cues else []
    if written is None or len(written) != len(cues):
        raise ValueError('Den genererade SRT-texten går inte att läsa tillbaka.')
    if [word for _, _, text in written for word in units(text)] != expected:
        raise ValueError('Ord har tappats, dubblerats eller flyttats i den genererade SRT-texten.')
    times = [(_ms(start), _ms(end)) for start, end, _ in written]
    limitations, position, first_row = [], 0, 0
    for number, ((cue_start, cue_end), (_, _, text)) in enumerate(zip(times, cues), 1):
        lines = str(text).split('\n')
        if len(lines) > MAX_LINES:
            raise ValueError('En ruta i den genererade SRT-texten har fler än två rader.')
        count = len(units(text))
        if any(_BARE_PUNCTUATION.fullmatch(line) for line in lines):
            raise ValueError('En rad i den genererade SRT-texten består bara av interpunktion.')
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
        if ownership is not None:
            ownership.append(tuple(ids))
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
        if any(width(line) > MAX_LINE for line in lines):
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
            need = max(_ms(READABLE_MINIMUM_SECONDS), -(-characters * 1000 // READABLE_CHARACTERS_PER_SECOND))
            limitations.append({**base, 'reason': reason, 'kinds': kinds, 'seconds': length / 1000, 'chars': characters,
                                'cps': round(characters * 1000 / length, 1), 'deficit_seconds': max(0, need - length) / 1000})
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
# Language-dependent grammar: conjunctions that may start a clause, per target language. A target without its own list uses
# only the universal punctuation boundaries (comma, semicolon, colon), never another language's words.
_CLAUSE_WORDS_BY_TARGET = {'sv': _CLAUSE_WORDS}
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
    from word_validity import reason
    if reason(row, words) is not None:
        return None
    for word in words:
        if 'probability' in word and not (_finite_number(word['probability']) and word['probability'] >= .35):
            return None
        if not word['start'] < word['end']:
            return None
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
    relation, _ = speaker_relation(first, second)
    if relation == 'different':
        return 'speaker_change'
    # Between two IDs only verified support of the same speaker (ID 0 included) allows moving words.
    if relation != 'same' or not all(known_label(speaker(r)) or type(speaker(r)) is int for r in (first, second)):
        return 'speaker_unknown'
    for key in (*_SPEAKER_KEYS, *_LANGUAGE_KEYS):
        if first.get(key) != second.get(key):
            return 'speaker_change' if key in _SPEAKER_KEYS else 'language_change'
    if _SENTENCE_END.search(first[target_key].strip()) or second[target_key].lstrip().startswith(('-', '–', '—')):
        return 'sentence_end'
    if float(second['start']) - float(first['end']) > MAXIMUM_JOIN_GAP:
        return 'pause'
    if not any(start <= float(first['end']) and float(second['start']) <= end for start, end in merged):
        return 'pause'
    if _safe_words(first) is None or _safe_words(second) is None:
        return 'no_word_times'
    return None


def _clause_words(target_key):
    language = str(target_key or '').replace('_', '-').split('-')[0].casefold()
    return _CLAUSE_WORDS_BY_TARGET.get(language, frozenset())


def _clause_split(words, split, target_key='sv'):
    left = words[split - 1]
    if _SENTENCE_END.search(left):
        return False
    return left.endswith((',', ';', ':')) or words[split].lower().strip(',;:') in _clause_words(target_key)


def redivide_with_reasons(rows, spans, duration, target_key='sv', *, gap=.08, needed=None):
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
        if needed is not None and not needed.intersection((first.get('id'), second.get('id'))):
            continue
        ids = [first.get('id'), second.get('id')]
        reason = _pair_reason(first, second, target_key, merged, gap)
        if reason:
            notes.append({'ids': ids, 'outcome': 'kept', 'reason': reason})
            continue
        left_words, right_words = first[target_key].split(), second[target_key].split()
        target_words = left_words + right_words
        source = _safe_words(first) + _safe_words(second)
        total_chars = len(' '.join(target_words))
        span_ms = _ms(source[-1]['end']) - _ms(source[0]['start'])
        best = None
        for split in range(max(1, len(left_words) - _MAX_MOVED_WORDS), min(len(target_words) - 1, len(left_words) + _MAX_MOVED_WORDS) + 1):
            if split == len(left_words) or not _clause_split(target_words, split, target_key):
                continue
            moved_left = split > len(left_words)  # target words and the time boundary must move the same way
            share = len(' '.join(target_words[:split])) / total_chars
            for boundary in range(1, len(source)):
                if boundary == len(_safe_words(first)) or (boundary > len(_safe_words(first))) != moved_left:
                    continue
                new_a_end, new_b_start = _ms(source[boundary - 1]['end']), _ms(source[boundary]['start'])
                if span_ms <= 0 or abs((new_a_end - _ms(source[0]['start'])) / span_ms - share) > _PROPORTION_TOLERANCE:
                    continue
                if not a_start < new_a_end <= new_b_start < b_end or new_b_start - new_a_end < _ms(gap):
                    continue
                left_text, right_text = ' '.join(target_words[:split]), ' '.join(target_words[split:])
                after = (_deficit(a_start, new_a_end, left_text), _deficit(new_b_start, b_end, right_text))

                lengths = (new_a_end - a_start, b_end - new_b_start)
                counts = [tuple(sum(n < floor for n in pair) for floor in (200, 1000, 1200))
                          for pair in (lengths, (a_end - a_start, b_end - b_start))]
                if counts[0] > counts[1]:
                    continue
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


def readable_times(rows, spans, duration, target_key='sv', *, guards=(), redivision=False):
    def shown(items):
        return pad_reading_time(items, [*spans, *guards], duration, target_key=target_key, readable=True, free_hold=FREE_HOLD_SECONDS)
    padded, changes = shown(rows)
    if not redivision:
        return padded, changes, []
    needed = {r.get('id') for r in padded if _deficit(_ms(r['start']), _ms(r['end']), target_text(r, target_key))}
    if not needed:
        return padded, changes, []
    divided, notes = redivide_with_reasons(rows, spans, duration, target_key=target_key, needed=needed)
    if not any(n['outcome'] == 'redivided' for n in notes):
        return padded, changes, notes
    trial, _ = shown(divided)
    position = {tuple(sorted((r.get('id'), s.get('id')), key=str)): n for n, (r, s) in enumerate(zip(rows, rows[1:]))}

    def rank(items, n):
        return screen_rank([(_ms(r['start']), _ms(r['end']), target_text(r, target_key)) for r in items[n:n+2]])
    final = list(divided)
    for note in notes:
        if note['outcome'] != 'redivided':
            continue
        n = position[tuple(sorted(note['ids'], key=str))]
        if not _better(rank(trial, n), rank(padded, n)):
            final[n:n+2] = [dict(r) for r in rows[n:n+2]]
            note.update(outcome='kept', reason='no_better_division')
            note.pop('moved_words', None)
    padded, changes = shown(final)
    return padded, changes, notes


def redivide(rows, spans, duration, target_key='sv'):
    return redivide_with_reasons(rows, spans, duration, target_key)[0]


def written_metrics(text):
    cues = parse_srt(text)
    if not cues:
        return {'invalid':1}, []
    counts = dict(cues=len(cues), under_one_second=0, short=0, fast=0, very_fast=0, overlap=0,
                  missing_ms=0, worst_ms=0)
    times = []
    for a,b,line in cues:
        ms = _ms(b)-_ms(a)
        missing = _deficit(_ms(a), _ms(b), line)
        counts['missing_ms'] += missing
        counts['worst_ms'] = max(counts['worst_ms'], missing)
        counts['overlap'] += int(bool(times) and a < times[-1][1])
        counts['under_one_second'] += int(ms<1000)
        counts['short'] += int(ms<1200)
        for key,rate in zip(('fast','very_fast'), FAST_REPORT_CPS):
            counts[key] += int(len(visible_text(line))*1000 > ms*rate)
        times.append((a,b))
    return counts,times


def written_evidence(text, rows, target_key, findings):
    cues = parse_srt(text) or []
    shortages, ends, content = [], [], []
    offset = 0
    for number, (a, b, line) in enumerate(cues, 1):
        content.append(''.join(line.split()))
        offset += len(content[-1])
        ends.append(offset)
        missing = _deficit(_ms(a), _ms(b), line)
        if missing:
            shortages.append(dict(cue=number, start=a, end=b, missing_ms=missing))
    if not findings:
        return shortages
    original = {}
    for row in rows:
        trace = row.get('redivided') or {}
        for key, entry in zip(trace.get('pair', []), trace.get('before', [])):
            original[key] = entry['text']
    positions, parts = {}, []
    offset, previous = 0, None
    for row in rows:
        part = ''.join(original.get(row.get('id'), row[target_key]).split())
        if previous is not None and row.get('id') == previous.get('id') and row.get(BREAK_KEY):

            positions[row.get('id')] = (positions[row.get('id')][0], positions[row.get('id')][1] + part)
        else:
            positions[row.get('id')] = (offset, part)
        previous = row
        parts.append(part)
        offset += len(part)
    matches = ''.join(parts) == ''.join(content)
    for flag in findings:
        flag['cues'] = []
        flag.pop('unmapped', None)
        if not matches or flag['id'] not in positions:
            flag['unmapped'] = 'text_changed' if not matches else 'missing_source'
            continue
        start, part = positions[flag['id']]
        quote = ''.join((flag.get('target_quote') or '').split())
        if quote and part.count(quote) == 1:
            start += part.index(quote)
            part = quote
        if part:
            first = bisect.bisect_right(ends, start) + 1
            last = bisect.bisect_left(ends, start + len(part)) + 1
            flag['cues'] = list(range(first, last + 1))
    return shortages


# must have validated word times, no inner pause longer than MAXIMUM_JOIN_GAP and no sign of a speaker change. Only allowed word
# and clause boundaries are tried, in the order of subtitle_layout._split_points; every screen keeps at most MAX_LINES lines of
# MAX_LINE and the logical (reading) order of the words. The outer start and end of the row never move, so neighbours keep their
# times. Accepted only when the result has fewer extreme screens, then a lower largest deficit, then a lower total deficit, and
# none of the three grows; equal results keep the original. Words never move between rows.
SAME_ID_VERSION = 'same-id-0.8.576.1'
_SAME_ID_CANDIDATES = 5000
_SAME_ID_BLOCKING = ('two_voices', 'conflict', 'partial_words', 'invalid_label')
_DIALOGUE_MARK = re.compile(r'(?:^|[.!?…]["”»’)]*\s+)[-–—]\s*\S')


def same_id_enabled():
    return os.getenv('SUBSYNQ_SAME_ID_DIVISION', '1') != '0'


def _division_score(parts):
    deficits = [_deficit(a, b, text) for a, b, text in parts]
    return (sum(b - a < 200 for a, b, _ in parts), max(deficits), sum(deficits))


# is published only when its rank is lower and none of the five values grows. The balance moves only FREE time: an inner boundary

# the neighbouring screen of the same row that lacks time. The donor never falls below its need, so no screen gets a larger
# shortage; the outer start (speech start) and the outer end of the row never move, so the neighbours keep their times and the
# 80 ms to them. Synchronisation: an inner boundary moves at most BALANCE_LIMIT_MS (and at most _PROPORTION_TOLERANCE of the row's
# time) from the position the ordinary layout gives it, and never later than the end of the row's speech when it was not already.
BALANCE_VERSION = 'balance-0.8.578.1'
BALANCE_LIMIT_MS = 250


def balance_enabled():
    return os.getenv('SUBSYNQ_SCREEN_BALANCE', '1') != '0'


def _need(text):
    return max(_ms(READABLE_MINIMUM_SECONDS), -(-len(visible_text(text)) * 1000 // READABLE_CHARACTERS_PER_SECOND))


def screen_rank(parts):
    lengths = [b - a for a, b, _ in parts]
    deficits = [_deficit(a, b, text) for a, b, text in parts]
    return (sum(n < 200 for n in lengths), sum(n < 1000 for n in lengths), sum(n < 1200 for n in lengths),
            max(deficits), sum(deficits))


def _better(after, before):
    return after < before and all(a <= b for a, b in zip(after, before))


def _balance(parts, latest_ms):
    if len(parts) < 2:
        return list(parts), 0
    start, end = parts[0][0], parts[-1][1]
    limit = max(0, min(BALANCE_LIMIT_MS, int(_PROPORTION_TOLERANCE * (end - start))))
    texts = [text for _, _, text in parts]
    needs = [_need(text) for text in texts]
    base = [start, *(b for _, b, _ in parts)]
    edges = list(base)
    for order in (range(1, len(parts)), range(len(parts) - 1, 0, -1)):
        for k in order:
            left = edges[k] - edges[k - 1] - needs[k - 1]
            right = edges[k + 1] - edges[k] - needs[k]
            if left > 0 > right:
                edges[k] -= max(0, min(left, -right, edges[k] - (base[k] - limit)))
            elif right > 0 > left:
                latest = min(base[k] + limit, max(base[k], latest_ms))
                edges[k] += max(0, min(right, -left, latest - edges[k]))
    moved = sum(abs(a - b) for a, b in zip(edges, base))
    return [(a, b, text) for a, b, text in zip(edges, edges[1:], texts)], moved


def _same_id_reason(row, target_key):
    if any(row.get(k) for k in (*_REDIVIDE_PROTECTED, target_key + '_protected', *UNCERTAIN_SOURCE_KEYS, 'redivided')):
        return 'protected'
    text = ' '.join(str(target_text(row, target_key) or '').split())
    if (_FORMATTING.search(text) or '\n' in str(target_text(row, target_key)).strip() or _DIALOGUE_MARK.search(text)
            or text.startswith('♪')):
        return 'dialogue_or_format'
    if is_wide(text) or units(text) != text.split():
        return 'wide_script'
    words = _safe_words(row)
    if words is None:
        return 'no_word_times'
    if any(b['start'] - a['end'] > MAXIMUM_JOIN_GAP for a, b in zip(words, words[1:])):
        return 'pause'
    if speaker_support(row)['reason'] in _SAME_ID_BLOCKING:
        return 'speaker_change'
    return None


def _allowed_cut(words, cut, target_key='sv'):
    last, following = words[cut - 1], words[cut]
    return (not protected_cut(words, cut) and has_content(' '.join(words[:cut])) and has_content(' '.join(words[cut:]))
            and not holds_next(last, target_key) and not re.fullmatch(r'\d+\.', last)
            and not (last[-1].isdigit() and following[0].isdigit()))


def _best_division(words, count, start_ms, end_ms, latest_ms=None, balance=False, target_key='sv'):
    order = [cut for cut in _split_points(words) if _allowed_cut(words, cut, target_key)]
    rank = {cut: n for n, cut in enumerate(order)}
    if len(order) < count - 1:
        return 'no_boundary'
    if math.comb(len(order), count - 1) > _SAME_ID_CANDIDATES:
        return 'too_many_candidates'
    best = None
    for cuts in combinations(sorted(order), count - 1):
        edges = (0, *cuts, len(words))
        texts = [' '.join(words[a:b]) for a, b in zip(edges, edges[1:])]
        wrapped = [wrap_lines(text) for text in texts]
        if any(w is None for w in wrapped):
            continue
        sizes = [width(text) for text in texts]
        total, running, times = sum(sizes), 0, [start_ms]
        for size in sizes[:-1]:
            running += size
            times.append(start_ms + round((end_ms - start_ms) * running / total))
        times.append(end_ms)
        if any(b <= a for a, b in zip(times, times[1:])):
            continue
        parts = [(a, b, w) for a, b, w in zip(times, times[1:], wrapped)]
        moved = 0
        if balance:
            parts, moved = _balance(parts, end_ms if latest_ms is None else latest_ms)
        key = (screen_rank(parts), moved, sum(rank[c] for c in cuts), cuts)
        if best is None or key < best[:4]:
            best = (*key, parts)
    return 'no_layout' if best is None else (best[0], best[1], best[4])


def _same_id_division(cues, rows, word_bounds, target_key, notes=None, balance=False):
    position, spans = 0, []
    for _, _, text in cues:
        spans.append((position, position + len(units(text))))
        position = spans[-1][1]
    groups, n = [], 0
    for index, (low, high) in enumerate(word_bounds):
        while n < len(spans) and spans[n][0] < low:
            n += 1
        members = []
        m = n
        while m < len(spans) and spans[m][0] >= low and spans[m][1] <= high:
            members.append(m)
            m += 1
        if (len(members) >= 2 and spans[members[0]][0] == low and spans[members[-1]][1] == high
                and all(spans[a][1] == spans[b][0] for a, b in zip(members, members[1:]))):
            groups.append((index, members))
    replaced = {}
    for index, members in groups:
        row = rows[index]
        original = [(_ms(cues[m][0]), _ms(cues[m][1]), cues[m][2]) for m in members]
        before = _division_score(original)
        if not before[0] and not before[2]:
            continue
        rank_before = screen_rank(original)
        note = dict(id=row.get('id'), screens=len(members), before=list(before), after=None, outcome='kept',
                    reason=_same_id_reason(row, target_key), version=SAME_ID_VERSION, rank_before=list(rank_before),
                    rank_after=None, moved_ms=0, balanced=False, **({'balance_version': BALANCE_VERSION} if balance else {}))
        if note['reason'] is None:
            words = ' '.join(str(target_text(row, target_key)).split()).split()
            latest = _ms(float(row.get('reading_time_source_end', row['end'])))
            found = _best_division(words, len(members), original[0][0], original[-1][1], latest, balance, target_key)
            options = [] if isinstance(found, str) else [(found[0], 1, found[1], found[2])]
            if balance:
                # The ordinary division with only its free time balanced keeps every screen text (the layout's own, best read
                # boundary) and wins a tie against a new text division.
                kept, moved = _balance(original, latest)
                if moved:
                    options.append((screen_rank(kept), 0, moved, kept))
            if not options:
                note['reason'] = found
            else:
                rank, _, moved, parts = min(options, key=lambda item: item[:3])
                score = _division_score(parts)
                note.update(after=list(score), rank_after=list(rank))
                if _better(rank, rank_before):
                    note.update(moved_ms=moved, balanced=bool(moved))
                    outer = (cues[members[0]][0], cues[members[-1]][1])
                    replaced[members[0]] = [(outer[0] if k == 0 else a / 1000, outer[1] if k == len(parts) - 1 else b / 1000, text)
                                            for k, (a, b, text) in enumerate(parts)]
                    replaced.update({m: [] for m in members[1:]})
                    note['outcome'] = 'redivided'
                else:
                    note['reason'] = 'no_better_division'
        if notes is not None:
            notes.append(note)
    if not replaced:
        return cues
    result = []
    for n, cue in enumerate(cues):
        result.extend(replaced.get(n, [cue]))
    return result


# affects publication. At most EARLIER_START_MS earlier, never more than the cue's own deficit, only in verified free space: at
# least `gap` after the previous screen and after all earlier speech, no speech evidence inside the moved interval, no clip, region
# or seam boundary there, and no known language or speaker change to the previous row.

# unresolved source, none across an utterance boundary of part 4, none over words of another row or an open gap. A proposal is
# `eligible` only when the boundary information, the open gaps, the speaker and language relation to the previous row, the
# source's word times and the audio coverage at the start are all known; otherwise it stays a preview with `preview_reasons`.
EARLIER_START_MS = 250
EARLIER_VERSION = 'earlier-start-0.8.578.1'


def _row_words(row):
    words = row.get('words') or row.get('asr_words') or row.get('display_words')
    return [(_ms(w['start']), _ms(w['end'])) for w in words or () if isinstance(w, dict)
            and _finite_number(w.get('start')) and _finite_number(w.get('end'))]


def _intervals(items):
    result = []
    for item in items or ():
        a, b = (item.get('start'), item.get('end')) if isinstance(item, dict) else tuple(item)[:2]
        if _finite_number(a) and _finite_number(b) and a < b:
            result.append((_ms(a), _ms(b)))
    return result


def _language(row):
    return next((str(row[k]).strip().casefold() for k in _LANGUAGE_KEYS if known_label(row.get(k))), None)


def earlier_start_preview(cues, owners, rows, spans, duration, *, boundaries=None, gap=.08, limit=64, target_key=None,
                          open_gaps=None, known_edges=(), inspected_starts=()):
    result = dict(version=EARLIER_VERSION, published=False, proposals=[], omitted=0,
                  counts=dict(considered=0, proposed=0, eligible=0, preview_only=0, blocked=0, gain_ms=0, eligible_gain_ms=0))
    written = parse_srt(format_srt(cues)) if cues else []
    if not written or len(written) != len(owners) or not _finite_number(duration) or duration <= 0:
        result['counts']['invalid'] = 1
        return result
    try:
        merged = [(_ms(a), _ms(b)) for a, b in _merged_spans(spans or [], duration)]
        gaps = None if open_gaps is None else _intervals(open_gaps)
        if target_key is not None:
            if [w for _, _, t in written for w in units(t)] != [w for r in rows for w in units(target_text(r, target_key))]:
                raise ValueError('Texten motsvarar inte raderna.')
            covered = _cue_rows([t for _, _, t in written], _row_word_bounds(rows, target_key))
        else:
            index = {r.get('id'): n for n, r in enumerate(rows)}
            if len(index) != len(rows):
                raise ValueError('Samma id i flera rader kräver ordpositioner.')
            covered = [(index.get(ids[0], -1), index.get(ids[-1], -1)) for ids in owners]
    except (KeyError, TypeError, ValueError, AttributeError):
        result['counts']['invalid'] = 1
        return result
    seams = sorted(_ms(t) for t in (*(boundaries or ()), *known_edges) if _finite_number(t))
    pause = _ms(gap)
    times = [(_ms(a), _ms(b)) for a, b, _ in written]
    blocked, unknown = {}, {}
    for n, ((a, b), (_, _, text)) in enumerate(zip(times, written)):
        need = _deficit(a, b, text)
        if not need:
            continue
        result['counts']['considered'] += 1
        ids = list(owners[n])
        first, last = covered[n]
        row = rows[first] if len(ids) == 1 and first == last and first >= 0 else None
        previous = rows[covered[n - 1][1]] if n and covered[n - 1][1] >= 0 else None
        reason, new = None, None
        if row is None:
            reason = 'shared_screen'
        elif a != _ms(row['start']):
            reason = 'inner_screen'
        elif any(row.get(k) for k in _CUT_OFF_KEYS):
            reason = 'cut_off_source'
        elif any(row.get(k) for k in (*_REDIVIDE_PROTECTED, *UNCERTAIN_SOURCE_KEYS)):
            reason = 'protected'
        elif row.get(BREAK_KEY):
            reason = 'utterance_boundary'
        elif not merged:
            reason = 'no_speech_evidence'
        elif previous is not None and previous is not row and boundary_between(previous, row) == 'language_change':
            reason = 'language_boundary'
        elif previous is not None and previous is not row and (
                boundary_between(previous, row) == 'speaker_change' or speaker_relation(previous, row)[0] == 'different'):
            reason = 'speaker_boundary'
        else:
            earlier_speech = [end for start, end in merged if start < a]
            if earlier_speech and max(earlier_speech) > a:
                reason = 'audio_not_free'
            else:
                floor = max([0, times[n - 1][1] + pause if n else 0, *(end + pause for end in earlier_speech)])
                limited = [t for t in seams if t <= a and t + pause > max(floor, a - EARLIER_START_MS)]
                if limited:
                    floor = max(floor, max(limited) + pause)
                new = max(floor, a - min(EARLIER_START_MS, need))
                if new >= a:
                    reason = 'clip_boundary' if limited else 'no_room'
                elif any(x < a and new - pause < y for other in rows if other is not row for x, y in _row_words(other)):
                    reason = 'other_words'
                elif gaps and any(x < a and new - pause < y for x, y in gaps):
                    reason = 'open_gap'
        entry = dict(cue=n + 1, ids=ids, start_ms=a, end_ms=b, deficit_ms=need, proposed_start_ms=None, shift_ms=0,
                     deficit_after_ms=need, status='blocked', reason=reason, eligible=False, preview_reasons=[])
        if reason is None:
            entry.update(proposed_start_ms=new, shift_ms=a - new, deficit_after_ms=_deficit(new, b, text), status='proposed')
            missing = [code for code, applies in (
                ('boundaries_unknown', boundaries is None and a not in inspected_starts),
                ('gaps_unknown', gaps is None),
                ('speaker_unknown', previous is not None and previous is not row
                 and speaker_relation(previous, row)[0] != 'same'),
                ('language_unknown', previous is not None and previous is not row
                 and (_language(previous) is None or _language(row) is None)),
                ('source_unverified', _safe_words(row) is None),
                ('coverage_unknown', not any(x <= a + pause and _ms(float(row.get('reading_time_source_end', row['end']))) > x
                                             and y > a for x, y in merged))) if applies]
            gain = need - entry['deficit_after_ms']
            entry.update(eligible=not missing, preview_reasons=missing)
            result['counts']['proposed'] += 1
            result['counts']['gain_ms'] += gain
            if missing:
                result['counts']['preview_only'] += 1
                for code in missing:
                    unknown[code] = unknown.get(code, 0) + 1
            else:
                result['counts']['eligible'] += 1
                result['counts']['eligible_gain_ms'] += gain
        else:
            result['counts']['blocked'] += 1
            blocked[reason] = blocked.get(reason, 0) + 1
        if len(result['proposals']) < limit:
            result['proposals'].append(entry)
        else:
            result['omitted'] += 1
    result['counts']['reasons'] = dict(sorted(blocked.items()))
    result['counts']['preview_reasons'] = dict(sorted(unknown.items()))
    return result


def cue_speakers(cues, owners, rows, limit=64):
    by_id = {row.get('id'): row for row in rows}
    pairs, counts, omitted = [], dict(same=0, different=0, unknown=0), 0
    for n in range(len(owners) - 1):
        left, right = by_id.get(owners[n][-1]), by_id.get(owners[n + 1][0])
        if left is None or right is None:
            relation, reason = 'unknown', 'missing_row'
        elif left is right:
            support = speaker_support(left)
            relation, reason = ('same', None) if support['speaker'] is not None else ('unknown', support['reason'])
        else:
            relation, reason = speaker_relation(left, right)
        counts[relation] += 1
        if len(pairs) < limit:
            pairs.append(dict(cues=[n + 1, n + 2], relation=relation, reason=reason))
        else:
            omitted += 1
    dashes = 0
    for n, (_, _, text) in enumerate(cues):
        if _DIALOGUE_MARK.search(' '.join(str(text).split())):
            ids = owners[n]
            if len(ids) < 2 or any(speaker_relation(by_id[a], by_id[b])[0] != 'different'
                                   for a, b in zip(ids, ids[1:]) if a in by_id and b in by_id):
                dashes += 1
    return dict(pairs=pairs, omitted=omitted, counts=counts, dash_without_support=dashes)
