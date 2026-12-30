import hashlib
import math

from source_units import comparison

METHOD = 'edges-576-v1'
CONTEXT_SECONDS = 2.0
EXPANDED_SECONDS = 4.0
WINDOWS_PER_MINUTE = 2
WINDOWS_PER_JOB = 12
DETAIL_LIMIT = 64
ACOUSTIC_KINDS = ('asr',)                # a voice of any other kind (text model, silence, music, vad) is never word evidence
STATES = ('covered_by_neighbor', 'acoustic_confirmed', 'supported_completion', 'still_unclear')
BLOCKING_SEAMS = ('seam_unmatched', 'seam_conflict')
SIDE = {'prefix': 'start', 'suffix': 'end', 'start': 'start', 'end': 'end'}
PROTECTED_KEYS = ('confirmed_source_words', 'confirmed_prefix', 'confirmed_lead_onset', 'alternatives', 'source_voted')
ANCHOR_WORDS = 2
GAP_RESOLUTIONS = ('covered_by_neighbor', 'unread_gap_row')
CLIP_MARGIN = .3                          # specialist_reread._clip reads row +-0.3 s; the clip row is the clip minus this margin


def source_version(row):
    return hashlib.sha256((row.get('source') or '').encode()).hexdigest()


def _finite(*values):
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values)


def _tokens(text):
    return comparison(text or '').split()


def _speaker(item):
    from speech_intervals import speaker
    return speaker(item)


def _valid_words(words):
    if not isinstance(words, (list, tuple)):
        return False
    return all(isinstance(w, dict) and isinstance(w.get('text'), str) and w['text'].strip() and _finite(w.get('start'), w.get('end'))
               and 0 <= w['start'] < w['end'] for w in words)


def _owners(edge, rows):
    a, b = edge['owner_start'], edge['owner_end']
    prefix = SIDE.get(edge.get('side')) == 'start'
    out = []
    for row in rows:
        if (row.get('source_reader') != edge.get('reader') or row.get('source_language') != edge.get('language')
                or _speaker(row) != edge.get('speaker') or not _finite(row.get('start'), row.get('end'))
                or row['end'] < a or row['start'] > b):
            continue
        anchor = [t for word in row.get('asr_words') or () if isinstance(word, dict) and _finite(word.get('start'), word.get('end'))
                  and a <= (t := (word['start'] + word['end']) / 2) < b]
        if anchor:
            out.append((min(anchor) - a if prefix else b - max(anchor), row.get('id')))   # no id yet in the unread pass
    out.sort(key=lambda item: item[0])
    return out


def basis_version(edge, track):
    import json
    words = [[w.get('text'), w.get('start'), w.get('end')] for w in edge.get('words') or () if isinstance(w, dict)]
    basis = [edge.get('id'), SIDE.get(edge.get('side')), edge.get('owner_start'), edge.get('owner_end'), words,
             edge.get('language'), edge.get('reader'), _speaker(edge), track, edge.get('method')]
    return hashlib.sha256(json.dumps(basis, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


def _measured(row):
    return [w for w in row.get('asr_words') or () if isinstance(w, dict) and _finite(w.get('start'), w.get('end'))
            and w['end'] > w['start'] >= 0]


def _position(side, words, row=None):
    count = len(words)
    if row is None:
        return {'side': side, 'first': None, 'count': count, 'relative_to': 'finding'}
    measured = _measured(row)
    return {'side': side, 'first': -count if side == 'start' else len(measured), 'count': count, 'relative_to': 'row_words'}


def _anchor_span(side, row):
    measured = sorted(_measured(row), key=lambda w: (w['start'], w['end']))
    anchor = measured[:ANCHOR_WORDS] if side == 'start' else measured[-ANCHOR_WORDS:]
    if not anchor:
        return None
    return min(w['start'] for w in anchor), max(w['end'] for w in anchor)


def renders(row, words):
    from boundary_words import _pair_matches
    listed = [w for w in row.get('asr_words') or () if isinstance(w, dict)]
    words = sorted(words, key=lambda w: (w['start'], w['end']))
    hits = sum(all(_pair_matches(w, listed[first + i]) for i, w in enumerate(words))
               for first in range(0, len(listed) - len(words) + 1))
    return bool(words) and hits == 1


def rendering_rows(edge, rows, exclude=None):
    words = [w for w in edge.get('words') or () if isinstance(w, dict)]
    return [row for row in rows if row is not exclude and row.get('source_reader') == edge.get('reader')
            and row.get('source_language') == edge.get('language') and _speaker(row) == _speaker(edge)
            and (exclude is None or all(row.get(k) == exclude.get(k) for k in ('track', 'track_id', 'channel')))
            and _finite(row.get('start'), row.get('end')) and renders(row, words)]


def key(entry):
    return (entry.get('id'), entry.get('side'), entry.get('boundary_id'), entry.get('source_hash'), entry.get('track'),
            entry.get('owner_start'), entry.get('owner_end'))


NEAR_SECONDS = 1.0          # how far outside the tolerance the same words may lie and still give a reread priority


def _word_ids(edge, track):
    return [hashlib.sha256(repr((track, edge.get('id'), edge.get('reader'), edge.get('language'), _speaker(edge), w.get('text'),
                                 w.get('start'), w.get('end'))).encode()).hexdigest()[:16] for w in edge.get('words') or ()]


def match_row(words, row):
    seq = _tokens(' '.join(w['text'] for w in words))
    if row is None or not seq:
        return 'none', None
    if renders(row, words):
        return 'rendered', [min(w['start'] for w in words), max(w['end'] for w in words)]
    listed = [(token, w) for w in _measured(row) for token in _tokens(w.get('text'))]
    lo, hi = min(w['start'] for w in words), max(w['end'] for w in words)
    hits = [[listed[i][1]['start'], listed[i+len(seq)-1][1]['end']] for i in range(len(listed) - len(seq) + 1)
            if [t for t, _ in listed[i:i+len(seq)]] == seq]
    near = [h for h in hits if h[0] - hi <= NEAR_SECONDS and lo - h[1] <= NEAR_SECONDS]
    if len(near) == 1:
        return 'near_miss', near[0]
    return ('ambiguous' if near else 'none'), None


def _heard_there(entry, row):
    if row is None or not _finite(entry.get('start'), entry.get('end')):
        return ''
    return ' '.join(str(w['text']) for w in _measured(row) if _overlaps(w['start'], w['end'], entry['start'], entry['end']))


def build_queue(job, rows):
    plan = job.get('language_reader_plan') or {}
    track = job.get('audio_stream')
    placed, unplaced, seen = [], [], set()
    for edge in plan.get('boundary_findings') or ():
        if isinstance(edge, dict) and edge.get('status') == 'resolved' and edge.get('resolved_by') in GAP_RESOLUTIONS:

            if len(rendering_rows(edge, rows)) == 1 and _valid_words(edge.get('words') or []):
                continue
            edge.update(status='unresolved', previous_resolution=edge.pop('resolved_by', None),
                        reopened='support_lost_before_source_review')
        if not isinstance(edge, dict) or edge.get('status') != 'unresolved':
            continue
        side = SIDE.get(edge.get('side'))
        if (side is None or not _finite(edge.get('owner_start'), edge.get('owner_end'))
                or not edge['owner_start'] < edge['owner_end'] or not _valid_words(edge.get('words') or [])):
            entry = {'kind': 'boundary', 'id': None, 'side': side, 'status': 'unplaced', 'placement': 'invalid_finding',
                     'boundary_id': edge.get('id'), 'track': track, 'source_hash': None, 'method': METHOD,
                     'state': 'still_unclear', 'unclear_reason': 'invalid_finding', 'basis_version': basis_version(edge, track)}
            if key(entry) not in seen:
                seen.add(key(entry))
                unplaced.append(entry)
            continue
        reason = edge.get('reason')
        decision = 'unsupported' if reason in ('unsupported', 'unverified_language_area') else 'disputed'
        words = [{k: w[k] for k in ('text', 'start', 'end')} for w in edge.get('words') or ()]
        base = {'kind': 'boundary', 'side': side, 'status': 'open', 'stage': 'decision', 'boundary_id': edge.get('id'),
                'detail': reason, 'decision': decision, 'reason': f'edge_{side}_{"unsupported" if decision == "unsupported" else "disputed"}',
                'track': track, 'owner_start': edge['owner_start'], 'owner_end': edge['owner_end'],
                'language': edge.get('language'), 'reader': edge.get('reader'), 'speaker': edge.get('speaker'),
                'words': words, 'method': METHOD, 'basis_version': basis_version(edge, track)}
        for name in ('gap_check', 'reopened'):
            if edge.get(name) is not None:
                base[name] = edge[name]
        if words:
            base.update(start=min(w['start'] for w in words), end=max(w['end'] for w in words))
            base.update(word_ids=_word_ids(edge, track), interval=[base['start'], base['end']],
                        alternatives=[' '.join(w['text'] for w in words), ''], match='none')
        candidates = _owners(edge, rows)
        if not candidates or (len(candidates) > 1 and candidates[0][0] == candidates[1][0]):
            entry = dict(base, id=None, status='unplaced', placement='ambiguous_owner' if candidates else 'no_owner',
                         source_hash=None, word_position=_position(side, words))
            if key(entry) not in seen:
                seen.add(key(entry))
                unplaced.append(entry)
            continue
        source = next(row for row in rows if row['id'] == candidates[0][1])
        entry = dict(base, id=source['id'], source_hash=source_version(source), word_position=_position(side, words, source))
        anchor = _anchor_span(side, source)
        if anchor is not None:
            entry.update(anchor_start=anchor[0], anchor_end=anchor[1])
        if words:
            entry['alternatives'] = [entry['alternatives'][0], _heard_there(entry, source)]
            entry['match'], found = match_row(words, source)
            if found:
                entry['match_interval'] = found
        entry.setdefault('start', source.get('start'))
        entry.setdefault('end', source.get('end'))
        if key(entry) not in seen:
            seen.add(key(entry))
            placed.append(entry)
    return placed, unplaced


def neighbor_covers(entry, rows):
    from boundary_words import _pair_matches
    words = sorted(entry.get('words') or (), key=lambda w: (w['start'], w['end']))
    if not words:
        return None, 'no_sought_words'
    own = next((row for row in rows if row['id'] == entry['id']), None)
    if own is None:
        return None, 'owner_missing'
    hits = []
    for row in rows:
        if (row is own or row.get('source_reader') != entry.get('reader')
                or row.get('source_language') != entry.get('language')
                or _speaker(row) != entry.get('speaker')
                or any(row.get(k) != own.get(k) for k in ('track', 'track_id', 'channel'))):
            continue
        if not _finite(row.get('start'), row.get('end')):
            continue
        if entry['side'] == 'start' and not row['start'] < own['start'] or entry['side'] == 'end' and not row['end'] > own['end']:
            continue                                     # the right side only: a covered start never settles the other end
        listed = [w for w in row.get('asr_words') or () if isinstance(w, dict)]
        if any(all(_pair_matches(w, listed[first + i]) for i, w in enumerate(words))
               for first in range(0, len(listed) - len(words) + 1)):
            hits.append(row)
    if len(hits) != 1:
        return None, 'no_neighbor_match' if not hits else 'ambiguous_neighbor_match'
    return {'row_id': hits[0]['id'], 'words': len(words), 'source_hash': source_version(hits[0])}, None


def blocked_spans(plan):
    spans = []
    for span in plan.get('boundary_forbidden') or ():
        try:
            a, b = span
        except (TypeError, ValueError):
            continue
        spans.append((a, b))
    spans += [(s.get('start'), s.get('end')) for s in plan.get('seam_joins') or ()
              if isinstance(s, dict) and s.get('status') in BLOCKING_SEAMS]
    # A malformed blocked span blocks everything: it can never be read as "nothing is blocked".
    return [(a, b) if _finite(a, b) and a <= b else (-math.inf, math.inf) for a, b in spans]


def _overlaps(a, b, c, d):
    return min(b, d) - max(a, c) > 0


def _touches_blocked(spans, blocked):
    return any(_overlaps(a, b, c, d) or (c == d and a < c < b) for a, b in spans for c, d in blocked)


def budget(total_seconds):
    if not _finite(total_seconds) or total_seconds <= 0:
        return 0
    return min(WINDOWS_PER_JOB, WINDOWS_PER_MINUTE * math.ceil(total_seconds / 60))


def window(entry, total_seconds, context):
    lo, hi = entry['start'], entry['end']
    if _finite(entry.get('anchor_start'), entry.get('anchor_end')):
        lo, hi = min(lo, entry['anchor_start']), max(hi, entry['anchor_end'])
    return (round(max(0.0, lo - context), 6), round(min(float(total_seconds), hi + context), 6))


def request_key(entry, span):
    return (span[0], span[1], entry.get('language'), entry.get('reader'), entry.get('track'),
            entry.get('owner_start'), entry.get('owner_end'))


def impossible(entry, row, rows):
    if row is None:
        return 'owner_missing'
    seq, _, why = _anchor(entry, row)
    if why:
        return why
    anchor = _anchor(entry, row)[1]
    full = seq + anchor if entry['side'] == 'start' else anchor + seq
    if _count(_tokens(row.get('source')), full) == 1:
        return None                                   # an acoustic confirmation of rendered words changes nothing
    if any(row.get(k) for k in PROTECTED_KEYS):
        return 'protected_by_vote'
    if 'source_before_punctuation' in row or 'punctuated_source' in row:
        return 'punctuated_source'
    if any(not entry['owner_start'] <= (w['start'] + w['end']) / 2 < entry['owner_end'] for w in entry['words']):
        return 'outside_owner'
    if any(other is not row and _finite(other.get('start'), other.get('end'))
           and _overlaps(entry['start'], entry['end'], other['start'], other['end']) for other in rows):
        return 'neighbor_overlap'
    return None


def _precheck(entry, total_seconds, blocked, row=None, rows=None):
    if budget(total_seconds) == 0:
        return 'audio_length_unknown'
    if not entry.get('words'):
        return 'no_sought_words'
    if not _finite(entry.get('start'), entry.get('end'), entry.get('owner_start'), entry.get('owner_end')):
        return 'invalid_finding'
    if _touches_blocked([(entry['start'], entry['end'])] + [(w['start'], w['end']) for w in entry['words']], blocked):
        return 'blocked_interval'
    if entry['start'] >= total_seconds:
        return 'outside_verified_audio'
    if rows is not None:
        return impossible(entry, row, rows)
    return None


def plan_windows(entries, total_seconds, blocked, used=0, rows=None):
    limit = budget(total_seconds)
    plans, reasons, by_request = {}, {}, set()
    by_id = {row.get('id'): row for row in rows or ()}
    for entry in entries:
        why = _precheck(entry, total_seconds, blocked, by_id.get(entry.get('id')), rows)
        if why:
            reasons[key(entry)] = why
    open_entries = [e for e in entries if key(e) not in reasons]
    buckets = {}
    for entry in sorted(open_entries, key=lambda e: (not e.get('words'), e.get('match') != 'near_miss', e['start'])):
        buckets.setdefault(int(entry['start'] // 60), []).append(entry)
    ordered = []
    for _ in range(len(open_entries)):           # bounded: every round takes at least one entry
        if not any(buckets.values()):
            break
        for minute in sorted(buckets):
            if buckets[minute]:
                ordered.append(buckets[minute].pop(0))
    for entry in ordered:
        span = window(entry, total_seconds, CONTEXT_SECONDS)
        if not span[1] > span[0]:
            reasons[key(entry)] = 'outside_verified_audio'
            continue
        request = request_key(entry, span)
        if request not in by_request:
            if used >= limit:
                reasons[key(entry)] = 'window_budget_reached'
                continue
            used += 1
            by_request.add(request)
        plans[key(entry)] = request
    return plans, reasons, used


def _count(tokens, seq):
    n = len(seq)
    return sum(tokens[i:i + n] == seq for i in range(len(tokens) - n + 1)) if n else 0


def _anchor(entry, row):
    seq = _tokens(' '.join(w['text'] for w in entry.get('words') or ()))
    own = _tokens(row.get('source'))
    if not seq or not own:
        return seq, [], 'no_sought_words'
    measured = _tokens(' '.join(w.get('text', '') for w in row.get('asr_words') or () if isinstance(w, dict)))
    if measured != own:
        return seq, [], 'anchor_unmeasured'      # a word the row does not measure is never an anchor
    n = len(seq)
    if entry['side'] == 'start':
        rest = own[n:] if own[:n] == seq else own
        anchor = rest[:ANCHOR_WORDS]
    else:
        rest = own[:-n] if own[-n:] == seq else own
        anchor = rest[-ANCHOR_WORDS:]
    if not anchor:
        return seq, [], 'anchor_missing'
    return seq, anchor, None


def judge(entry, row, voices):
    from model_families import family
    voices = [v for v in voices if isinstance(v, dict)] if isinstance(voices, list) else []
    seq, anchor, why = _anchor(entry, row)
    if why:
        return 'still_unclear', why, {}
    full = seq + anchor if entry['side'] == 'start' else anchor + seq
    selected = [v for v in voices if v.get('role') == 'selected']
    if len(selected) != 1 or selected[0].get('name') != entry.get('reader'):
        return 'still_unclear', 'selected_reader_missing', {}
    chosen = selected[0]
    if any(v.get('skip_status') == 'paused' for v in voices):
        return 'still_unclear', 'model_paused', {}
    if (chosen.get('kind', 'asr') not in ACOUSTIC_KINDS or chosen.get('valid') is not True
            or not isinstance(chosen.get('text'), str)):
        return 'still_unclear', 'selected_reader_invalid', {}
    selected_family = family(chosen['name'])
    families, ignored = {selected_family: chosen}, []
    for voice in voices:
        if voice is chosen:
            continue
        if (voice.get('role') != 'witness' or voice.get('kind', 'asr') not in ACOUSTIC_KINDS or voice.get('valid') is not True
                or not isinstance(voice.get('text'), str)):
            ignored.append(str(voice.get('name'))[:64])
            continue
        fam = family(voice.get('name'))
        if fam in families:
            ignored.append(str(voice.get('name'))[:64])      # another size or call of one family is no further voice
            continue
        families[fam] = voice
    heard, dissent, no_anchor, ambiguous = [], [], [], []
    for fam, voice in families.items():
        tokens = _tokens(voice['text'])
        anchors, hits = _count(tokens, anchor), _count(tokens, full)
        if anchors == 0:
            no_anchor.append(fam)
        elif anchors > 1 or hits > 1:
            ambiguous.append(fam)                # a repeated anchor is never a measured position
        elif hits == 1:
            heard.append(fam)
        else:
            dissent.append(fam)
    detail = {'heard': sorted(heard), 'dissent': sorted(dissent), 'no_anchor': sorted(no_anchor), 'ambiguous': sorted(ambiguous),
              'ignored': ignored[:8], 'ignored_total': len(ignored)}
    if dissent and heard:
        return 'still_unclear', 'disagreement', detail
    if selected_family not in heard:
        if selected_family in no_anchor:
            reason = 'anchor_missing'
        elif selected_family in ambiguous:
            reason = 'ambiguous_anchor'
        else:
            reason = 'selected_reader_differs'
        return 'still_unclear', reason, detail
    if len(heard) < 2:
        return 'still_unclear', ('anchor_missing' if no_anchor else 'ambiguous_anchor' if ambiguous
                                 else 'no_independent_support'), detail
    rendered = _count(_tokens(row.get('source')), full) == 1
    return ('acoustic_confirmed' if rendered else 'supported_completion'), None, detail


def _measured_run(entry, timed_words, row_words):
    from boundary_words import _pair_matches
    sought = sorted(entry['words'], key=lambda w: (w['start'], w['end']))
    keyed = [(' '.join(_tokens(w.get('text'))), w) for w in timed_words
             if isinstance(w, dict) and isinstance(w.get('text'), str) and _tokens(w['text'])]
    if any(not _finite(w.get('start'), w.get('end')) or not w['end'] >= w['start'] >= 0 for _, w in keyed):
        return None
    if any(b['start'] < a['end'] - 1e-6 for (_, a), (_, b) in zip(keyed, keyed[1:])):
        return None                               # an unordered or overlapping reading is no measured sequence
    want = [' '.join(_tokens(w['text'])) for w in sought]
    row_anchor = row_words[0] if entry['side'] == 'start' else row_words[-1]
    found = []
    n = len(want)
    for i in range(len(keyed) - n + 1):
        run = keyed[i:i + n]
        if [k for k, _ in run] != want:
            continue
        near = i + n if entry['side'] == 'start' else i - 1
        if not 0 <= near < len(keyed):
            continue
        if keyed[near][0] != ' '.join(_tokens(row_anchor.get('text'))) or not _pair_matches(keyed[near][1], row_anchor):
            continue
        if not all(_pair_matches(w, s) for (_, w), s in zip(run, sought)):
            continue
        found.append([w for _, w in run])
    return found[0] if len(found) == 1 else None


def apply_completion(worker, rows, entry, timed_words, blocked=()):
    from language_readers import text_offsets
    import source_units
    row = next((r for r in rows if r['id'] == entry['id']), None)
    if row is None or source_version(row) != entry.get('source_hash'):
        return None, 'source_version_changed'
    if any(row.get(k) for k in PROTECTED_KEYS):
        return None, 'protected_by_vote'          # an earlier vote decided these words; the edge never edits around it
    if 'source_before_punctuation' in row or 'punctuated_source' in row:
        return None, 'punctuated_source'
    row_words = [w for w in row.get('asr_words') or () if isinstance(w, dict)]
    if not row_words or source_units.spans(row) is None:
        return None, 'invalid_timing'
    measured = _measured_run(entry, timed_words if isinstance(timed_words, list) else [], row_words)
    if measured is None:
        return None, 'words_not_measured'
    if any(not _finite(w.get('start'), w.get('end')) or not w['end'] > w['start'] >= 0 for w in measured):
        return None, 'words_not_measured'
    if any(b['start'] < a['end'] for a, b in zip(measured, measured[1:])):
        return None, 'words_not_measured'
    if any(not (entry['owner_start'] <= (w['start'] + w['end']) / 2 < entry['owner_end']) for w in measured):
        return None, 'outside_owner'
    if _touches_blocked([(w['start'], w['end']) for w in measured], blocked):
        return None, 'blocked_interval'
    if (entry['side'] == 'start' and measured[-1]['end'] > row_words[0]['start']
            or entry['side'] == 'end' and measured[0]['start'] < row_words[-1]['end']):
        return None, 'anchor_overlap'
    lo, hi = measured[0]['start'], measured[-1]['end']
    for other in rows:
        if other is not row and _finite(other.get('start'), other.get('end')) and _overlaps(lo, hi, other['start'], other['end']):
            return None, 'neighbor_overlap'
    before = {k: row[k] for k in ('source', 'asr_words', 'start', 'end', 'asr_source_sha256') if k in row}
    added = [{'text': w['text'].strip(), 'start': w['start'], 'end': w['end']} for w in measured]
    text = ' '.join(w['text'] for w in added)
    old = [{k: v for k, v in w.items() if k not in ('source_start', 'source_end')} for w in row_words]
    if entry['side'] == 'start':
        words, source, start, end = added + old, f"{text} {row['source']}".strip(), min(row['start'], lo), row['end']
    else:
        words, source, start, end = old + added, f"{row['source']} {text}".strip(), row['start'], max(row['end'], hi)
    offsets = text_offsets(source, words)
    if offsets is None:
        return None, 'invalid_timing'
    words = [{**w, 'source_start': a, 'source_end': b} for w, (a, b) in zip(words, offsets)]
    row.update(source=source, asr_words=words, start=start, end=end)
    if 'asr_source_sha256' in before:
        row['asr_source_sha256'] = source_units.digest(source)
    try:
        if source_units.spans(row) is None:
            raise ValueError('timing')
        worker.validate_episode_segments(rows)
    except Exception as error:
        for k in ('source', 'asr_words', 'start', 'end', 'asr_source_sha256'):
            row.pop(k, None)
        row.update(before)
        return None, f'validation_failed: {type(error).__name__}'
    return {'from_hash': entry['source_hash'], 'to_hash': source_version(row), 'added_words': len(added)}, None


def close_finding(findings, finding, resolved_by):
    from specialist_reread import close_finding as close
    return close(findings, finding, resolved_by)


def recheck(entries, rows):
    current = {row['id']: source_version(row) for row in rows}
    completions = {(e['id'], e['change']['from_hash']): e['change']['to_hash']
                   for e in entries if e.get('change') and e.get('status') == 'closed'}
    reopened = []
    for entry in entries:
        if entry.get('status') != 'closed' or entry.get('id') is None:
            continue
        expected = (entry.get('change') or {}).get('to_hash') or entry.get('source_hash')
        # A completion on the other side is valid only for the same
        # original row version. An unrelated later edit must reopen it.
        neighbor = entry.get('neighbor')
        lost_support = neighbor is not None and neighbor_covers(entry, rows)[0] != neighbor
        if lost_support or current.get(entry['id']) not in (expected, completions.get((entry['id'], expected), expected)):
            entry.update(status='open', state='still_unclear', unclear_reason='source_changed_after_edge_check',
                         previous_resolution=entry.pop('resolved_by', None))
            reopened.append(entry['id'])
    return reopened


def open_ids(findings):
    return {item['id'] for item in findings if item.get('id') is not None and item.get('status') in ('open', 'unresolved')}


def _voices_of(result, requests):
    if not isinstance(result, dict):
        return {}
    return {k: [v for v in result.get(k) if isinstance(v, dict)] for k in requests if isinstance(result.get(k), list)}


def _read(read_windows, job, rows, requests):
    if not requests or read_windows is None:
        return {}
    return _voices_of(read_windows(job, rows, requests), requests)


def run(worker, job, rows, read_windows=None, paused=False, queue=None):
    plan = job.get('language_reader_plan') or {}
    placed, unplaced = queue if queue is not None else build_queue(job, rows)
    total = (job.get('reading_context') or {}).get('duration')
    limit = budget(total)
    blocked = blocked_spans(plan)
    by_id = {row['id']: row for row in rows}
    changed = []
    pending = []
    for entry in placed:
        detail, why = neighbor_covers(entry, rows)
        if detail:
            entry.update(state='covered_by_neighbor', status='closed', resolved_by='covered_by_neighbor', neighbor=detail)
            entry.pop('unclear_reason', None)
        else:
            entry['neighbor_reason'] = why
            pending.append(entry)
    if paused:
        for entry in pending:
            entry.update(state='still_unclear', unclear_reason='paused')
        pending = []
    if read_windows is None:
        for entry in pending:
            entry.update(state='still_unclear', unclear_reason='no_reader')
        pending = []
    plans, reasons, used = plan_windows(pending, total, blocked, used=job.get('_edge_windows_used', 0), rows=rows)
    job['_edge_windows_used'] = used
    for entry in unplaced:
        _unplaced_reason(entry, rows, blocked, total)
    for entry in pending:
        if key(entry) in reasons:
            entry.update(state='still_unclear', unclear_reason=reasons[key(entry)])
        elif entry.get('id') not in by_id:
            entry.update(state='still_unclear', unclear_reason='owner_missing')
    requests = {}
    for entry in pending:
        if key(entry) in plans and entry.get('id') in by_id:
            requests.setdefault(plans[key(entry)], []).append(entry)
    voices = _read(read_windows, job, rows, requests)
    _count_misses(job, requests, voices)
    expand = []
    for request, entries in requests.items():
        for entry in entries:
            entry['window'] = [request[0], request[1]]
            state, why, detail = judge(entry, by_id[entry['id']], voices.get(request) or [])
            entry['evidence'] = detail
            if why == 'anchor_missing':
                expand.append(entry)
            _settle(worker, rows, entry, state, why, voices.get(request) or [], changed, blocked)
    if expand and read_windows is not None:
        more = {}
        for entry in expand:
            why = _precheck(entry, total, blocked, by_id.get(entry['id']), rows)     # the same blocks and limits as the first window
            if why:
                entry.update(state='still_unclear', unclear_reason=why)
                continue
            span = window(entry, total, EXPANDED_SECONDS)
            request = request_key(entry, span)
            if request in requests:
                entry['unclear_reason'] = 'expansion_identical'      # the same clip again is no new measurement
                continue
            if request not in more:
                if used >= limit:
                    entry['unclear_reason'] = 'window_budget_reached'
                    continue
                used += 1
            more.setdefault(request, []).append(entry)
        job['_edge_windows_used'] = used
        extra = _read(read_windows, job, rows, more)
        _count_misses(job, more, extra)
        for request, entries in more.items():
            for entry in entries:
                entry['window'] = [request[0], request[1]]
                state, why, detail = judge(entry, by_id[entry['id']], extra.get(request) or [])
                entry['evidence'] = detail
                entry['expanded'] = True
                _settle(worker, rows, entry, state, why, extra.get(request) or [], changed, blocked)
    for entry in placed:
        entry.setdefault('state', 'still_unclear')
        if entry['state'] == 'still_unclear':
            entry.setdefault('unclear_reason', 'not_checked')
    out = report(placed, unplaced, used, limit, changed)
    out['window_misses'] = job.get('_edge_window_misses', 0)
    return out


def _count_misses(job, requests, voices):
    for request in requests:
        selected = [v for v in voices.get(request) or () if v.get('role') == 'selected']
        if len(selected) != 1 or selected[0].get('valid') is not True:
            job['_edge_window_misses'] = job.get('_edge_window_misses', 0) + 1


def classify_gap(entry, rows, blocked=(), total=None):
    words = [w for w in entry.get('words') or () if isinstance(w, dict) and _finite(w.get('start'), w.get('end'))]
    if not words or not _valid_words(words):
        return 'invalid', None
    lo, hi = min(w['start'] for w in words), max(w['end'] for w in words)
    if _touches_blocked([(lo, hi)] + [(w['start'], w['end']) for w in words], blocked):
        return 'blocked', None
    if _finite(total) and lo >= total:
        return 'outside_verified_audio', None
    timed = [row for row in rows if _finite(row.get('start'), row.get('end'))]
    if any(_overlaps(lo, hi, row['start'], row['end']) for row in timed):
        return 'occupied', None
    before = max((row['end'] for row in timed if row['end'] <= lo), default=0.0)
    after = min((row['start'] for row in timed if row['start'] >= hi), default=float(total) if _finite(total) else hi)
    return 'gap', (before, after)


GAP_WITHHELD = ('unresolved', 'unconfirmed_gap', 'generalist')


def reserve_window(job, total_seconds, *, at=None):
    used, limit = job.get('_edge_windows_used', 0), budget(total_seconds)
    if used >= limit:
        return False
    if at is not None and limit > 2:
        parts = job.setdefault('_edge_windows_parts', [0, 0, 0])
        part = min(2, max(0, int(3 * at / total_seconds)))
        if parts[part] >= math.ceil(limit / 3):
            return False
        parts[part] += 1
    job['_edge_windows_used'] = used + 1
    return True


def _barriers(units, language, speaker):
    from language_regions import UNVERIFIED_DIALOGUE
    out = []
    for unit in units or ():
        if not isinstance(unit, dict) or not _finite(unit.get('start'), unit.get('end')):
            continue
        status = unit.get('status')
        if (status in GAP_WITHHELD or unit.get('basis') == UNVERIFIED_DIALOGUE
                or status == 'candidate' and unit.get('language') != language
                or status == 'candidate' and _speaker(unit) is not None and _speaker(unit) != speaker):
            out.append((unit['start'], unit['end']))
    return out


def gap_requests(job, plan, rows, units, total_seconds, readings=()):
    from language_readers import reader_for
    track = job.get('audio_stream')
    blocked = blocked_spans(plan)
    groups = {}
    for finding in plan.get('boundary_findings') or ():
        if not isinstance(finding, dict) or finding.get('status') != 'unresolved':
            continue
        side = SIDE.get(finding.get('side'))
        words = [w for w in finding.get('words') or () if isinstance(w, dict)]
        if (side is None or not words or not _valid_words(words)
                or not _finite(finding.get('owner_start'), finding.get('owner_end'))):
            continue
        if _owners(finding, rows):
            continue                                       # an owning row exists: the source review handles it
        status = None
        covering = rendering_rows(finding, rows)
        if len(covering) == 1:
            finding.update(status='resolved', resolved_by='covered_by_neighbor')
            finding['gap_check'] = {'status': 'covered_by_neighbor', 'method': METHOD,
                                    'row': [covering[0]['start'], covering[0]['end']]}
            continue
        kind, interval = classify_gap({'words': words}, rows, blocked, total_seconds)
        if kind != 'gap':
            status = {'blocked': 'blocked_interval'}.get(kind, kind)
        language, reader_id, who = finding.get('language'), finding.get('reader'), _speaker(finding)
        reader = reader_for(language, reader_id) if status is None else None
        if status is None and (not reader or reader.get('id') != reader_id):
            status = 'reader_missing'
        if status is None:
            lo, hi = min(w['start'] for w in words), max(w['end'] for w in words)
            if any(_overlaps(lo, hi, a, b) or (a == b and lo <= a < hi) for a, b in _barriers(units, language, who)):
                status = 'language_barrier'
        if status is not None:
            finding['gap_check'] = {'status': status, 'method': METHOD}
            continue
        group = groups.setdefault((track, language, reader_id, who, round(interval[0], 6), round(interval[1], 6)),
                                  {'findings': [], 'reader': reader, 'gap': interval, 'speaker': who})
        group['findings'].append(finding)
    out = []
    for (_, language, reader_id, who, _, _), group in sorted(groups.items(), key=lambda item: item[0][4:]):
        spans = [(w['start'], w['end']) for f in group['findings'] for w in f['words']]
        lo, hi = min(a for a, _ in spans), max(b for _, b in spans)
        gap_a, gap_b = group['gap']
        clip_a, clip_b = max(0.0, lo - CONTEXT_SECONDS), min(float(total_seconds), hi + CONTEXT_SECONDS)
        owner_a, owner_b = max(gap_a, clip_a), min(gap_b, clip_b)
        for a, b in _barriers(units, language, who):
            if b <= lo:
                clip_a, owner_a = max(clip_a, b), max(owner_a, b)
            elif a >= hi:
                clip_b, owner_b = min(clip_b, a), min(owner_b, a)
        snap = lambda t: round(t * 16000) / 16000
        clip_a, clip_b, owner_a, owner_b = map(snap, (clip_a, clip_b, owner_a, owner_b))
        if not (clip_a <= owner_a <= lo and hi <= owner_b <= clip_b) or not clip_b - clip_a > 2 * CLIP_MARGIN:
            for finding in group['findings']:
                finding['gap_check'] = {'status': 'clip_too_short', 'method': METHOD}
            continue
        region = {'start': clip_a, 'end': clip_b, 'owner_start': owner_a, 'owner_end': owner_b, 'language': language,
                  'reader': dict(group['reader']), 'status': 'candidate', 'allow_empty_specialist': True,
                  'independent_languages': False, 'align_language': False, 'language_basis': 'edge_gap_reading',
                  'source_words_approved': False, 'edge_gap': True}
        if who is not None:
            region['speaker'] = who
        request = (clip_a, clip_b, language, reader_id, track, owner_a, owner_b)
        already = any(list(r) == list(request) for r in job.get('_edge_gap_reads') or ())
        already |= any(isinstance(r, dict) and r.get('status') == 'timed' and (r.get('reader') or {}).get('id') == reader_id
                       and _finite(r.get('start'), r.get('end')) and r['start'] <= clip_a and r['end'] >= clip_b
                       and r.get('owner_start', r['start']) <= lo and r.get('owner_end', r['end']) >= hi
                       for r in readings or ())
        if already:
            for finding in group['findings']:
                finding['gap_check'] = {'status': 'already_read', 'method': METHOD, 'request': [clip_a, clip_b]}
            continue
        out.append({'request': request, 'region': region, 'findings': group['findings'], 'gap': [gap_a, gap_b]})
    return out


def settle_gap(group, kept, status):
    request = group['request']
    for finding in group['findings']:
        check = {'status': status, 'method': METHOD, 'request': [request[0], request[1]],
                 'owner': [request[5], request[6]], 'rows_added': len(kept)}
        hits = [row for row in kept if renders(row, finding['words'])] if status == 'timed' else []
        if len(hits) == 1:
            check['status'] = 'rendered'
            finding.update(status='resolved', resolved_by='unread_gap_row')
        elif status == 'timed':
            check['status'] = 'not_rendered'
        finding['gap_check'] = check


def _unplaced_reason(entry, rows, blocked, total):
    if entry.get('placement') == 'invalid_finding':
        return
    kind, interval = classify_gap(entry, rows, blocked, total)
    entry['gap_kind'] = kind
    if interval is not None:
        entry['gap'] = [round(interval[0], 6), round(interval[1], 6)]
    check = entry.get('gap_check') or {}
    if entry.get('placement') == 'ambiguous_owner':
        reason = 'ambiguous_owner'
    elif check.get('status'):
        reason = 'gap_' + str(check['status'])
    elif kind == 'gap':
        reason = 'gap_not_read'
    elif kind == 'occupied':
        reason = 'occupied_without_owner'
    elif kind == 'blocked':
        reason = 'blocked_interval'
    else:
        reason = kind
    entry.update(state='still_unclear', unclear_reason=reason)


def _settle(worker, rows, entry, state, why, voices, changed, blocked):
    if state == 'supported_completion':
        selected = [v for v in voices if v.get('role') == 'selected']
        timed = selected[0].get('words') if len(selected) == 1 else None
        change, refused = apply_completion(worker, rows, entry, timed if isinstance(timed, list) else [], blocked)
        if change is None:
            state, why = 'still_unclear', refused
        else:
            entry['change'] = change
            changed.append(entry['id'])
    entry['state'] = state
    if state == 'still_unclear':
        entry['unclear_reason'] = why
    else:
        entry.update(status='closed', resolved_by=state)
        entry.pop('unclear_reason', None)


def _detail(entry):
    out = {'id': entry.get('id'), 'boundary_id': entry.get('boundary_id'), 'side': entry.get('side'),
           'status': entry.get('status'), 'state': entry.get('state', 'still_unclear'), 'track': entry.get('track'),
           'owner': [entry.get('owner_start'), entry.get('owner_end')], 'words': len(entry.get('words') or ())}
    for name in ('unclear_reason', 'placement', 'neighbor_reason', 'window', 'expanded', 'gap', 'gap_kind', 'word_position',
                 'basis_version'):
        if entry.get(name) is not None:
            out[name] = entry[name]
    if isinstance(entry.get('gap_check'), dict):
        out['gap_check'] = {k: entry['gap_check'].get(k) for k in ('status', 'request', 'owner', 'rows_added')
                            if entry['gap_check'].get(k) is not None}
    if entry.get('neighbor'):
        out['neighbor'] = {k: entry['neighbor'].get(k) for k in ('row_id', 'words')}
    if entry.get('change'):
        out['change'] = {k: entry['change'].get(k) for k in ('from_hash', 'to_hash', 'added_words')}
    if entry.get('evidence'):
        out['evidence'] = {k: entry['evidence'][k] for k in ('heard', 'dissent', 'no_anchor', 'ambiguous', 'ignored_total')
                           if k in entry['evidence']}
    return out


def report(placed, unplaced, used, limit, changed):
    counts = {state: 0 for state in STATES}
    for entry in placed:
        counts[entry.get('state') if entry.get('state') in counts else 'still_unclear'] += 1
    counts['unplaced'] = len(unplaced)
    reasons = {}
    for entry in list(placed) + list(unplaced):
        code = entry.get('unclear_reason') if entry.get('state', 'still_unclear') == 'still_unclear' else None
        if code:
            code = str(code).split(':')[0]
            reasons[code] = reasons.get(code, 0) + 1
    items = [_detail(e) for e in list(placed) + list(unplaced)]
    return {'method': METHOD, 'windows_used': used, 'window_budget': limit, 'counts': counts, 'reasons': reasons,
            'changed': list(changed), 'details': items[:DETAIL_LIMIT], 'details_total': len(items),
            'details_dropped': max(0, len(items) - DETAIL_LIMIT)}


def _plan_window(job, entry):
    plan = job.get('language_reader_plan') or {}
    found = [w for w in plan.get('windows') or () if isinstance(w, dict) and (w.get('reader') or {}).get('id') == entry.get('reader')
             and not w.get('alternative_only') and _finite(w.get('start'), w.get('end'))
             and (_speaker(w) is None or _speaker(w) == entry.get('speaker'))
             and w['start'] <= entry['owner_start'] and w['end'] >= entry['owner_end']]
    return found[0] if len(found) == 1 else None


def readers(worker):
    def read_windows(job, rows, requests):
        import tempfile
        from pathlib import Path
        import specialist_reread
        from word_check import GpuUnverified
        from language_readers import reader_for, timed_rows
        from unread_speech import MINIMUM_CLIP_SECONDS
        device = getattr(worker.MODEL_JOB, 'device', None)
        worker.require_standard_device(device)
        out, state, clips, session = {}, {}, {}, None
        release = getattr(worker, 'release_language_model_before_asr', None)
        if callable(release):
            release()
        try:
            with tempfile.TemporaryDirectory(prefix='subsynq-edge-check-') as folder:
                for request, entries in requests.items():
                    entry = entries[0]
                    out[request] = voices = []
                    reader = reader_for(entry.get('language'), entry.get('reader'))
                    if not reader or reader['id'] != entry.get('reader'):
                        voices.append({'role': 'selected', 'name': entry.get('reader'), 'valid': False, 'error': 'reader_missing'})
                        continue
                    blocked = specialist_reread._blocked(reader['id'])
                    if blocked:
                        voices.append({'role': 'selected', 'name': reader['id'], 'valid': False, 'skip_status': blocked})
                        continue
                    owner = _plan_window(job, entry)
                    if owner is None:
                        voices.append({'role': 'selected', 'name': reader['id'], 'valid': False, 'error': 'plan_window_missing'})
                        continue
                    start, end = max(request[0], owner['start']), min(request[1], owner['end'])
                    if not end - start >= MINIMUM_CLIP_SECONDS:      # B4: the length alone never makes a clip unusable
                        voices.append({'role': 'selected', 'name': reader['id'], 'valid': False, 'error': 'clip_too_short'})
                        continue
                    # The whole clip is read as evidence only; apply_completion still requires the word midpoints in the owner interval.
                    region = {**owner, 'speaker': entry.get('speaker'), 'reader': dict(reader), 'language': entry['language'],
                              'start': start, 'end': end, 'owner_start': start, 'owner_end': end}
                    clip_row = {'id': None, 'start': start, 'end': end, 'source': '', '_exact_clip': True,
                                'source_language': entry['language']}
                    clip = specialist_reread.clip_path(job, clip_row, folder)
                    worker.check_cancelled(job['id'])
                    try:
                        if session is None:
                            remote = (worker.RemoteCloudWhisperModel(worker.cloud_base_url(), 'Språkspecialist', reader['name'])
                                      if str(device).startswith('cloud-') else None)
                            session = worker.SequentialASRModels(remote)
                        result = worker.read_language_region(job, Path(job['media_path']), session, device, region, clip)
                        if owner.get('align_language'):
                            from reader_timing import align_result
                            result = align_result(worker, job, session, device, region, clip, result)
                        decoded = timed_rows(result, region)
                        words = [w for item in decoded for w in item['asr_words']]
                        digest = hashlib.sha256(clip.read_bytes()).hexdigest() if clip.is_file() else None
                        if digest is None or not words:
                            raise ValueError('no_clip_or_words')
                        voices.append({'role': 'selected', 'name': reader['id'], 'valid': True, 'kind': 'asr',
                                       'text': ' '.join(item['source'] for item in decoded), 'words': words, 'clip_sha256': digest})
                        clips[request] = (clip_row, digest)
                    except (worker.JobCancelled, GpuUnverified):
                        raise
                    except Exception as error:
                        voices.append({'role': 'selected', 'name': reader['id'], 'valid': False, 'error': type(error).__name__})
                if session is not None:
                    session.close()
                    session = None
                    worker.release_cloud_gpu_memory()
                # Witnesses only for a valid selected reading, on the very file it decoded (clip_path makes _clip reuse it).
                for request, (clip_row, digest) in clips.items():
                    worker.check_cancelled(job['id'])
                    second = specialist_reread.second_reading(worker, job, clip_row, device, folder, state)
                    if second is not None:
                        out[request].append(_witness(specialist_reread.SECOND_READER['id'], second, digest, clip_row['source_language']))
                if state.get('model') is not None:
                    specialist_reread.unload_witness(state.pop('model'), device)
                for request, (clip_row, digest) in clips.items():
                    worker.check_cancelled(job['id'])
                    other = specialist_reread.qwen_reading(worker, job, clip_row, device, folder)
                    if other is not None:
                        out[request].append(_witness('qwen3-asr', other, digest, clip_row['source_language']))
        finally:
            if session is not None:
                session.close()
            if state.get('model') is not None:
                specialist_reread.unload_witness(state.pop('model'), device)
        return out
    return read_windows


def _witness(name, reading, digest=None, language=None):
    import model_response
    validation = reading.get('validation') or {}
    same_clip = (digest is not None and reading.get('clip_sha256') == digest and isinstance(validation, dict)
                 and validation.get('audio_sha256') == digest)       # the same receipt rule as specialist_reread.apply_vote
    observed = model_response.language_code(reading.get('language')) if reading.get('language') else None
    same_language = language is None or observed is None or observed == model_response.language_code(language)
    valid = (bool(reading.get('text')) and not reading.get('error') and isinstance(validation, dict)
             and validation.get('status') == model_response.VALID and same_clip and same_language)
    return {'role': 'witness', 'name': name, 'kind': 'asr', 'text': reading.get('text'), 'skip_status': reading.get('skip_status'),
            'valid': valid, **({} if same_clip else {'error': 'clip_mismatch'}),
            **({} if same_language else {'error': 'language_mismatch'})}
