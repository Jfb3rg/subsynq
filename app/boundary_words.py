import hashlib
import json
import re
from source_units import comparison

METHOD = 'boundary-words-572-v1'
DUPLICATE_SECONDS = .05           # the same measured audio: start and end each within this (a real repetition elsewhere is never a duplicate)
UNRESOLVED = 'unresolved_boundary'
CONTROL_KEYS = ('control_clip', 'diagnostic_only', 'probe_only', 'alternative_only')
WITHHELD_STATUSES = ('unresolved', 'unconfirmed_gap', 'generalist')


def _speaker(item):
    from speech_intervals import speaker
    return speaker(item)


def _key(text):
    return comparison(text or '')


def _overlaps(a, b, c, d):
    if a == b:
        return c <= a < d or (c == d == a)
    if c == d:
        return a <= c < b
    return min(b, d) - max(a, c) > 0


def _mid(word):
    return (word['start'] + word['end']) / 2


def _same_speaker(region, other):
    a, b = _speaker(region), _speaker(other)
    if a is None and b is None:
        return True, None
    if a is None or b is None:
        return False, 'unknown_speaker_at_disputed_edge'
    return (True, None) if a == b else (False, 'other_speaker')


def is_control_clip(region):
    return any(region.get(key) for key in CONTROL_KEYS) or region.get('row_id') is not None


def finding_id(finding):
    basis = [finding.get(k) for k in ('side', 'reason', 'language', 'reader', 'speaker')]
    basis.append([(w['text'], round(w['start'], 4), round(w['end'], 4)) for w in finding.get('words', [])])
    return hashlib.sha256(json.dumps(basis, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:24]


class TimeIndex:

    def __init__(self, rows=(), owners=(), units=(), forbidden=()):
        from speech_intervals import Index
        self.rows = list(rows)
        self.index = Index(self.rows)
        self.owners = [o for o in owners if not is_control_clip(o)]
        self.units = list(units)
        self.forbidden = [(float(a), float(b)) for a, b in forbidden]

    def covering_words(self, word, own_rows):
        own = {id(row) for row in own_rows}
        for row in self.index.overlapping(word['start'] - 1e-6, word['end'] + 1e-6):
            if id(row) in own:
                continue
            for other in row.get('asr_words') or ():
                try:
                    a, b = float(other['start']), float(other['end'])
                except (KeyError, TypeError, ValueError):
                    continue
                if _overlaps(word['start'], word['end'], a, b):
                    yield row, other

    def check(self, word, region, own_key, own_rows):
        covered = None
        for row, other in self.covering_words(word, own_rows):
            # The neighbour renders the same word on overlapping audio (two windows time one word a little differently): it wins and
            # nothing is added. Different words on the same audio are a disagreement. Nothing is ever added over an existing word.
            same = bool(_key(word['text'])) and _key(other.get('text')) == _key(word['text'])
            detail = {'row_start': row.get('start'), 'row_end': row.get('end'), 'reader': row.get('source_reader'),
                      'text': other.get('text'), 'start': other.get('start'), 'end': other.get('end')}
            if not same:
                return 'neighbor_disagrees', detail
            covered = detail
        if covered:
            return 'covered', covered
        for a, b in self.forbidden:
            if _overlaps(word['start'], word['end'], a, b):
                return 'forbidden_interval', {'start': a, 'end': b}
        language = region.get('language')
        reader = (region.get('reader') or {}).get('id')
        middle = _mid(word)
        supported = False
        compared = []
        for owner in self.owners:
            if owner.get('_key') == own_key:
                continue
            a = owner.get('owner_start', owner.get('start'))
            b = owner.get('owner_end', owner.get('end'))
            if a is None or b is None or not a <= middle < b:
                continue
            entry = {'start': a, 'end': b, 'language': owner.get('language'),
                     'reader': (owner.get('reader') or {}).get('id'), 'speaker': _speaker(owner)}
            compared.append(entry)
            if owner.get('generalist') or owner.get('language') != language:
                return 'other_language_owner', entry
            if entry['reader'] != reader:
                return 'other_reader_owner', entry
            if _speaker(region) is None and _speaker(owner) is None:
                return 'unknown_speaker_at_disputed_edge', entry
            ok, reason = _same_speaker(region, owner)
            if not ok:
                return reason, entry
            supported = True
        from language_regions import UNVERIFIED_DIALOGUE, language_conflict
        for unit in self.units:
            a, b = unit.get('start'), unit.get('end')
            if a is None or b is None or not _overlaps(word['start'], word['end'], a, b):
                continue
            entry = {'start': a, 'end': b, 'status': unit.get('status'), 'language': unit.get('language')}
            if unit.get('status') in WITHHELD_STATUSES or unit.get('basis') == UNVERIFIED_DIALOGUE:
                return 'unverified_language_area', entry
            if unit.get('status') != 'candidate':
                continue
            if unit.get('language') != language:
                return 'language_barrier', entry
            if language_conflict(unit, language, word['start'], max(word['end'], word['start'] + 1e-6)):
                return 'native_language_conflict', entry
            ok, reason = _same_speaker(region, unit)
            if not ok:
                return reason, entry
            supported |= a <= middle < b
        if not supported:
            return 'unsupported', None
        return 'free', compared


def _exact(value):
    from decimal import Decimal
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError('time')
    return Decimal(value) if isinstance(value, int) else Decimal(repr(float(value)))


def _within(a, b):
    from decimal import Decimal
    return abs(_exact(a) - _exact(b)) <= Decimal(repr(DUPLICATE_SECONDS))


def _times(word):
    try:
        a, b = word['start'], word['end']
        if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return None
        return float(a), float(b)
    except (KeyError, TypeError):
        return None


def _pair_matches(word, other):
    mine, theirs = _times(word), _times(other)
    if mine is None or theirs is None or not mine[1] > mine[0] or not theirs[1] > theirs[0]:
        return False
    key = _key(word.get('text'))
    if not key or key != _key(other.get('text')):
        return False
    if not min(mine[1], theirs[1]) - max(mine[0], theirs[0]) > 0:
        return False
    return _within(word['start'], other['start']) and _within(word['end'], other['end'])


def _row_language(row):
    return row.get('source_language') or row.get('language')


def neighbor_sequence(block, region, index, own_rows):
    words = sorted(block, key=lambda w: (w['start'], w['end']))       # time order on both sides, also left of the core
    if not words or any(_times(w) is None for w in words):
        return None, 'no_neighbor_match'
    own = {id(row) for row in own_rows}
    lo, hi = min(w['start'] for w in words), max(w['end'] for w in words)
    rows = [row for row in index.index.overlapping(lo - 1e-6, hi + 1e-6) if id(row) not in own]
    candidates = []
    for row in rows:
        listed = row.get('asr_words') or ()
        if any(_times(w) is None for w in listed):
            continue
        for first in range(0, len(listed) - len(words) + 1):
            if all(_pair_matches(w, listed[first + i]) for i, w in enumerate(words)):
                candidates.append((row, first, listed))
    if len(candidates) != 1:
        return None, 'no_neighbor_match' if not candidates else 'ambiguous_neighbor_match'
    row, first, listed = candidates[0]
    matched = {id(w) for w in listed[first:first + len(words)]}
    # Nothing else may touch the block: no other row (simultaneous voice) and no neighbour word outside the matched sequence.
    for other_row, other in (pair for w in words for pair in index.covering_words(w, own_rows)):
        if other_row is not row or id(other) not in matched:
            return None, 'competing_speech'
    for other_row in rows:
        if other_row is not row and _overlaps(lo, hi, float(other_row['start']), float(other_row['end'])):
            return None, 'competing_speech'
    for key in ('audio_stream', 'track'):
        if region.get(key) is not None and row.get(key) is not None and region.get(key) != row.get(key):
            return None, 'other_track'
    if _row_language(row) != region.get('language'):
        return None, 'language_barrier'
    if row.get('source_reader') != (region.get('reader') or {}).get('id'):
        return None, 'other_reader_owner'
    ok, reason = _same_speaker(region, row)
    if not ok:
        return None, reason
    for word in words:
        for a, b in index.forbidden:
            if _overlaps(word['start'], word['end'], a, b):
                return None, 'forbidden_interval'
        middle = _mid(word)
        for owner in index.owners:
            a = owner.get('owner_start', owner.get('start'))
            b = owner.get('owner_end', owner.get('end'))
            if a is None or b is None or not a <= middle < b or owner.get('_key') is not None and owner.get('_key') == region.get('_key'):
                continue
            if owner.get('generalist') or owner.get('language') != region.get('language'):
                return None, 'other_language_owner'
            if (owner.get('reader') or {}).get('id') != (region.get('reader') or {}).get('id'):
                return None, 'other_reader_owner'
            if _speaker(owner) is not None or _speaker(region) is not None:
                ok, reason = _same_speaker(region, owner)
                if not ok:
                    return None, reason
        from language_regions import UNVERIFIED_DIALOGUE, language_conflict
        for unit in index.units:
            a, b = unit.get('start'), unit.get('end')
            if a is None or b is None or not _overlaps(word['start'], word['end'], a, b):
                continue
            if unit.get('status') in WITHHELD_STATUSES or unit.get('basis') == UNVERIFIED_DIALOGUE:
                return None, 'unverified_language_area'
            if unit.get('status') == 'candidate':
                if (unit.get('language') != region.get('language')
                        or language_conflict(unit, region['language'], word['start'], word['end'])):
                    return None, 'language_barrier'
                if not _same_speaker(region, unit)[0]:
                    return None, 'other_speaker'
    return {'match': 'neighbor_sequence', 'row_start': row.get('start'), 'row_end': row.get('end'),
            'reader': row.get('source_reader'), 'words': len(words), 'first': first,
            'speaker_unknown': _speaker(region) is None and _speaker(row) is None}, None


def _claim(proposal, side, index):
    region, edges = proposal['region'], proposal.get('edges') or {}
    run = list(edges.get(side) or [])
    base = {'key': proposal['key'], 'side': side, 'language': region.get('language'),
            'reader': (region.get('reader') or {}).get('id'), 'speaker': _speaker(region),
            'owner_start': edges.get('owner_start'), 'owner_end': edges.get('owner_end'),
            'stop': edges.get(side + '_stop'), 'words': run, 'accepted': 0}
    if not run:
        return {**base, 'decision': 'no_run'}
    if not edges.get('core'):
        return {**base, 'decision': 'refused', 'reason': 'no_safe_core'}
    if is_control_clip(region):
        return {**base, 'decision': 'control_clip'}
    if not proposal.get('extendable', True):
        return {**base, 'decision': 'refused', 'reason': proposal.get('not_extendable_reason') or 'not_extendable'}
    if region.get('generalist') or not region.get('language'):
        return {**base, 'decision': 'refused', 'reason': 'language_not_settled'}
    if any(w.get('language') not in (None, region['language']) for w in run):
        return {**base, 'decision': 'refused', 'reason': 'word_language_differs'}
    accepted, checks = 0, []
    for position, word in enumerate(run):
        verdict, detail = index.check(word, region, proposal['key'], proposal.get('rows') or [])
        if verdict == 'neighbor_disagrees' or (verdict == 'covered' and _pair_matches(word,detail) and len(run)-position > 1
                and any(index.check(rest, region, proposal['key'], proposal.get('rows') or [])[0]
                        == 'neighbor_disagrees' for rest in run[position+1:])):

            # remaining run. Only an unbroken one-to-one match of everything from here outward turns this into 'covered'.
            match, why = neighbor_sequence(run[position:], {**region, '_key': proposal['key']}, index,
                                           proposal.get('rows') or [])
            if match is not None:
                verdict, detail = 'covered', {**detail, 'neighbor_sequence': match}
            else:
                verdict = 'neighbor_disagrees'
                detail = {**detail, 'neighbor_sequence': why}
        checks.append({'text': word['text'], 'start': word['start'], 'end': word['end'], 'verdict': verdict,
                       **({'detail': detail} if detail else {})})
        if verdict == 'free':
            accepted += 1
            continue
        if verdict == 'covered':
            break                    # the neighbour already renders these words; never search beyond it
        return {**base, 'checks': checks, 'decision': 'refused', 'reason': verdict}
    # A run may only end on a measured length (language_readers trims the run itself; trimming here follows a covered stop).
    while accepted and run[accepted-1]['end'] <= run[accepted-1]['start']:
        accepted -= 1
    if not accepted:
        return {**base, 'checks': checks, 'decision': 'covered_by_neighbor'}
    return {**base, 'checks': checks, 'decision': 'accepted', 'accepted': accepted}


def _span(claim):
    words = claim['words'][:claim['accepted']]
    return min(w['start'] for w in words), max(w['end'] for w in words)


def _anchor_gap(claim, proposal):
    words = proposal['edges']['words']
    core = words[proposal['edges']['first_owned']] if claim['side'] == 'prefix' else words[proposal['edges']['last_owned']]
    near = claim['words'][0]
    return abs(core['start'] - near['end']) if claim['side'] == 'prefix' else abs(near['start'] - core['end'])


def _identical(left, right):
    lw = sorted(left['words'][:left['accepted']], key=lambda w: (w['start'], w['end']))
    rw = sorted(right['words'][:right['accepted']], key=lambda w: (w['start'], w['end']))
    return len(lw) == len(rw) and all(_key(x['text']) == _key(y['text']) and abs(x['start']-y['start']) <= DUPLICATE_SECONDS
                                      and abs(x['end']-y['end']) <= DUPLICATE_SECONDS for x, y in zip(lw, rw))


def _joint(claims, proposals):
    live = sorted((c for c in claims if c['decision'] == 'accepted'), key=_span)
    spans = [_span(c) for c in live]
    parent = list(range(len(live)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, left in enumerate(live):
        for j in range(i+1, len(live)):
            if spans[j][0] > spans[i][1]:
                break
            if _overlaps(*spans[i], *spans[j]):
                parent[root(i)] = root(j)
    groups = {}
    for i in range(len(live)):
        groups.setdefault(root(i), []).append(live[i])
    for group in groups.values():
        if len(group) < 2:
            continue
        if not all(_identical(a, b) for a in group for b in group if a is not b):
            for claim in group:
                claim.update(decision='refused', reason='conflicting_claims', accepted=0)
            continue
        gaps = sorted((_anchor_gap(c, proposals[c['key']]), id(c)) for c in group)
        if gaps[1][0] - gaps[0][0] <= 1e-6:
            for claim in group:
                claim.update(decision='refused', reason='competing_identical_claims', accepted=0)
            continue
        for claim in group:
            if id(claim) != gaps[0][1]:
                claim.update(decision='duplicate_of_nearer_claim', accepted=0)


def _overlap_seconds(rows, others, tolerance):
    result = {}
    for row in rows:
        for other in others:
            seconds = min(row['end'], other['end']) - max(row['start'], other['start'])
            if seconds > tolerance:
                result[id(other)] = result.get(id(other), 0.) + seconds
    return result


def extend(proposal, prefix, suffix):
    from language_readers import timed_rows
    region, edges, reading = proposal['region'], proposal['edges'], proposal['reading']
    words, first, last = edges['words'], edges['first_owned'], edges['last_owned']
    owner_start, owner_end = edges['owner_start'], edges['owner_end']
    if prefix:
        far = first - prefix
        owner_start = _mid(words[far]) - 1e-7          # inclusive start; the margin only absorbs float rounding of the absolute midpoint
        if far and _mid(words[far-1]) >= owner_start:
            raise ValueError('ambiguous_owner_edge')
    if suffix:
        far = last + suffix
        if far + 1 < len(words):
            following = _mid(words[far+1])
            if following <= _mid(words[far]):
                raise ValueError('ambiguous_owner_edge')
            owner_end = (_mid(words[far]) + following) / 2
        else:
            owner_end = max(owner_end, region['end'] + 1e-6, _mid(words[far]) + 1e-6)
    widened = {**region, 'owner_start': owner_start, 'owner_end': owner_end}
    rows = timed_rows(reading, widened)
    same = lambda m, e: m[0] == e[0] and abs(m[1]-e[1]) <= 1e-6 and abs(m[2]-e[2]) <= 1e-6
    triple = lambda w: (w['text'], w['start'], w['end'])
    measured = [triple(w) for row in rows for w in row['asr_words']]
    # Text and measured times untouched: the rendered words are, in order, words of this reading's widened range; every accepted run word
    # and every word the window rendered before is among them exactly once.
    span = [triple(w) for w in words[first-prefix:last+suffix+1]]
    cursor = 0
    for m in measured:
        while cursor < len(span) and not same(m, span[cursor]):
            cursor += 1
        if cursor == len(span):
            raise ValueError('owned_words_changed')
        cursor += 1
    required = ([triple(w) for w in words[first-prefix:first]] + [triple(w) for w in words[last+1:last+suffix+1]]
                + [triple(w) for row in proposal.get('rows') or [] for w in row['asr_words']])
    if any(sum(same(m, r) for m in measured) != 1 for r in required):
        raise ValueError('owned_words_changed')
    return rows, (owner_start, owner_end)


def _cut_off(rows):
    from translation_qa import source_is_cut_off
    ordered = sorted(rows, key=lambda r: (r['start'], r['end']))
    return sum(bool(source_is_cut_off(ordered, i)) for i in range(len(ordered)))


def resolve(proposals, rows, *, units=(), owners=(), forbidden=(), validate=None, tolerance=.001):
    ordered = sorted(proposals, key=lambda p: (p['region'].get('owner_start', p['region']['start']), p['region']['start'],
                                               (p['region'].get('reader') or {}).get('id') or '', str(p['key'])))
    by_key = {p['key']: p for p in ordered}
    if len(by_key) != len(ordered):
        raise ValueError('Gränsprövningen kräver unika nycklar.')
    own_owners = [{**p['region'], '_key': p['key'],
                   'owner_start': (p.get('edges') or {}).get('owner_start', p['region'].get('owner_start', p['region']['start'])),
                   'owner_end': (p.get('edges') or {}).get('owner_end', p['region'].get('owner_end', p['region']['end']))}
                  for p in ordered]
    index = TimeIndex(rows, [*owners, *own_owners], units, forbidden)
    claims = [_claim(p, side, index) for p in ordered for side in ('prefix', 'suffix')]
    _joint(claims, by_key)
    grouped = {key: [] for key in by_key}
    for claim in claims:
        grouped[claim['key']].append(claim)
    result = list(rows)
    report = {'method': METHOD, 'decisions': [], 'findings': [], 'extended': 0, 'recovered_words': 0, 'rows_by_key': {}}
    for proposal in ordered:
        mine = grouped[proposal['key']]
        prefix = next(c['accepted'] for c in mine if c['side'] == 'prefix')
        suffix = next(c['accepted'] for c in mine if c['side'] == 'suffix')
        current = list(proposal.get('rows') or [])
        report['rows_by_key'][proposal['key']] = current
        if prefix or suffix:
            own = {id(r) for r in current}
            others = [r for r in result if id(r) not in own]
            try:
                new_rows, owner = extend(proposal, prefix, suffix)
                before = _overlap_seconds(current, others, tolerance)
                after = _overlap_seconds(new_rows, others, tolerance)
                # No new overlap: simultaneous speech that already overlapped this window may stay, but never grow or spread.
                if any(other not in before or seconds > before[other] + tolerance for other, seconds in after.items()):
                    raise ValueError('overlaps_existing_rows')
                from language_regions import fitting_rows
                # Pre-existing simultaneous speech may remain, but additions
                # must fit all other neighbours as well as each other.
                kept, dropped = fitting_rows(new_rows, [r for r in others if id(r) not in before], tolerance)
                if dropped:
                    raise ValueError('overlaps_existing_rows')
                if validate is not None:
                    validate(new_rows)
                if _cut_off(new_rows) > _cut_off(current):
                    raise ValueError('more_cut_off_rows')
                if len({(r['start'], r['end']) for r in new_rows}) != len(new_rows):
                    raise ValueError('duplicate_rows')
            except Exception as error:          # noqa: BLE001 – any failed check keeps the ordinary result
                code = str(error) if re.fullmatch(r'[a-z_]+', str(error)) else 'rerun_rejected'
                for claim in mine:
                    if claim['accepted']:
                        claim.update(decision='refused', reason=code, accepted=0,
                                     **({} if code != 'rerun_rejected' else {'error': str(error)[:300]}))
            else:
                result = [*others, *kept]
                report['rows_by_key'][proposal['key']] = kept
                report['extended'] += 1
                report['recovered_words'] += prefix + suffix
                for claim in mine:
                    if claim['accepted']:
                        claim['owner_after'] = list(owner)
        for claim in mine:
            if claim['decision'] == 'no_run':
                continue
            decision = {k: claim[k] for k in ('key', 'side', 'decision', 'accepted', 'stop', 'language', 'reader', 'speaker',
                                              'owner_start', 'owner_end') if k in claim}
            decision.update({k: claim[k] for k in ('reason', 'owner_after', 'checks', 'error') if k in claim})
            decision['words'] = [{k: w[k] for k in ('text', 'start', 'end')} for w in claim['words']]
            report['decisions'].append(decision)
            if claim['decision'] == 'refused' and claim['words']:
                blocking = next((c for c in reversed(claim.get('checks') or []) if c['verdict'] not in ('free', 'covered')), None)
                finding = {'kind': UNRESOLVED, 'status': 'unresolved', 'method': METHOD, 'reason': claim['reason'],
                           'side': claim['side'], 'language': claim['language'], 'reader': claim['reader'],
                           'speaker': claim['speaker'], 'owner_start': claim['owner_start'], 'owner_end': claim['owner_end'],
                           'start': min(w['start'] for w in claim['words']), 'end': max(w['end'] for w in claim['words']),
                           'words': decision['words'], 'unrendered_words': len(claim['words']), 'window': claim['key'],
                           **({'blocking': blocking} if blocking else {}), 'source_words_approved': False}
                finding['id'] = finding_id(finding)
                report['findings'].append(finding)
    result.sort(key=lambda r: (r['start'], r['end']))
    return result, report


def merge_findings(existing, new):
    seen = {f.get('id') for f in existing}
    return [*existing, *(f for f in new if f.get('id') not in seen and not seen.add(f.get('id')))]
