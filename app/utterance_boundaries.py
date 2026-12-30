import hashlib
import math
import re

from language_readers import TITLE_ABBREVIATIONS, text_offsets, timed_rows
from speech_intervals import bounds, speaker, speaker_label, subtract, union
from speech_timing import (GRAMMAR, READABLE_CHARACTERS_PER_SECOND, READABLE_MINIMUM_SECONDS, base_language, target_text,
                           visible_text)
from subtitle_layout import _CLAUSE_MARKS, ends_sentence, has_content, is_wide

VERSION = 'utterance-boundaries-0.8.590.1'
SAMPLE_RATE = 16000
MINIMUM_GAP_SAMPLES = 8000
PAUSE_RULE_SAMPLES = 19200
MINIMUM_CUE_GAP = .08             # the ordinary 80 ms between two cues
DECISION_LIMIT = 200              # bounded diagnosis; the counters always cover every decision
# Cased alphabets whose sentence end and following capital the readers write in the ordinary way. Every other language (Hindi, Tamil,
# Japanese, Chinese, an unknown or generalist language) abstains with 'unknown_language'.
SUPPORTED_LANGUAGES = frozenset({'en', 'sv', 'no', 'nn', 'da', 'de', 'fr', 'it', 'es', 'ru'})
# Evidence that names positions in the whole row text or its display; a row that carries one is not split (it is reported).
BOUND_KEYS = ('confirmed_prefix', 'confirmed_source_words', 'completion_span', 'alternatives', '_spanish_candidate', 'source_judge',
              'consensus_prefixes', 'reading_time_limit', 'reading_time_source_end', 'display_end', 'display_words')
# An unresolved source is protected against any voluntary re-split (part 3).
UNRESOLVED_KEYS = ('pause_word_uncertain', 'timing_disputed', 'source_unclear', 'source_uncertain', 'source_doubtful',
                   'boundary_uncertain', '_require_witness_times', 'language_specialist_missing', 'language_pack_missing')
GENERALIST_READER = 'whisper-large-v3-generalist'
_CHANNEL_KEYS = ('track', 'track_id', 'audio_track', 'channel')
_PASS_KEYS = ('segmentation', 'speaker_pass')
_CLOSERS = '"\'”’»)]」』）'

_SHORT_FORMS = frozenset('st vs nr kl ca hr mr mrs ms dr'.split())
_OPENERS = '"“„«‘\''
_TOKENS = re.compile(r'[^\W_]+')
COUNTERS = ('rows', 'candidates', 'split', 'forced', 'uncertain', 'protected', 'no_room', 'pause_rule', 'rows_split',
            'rows_added', 'shortfall_ms', 'second_readings', 'unusable_readings')


def _samples(value):
    return int(round(float(value) * SAMPLE_RATE))


def _finite(*values):
    return all(type(v) in (int, float) and math.isfinite(v) for v in values)


def _tokens(text):
    return _TOKENS.findall(str(text).casefold())


def _bare(word):
    return str(word).rstrip(_CLOSERS)


def _need_ms(text):
    return max(int(round(READABLE_MINIMUM_SECONDS * 1000)), -(-len(visible_text(text)) * 1000 // READABLE_CHARACTERS_PER_SECOND))


def _ms(seconds):
    return int(round(seconds * 1000))


def parent_key(row):
    existing = row.get('utterance_parent_578')
    if isinstance(existing, dict) and existing.get('key'):
        return existing['key']
    text = str(row.get('source') or '')
    basis = '|'.join(str(v) for v in (row.get('source_reader'), row.get('source_language'), row.get('start'), row.get('end'),
                                      hashlib.sha256(text.encode()).hexdigest()))
    return 'u578-' + hashlib.sha256(basis.encode()).hexdigest()[:16]


def _maps(routing):
    result = []
    for key in ('speech', 'strict_speech'):
        spans = (routing or {}).get(key)
        spans = union(b for s in spans or () if isinstance(s, dict) and (b := bounds(s))) if spans else []
        result.append(spans or None)
    return result


def _overlaps(spans, a, b):
    return any(x < b and a < y for x, y in spans)


def _pause_state(spans, left, right):
    a, b = bounds({'start': left['end'], 'end': right['start']}) or (left['end'], right['start'])
    if any(a < x and y < b for x, y in spans):
        return 'speech_in_pause'
    return 'free' if any(True for _ in subtract([(a, b)], spans)) else 'bridged'


def _word_spans(words):
    return [(w['start'], w['end']) for w in words]


def _row_words(row):
    words = row.get('asr_words')
    if not isinstance(words, list) or len(words) < 2 or not all(isinstance(w, dict) for w in words):
        return None
    return words


def _offsets(row, words):
    bare = [{k: v for k, v in w.items() if k not in ('source_start', 'source_end')} for w in words]
    return text_offsets(row.get('source'), bare)


def _speaker_changes(row, words):
    labels = [speaker(w) for w in words]
    if all(label is None for label in labels):
        return [], []
    differ = [i for i in range(len(words) - 1)
              if labels[i] is not None and labels[i + 1] is not None and labels[i] != labels[i + 1]]
    marked = [speaker_label(label) for label in labels]
    verified = (all(label is not None for label in marked) and len({type(label) for label in marked}) == 1
                and not row.get('speaker_conflict') and row.get('speaker_verified') is not False
                and all(len({w.get(k, row.get(k)) for w in words}) == 1 for k in _CHANNEL_KEYS + _PASS_KEYS)
                and all(w.get('speaker_verified') is not False for w in words))
    if verified:
        return [i for i in range(len(words) - 1) if marked[i] != marked[i + 1]], []
    return [], differ


def _closes(word, language):
    if ends_sentence(word):
        return True
    bare = _bare(word)
    letters = re.sub(r'[^\w]', '', bare.casefold())
    return (bare.endswith('.') and not bare.endswith('..') and len(letters) > 1 and not letters.isdigit()
            and letters not in _SHORT_FORMS and language in SUPPORTED_LANGUAGES
            and letters not in GRAMMAR[base_language(language)][0])


def _grammar(left, right, language, pending):
    word = left.rstrip('.,;:!?…–—').casefold()
    binding, open_words = GRAMMAR[base_language(language)]
    if word in binding:
        return 'grammar'
    if word not in open_words:
        return None
    if left.endswith(('…', '..')):
        return 'grammar'
    if _closes(left, language):
        return None
    if pending and left[-1:].isalnum():
        first = next((c for c in right if c.isalpha()), '')
        pronoun = base_language(language) == 'en' and re.match(r"i(?:\b|['’])", right, re.I)
        return 'name' if first.isupper() and not pronoun else None
    return 'grammar'


def _protected(left_text, right_text, before_text, language, pending=False):
    left, right = _bare(left_text), str(right_text)
    if language not in SUPPORTED_LANGUAGES:
        return 'unknown_language'
    if is_wide(left_text) or is_wide(right_text):
        return 'no_spaces_script'
    word = left.rstrip('.,;:!?…–—')
    folded = left.casefold()
    if folded in TITLE_ABBREVIATIONS or word.casefold() in {t.rstrip('.') for t in TITLE_ABBREVIATIONS}:
        return 'title'
    if (left.endswith('.') and word.casefold() in _SHORT_FORMS) or '.' in word or (left.endswith('.') and len(_tokens(word)) == 1 and len(word) == 1 and word.isalpha()):
        return 'abbreviation'
    if (any(c.isdigit() for c in word) and right[:1].isdigit()) or (word.isdigit() and left.endswith('.')):
        return 'number'
    code = _grammar(left, right, language, pending)
    if code:
        return code
    # Inside an open quotation: an odd number of straight or curly double quotes („…“ and “…” both close with the second mark), or
    # more « than ». Apostrophes are never counted (don’t, l’homme).
    curly = sum(before_text.count(q) for q in '"“”„')
    if curly % 2 or before_text.count('«') > before_text.count('»'):
        return 'quotation'
    return None


def _name(left_text, right_text):
    first = next((c for c in str(left_text) if c.isalpha()), '')
    second = next((c for c in str(right_text) if c.isalpha()), '')
    return bool(first and second and first.isupper() and second.isupper())


def _readings(plan, cache):
    if 'readings' in cache:
        return cache['readings']
    result, unusable = [], 0
    for record in (plan or {}).get('readings') or ():
        if not isinstance(record, dict) or record.get('generalist') or record.get('timing_error'):
            continue
        reading = record.get('timed_reading')
        if record.get('status') != 'timed' or not isinstance(reading, dict) or not isinstance(record.get('reader'), dict):
            continue
        if not _finite(record.get('start'), record.get('end')):
            unusable += 1
            continue
        context = {k: v for k, v in record.items() if k not in ('owner_start', 'owner_end')}
        try:
            decoded = timed_rows(reading, context)
        except (ValueError, KeyError, TypeError):
            unusable += 1
            continue
        words = [{**w, 'language': w.get('language', r.get('source_language'))} for r in decoded for w in r['asr_words']]
        if words:
            result.append((record, words))
    cache['readings'], cache['unusable'] = result, unusable
    return result


def _same_reading(row, record, words):
    if any(r is row for r in record.get('rows') or ()):
        return True
    own = [(w['text'], w['start'], w['end']) for w in row['asr_words']]
    triples = [(w['text'], w['start'], w['end']) for w in words]
    return any(triples[i:i + len(own)] == own for i in range(len(triples) - len(own) + 1))


def _second_reading_end(row, words, index, plan, cache):
    covering, outcomes = 0, []
    for record, heard in _readings(plan, cache):
        if record['start'] > row['start'] or record['end'] < row['end'] or _same_reading(row, record, heard):
            continue
        inside = [w for w in heard if w['start'] < row['end'] and row['start'] < w['end']
                  or (w['start'] == w['end'] and row['start'] <= w['start'] <= row['end'])]
        if not inside or any(w['language'] != row.get('source_language') for w in inside):
            continue
        covering += 1
        if (len(inside) != len(words) or any(_tokens(a['text']) != _tokens(b['text']) for a, b in zip(inside, words))
                or any(not (max(a['start'], b['start']) < min(a['end'], b['end'])) for a, b in zip(inside, words))):
            outcomes.append('changed_words')
            continue
        left, right = inside[index]['text'], inside[index + 1]['text']
        before = ' '.join(w['text'] for w in inside[:index + 1])
        marked = _bare(left).endswith(('.', '!', '?', '…'))
        code = _protected(left, right, before, row.get('source_language')) if marked else None
        if not code and not (_closes(left, row.get('source_language')) and _bare(left).casefold() not in TITLE_ABBREVIATIONS):
            outcomes.append('no_sentence_end')
            continue
        first = next((c for c in right if c.isalpha() or c.isdigit()), '')
        if code is None and not (first.isalpha() and first.isupper()):
            code = 'grammar'               # a full stop before a lower-case continuation is not two utterances
        outcomes.append(('protected', code) if code else 'sentence_end')
    if not covering:
        left, right = words[index]['text'], words[index + 1]['text']
        first = next((c for c in right if c.isalpha() or c.isdigit()), '')
        if not ends_sentence(left) and _closes(left, row.get('source_language')) and first.isupper():
            return 'split', 'own_sentence_end'
        return 'observation', 'no_second_reading'
    ends = [o for o in outcomes if o == 'sentence_end']
    if ends and len(ends) != len(outcomes):
        return 'observation', 'conflict'
    if ends:
        return 'split', 'sentence_end'
    protected = [o for o in outcomes if isinstance(o, tuple)]
    if protected:
        return 'protected', protected[0][1]
    return 'observation', 'changed_words' if 'changed_words' in outcomes else 'no_sentence_end'


def _gap(row, words, index, maps, plan):
    left, right = words[index], words[index + 1]
    if left.get('language', row.get('source_language')) != right.get('language', row.get('source_language')):
        return 'existing', 'language_boundary'
    speech, strict = maps
    if speech is None or strict is None:
        return 'observation', 'missing_speech_map'
    part_one, part_two = _word_spans(words[:index + 1]), _word_spans(words[index + 1:])
    for spans in (speech, strict):
        if not any(_overlaps(spans, a, b) for a, b in part_one) or not any(_overlaps(spans, a, b) for a, b in part_two):
            return 'observation', 'no_speech_support'
    states = {_pause_state(spans, left, right) for spans in (speech, strict)}
    if states != {'free'}:
        if len(states) > 1 and 'free' in states:
            return 'observation', 'conflicting_speech_maps'
        return 'observation', 'speech_in_pause' if 'speech_in_pause' in states else 'pause_not_free'
    for a, b in (plan or {}).get('boundary_forbidden') or ():
        if _finite(a, b) and a < right['end'] and left['start'] < b:
            return 'protected', 'seam'
    return None


def _segments(cuts, count):
    edges = [0, *[c + 1 for c in sorted(cuts)], count]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def _room(words, segments, position, row_end_bound):
    a, b = segments[position]
    start = words[a]['start']
    end = words[segments[position + 1][0]]['start'] - MINIMUM_CUE_GAP if position + 1 < len(segments) else row_end_bound
    return _ms(end - start)


def _end_bound(row, rows):
    later = [r['start'] for r in rows if r is not row and _finite(r.get('start')) and r['start'] >= row['end']]
    return max(row['end'], min(later) - MINIMUM_CUE_GAP) if later else row['end']


def _shortfall(words, segments, texts, bound):
    return [max(0, _need_ms(texts[i]) - _room(words, segments, i, bound)) for i in range(len(segments))]


def _parts(row, words, spans, cuts, kind, reasons, gaps, text_key=None, target_cuts=None):
    source = row['source']
    bare = [{k: v for k, v in w.items() if k not in ('source_start', 'source_end')} for w in words]
    segments = _segments(cuts, len(words))
    origin = row.get('utterance_parent_578') if isinstance(row.get('utterance_parent_578'), dict) else {}
    base = origin.get('words', [0, len(words)])[0]
    key = parent_key(row)
    parent = {'key': key, 'version': VERSION,
              'start': origin.get('start', row['start']), 'end': origin.get('end', row['end']),
              'source_sha256': origin.get('source_sha256', hashlib.sha256(source.encode()).hexdigest()),
              **({'id': origin.get('id', row.get('id'))} if origin.get('id', row.get('id')) is not None else {})}
    target = target_text(row, text_key) if text_key else None
    t_edges = [0, *(target_cuts or ()), len(target)] if text_key else None
    result = []
    for position, (a, b) in enumerate(segments):
        text = source[spans[a][0]:spans[b - 1][1]]
        part_words = [{**w, 'source_start': s - spans[a][0], 'source_end': e - spans[a][0]}
                      for w, (s, e) in zip(bare[a:b], spans[a:b])]
        part = {k: v for k, v in row.items() if k not in ('asr_words', 'source', 'asr_source_sha256', 'start', 'end', 'id',
                                                         'break_before_578', 'utterance_boundary_578', 'utterance_parent_578')}
        part.update(start=row['start'] if position == 0 else round(words[a]['start'], 3),
                    end=row['end'] if position == len(segments) - 1 else round(words[b - 1]['end'], 3),
                    source=text, asr_source_sha256=hashlib.sha256(text.encode()).hexdigest(), asr_words=part_words)
        if kind == 'source':
            part['utterance_parent_578'] = {**parent, 'words': [base + a, base + b], 'part': position, 'parts': len(segments)}
        else:
            part['id'] = row.get('id')
            if isinstance(row.get('utterance_parent_578'), dict):
                part['utterance_parent_578'] = row['utterance_parent_578']
            piece = target[t_edges[position]:t_edges[position + 1]].strip()
            part[text_key] = piece
            part['display_part_578'] = {'id': row.get('id'), 'key': key, 'part': position, 'parts': len(segments),
                                        'target_key': text_key, 'words': [a, b],
                                        'target_sha256': hashlib.sha256(target.encode()).hexdigest()}
        if position:
            part['break_before_578'] = True
            part['utterance_boundary_578'] = {'reason': reasons[position - 1], 'gap_ms': gaps[position - 1], 'kind': kind}
        result.append(part)
    return result


def _decide(row, rows, maps, plan, cache, counts, decisions, kind, evidence):
    words = _row_words(row)
    if words is None:
        return None
    counts['rows'] += 1
    language = None if row.get('source_reader') == GENERALIST_READER else row.get('source_language')
    forced, unverified = _speaker_changes(row, words)
    display_forced = set()
    if kind != 'source':
        # A target text is divided only at a corresponding target boundary: a speaker change there needs the same evidence.
        display_forced, forced = set(forced), []
    valid_times = all(_finite(w.get('start'), w.get('end')) and w['end'] > w['start'] for w in words)
    spans = _offsets(row, words)
    blocked = next((k for k in BOUND_KEYS if row.get(k) is not None), None) if kind == 'source' else None
    unresolved = next((k for k in UNRESOLVED_KEYS if row.get(k)), None)
    key = parent_key(row)

    def note(index, status, reason, gap, **extra):
        counts['candidates'] += status != 'existing'
        if status in ('observation', 'protected'):
            counts['uncertain'] += 1
            counts['protected'] += status == 'protected'
            counts['no_room'] += reason == 'no_room'
        decisions.append({'kind': kind, 'parent': key, **({'id': row['id']} if row.get('id') is not None else {}),
                          'after_word': index, 'start': words[index]['end'], 'end': words[index + 1]['start'],
                          'gap_ms': gap, 'status': status, 'reason': reason, **extra})

    candidates = []
    for index in range(len(words) - 1):
        if not valid_times and not _finite(words[index].get('end'), words[index + 1].get('start')):
            continue
        gap_samples = (_samples(words[index + 1]['start']) - _samples(words[index]['end'])
                       if _finite(words[index]['end'], words[index + 1]['start']) else None)
        gap = None if gap_samples is None else gap_samples * 1000 // SAMPLE_RATE
        if index in forced:
            candidates.append((index, 'forced', gap))
        elif gap_samples is not None and gap_samples >= PAUSE_RULE_SAMPLES:
            counts['pause_rule'] += 1
        elif gap_samples is not None and gap_samples > MINIMUM_GAP_SAMPLES:
            candidates.append((index, 'voluntary', gap))
        elif index in unverified:
            note(index, 'observation', 'unverified_speaker_change', gap)
        elif index in display_forced:
            note(index, 'observation', 'speaker_change_unsplit', gap, detail='display_target')
    if not candidates:
        return None
    accepted, reasons = [], {}
    for index, mode, gap in candidates:
        if mode != 'forced':
            continue
        trial = sorted([*accepted, index])
        texts = cache['texts'](row, words, spans, trial) if valid_times and spans is not None else ()
        position = trial.index(index)
        if not valid_times or spans is None or blocked or not all(has_content(texts[p]) for p in (position, position + 1)):
            note(index, 'observation', 'speaker_change_unsplit', gap,
                 detail='non_positive_times' if not valid_times else 'no_offsets' if spans is None
                 else 'bound_evidence' if blocked else 'empty_part')
            continue
        accepted = trial
        reasons[index] = 'speaker_change'
    for index, mode, gap in candidates:
        if mode != 'voluntary':
            continue
        if index in unverified:
            note(index, 'observation', 'unverified_speaker_change', gap)
            continue
        status = (('observation', 'bound_evidence') if blocked else ('observation', 'unresolved_source') if unresolved
                  else ('observation', 'non_positive_times') if not valid_times else ('observation', 'no_offsets') if spans is None
                  else None)
        if status is None:
            code = _protected(words[index]['text'], words[index + 1]['text'], row['source'][:spans[index][1]], language,
                              pending=kind == 'source')
            if code is None and _name(words[index]['text'], words[index + 1]['text']):
                code = 'name'
            status = ('protected', code) if code else _gap(row, words, index, maps, plan)
        if status is None:
            status = evidence(words, spans, index)
        if status is not None and status[0] != 'split':
            note(index, status[0], status[1], gap)
            continue
        trial = sorted([*accepted, index])
        segments = _segments(trial, len(words))
        texts = cache['texts'](row, words, spans, trial)
        bound = _end_bound(row, rows)
        position = trial.index(index)
        if not all(has_content(texts[p]) for p in (position, position + 1)):
            note(index, 'observation', 'empty_part', gap)
            continue
        if any(_shortfall(words, segments, texts, bound)[p] for p in (position, position + 1)):
            note(index, 'observation', 'no_room', gap)
            continue
        accepted = trial
        reasons[index] = status[1]
    if not accepted:
        return None
    accepted.sort()
    segments = _segments(accepted, len(words))
    texts = cache['texts'](row, words, spans, accepted)
    shortfall = _shortfall(words, segments, texts, _end_bound(row, rows))
    gaps = {i: g for i, _, g in candidates}
    for position, index in enumerate(accepted):
        forced_here = reasons[index] == 'speaker_change'
        counts['split'] += 1
        counts['candidates'] += 1
        counts['forced'] += forced_here
        lack = shortfall[position] + shortfall[position + 1] if forced_here else 0
        counts['shortfall_ms'] += lack
        decisions.append({'kind': kind, 'parent': key, **({'id': row['id']} if row.get('id') is not None else {}),
                          'after_word': index, 'start': words[index]['end'], 'end': words[index + 1]['start'],
                          'gap_ms': gaps[index], 'status': 'split', 'reason': reasons[index],
                          **({'shortfall_ms': lack} if forced_here else {})})
    return words, spans, accepted, [reasons[i] for i in accepted], [gaps[i] for i in accepted]


def _store(plan, kind, counts, decisions, target_language=None):
    record = {'version': VERSION, 'counts': dict(counts), 'decisions': decisions[:DECISION_LIMIT],
              'omitted': max(0, len(decisions) - DECISION_LIMIT),
              'reasons': {}}
    for item in decisions:
        record['reasons'][item['reason']] = record['reasons'].get(item['reason'], 0) + 1
    if plan is None:
        return
    previous = plan.get('utterance_boundaries') if isinstance(plan.get('utterance_boundaries'), dict) else {}
    if kind == 'source':
        plan['utterance_boundaries'] = {**record, **({'display': previous['display']} if 'display' in previous else {})}
    else:
        previous = plan.setdefault('utterance_boundaries', {'version': VERSION})
        previous.setdefault('display', {})[target_language] = record


def split_rows(rows, routing, plan):
    counts = dict.fromkeys(COUNTERS, 0)
    decisions, cache = [], {}
    maps = _maps(routing)
    cache['texts'] = lambda row, words, spans, cuts: [row['source'][spans[a][0]:spans[b - 1][1]]
                                                      for a, b in _segments(cuts, len(words))]
    snapshot = list(rows)
    result = []
    for row in snapshot:
        decided = _decide(row, snapshot, maps, plan, cache, counts, decisions, 'source',
                          lambda words, spans, index, row=row: _second_reading_end(row, words, index, plan, cache))
        if decided is None:
            result.append(row)
            continue
        words, spans, cuts, reasons, gaps = decided
        parts = _parts(row, words, spans, cuts, 'source', reasons, gaps)
        counts['rows_split'] += 1
        counts['rows_added'] += len(parts) - 1
        result.extend(parts)
    counts['second_readings'] = len(cache.get('readings') or ())
    counts['unusable_readings'] = cache.get('unusable', 0)
    rows[:] = result
    _store(plan, 'source', counts, decisions)
    return counts


def _target_marks(target, language):
    tokens = [(m.start(), m.end()) for m in re.finditer(r'\S+', target)]
    marks = [(i, e) for i, (s, e) in enumerate(tokens[:-1])
             if _bare(target[s:e]).endswith(tuple(_CLAUSE_MARKS)) or _closes(target[s:e], language)]
    return tokens, marks


def _source_marks(row, words):
    return [i for i, w in enumerate(words[:-1])
            if _bare(w['text']).endswith(tuple(_CLAUSE_MARKS)) or _closes(w['text'], row.get('source_language'))]


def split_display(rows, routing, plan, *, target_key, target_language, reviewed_ids):
    counts = dict.fromkeys(COUNTERS, 0)
    decisions, cache = [], {}
    maps = _maps(routing)
    reviewed = set(reviewed_ids or ())
    cuts_by_row = {}

    def target_slices(row, words, spans, cuts):
        target = target_text(row, target_key)
        tokens, marks = _target_marks(target, target_language)
        sources = _source_marks(row, words)
        edges = [0, *[tokens[marks[sources.index(c)][0] + 1][0] for c in cuts], len(target)]
        cuts_by_row[id(row)] = edges[1:-1]
        return [target[edges[i]:edges[i + 1]].strip() for i in range(len(edges) - 1)]
    cache['texts'] = target_slices

    def evidence(row, words, spans, index):
        target = target_text(row, target_key)
        if not isinstance(target, str) or not has_content(target):
            return 'observation', 'no_target'
        if target_language not in SUPPORTED_LANGUAGES:
            return 'protected', 'unknown_language'
        if is_wide(target):
            return 'protected', 'no_spaces_script'
        sources = _source_marks(row, words)
        tokens, marks = _target_marks(target, target_language)
        if index not in sources:
            return 'observation', 'no_source_clause'
        if len(sources) != len(marks):
            return 'observation', 'ambiguous_target'
        position = sources.index(index)
        at, _ = marks[position]
        left, right = target[tokens[at][0]:tokens[at][1]], target[tokens[at + 1][0]:tokens[at + 1][1]]
        code = _protected(left, right, target[:tokens[at][1]], target_language)
        if code:
            return 'protected', code
        if not has_content(target[:tokens[at][1]]) or not has_content(target[tokens[at + 1][0]:]):
            return 'observation', 'empty_part'
        return 'split', 'reviewed_target_clause'

    snapshot = list(rows)
    result = []
    for row in snapshot:
        if row.get('display_part_578') or row.get('id') not in reviewed or row.get('id') is None:
            result.append(row)
            continue
        decided = _decide(row, snapshot, maps, plan, cache, counts, decisions, 'display',
                          lambda words, spans, index, row=row: evidence(row, words, spans, index))
        if decided is None:
            result.append(row)
            continue
        words, spans, cuts, reasons, gaps = decided
        target_slices(row, words, spans, cuts)
        parts = _parts(row, words, spans, cuts, 'display', reasons, gaps, text_key=target_key,
                       target_cuts=cuts_by_row[id(row)])
        target = target_text(row, target_key)
        if (' '.join(p[target_key] for p in parts).split() != target.split()
                or ' '.join(p['source'] for p in parts).split() != row['source'].split()):
            raise ValueError('Visningsdelningen ändrade texten.')       # never reached by construction; never publish a changed text
        counts['rows_split'] += 1
        counts['rows_added'] += len(parts) - 1
        result.extend(parts)
    rows[:] = result
    _store(plan, 'display', counts, decisions, target_language)
    return counts
