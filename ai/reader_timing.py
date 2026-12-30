import math
import re
import wave
from forced_alignment import LANGUAGES
from aligned_source import source_items
from language_readers import text_offsets, timed_rows, unit_issue, TimingUnitError, UTTERANCE_PAUSE_SECONDS
from asr_windows import validate_episode_segments
import cpu_performance as performance

QWEN_ALIGNER = 'Qwen/Qwen3-ForcedAligner-0.6B'
TAMIL_ALIGNER = 'ctc-tamil-aligner'


MAX_UNTIMED_WINDOWS = 4
UNTIMED_PER_READING = 2


def _valid(reading, region):
    try:
        validate_episode_segments(timed_rows(reading, region))
    except ValueError:
        return False
    return True


def align_result(worker, job, models, device, region, clip, reading):
    try:
        return _align_result(worker, job, models, device, region, clip, reading)
    except ValueError as error:
        partial = getattr(error, 'partial', None)
        for base in (reading, partial):
            tried = job.get('_untimed_windows', 0)
            measured = base and _measure_untimed(worker, job, models, device, region, clip, base)
            if measured and _valid(measured, region):
                return measured
            if job.get('_untimed_windows', 0) != tried:
                break
        raise


def isolate_untimed(job, region, *readings):
    for reading in readings:
        if not reading:
            continue
        candidate, lost = {**reading, 'isolate_untimed': True}, []
        try:
            validate_episode_segments(timed_rows(candidate, region, lost=lost))
        except ValueError:
            continue
        if lost:
            job.setdefault('language_reader_plan', {}).setdefault('untimed_words', []).extend(
                dict(word, language=region['language'], reader=region['reader']['id'], reason='no_measured_length') for word in lost)
            return candidate
    return None


def _written_words(text, items):
    from subtitle_layout import is_wide
    spans = text_offsets(text, items)
    if spans is None or is_wide(text):
        return None
    words = []
    for i, (item, (a, b)) in enumerate(zip(items, spans)):
        if words and words[-1][5] == a:
            words[-1] = (words[-1][0], i, words[-1][2], item['end'], words[-1][4], b)
        else:
            words.append((i, i, item['start'], item['end'], a, b))
    return words


def _measure_untimed(worker, job, models, device, region, clip, reading):
    import tempfile
    from pathlib import Path
    from optional_steps import FAILURES, failure_code
    language, items = region['language'], reading.get('items') or []
    if region.get('generalist') or reading.get('time_source') == _measurer(language):
        return None
    text = str(reading.get('text') or '')
    if unit_issue(items, region['end'] - region['start'], time_unit=reading.get('time_unit') or 's'):
        return None
    words = _written_words(text, items)
    if not words:
        return None
    routing = job.get('language_routing') or {}
    speech = [(s['start'] - region['start'], s['end'] - region['start']) for key in ('strict_speech', 'speech') for s in routing.get(key) or ()]
    heard = lambda a, b: any(max(a, x) < min(b, y) for x, y in speech)
    runs, i = [], 0
    while i < len(words):
        j = i
        while j < len(words) and words[j][3] <= words[j][2]:
            j += 1
        if j > i:
            runs.append((i, j-1))
        i = max(j, i+1)
    plan, changed, done = job.setdefault('language_reader_plan', {}), {}, 0
    for first, last in sorted(runs, key=lambda run: (run[0]-run[1], run[0])):
        instant, stop = words[first][2], words[last][3]
        before = words[first-1] if first else None
        after = words[last+1] if last+1 < len(words) else None
        low = max(before[3] if before else 0., instant - UTTERANCE_PAUSE_SECONDS)
        high = min(after[2] if after else region['end'] - region['start'], stop + UTTERANCE_PAUSE_SECONDS)
        left = before if before and before[3] > instant - UTTERANCE_PAUSE_SECONDS else None
        right = after if after and after[2] < stop + UTTERANCE_PAUSE_SECONDS else None
        if not left and not right or not high > low or not heard(low, high):
            continue
        if done >= UNTIMED_PER_READING or job.get('_untimed_windows', 0) >= MAX_UNTIMED_WINDOWS:
            plan['untimed_budget_skips'] = plan.get('untimed_budget_skips', 0) + 1
            continue
        a, b = left[2] if left else low, right[3] if right else high
        sought = words[first-bool(left):last+1+bool(right)]
        part_text = text[sought[0][4]:sought[-1][5]]
        record = dict(reader=region['reader']['id'], language=language, start=region['start']+a, end=region['start']+b, text=part_text,
                      reason='untimed_words', measurer=_measurer(language), status='pending')
        with tempfile.TemporaryDirectory(prefix='subsynq-untimed-') as folder:
            part = Path(folder) / 'untimed.wav'
            try:
                offset, duration = cut_pcm(clip, a, b, part)
            except (ValueError, OSError, EOFError, wave.Error):
                return None
            plan.setdefault('alignments', []).append(record)
            job['_untimed_windows'] = job.get('_untimed_windows', 0) + 1
            done += 1
            _prepare(worker, job, models, region)
            try:
                raw = (models.qwen(worker.ctc_align_tamil, part, part_text, device) if language == 'ta'
                       else models.qwen(worker.qwen_forced_align, part, part_text, device, language))
                worker.check_cancelled(job['id'])
                units = source_items(part_text, raw['items'], include_marks=language == 'ta')
                measured = None if unit_issue(units, duration) else _written_words(part_text, units)
            except (ValueError, KeyError, TypeError) as error:
                record.update(status='invalid_measurement', error_type=type(error).__name__)
                continue
            except FAILURES as error:
                record.update(status=failure_code(worker, error))
                break
        if not measured or len(measured) != len(sought):
            record['status'] = 'different_words'
            continue
        times = [(offset+m[2], offset+m[3]) for m in measured[bool(left):len(measured)-bool(right)]]
        edge, good = low, True
        for x, y in times:
            good = good and edge <= x < y <= high and heard(x, y)
            edge = y
        record['status'] = 'measured' if good else 'unsupported_time'
        if good:
            changed.update(zip(range(first, last+1), times))
    if not changed:
        return None
    result = []
    for index, word in enumerate(words):
        if index in changed:
            x, y = changed[index]
            result.append({**items[word[0]], 'text': text[word[4]:word[5]], 'start': x, 'end': y, 'measured_by': _measurer(language)})
        else:
            result.extend(items[word[0]:word[1]+1])
    return {**reading, 'items': result, 'untimed_measured': len(changed)}


def _align_result(worker, job, models, device, region, clip, reading):
    if region.get('generalist'):
        return reading          # the generalist's own native word times; never forced-aligned under a guessed language
    language = region['language']
    text = reading.get('text', '')
    if (language not in LANGUAGES and language!='ta') or not str(text).strip():
        return reading
    # Native times are primary when the unchanged reading validates for the words this region owns.
    full_region=region
    try:
        native_rows=timed_rows(reading,full_region)
        validate_episode_segments(native_rows)
    except ValueError:
        pass
    else:
        return reading
    if reading.get('alignment') in ('qwen3-forced-aligner','vakyansh-ctc'):
        return reading  # Japanese already uses this checked endpoint in its reader.
    record = {'reader':region['reader']['id'], 'language':language,
              'start':region['start'], 'end':region['end'], 'text':text,
              'native_items':reading.get('items', []), 'status':'pending'}
    job.setdefault('language_reader_plan', {}).setdefault('alignments', []).append(record)
    aligned = None
    try:
        _prepare(worker, job, models, region)
        aligned = _measure(worker, models, device, region, clip, reading, record)
        # Validate every word this region owns before translation (lead-in words of a neighbour are discarded).
        try:
            validate_episode_segments(timed_rows(aligned, full_region))
        except ValueError:
            # At a collapsed aligned word, try the specialist's measured prefix
            # and the aligner's measured suffix from the very same clip.
            items = aligned['items']
            collapsed = next((i for i, word in enumerate(items) if word['end'] == word['start']), None)
            if collapsed is None or collapsed + 1 >= len(items):
                raise
            suffix = items[collapsed + 1:]
            prefix_text = ' '.join(word['text'] for word in items[:collapsed + 1])
            native = reading.get('items', [])
            for cut in range(1, len(native) + 1):
                prefix = native[:cut]
                if prefix[-1]['end'] > suffix[0]['start']:
                    break
                if ''.join(w['text'].strip() for w in prefix) != prefix_text.replace(' ', ''):
                    continue
                candidate = {**aligned, 'items': prefix + suffix, 'alignment': 'native-prefix-aligned-suffix'}
                try:
                    validate_episode_segments(timed_rows(candidate, full_region))
                except ValueError:
                    continue
                aligned = candidate
                record['timing_source'] = candidate['alignment']
                break
            else:
                raise
            if aligned.get('alignment') != 'native-prefix-aligned-suffix':
                raise
        record['status'] = 'aligned'
        return aligned
    except Exception as error:
        record.update(status='failed', error=str(error))
        if aligned is not None:
            error.partial = aligned
        raise


def _prepare(worker, job, models, region, *, short=False):
    language = region['language']
    worker.check_cancelled(job['id'])
    worker.update_job(job['id'], 'transcribing', region.get('timing_progress', 58),
                      ('Mäter om korta repliker · ' if short else 'Tidsätter specialistens oförändrade avskrift · ')+language,
                      model='Vakyansh CTC (tamil)' if language=='ta' else 'Qwen3-ForcedAligner 0.6B')
    # ASR and aligner must never occupy the same memory budget together.
    models.release_whisper()
    models.release_qwen()
    worker.release_cloud_gpu_memory()


def _measure(worker, models, device, region, clip, reading, record):
    language, text = region['language'], reading['text']
    # One word-timing run over the whole region clip. A later remeasurement of
    # the same clip is reported as repeated audio, not as new audio.
    with performance.operation('align', model=TAMIL_ALIGNER if language == 'ta' else QWEN_ALIGNER,
                               audio={'start': region['start'], 'end': region['end']}):
        result = (models.qwen(worker.ctc_align_tamil,clip,text,device) if language=='ta'
                  else models.qwen(worker.qwen_forced_align, clip, text, device, language))
    record['raw_alignment'] = result
    aligned = {**reading, 'items':source_items(text, result['items'],include_marks=language=='ta'),
               'alignment':'vakyansh-ctc' if language=='ta' else 'qwen3-forced-aligner', 'raw_alignment':result}
    return aligned


# Bound optional inference independently of the required recovery for invalid times.
MAX_SHORT_WINDOWS = 2


def _ms(value):
    return round(value * 1000)


def _length(row):
    return _ms(row['end']) - _ms(row['start'])


def _short_groups(rows):
    first = None
    for i, row in enumerate(rows):
        if (i + 1 < len(rows) and 0 < _length(row) <= 200
                and 0 <= _ms(rows[i+1]['start']) - _ms(row['end']) <= 80):
            if first is None:
                first = i
        elif first is not None:
            yield first, i
            first = None


def _inside(region, spans, start, end):
    return (region.get('owner_start', region['start']) <= start < end <= region.get('owner_end', region['end'])
            and any(span['start'] <= start and end <= span['end'] for span in spans))


def _improves(old, new):
    # Compare measured times only. The last row may gain time but must
    # never pay for the preceding rows with a shorter reading interval.
    if new[0]['start'] > old[0]['start'] or new[-1]['end'] < old[-1]['end']:
        return False
    for before, after in zip(old, new):
        if _length(after) < max(250, _length(before)):
            return False
        for a,b in zip(before['asr_words'], after['asr_words']):
            if (_ms(b['start']) >= _ms(b['end'])
                    or any(abs(_ms(a[key]) - _ms(b[key])) > 500 for key in ('start','end'))):
                return False
    return True


def _not_measurable(region, reading, language):
    if region.get('generalist'):
        return 'generalist_native', None            # the generalist's own times; remeasured only via its own path
    if region.get('alternative_only'):
        return 'alternative_reading', None
    if region.get('missing_pack') or region.get('missing_specialist'):
        return 'no_independent_timer', 'missing_reader'
    if language not in LANGUAGES and language != 'ta':
        return 'no_independent_timer', 'unsupported_language'
    if (reading or {}).get('alignment') or not independent(_measurer(language), reading):
        return 'no_independent_timer', 'self_timer'
    return None


def _measurer(language):
    return TAMIL_ALIGNER if language == 'ta' else QWEN_ALIGNER


def check_short_times(worker, job, models, device, region, clip, reading, rows, *, pending=None, note=True):
    language = region['language']
    plan = job.setdefault('language_reader_plan', {})
    spans = (job.get('language_routing') or {}).get('strict_speech') or []
    kind = granularity(reading)
    findings = local_groups(rows, kind)
    if note:
        _report(plan)['findings'] += len(findings)
    blocked = _not_measurable(region, reading, language)
    if blocked:
        if note:
            for g in findings:
                _note(plan, region, g, blocked[0], detail=blocked[1], granularity=kind or 'unknown')
        return rows

    def refusal(g):
        if g['cross_owner']:
            return 'cross_owner'
        if not _inside(region, spans, g['start'], g['end']):
            return 'outside_owner_or_speech'
        if not all(r['source_language'] == language and not r.get('source_unclear')
                   and not r.get('source_cut_off') for r in rows[g['first']:g['last']+1]):
            return 'source_unclear'
        return None

    found = []
    for g in findings:
        why = refusal(g)
        if why is None:
            found.append(g)
            continue
        if note:
            _note(plan, region, g, why, granularity=kind or 'unknown')

        found.extend(b for b in local_groups(rows, None)
                     if g['first'] <= b['first'] and b['last'] <= g['last'] and refusal(b) is None)
    found = _feasible(plan, job, region, rows, found, spans, findings, note=note)
    groups = [(g['first'], g['last']) for g in found]
    if not groups:
        return rows
    base = worker.cloud_base_url()
    if (not worker.QWEN_ASR_URL or bool(base) != device.startswith('cloud-')
            or (base and worker.QWEN_ASR_URL != base + '/qwen')):
        if note:
            for g in found:
                _note(plan, region, g, 'no_independent_timer', detail='service_unavailable')
        return rows
    record = dict(reader=region['reader']['id'], language=language, start=region['start'], end=region['end'],
                  reason='short_blocked', groups=groups, applied=[], status='pending',
                  measurer=_measurer(language), purposes=['short_timing'])
    if _used(plan, job) >= MAX_SHORT_WINDOWS:
        plan['short_timing_budget_skips'] = plan.get('short_timing_budget_skips', 0) + 1
        if note:
            for g in found:
                _note(plan, region, g, 'budget')
        return rows
    from model_pause import require, ModelPaused
    try:
        require('/config', model_id='ctc-tamil-aligner' if language == 'ta' else 'qwen3-aligner')
    except ModelPaused:
        plan['short_timing_paused'] = True
        return rows
    if pending is not None:
        _report(plan)['measurable'] += len(found)
        pending.append(dict(start=rows[groups[0][0]]['start'], end=rows[groups[-1][1]]['end'],
                            language=language, risk=sum(j-i for i,j in groups),
                            priority=min(map(priority, found)), args=(region, clip, reading, rows)))
        return rows
    if note:
        _report(plan)['measurable'] += len(found)
    # Register first so the inventory's finally block also unloads on errors.
    _charge(job, record)
    _prepare(worker, job, models, region, short=True)
    try:
        aligned = _measure(worker, models, device, region, clip, reading, record)
        worker.check_cancelled(job['id'])
        measured = timed_rows(aligned, region)
        validate_episode_segments(measured)
    except (worker.JobCancelled, RuntimeError, OSError) as error:
        record.update(status='interrupted', error_type=type(error).__name__)
        raise
    except (ValueError, KeyError, TypeError) as error:
        worker.check_cancelled(job['id'])
        record.update(status='invalid_measurement', error_type=type(error).__name__)
        if isinstance(error, TimingUnitError):
            record['issue'] = error.code                  # structural, distinct from suspected density
        raw = (record.get('raw_alignment') or {}).get('items') if isinstance(record.get('raw_alignment'), dict) else None
        record['raw_check'] = raw_outside(raw, region['end'] - region['start'])
        _note(plan, region, _span(rows, groups[0][0], groups[-1][1]), 'invalid_response',
              detail=record.get('issue') or type(error).__name__, outside=record['raw_check']['outside'],
              units=record['raw_check']['units'])
        return narrow_remeasure(worker, job, models, device, region, clip, rows, found, spans,
                                findings=findings, reading=reading)

    def identity(row):
        return (row['source'], row['source_language'], row['source_reader'],
                [word['text'] for word in row['asr_words']])

    if list(map(identity, rows)) != list(map(identity, measured)):
        record['status'] = 'different_words'               # an OK response must also pass the content check
        _note(plan, region, _span(rows, groups[0][0], groups[-1][1]), 'invalid_response', detail='different_words')
        return narrow_remeasure(worker, job, models, device, region, clip, rows, found, spans,
                                findings=findings, reading=reading)
    result = list(rows)
    for i,j in groups:
        # Earlier groups may already have moved. The next group is still native.
        # Leave room for the previous cue's 1 s hold plus the 80 ms gap.
        left = result[i-1]['end'] if i else region.get('owner_start', region['start'])
        right = rows[j+1]['start'] if j+1 < len(rows) else region.get('owner_end', region['end'])
        # A new detected voice can block padding even with no following subtitle.
        right = min(right, min((s['start'] for s in spans if s['start'] >= rows[j]['end']), default=right))
        start, end = measured[i]['start'], measured[j]['end']
        if (not _inside(region, spans, start, end)
                or start < left or end > right
                or (start < rows[i]['start'] and _ms(start) - _ms(left) < 1080)
                or (measured[j]['start'] > rows[j]['start'] and _ms(right) - _ms(end) < 1080)
                or not _improves(rows[i:j+1], measured[i:j+1])):
            continue
        result[i:j+1] = measured[i:j+1]
        record['applied'].append((i,j))
        _note(plan, region, _span(rows, i, j), 'applied', detail='region')
    record['status'] = 'applied' if record['applied'] else 'kept_native'
    _report(plan)['applied'] += len(record['applied'])
    rest = [g for g in found if (g['first'], g['last']) not in record['applied']]
    if rest:
        done = set(record['applied'])
        open_findings = [g for g in findings if not any(a <= g['first'] and g['last'] <= b for a, b in done)]
        result = narrow_remeasure(worker, job, models, device, region, clip, result, rest, spans,
                                  findings=open_findings, reading=reading)
    return result


def schedule_after_seams(worker, job, models, device, inputs, rows, total):
    plan = job['language_reader_plan']
    plan['track_duration_seconds'] = total
    present = {id(r) for r in rows}
    forbidden = _forbidden_spans(plan)
    spans = (job.get('language_routing') or {}).get('strict_speech') or []
    pending = []
    boundaries = {}
    for region, clip, reading, group, fingerprint in inputs:
        if (not group or not all(id(r) in present for r in group)
                or _identity(group,0,len(group)-1) != fingerprint
                or any(_unclear(r,forbidden) for r in group)):
            _report(plan)['reasons']['source_changed_or_blocked'] = (
                _report(plan)['reasons'].get('source_changed_or_blocked',0)+1)
            continue
        entry = (dict(region, verified_owner_edges={}), clip, reading, group)
        pending.append(entry)
        if region.get('alternative_only'):
            continue
        for side in ('start','end'):
            boundary = region.get('owner_'+side,region[side])
            boundaries.setdefault(boundary,{}).setdefault(side,[]).append(entry)
    # Two distinct adjacent owners, measured word ends, an actual pause,
    # and no contradictory seam. None of these alone verifies ownership.
    disputed = {s.get('boundary') for s in plan.get('seam_joins',())}
    for b, sides in boundaries.items():
        if (b in disputed or len(sides.get('start',()))!=1 or len(sides.get('end',()))!=1
                or any(s['start'] <= b <= s['end'] for s in spans)):
            continue
        left,right = sides['end'][0],sides['start'][0]
        a,c = left[-1][-1].get('asr_words'),right[-1][0].get('asr_words')
        if (a and c and _positive(a[-1]) and _positive(c[0]) and a[-1]['end'] < b < c[0]['start']
                and c[0]['start']-a[-1]['end'] >= PAUSE_MS/1000
                and all(any(s['start']<=w['start']<w['end']<=s['end'] for s in spans) for w in (a[-1],c[0]))):
            left[0]['verified_owner_edges']['end'] = True
            right[0]['verified_owner_edges']['start'] = True
    scheduled = []
    for args in pending:
        check_short_times(worker,job,models,device,*args,pending=scheduled)
    if scheduled:
        measure_selected(worker,job,models,device,scheduled)


def measure_selected(worker, job, models, device, pending):
    from speech_intervals import distribute, skip_selected
    plan = job['language_reader_plan']
    stats = plan.setdefault('budgets', {})['short_timing'] = {}
    if pending and all('priority' in item for item in pending):

        ordered = sorted(pending, key=lambda item: item['priority'])
        selected = ordered[:MAX_SHORT_WINDOWS]
        stats.update(possible=len(pending), selected=len(selected), performed=0, recovered=0,
                     limit=MAX_SHORT_WINDOWS, skipped=[dict(start=i['start'], end=i['end'], language=i.get('language'),
                                                           speaker=None, reason='budget') for i in ordered[MAX_SHORT_WINDOWS:]])
    else:
        selected = distribute(pending, MAX_SHORT_WINDOWS, stats, risk=lambda c:c['risk'])
    plan['short_timing_budget_skips'] = len(stats['skipped'])
    for item in selected:
        before = len(plan.get('alignments', []))
        try:
            result = check_short_times(worker, job, models, device, *item['args'], note=False)
            if len(plan.get('alignments', [])) > before:
                stats['performed'] += 1
            else:
                skip_selected(stats, item, 'unavailable')
            if result != item['args'][-1]:
                stats['recovered'] += 1
                for old,new in zip(item['args'][-1], result):
                    old.update(new)
        finally:
            if len(plan.get('alignments', [])) > before:
                models.release_whisper()
                models.release_qwen()
                worker.release_cloud_gpu_memory()


# ---------------------------------------------------------------------------

# no media-specific rule. Times in ms use the SRT rounding (round(s*1000)).
# Density never proves a text error and a failed remeasurement proves nothing.

EXTREME_MS = 200                 # a display shorter than this after rounding is extreme
BLOCK_GAP_MS = 80                # blocked: the next cue starts at most this much later
DENSE_WINDOW_MS = 200
DENSE_UNITS = {'word': 3, 'syllable': 5, 'character': 5}   # probe thresholds, not evidence of an ASR error
ZERO_SHARE = .2
MIN_ZERO_SHARE_UNITS = 3
MAX_BOUNDARY_SHIFT_MS = 500
HOLD_MARGIN_MS = 1080
READABLE_MS = 1200
MAX_DETAIL = 64
NARROW_REASON = 'short_narrow'
OPTIONAL_REASONS = ('short_blocked', NARROW_REASON)
ALIGNER_SOURCES = {'qwen3-forced-aligner': QWEN_ALIGNER, 'vakyansh-ctc': TAMIL_ALIGNER}
_CONTENT = re.compile(r'[^\W_]')


def granularity(reading):
    declared = (reading or {}).get('granularity')
    if declared is not None:
        return declared if declared in DENSE_UNITS else None
    from subtitle_layout import is_wide
    return 'character' if is_wide(str((reading or {}).get('text') or '')[:200]) else 'word'


def spoken_units(rows):
    units = []
    for r, row in enumerate(rows):
        for k, word in enumerate(row.get('words') or row.get('asr_words') or ()):
            if not isinstance(word, dict) or any(type(word.get(t)) not in (int,float) or not math.isfinite(word[t])
                                                for t in ('start','end')):
                continue  # invalid evidence is rejected by the structural or export check
            if word.get('filler') or word.get('subtoken') or not _CONTENT.search(str(word.get('text') or word.get('word') or '')):
                continue
            units.append(dict(row=r, order=k, start=word['start'], end=word['end']))
    return units                                   # already in order; equal times keep their order index


def _area(row):
    from speech_intervals import speaker
    return (row.get('source_reader'), row.get('source_language'), speaker(row),
            row.get('track'),row.get('channel'),row.get('owner_start'),row.get('owner_end'))


def density_findings(rows, unit_kind='word'):
    found = [dict(signal='blocked_short', first=i, last=j) for i, j in _short_groups(rows)]
    if unit_kind not in DENSE_UNITS:
        return found
    units = spoken_units(rows)
    zero = lambda u: _ms(u['end']) <= _ms(u['start'])
    for a, b in zip(units, units[1:]):
        if zero(a) and zero(b):
            found.append(dict(signal='adjacent_zero', first=a['row'], last=b['row']))
    from itertools import groupby
    for r, group in groupby(units, key=lambda u: u['row']):
        own = list(group)
        if len(own) >= MIN_ZERO_SHARE_UNITS and sum(map(zero, own)) > ZERO_SHARE * len(own):
            found.append(dict(signal='zero_share', first=r, last=r))
    n = DENSE_UNITS[unit_kind]
    for i in range(len(units) - n + 1):
        if 0 <= _ms(units[i+n-1]['end']) - _ms(units[i]['start']) <= DENSE_WINDOW_MS:
            found.append(dict(signal='dense_run', first=units[i]['row'], last=units[i+n-1]['row']))
    return found


def display_evidence(rows):
    from itertools import groupby
    def area(r):
        return _area(r), granularity(dict(text=r.get('source'),granularity=r.get('granularity')))
    result = []
    for (_,kind), segment in groupby(rows, key=area):
        group = list(segment)
        if all(r.get('end',0)-r.get('start',0) >= .201 for r in group):
            result.extend(group)
            continue
        bad = set()
        for finding in density_findings(group, kind):
            if finding['signal'] != 'blocked_short':
                bad.update(range(finding['first'],finding['last']+1))
        result.extend({**r,'timing_disputed':True} if i in bad else r for i,r in enumerate(group))
    return result


def local_groups(rows, unit_kind='word'):
    groups = []
    for f in sorted(density_findings(rows, unit_kind), key=lambda f: (f['first'], f['last'])):
        g = groups[-1] if groups else None
        touches = g and (f['first'] <= g['last'] or (
            f['first'] == g['last'] + 1 and ('blocked_short' in g['signals'] or f['signal'] == 'blocked_short')
            and _ms(rows[f['first']]['start']) - _ms(rows[g['last']]['end']) <= BLOCK_GAP_MS))
        if touches and len({_area(r) for r in rows[g['first']:max(g['last'], f['last'])+1]}) == 1:
            g['last'] = max(g['last'], f['last'])
            g['signals'].add(f['signal'])
        else:
            groups.append(dict(first=f['first'], last=f['last'], signals={f['signal']}))
    result = []
    for g in groups:
        core = rows[g['first']:g['last']+1]
        lengths = [_length(r) for r in core]
        result.append(_span(rows, g['first'], g['last'], sorted(g['signals'])))
    return result


def _span(rows, first, last, signals=()):
    core = rows[first:last+1]
    lengths = [_length(r) for r in core]
    return dict(
        first=first, last=last, signals=list(signals),
        context=(max(0, first-1), min(len(rows)-1, last+1)),
        start=core[0]['start'], end=core[-1]['end'], shortest_ms=min(lengths),
        deficit_ms=sum(max(0, READABLE_MS - x) for x in lengths),
        cross_owner=len({_area(r) for r in core}) > 1, export_risk=export_risk(rows, first, last))


def export_risk(rows, first, last):
    core = rows[first:last+1]
    if any(_length(r) <= 0 for r in core):
        return True
    return any(0 < _length(a) < EXTREME_MS and 0 < _length(b) < EXTREME_MS
               and _ms(b['start']) - _ms(a['end']) <= BLOCK_GAP_MS for a, b in zip(core, core[1:]))


def priority(group):
    return (0 if group.get('export_risk') else 1, group['shortest_ms'], -group['deficit_ms'],
            group['start'], group.get('first', 0))


def _overlaps(a, b):
    return (all(k in g for g in (a, b) for k in ('first', 'last'))
            and a['first'] <= b['last'] and b['first'] <= a['last'])


def select_groups(groups, available):
    selected, reasons = [], {}
    for g in sorted(groups, key=priority):
        if g.get('cross_owner'):
            reasons[id(g)] = 'cross_owner'
        elif any(_overlaps(g, s) for s in selected):
            reasons[id(g)] = 'covered'
        elif len(selected) < max(0, available):
            selected.append(g)
        else:
            reasons[id(g)] = 'budget'
    skipped = [dict(start=g['start'], end=g['end'], shortest_ms=g['shortest_ms'], reason=reasons[id(g)])
               for g in groups if id(g) in reasons]                  # reported in input order
    return selected, skipped


def capped(events):
    events = list(events)
    return dict(total=len(events), dropped=max(0, len(events) - MAX_DETAIL), events=events[:MAX_DETAIL])


def local_report(rows, reading=None):
    kind = granularity(reading or {})
    groups = local_groups(rows, kind)
    return dict(granularity=kind or 'unknown', groups=capped(
        dict(first=g['first'], last=g['last'], signals=g['signals'], start_ms=_ms(g['start']),
             end_ms=_ms(g['end']), shortest_ms=g['shortest_ms'], deficit_ms=g['deficit_ms'],
             cross_owner=g['cross_owner']) for g in groups))


def independent(measurer, reading):
    own = ALIGNER_SOURCES.get((reading or {}).get('alignment'), (reading or {}).get('alignment'))
    return measurer is not None and measurer != own and measurer != (reading or {}).get('time_source')


def evidence_matches(evidence, expected):
    return all(key in evidence and evidence[key] == value for key, value in expected.items())


# ---------------------------------------------------------------------------


VERSION_576 = '0.8.576'
MIN_ROW_MS = 250
PAUSE_MS = 1200                  # = language_readers.UTTERANCE_PAUSE_SECONDS: an extension never crosses a pause
EDGE_TOLERANCE = 1e-3            # owner/track edge equality in seconds (one ms; frames are finer)


def track_edges(region, job=None):
    owner_start = region.get('owner_start', region['start'])
    owner_end = region.get('owner_end', region['end'])
    verified = region.get('verified_owner_edges') or {}
    total = ((job or {}).get('language_reader_plan') or {}).get('track_duration_seconds')
    if total is None:
        total = ((job or {}).get('language_routing') or {}).get('duration_seconds')
    edges = {}
    if region['start'] <= EDGE_TOLERANCE and owner_start <= EDGE_TOLERANCE:
        edges['start'] = ('track_start', max(region['start'], owner_start, 0.))
    elif verified.get('start') is True:
        edges['start'] = ('owner_boundary', max(region['start'], owner_start))
    if (isinstance(total, (int, float)) and not isinstance(total, bool) and math.isfinite(total) and total > 0
            and min(region['end'], owner_end) >= total - EDGE_TOLERANCE):
        edges['end'] = ('track_end', min(region['end'], owner_end, total))
    elif verified.get('end') is True:
        edges['end'] = ('owner_boundary', min(region['end'], owner_end))
    return edges


def _forbidden_spans(plan):
    spans = []
    for item in (plan or {}).get('boundary_forbidden') or ():
        if isinstance(item, dict):
            spans.append((item.get('start'), item.get('end')))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            spans.append(tuple(item))
    return [(a, b) for a, b in spans if isinstance(a, (int, float)) and isinstance(b, (int, float))]


def _unclear(row, forbidden=()):
    if row.get('source_unclear') or row.get('source_cut_off') or row.get('seam_unmatched') or row.get('timing_disputed'):
        return True
    return any(a < row['end'] and row['start'] < b for a, b in forbidden)


def _positive(word):
    return (isinstance(word, dict) and all(type(word.get(k)) in (int, float) and math.isfinite(word[k])
                                           for k in ('start', 'end'))
            and word['end'] > word['start'] and _ms(word['end']) > _ms(word['start']))


def _in_finding(index, findings):
    return any(f['first'] <= index <= f['last'] for f in findings or ())


def _safe_anchor(rows, index, side, findings=(), forbidden=()):
    if not 0 <= index < len(rows):
        return False
    row = rows[index]
    words = row.get('asr_words') or ()
    if not words or _unclear(row, forbidden) or _in_finding(index, findings):
        return False
    return _positive(words[-1] if side == 'before' else words[0])


def room(rows, first, last, region, spans, edges=None):
    owner_start = max(region['start'], region.get('owner_start', region['start']))
    owner_end = min(region['end'], region.get('owner_end', region['end']))
    total = ((edges or {}).get('end') or (None, None))[1]
    core = rows[first:last+1]
    # The same sentence can occur more than once. Each source row needs its own slot.
    required = sum(max(MIN_ROW_MS, _ms(r['end']) - _ms(r['start'])) for r in core)
    if first:
        left = rows[first-1]['end']
        earliest = min(core[0]['start'], left + HOLD_MARGIN_MS / 1000)    # moving earlier keeps the hold margin
    else:
        left = earliest = owner_start
    right = rows[last+1]['start'] if last + 1 < len(rows) else owner_end
    right = min(right, min((s['start'] for s in spans if s['start'] >= core[-1]['end']), default=right))
    span = next((s for s in spans if s['start'] <= core[0]['start'] and core[-1]['end'] <= s['end']), None)
    if span is None:
        return dict(feasible=False, reason='no_speech_support', available_ms=0, required_ms=required)
    earliest = max(earliest, left, owner_start, span['start'])
    latest = min(right, span['end'], owner_end, *(t for t in (total,) if t is not None))
    available = max(0, _ms(latest) - _ms(earliest))
    return dict(feasible=required <= available, reason=None if required <= available else 'insufficient_room',
                available_ms=available, required_ms=required, start_ms=_ms(earliest), end_ms=_ms(latest))


def extend(rows, group, region, spans, *, edges=None, findings=(), forbidden=()):
    i, j = group['first'], group['last']
    earlier = i > 0 and _area(rows[i-1]) == _area(rows[i])
    step, k = (-1, i) if earlier else (1, j)
    area = _area(rows[i])
    while True:
        k += step
        if not 0 <= k < len(rows):
            return None, dict(reason='no_safe_anchor')
        row = rows[k]
        if _area(row) != area:
            return None, dict(reason='owner_boundary')
        if _unclear(row, forbidden):
            return None, dict(reason='unclear_seam')
        gap = rows[k+1]['start'] - row['end'] if earlier else row['start'] - rows[k-1]['end']
        if _ms(gap) > PAUSE_MS:
            return None, dict(reason='pause')
        anchor = k + step
        if not 0 <= anchor < len(rows):
            return None, dict(reason='no_safe_anchor')
        if _area(rows[anchor]) != area:
            return None, dict(reason='owner_boundary')
        if _safe_anchor(rows, anchor, 'before' if earlier else 'after', findings, forbidden):
            break
    first, last = (k, j) if earlier else (i, k)
    fit = room(rows, first, last, region, spans, edges)
    if not fit['feasible']:
        return None, dict(fit, reason='insufficient_room_extended')
    widened = _span(rows, first, last, sorted({*group.get('signals', ()), 'extended'}))
    widened['extended_from'] = (i, j)
    return widened, fit


def raw_outside(items, duration):
    items = list(items or ()) if isinstance(items, (list, tuple)) else []
    ends = [it['end'] for it in items if isinstance(it, dict) and type(it.get('end')) in (int, float)
            and math.isfinite(it['end'])]
    outside = [e for e in ends if duration is not None and e > duration + .00001]
    return dict(units=len(items), outside=len(outside), max_end_ms=_ms(max(ends)) if ends else None,
                excess_ms=_ms(max(outside) - duration) if outside else 0)


def _report(plan):
    return plan.setdefault('short_timing_576', dict(
        version=VERSION_576, findings=0, measurable=0, extended=0, impossible=0, attempts=0, applied=0,
        reasons={}, events=[], events_total=0, events_omitted=0))


def _note(plan, region, group, outcome, **detail):
    report = _report(plan)
    report['reasons'][outcome] = report['reasons'].get(outcome, 0) + 1
    report['events_total'] += 1
    if len(report['events']) < MAX_DETAIL:
        event = dict(outcome=outcome, language=region.get('language'), first=group.get('first'),
                     last=group.get('last'), start_ms=_ms(group['start']), end_ms=_ms(group['end']),
                     signals=list(group.get('signals') or ()))
        event.update({k: v for k, v in detail.items() if v is not None})
        report['events'].append(event)
    report['events_omitted'] = report['events_total'] - len(report['events'])


def _feasible(plan, job, region, rows, groups, spans, findings, *, note=True):
    edges, forbidden, result = track_edges(region, job), _forbidden_spans(plan), []
    for g in sorted(groups, key=priority):
        fit = room(rows, g['first'], g['last'], region, spans, edges)
        if not fit['feasible']:
            others = [f for f in findings if not _overlaps(f, g)]
            wider, info = extend(rows, g, region, spans, edges=edges, findings=others, forbidden=forbidden)
            if wider is None:
                if note:
                    _report(plan)['impossible'] += 1
                    _note(plan, region, g, 'insufficient_room', detail=info.get('reason'),
                          available_ms=fit.get('available_ms'), required_ms=fit.get('required_ms'))
                continue
            if note:
                _report(plan)['extended'] += 1
                _note(plan, region, wider, 'extended', available_ms=info['available_ms'],
                      required_ms=info['required_ms'], from_first=g['first'], from_last=g['last'])
            g = wider
        if any(_overlaps(g, kept) for kept in result):
            if note:
                _note(plan, region, g, 'covered')
            continue
        result.append(g)
    return sorted(result, key=lambda g: g['first'])


def _charge(job, record):
    plan = job.setdefault('language_reader_plan', {})
    plan.setdefault('alignments', []).append(record)
    budget = job.setdefault('short_timing_budget', dict(limit=MAX_SHORT_WINDOWS, used=0))
    budget['used'] = budget.get('used', 0) + 1
    record['budget_charged'] = 'short_timing'
    _report(plan)['attempts'] += 1


def _identity(rows, first, last):
    lo, hi = max(0, first - 1), min(len(rows) - 1, last + 1)
    from speech_intervals import speaker, speaker_scope
    return [(r.get('source'), r.get('source_reader'), r.get('source_language'),
             r.get('start'), r.get('end'), speaker(r), speaker_scope(r),
             tuple((w.get('text'), w.get('start'), w.get('end'), speaker(w)) for w in r.get('asr_words') or ()))
            for r in rows[lo:hi+1]]


def narrow_window(rows, group, region, edges=None, findings=()):
    i, j = group['first'], group['last']
    edges = edges or {}
    has_before, has_after = i > 0, j + 1 < len(rows)
    edge_start = edge_end = None
    if not has_before:
        edge = edges.get('start')
        if not edge or not has_after or rows[i].get('source_cut_off'):
            return None, 'no_anchor'
        edge_start = edge[1]
    if not has_after:
        edge = edges.get('end')
        if not edge or not has_before or rows[j].get('source_cut_off'):
            return None, 'no_anchor'
        edge_end = edge[1]
    before = rows[i-1]['asr_words'][-1] if has_before else None
    after = rows[j+1]['asr_words'][0] if has_after else None
    if any(a is not None and _ms(a['end']) <= _ms(a['start']) for a in (before, after)):
        return None, 'no_anchor'
    if (has_before and _area(rows[i-1]) != _area(rows[i])) or (has_after and _area(rows[j+1]) != _area(rows[j])):
        return None, 'owner_boundary'
    owner_start, owner_end = region.get('owner_start', region['start']), region.get('owner_end', region['end'])
    start = before['start'] if before is not None else edge_start
    end = after['end'] if after is not None else edge_end
    if not (owner_start <= start and end <= owner_end):
        return None, 'owner_boundary'
    others = [f for f in findings or () if not (f['first'] <= i and j <= f['last'])]
    if ((has_before and not _safe_anchor(rows, i-1, 'before', others))
            or (has_after and not _safe_anchor(rows, j+1, 'after', others))):
        return None, 'unsafe_anchor'
    words = ([before['text']] if before is not None else []) + [
        w['text'] for r in rows[i:j+1] for w in r['asr_words']] + ([after['text']] if after is not None else [])
    return dict(start=start, end=end, words=words, anchors=(before, after), edge_start=edge_start,
                edge_end=edge_end, identity=_identity(rows, i, j)), None


def cut_pcm(clip, start, end, destination):
    with wave.open(str(clip), 'rb') as source:
        if source.getcomptype() != 'NONE' or source.getsampwidth() not in (2, 4):
            raise ValueError('pcm_unverified')
        rate, total = source.getframerate(), source.getnframes()
        first, last = math.floor(start * rate), math.ceil(end * rate)
        if not (0 <= first < last <= total):
            raise ValueError('outside_audio')
        source.setpos(first)
        data, params = source.readframes(last - first), source.getparams()
    with wave.open(str(destination), 'wb') as out:
        out.setparams(params)
        out.writeframes(data)
    return first / rate, (last - first) / rate


def accept_narrow(rows, group, window, measured, *, region, spans, offset, duration):
    issue = unit_issue(measured, duration)
    if issue:
        return None, issue[0]
    if [str(u.get('text') or '').strip() for u in measured] != window['words']:
        return None, 'different_words'
    i, j = group['first'], group['last']
    if window.get('identity') is not None and window['identity'] != _identity(rows, i, j):
        return None, 'source_changed'                  # source or neighbour changed after the window was cut
    if any(not u['end'] > u['start'] for u in measured):
        return None, 'not_positive'                   # before rounding; the ms check follows below
    mapped = [dict(start=offset + u['start'], end=offset + u['end']) for u in measured]
    before, after = window['anchors']
    pairs = ([(before, mapped[0])] if before is not None else []) + ([(after, mapped[-1])] if after is not None else [])
    for anchor, new in pairs:
        if any(abs(_ms(anchor[k]) - _ms(new[k])) > MAX_BOUNDARY_SHIFT_MS for k in ('start', 'end')):
            return None, 'anchor_moved'
    cursor, new_rows = (1 if before is not None else 0), []
    for row in rows[i:j+1]:
        words = []
        for word in row['asr_words']:
            words.append({**word, **mapped[cursor]})
            cursor += 1
        new_rows.append({**row, 'asr_words': words, 'start': words[0]['start'], 'end': words[-1]['end']})
    if cursor != len(mapped) - (1 if after is not None else 0):
        return None, 'different_words'
    if any(_ms(w['end']) <= _ms(w['start']) for w in mapped):
        return None, 'not_positive'
    flat = [w for r in new_rows for w in r['asr_words']]
    if any(b['start'] < a['end'] - 1e-9 for a, b in zip(flat, flat[1:])):
        return None, 'overlap'
    left = rows[i-1]['end'] if i else window['edge_start']
    right = rows[j+1]['start'] if j + 1 < len(rows) else window['edge_end']
    voice = min((s['start'] for s in spans if s['start'] >= rows[j]['end']), default=None)
    voiced = voice is not None and voice < right
    right = min(right, voice) if voiced else right
    start, end = new_rows[0]['start'], new_rows[-1]['end']
    if start < left or end > right or not _inside(region, spans, start, end):
        return None, 'boundary'

    if ((i and start < rows[i]['start'] and _ms(start) - _ms(left) < HOLD_MARGIN_MS)
            or ((j + 1 < len(rows) or voiced) and new_rows[-1]['start'] > rows[j]['start']
                and _ms(right) - _ms(end) < HOLD_MARGIN_MS)):
        return None, 'margin'
    if not _improves(rows[i:j+1], new_rows):
        return None, 'not_improved'
    return new_rows, None


def _used(plan, job=None):
    in_plan = sum(r.get('reason') in OPTIONAL_REASONS for r in plan.get('alignments', []))
    return max(in_plan, ((job or {}).get('short_timing_budget') or {}).get('used', 0))


def narrow_remeasure(worker, job, models, device, region, clip, rows, groups, spans, *, folder=None,
                     findings=None, reading=None):
    import tempfile
    from pathlib import Path
    plan = job['language_reader_plan']
    report = plan.setdefault('short_timing_narrow', dict(attempted=0, applied=0, skipped=[]))
    def omit(details):
        report['skipped_total'] = report.get('skipped_total', 0) + len(details)
        report['skipped'].extend(details[:max(0, 64 - len(report['skipped']))])
        report['skipped_omitted'] = report['skipped_total'] - len(report['skipped'])
        for d in details:
            _note(plan, region, d, d['reason'], **{k: d.get(k) for k in ('available_ms', 'required_ms')})
    language, result = region['language'], list(rows)
    measurer = _measurer(language)
    if reading is not None and not independent(measurer, reading):
        omit([dict(start=g['start'], end=g['end'], first=g.get('first'), last=g.get('last'),
                   reason='no_independent_timer') for g in groups])
        return result
    edges, forbidden = track_edges(region, job), _forbidden_spans(plan)
    findings = list(groups if findings is None else findings)
    viable = []
    for group in groups:
        fit = room(result, group['first'], group['last'], region, spans, edges)
        if not fit['feasible']:
            wider, info = extend(result, group, region, spans, edges=edges, forbidden=forbidden,
                                 findings=[f for f in findings if not _overlaps(f, group)])
            if wider is None:
                _report(plan)['impossible'] += 1
                omit([dict(start=group['start'], end=group['end'], first=group['first'], last=group['last'],
                           reason='insufficient_room', available_ms=fit.get('available_ms'),
                           required_ms=fit.get('required_ms'))])
                continue
            _report(plan)['extended'] += 1
            group = wider
        window, reason = narrow_window(result, group, region, edges, findings)
        if window is None:
            omit([dict(start=group['start'], end=group['end'], first=group['first'], last=group['last'], reason=reason)])
            continue
        viable.append(group)
    selected, skipped = select_groups(viable, MAX_SHORT_WINDOWS - _used(plan, job))
    omit(skipped)
    for group in sorted(selected, key=lambda g: g['first']):
        window, reason = narrow_window(result, group, region, edges, findings)     # earlier groups may have moved
        if window is None:
            omit([dict(start=group['start'], end=group['end'], first=group['first'], last=group['last'], reason=reason)])
            continue
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            part = Path(tmp) / 'narrow.wav'
            try:
                local, duration = cut_pcm(clip, window['start'] - region['start'], window['end'] - region['start'], part)
            except (ValueError, OSError, EOFError, wave.Error) as error:
                code = str(error) if str(error) in ('pcm_unverified', 'outside_audio') else 'pcm_unverified'
                omit([dict(start=group['start'], end=group['end'], first=group['first'], last=group['last'], reason=code)])
                continue
            offset = region['start'] + local
            sub = {**region, 'start': offset, 'end': offset + duration}
            text = ' '.join(window['words'])
            record = dict(reader=region['reader']['id'], language=language, start=sub['start'], end=sub['end'],
                          reason=NARROW_REASON, groups=[(group['first'], group['last'])], applied=[],
                          status='pending', measurer=measurer, purposes=['short_timing'],
                          anchors=sum(a is not None for a in window['anchors']),
                          edges=[e for e, v in (('start', window['edge_start']), ('end', window['edge_end']))
                                 if v is not None],
                          owner=dict(start=region.get('owner_start', region['start']),
                                     end=region.get('owner_end', region['end']), track=region.get('track')))
            if group.get('extended_from'):
                record['extended_from'] = tuple(group['extended_from'])
            _charge(job, record)                                   # counted even when the call fails
            report['attempted'] += 1
            _prepare(worker, job, models, sub, short=True)
            try:
                raw = (models.qwen(worker.ctc_align_tamil, part, text, device) if language == 'ta'
                       else models.qwen(worker.qwen_forced_align, part, text, device, language))
                worker.check_cancelled(job['id'])
            except (worker.JobCancelled, RuntimeError, OSError) as error:
                record.update(status='interrupted', error_type=type(error).__name__)
                raise
            except (ValueError, KeyError, TypeError) as error:
                record.update(status='invalid_measurement', error_type=type(error).__name__)
                _note(plan, region, group, 'invalid_response', detail=type(error).__name__)
                continue
            if not isinstance(raw, dict) or raw.get('language', language) not in (language, LANGUAGES.get(language)):
                record['status'] = 'wrong_owner'
                _note(plan, region, group, 'invalid_response', detail='wrong_owner')
                continue
            items = raw.get('items') or []
            record['raw_check'] = raw_outside(items, duration)
            changed, code = accept_narrow(result, group, window, items, region=region,
                                          spans=spans, offset=offset, duration=duration)
            if changed is None:
                record['status'] = code
                _note(plan, region, group, 'rejected', detail=code, outside=record['raw_check']['outside'] or None)
                continue
            result[group['first']:group['last']+1] = changed
            record.update(status='applied', applied=[(group['first'], group['last'])])
            report['applied'] += 1
            _report(plan)['applied'] += 1
            _note(plan, region, group, 'applied', detail='narrow')
    return result
