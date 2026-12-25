from pathlib import Path

from asr_consensus import normalized
from language_readers import reader_for, timed_rows
from language_switch_report import (MAX_EXACT_SIDE_SECONDS, MIN_EXACT_SIDE_SECONDS, MIN_LOCAL_SPEECH_SECONDS,
                                route_verified_splits)

MAX_WORD_CHECKS = 2
CONTEXT_EXTENSIONS = (.45, .8)
MAX_EDGE_DRIFT = .12
MAX_BOUNDARY_GAP = .25


def edges(rows, left):
    lexical = [w for row in rows for w in row['asr_words'] if normalized(w['text']) and w['end'] > w['start']]
    return lexical[-2:] if left else lexical[:2]


def stable_cut(left, right, low, high):
    for variants in (left, right):
        first, second = variants
        if (len(first) != 2 or len(second) != 2
                or any(normalized(a['text']) != normalized(b['text'])
                       or any(abs(a[key]-b[key]) > MAX_EDGE_DRIFT for key in ('start', 'end'))
                       for a, b in zip(first, second))):
            return None
    after_left = max(variant[-1]['end'] for variant in left)
    before_right = min(variant[0]['start'] for variant in right)
    if not 0 <= before_right - after_left <= MAX_BOUNDARY_GAP:
        return None
    cut = round((after_left + before_right) * 8000) / 16000
    return cut if low-.25 <= cut <= high+.25 and after_left <= cut <= before_right else None


def route_continuous(units, report, strict_speech, read, check):
    pending = {}
    for candidate in report['checks']:
        hint = candidate.get('word_check')
        if not hint:
            continue
        low, high = hint['range']
        possible = [(i, u) for i, u in enumerate(units) if u['start'] < low <= high < u['end']]
        if len(possible) == 1:
            index, _ = possible[0]
            pending.setdefault(index, []).append((low, high, candidate))

    from speech_intervals import distribute
    eligible = []
    for index, proposals in pending.items():
        if len(proposals) != 1:
            continue
        low, high, candidate = proposals[0]
        unit = units[index]
        start, end = unit['start'], unit['end']
        if (unit['status'] not in ('generalist', 'unresolved')
                or end-start > 2*MAX_EXACT_SIDE_SECONDS
                or min(low-start, end-high) < MIN_EXACT_SIDE_SECONDS
                or any(u is not unit and u['start'] < end and u['end'] > start for u in units)
                or not all(any(min(b, span['end']) - max(a, span['start']) >= MIN_LOCAL_SPEECH_SECONDS
                               for span in strict_speech)
                           for a,b in ((max(start, low-1.), low), (high, min(end, high+1.))))):
            continue
        eligible.append(dict(start=start, end=end, index=index, low=low, high=high, candidate=candidate))
    choices = []
    stats = report['word_budget'] = {}
    for item in distribute(eligible, MAX_WORD_CHECKS, stats, risk=lambda i:i['high']-i['low']):
        index, start, end = item['index'], item['start'], item['end']
        low, high, candidate = item['low'], item['high'], item['candidate']
        stats['performed'] += 1
        languages = candidate['word_check']['languages']
        missing = getattr(read, 'unavailable', None)
        missing_before = len(missing) if missing is not None else 0
        left, right = [], []
        for pad in CONTEXT_EXTENSIONS:
            a, b = max(start, low-pad), min(end, high+pad)
            for lang, first, last, before, results in (
                    (languages[0], start, b, True, left), (languages[1], a, end, False, right)):
                rows = read(first, last, lang)
                found = edges(rows, before)
                # An edge at the clip boundary may be a word cut by the probe.
                inside = found and (last-found[-1]['end'] >= .15 if before else found[0]['start']-first >= .15)
                results.append(found if inside else [])
        if missing is not None and len(missing) > missing_before:
            # E4/A12: a paused or missing specialist is reported as such, not as an unclear switch.
            candidate.update(word_check_result='reader_unavailable', unavailable=missing[missing_before:])
            continue
        at = stable_cut(left, right, low, high)
        if at is None or any(not MIN_EXACT_SIDE_SECONDS <= b-a <= MAX_EXACT_SIDE_SECONDS
                             for a,b in ((start, at), (at, end))):
            candidate['word_check_result'] = 'unclear'
            continue
        candidate['word_check_result'] = 'timed'
        choices.append((index, at, candidate, [(start, at), (at, end)], languages))
    result = route_verified_splits(units, choices, check, 'verified_continuous_language_switch')
    stats['recovered'] = sum(bool(c.get('used_for_routing')) for c in report['checks'] if c.get('word_check'))
    return result


def word_reader(worker, job, media, models, device, audio, folder):
    from gap_words import read_window
    from model_pause import ModelPaused, require

    tmp_job = {**job, 'language_reader_plan': {}}
    serial = 0

    def read(start, end, language):
        nonlocal serial
        worker.check_cancelled(job['id'])
        reader = reader_for(language)
        if reader is None:
            read.unavailable.append({'language': language, 'reason': 'no_specialist'})
            return []
        try:
            require('/config', name=reader['name'])
        except ModelPaused:
            read.unavailable.append({'language': language, 'reason': 'model_paused', 'reader': reader.get('label')})
            return []
        serial += 1
        region = {'start': round(start*16000)/16000, 'end': round(end*16000)/16000,
                  'language': language, 'reader': dict(reader), 'allow_empty_specialist': True}
        try:
            reading = read_window(worker, tmp_job, media, models, device, audio, region,
                                  Path(folder)/f'switch-words-{serial}.wav')
            return timed_rows(reading, region)
        except (ValueError, worker.SourceQualityError):
            return []
        finally:
            models.release_whisper()
            models.release_qwen()
            worker.release_cloud_gpu_memory()

    read.unavailable = []
    return read
