from time import monotonic
import wave

from language_readers import reader_for
from language_routing import merged

MAX_SCOPES = 8
MAX_POINTS = 5
MAX_SWITCH_GAP_SECONDS = 8.  # The 16 s scope still leaves at least 4 s of context on each side.
MIN_EXACT_SIDE_SECONDS = .75
MAX_EXACT_SIDE_SECONDS = 6.
MIN_LOCAL_SPEECH_SECONDS = .18


def switch_scopes(units, total):
    confirmed = [unit for unit in units if unit['status'] == 'candidate']
    centers = {}
    for left, right in zip(confirmed, confirmed[1:]):
        if left['language'] != right['language'] and right['start'] - left['end'] <= MAX_SWITCH_GAP_SECONDS:
            center = (left['end'] + right['start']) / 2
            centers[center] = center
    for unit in units:
        if unit['status'] not in ('unconfirmed_gap', 'no_identified_speech', 'generalist', 'unresolved'):
            continue
        languages = {
            label for label in ((unit.get('whisper') or {}).get('language'),
                                (unit.get('qwen') or {}).get('language'),
                                *(item.get('language') for item in unit.get('native_observations', ()))
                                ) if reader_for(label)
        }
        if len(languages) > 1:
            center = (unit['start'] + unit['end']) / 2
            if all(abs(center - nearby) >= 3 for nearby in centers):
                centers[center] = None
    return [{'start': max(0., center-8), 'end': min(total, center+8), 'center': center,
             'current_boundary': existing}
            for center, existing in sorted(centers.items()) if 3 <= center <= total-3]


def short_speech(worker, job, audio, scope):
    import numpy as np

    start, end = scope['start'], scope['end']
    windows = sorted({(start, min(end, start+14)), (max(start, end-14), end)})
    options = worker.VadOptions(threshold=.32, min_speech_duration_ms=250, min_silence_duration_ms=350,
                                speech_pad_ms=150, max_speech_duration_s=8)
    hits = []
    with wave.open(str(audio)) as track:
        for first, last in windows:
            worker.check_cancelled(job['id'])
            a, b = round(first*16000), round(last*16000)
            track.setpos(a)
            samples = np.frombuffer(track.readframes(b-a), dtype='<i2').astype(np.float32)/32768
            spans = worker.get_speech_timestamps(samples, options)
            hits.extend(((a+s['start'])/16000, (a+s['end'])/16000) for s in spans
                        if 0 <= s['start'] < s['end'] <= len(samples))
    return merged(hits)


def probe_points(scope, speech):
    start, end, center = (scope[key] for key in ('start', 'end', 'center'))
    pauses = [(left+right)/2 for (_, left), (right, _) in zip(speech, speech[1:])
              if right-left >= .25 and start+3 <= (left+right)/2 <= end-3]
    if pauses:
        return 'pause', sorted(sorted(pauses, key=lambda at: (abs(at-center), at))[:MAX_POINTS])
    if not speech:
        return 'no_speech', []
    points = [center + delta for delta in (-1., -.5, 0., .5, 1.)
              if start+3 <= center+delta <= end-3
              and any(first < center+delta-.25 for first, _ in speech)
              and any(last > center+delta+.25 for _, last in speech)]
    return 'overlapping_windows', points


def flank(start, end):
    return {'start': start, 'end': end, 'context_start': start, 'context_end': end,
            'strict_vad_speech': False, 'vad_speech': False, 'native_observations': []}


def choose_boundary(scope, mode, points, answers):
    result = {**scope, 'method': mode, 'checked_points': len(points), 'status': 'unclear'}
    supported = []
    for at, left, right in zip(points, answers[::2], answers[1::2]):
        if left['status'] == right['status'] == 'candidate' and left['language'] != right['language']:
            supported.append((at, left, right))
    directions = {(left['language'], right['language']) for _, left, right in supported}
    if len(directions) != 1:
        return result
    if mode == 'overlapping_windows' and len(supported) >= 2:
        result['word_check'] = {'languages': list(next(iter(directions))),
                                'range': [supported[0][0], supported[-1][0]]}
    if mode == 'overlapping_windows' and supported[-1][0] - supported[0][0] > 1.:
        return result

    def score(entry):
        at, left, right = entry
        probabilities = sorted(round(side['whisper']['probability'], 3) for side in (left, right))
        return (*probabilities, -abs(at-scope['center']))

    at, left, right = max(supported, key=score)
    result.update(status='proposed', time=at, sides=[
        {'start': scope['start'], 'end': at, 'language': left['language'],
         'reader': reader_for(left['language'])['label']},
        {'start': at, 'end': scope['end'], 'language': right['language'],
         'reader': reader_for(right['language'])['label']},
    ])
    return result


def route_confirmed_pauses(units, report, strict_speech, check):
    pending = {}
    for candidate in report['checks']:
        if candidate['status'] != 'proposed' or candidate['method'] != 'pause':
            continue
        at = round(candidate['time'] * 16000) / 16000
        overlaps = [i for i, unit in enumerate(units) if unit['start'] < at < unit['end']]
        if len(overlaps) == 1:
            pending.setdefault(overlaps[0], []).append((at, candidate))

    choices = []
    for index, proposals in pending.items():
        unit = units[index]
        if len(proposals) != 1 or unit['status'] not in ('generalist', 'unresolved'):
            continue
        at, candidate = proposals[0]
        if any(other is not unit and other['start'] < unit['end'] and other['end'] > unit['start'] for other in units):
            continue
        sides = [(unit['start'], at), (at, unit['end'])]
        if (any(not MIN_EXACT_SIDE_SECONDS <= end - start <= MAX_EXACT_SIDE_SECONDS for start, end in sides)
                or any(span['start'] < at+.1 and span['end'] > at-.1 for span in strict_speech)
                or not all(any(min(end, span['end']) - max(start, span['start']) >= MIN_LOCAL_SPEECH_SECONDS
                               for span in strict_speech) for start, end in sides)):
            continue
        choices.append((index, at, candidate, sides, [side['language'] for side in candidate['sides']]))
    result = route_verified_splits(units, choices, check, 'verified_pause_language_switch')
    if 'budget' in report:
        report['budget']['recovered'] = sum(bool(c.get('used_for_routing')) for c in report['checks']
                                             if c.get('method') == 'pause')
    return result


def route_verified_splits(units, choices, check, basis):
    from language_map import MIN_LANGUAGE_PROBABILITY
    from language_regions import language_conflict

    requests, eligible = [], []
    for index, at, candidate, sides, languages in choices:
        unit = units[index]
        # E4/A12: the common conflict rule (risk and audio limit) for every language on each exact side.
        if any(language_conflict(unit, language, start, end) for (start, end), language in zip(sides, languages)):
            candidate['switch_rejected'] = 'native_language_conflict'
            continue
        requests.extend({**flank(start, end), 'strict_vad_speech': True, 'vad_speech': True}
                        for start, end in sides)
        eligible.append((index, at, candidate, sides, languages))

    if not requests:
        return units
    answers = check(requests, 'switch-routing')
    if len(answers) != len(requests):
        raise ValueError('Språkbytet saknar svar för de avgränsade ljudklippen.')
    split = {}
    for n, (index, at, candidate, sides, languages) in enumerate(eligible):
        pair = answers[2*n:2*n+2]
        if not all(answer.get('status') == 'candidate' and answer.get('language') == language
                   and (answer.get('whisper', {}).get('probability') or 0) >= MIN_LANGUAGE_PROBABILITY
                   and abs(answer['context_start'] - start) <= 1/16000
                   and abs(answer['context_end'] - end) <= 1/16000
                   for answer, language, (start, end) in zip(pair, languages, sides)):
            continue
        split[index] = [{**answer, 'basis': basis, 'switch_boundary': at,
                         'specialist_context': bounds, 'vad_missed': False, 'previous_evidence': units[index]}
                        for answer, bounds in zip(pair, sides)]
        candidate.update(status='proposed', time=at, used_for_routing=True, sides=[
            {'start': start, 'end': end, 'language': language, 'reader': reader_for(language)['label']}
            for (start, end), language in zip(sides, languages)])
    return [part for index, unit in enumerate(units) for part in split.get(index, [unit])] if split else units


def collect(worker, job, audio, units, total, check):
    started = monotonic()
    scopes = switch_scopes(units, total)
    prepared = []
    flanks = []
    # Check competing language evidence before reporting switches that are already routed.
    from speech_intervals import distribute
    stats = {}
    for scope in distribute(scopes, MAX_SCOPES, stats, risk=lambda r: r['current_boundary'] is None):
        stats['performed'] += 1
        mode, points = probe_points(scope, short_speech(worker, job, audio, scope))
        prepared.append((scope, mode, points))
        for at in points:
            flanks.extend((flank(max(scope['start'], at-6), at), flank(at, min(scope['end'], at+6))))
    answers = check(flanks, 'switch-report') if flanks else []
    checks = []
    for scope, mode, points in prepared:
        count = 2*len(points)
        checks.append(choose_boundary(scope, mode, points, answers[:count]))
        answers = answers[count:]
    return {'status': 'complete', 'elapsed_seconds': round(monotonic()-started, 2),
            'available_scopes': len(scopes), 'checks': checks, 'budget': stats}
