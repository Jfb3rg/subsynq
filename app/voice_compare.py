import math

VOICE_VERSION = 'voice-compare-0.8.576.1'
MINIMUM_SECONDS = .6           # active speech per part
MAXIMUM_GAP_SECONDS = 2.0      # "nearby"
BLOCK_SECONDS = .25            # each half of a part at least this long
SAME_MAX = .75                 # between/within at or below: same voice (measurement, synthetic default)
DIFFERENT_MIN = 1.45           # at or above: different voice (measurement, synthetic default)
NOISE_FLATNESS = .3
OVERLAP_PERIODICITY = .68
SINGING_SHARE = .5
CHANNEL_DB = 6.0
_COEFFICIENTS = 12
_BANDS = 26


def _unknown(reason, **extra):
    return dict(version=VOICE_VERSION, relation='unknown', reason=reason, published=False, **extra)


def _mel(hz):
    return 2595 * math.log10(1 + hz / 700)


def _filterbank(np, rate, size):
    top = min(7600.0, rate / 2 - 1)
    edges = [700 * (10 ** (m / 2595) - 1) for m in np.linspace(_mel(80.0), _mel(top), _BANDS + 2)]
    bins = np.fft.rfftfreq(size, 1 / rate)
    bank = np.zeros((_BANDS, len(bins)))
    for band in range(_BANDS):
        low, centre, high = edges[band:band + 3]
        rise = (bins - low) / (centre - low)
        fall = (high - bins) / (high - centre)
        bank[band] = np.clip(np.minimum(rise, fall), 0, None)
    return bank, bins


def _frames(np, signal, frame, hop):
    if len(signal) < frame:
        return np.zeros((0, frame))
    count = 1 + (len(signal) - frame) // hop
    index = np.arange(frame)[None, :] + hop * np.arange(count)[:, None]
    return signal[index]


def _part_features(np, signal, rate):
    frame, hop = round(.025 * rate), round(.01 * rate)
    pitch_frame = round(.04 * rate)
    size = 1 << (frame - 1).bit_length()
    window = np.hanning(frame)
    frames = _frames(np, signal, frame, hop)
    if not len(frames):
        return None
    power = np.abs(np.fft.rfft(frames * window, size)) ** 2
    energy = 10 * np.log10(power.sum(axis=1) + 1e-12)
    active = energy >= energy.max() - 30
    bank, bins = _filterbank(np, rate, size)
    log_bands = np.log(power @ bank.T + 1e-10)
    n = np.arange(_BANDS)
    dct = np.cos(np.pi / _BANDS * (n[None, :] + .5) * np.arange(1, _COEFFICIENTS + 1)[:, None])
    cepstra = log_bands @ dct.T
    useful = (bins >= 100) & (bins <= min(7000, rate / 2))
    spectrum = power[:, useful] + 1e-12
    flatness = np.exp(np.log(spectrum).mean(axis=1)) / spectrum.mean(axis=1)

    lows, highs = int(rate / 400), int(rate / 70)
    periodicity, f0 = [], []
    for start in range(0, len(signal) - pitch_frame + 1, hop)[:len(frames)]:
        piece = signal[start:start + pitch_frame] - signal[start:start + pitch_frame].mean()
        spectrum2 = np.fft.rfft(piece, 2 * pitch_frame)
        corr = np.fft.irfft(np.abs(spectrum2) ** 2)[:pitch_frame]
        if corr[0] <= 0 or highs >= pitch_frame:
            periodicity.append(0.0)
            f0.append(float('nan'))
            continue
        lags = np.arange(lows, highs)
        norm = corr[lags] / (corr[0] * (pitch_frame - lags) / pitch_frame)
        # The shortest lag close to the maximum: a multiple of the period is no lower octave.
        best = int(np.argmax(norm >= .9 * norm.max()))
        periodicity.append(float(norm.max()))
        f0.append(rate / lags[best])
    size_p = len(periodicity)
    active = active[:size_p]
    return (cepstra[:size_p][active], flatness[:size_p][active], np.array(periodicity)[active], np.array(f0)[active])


def _singing_share(np, f0, voiced):
    track = np.where(voiced, 12 * np.log2(np.where(voiced, f0, 1) / 55.0), np.nan)
    if voiced.sum() < 40:
        return 0.0
    smooth = np.array([np.nanmean(track[max(0, i - 10):i + 10]) if voiced[i] else np.nan for i in range(len(track))])
    held = np.zeros(len(track), bool)
    start = 0
    while start < len(track):
        if not voiced[start]:
            start += 1
            continue
        end, low, high = start, smooth[start], smooth[start]
        while end + 1 < len(track) and voiced[end + 1]:
            low, high = min(low, smooth[end + 1]), max(high, smooth[end + 1])
            if high - low > .6:
                break
            end += 1
        if end - start + 1 >= 40:
            held[start:end + 1] = True
            start = end + 1
        else:
            start += 1
    return float(held.sum() / voiced.sum())


def compare(samples, rate, first, second, *, supported=(True, True), overlap=False):
    import numpy as np
    if not all(supported):
        return _unknown('no_support')
    if overlap:
        return _unknown('overlap')
    if type(rate) is not int or rate < 8000:
        return _unknown('invalid_audio')
    try:
        audio = np.asarray(samples, dtype=float)
    except (TypeError, ValueError):
        return _unknown('invalid_audio')
    if audio.ndim not in (1, 2) or not audio.size or not np.isfinite(audio).all():
        return _unknown('invalid_audio')
    try:
        (a0, a1), (b0, b1) = (tuple(map(float, part)) for part in (first, second))
    except (TypeError, ValueError):
        return _unknown('invalid_interval')
    total = audio.shape[0] / rate
    if not all(math.isfinite(t) for t in (a0, a1, b0, b1)) or not 0 <= a0 < a1 <= b0 < b1 <= total:
        return _unknown('invalid_interval' if not (a1 > b0 and a0 < b1) else 'overlap')
    if b0 - a1 > MAXIMUM_GAP_SECONDS:
        return _unknown('not_nearby')
    parts = [audio[round(a0 * rate):round(a1 * rate)], audio[round(b0 * rate):round(b1 * rate)]]
    if audio.ndim == 2:
        levels = [10 * np.log10((p ** 2).mean(axis=0) + 1e-12) for p in parts]
        balance = [level - level.max() for level in levels]
        if np.abs(balance[0] - balance[1]).max() > CHANNEL_DB or int(np.argmax(levels[0])) != int(np.argmax(levels[1])):
            return _unknown('channel_change')
        parts = [p.mean(axis=1) for p in parts]
    measured = []
    for part in parts:
        if len(part) < MINIMUM_SECONDS * rate:
            return _unknown('short')
        features = _part_features(np, part, rate)
        if features is None or len(features[0]) < MINIMUM_SECONDS * 100:
            return _unknown('short')
        cepstra, flatness, periodicity, f0 = features
        if float(np.median(flatness)) > NOISE_FLATNESS:
            return _unknown('noise')
        voiced = periodicity > .4
        if voiced.mean() < .2:
            return _unknown('noise')
        if float(np.median(periodicity[voiced])) < OVERLAP_PERIODICITY:
            return _unknown('overlap')
        if _singing_share(np, f0, voiced) > SINGING_SHARE:
            return _unknown('singing')
        measured.append(cepstra)
    # Scale by the variation INSIDE the parts, so a real difference between them is not divided away.
    centre = np.vstack(measured).mean(axis=0)
    scale = np.sqrt(np.mean([m.var(axis=0) for m in measured], axis=0)) + 1e-9
    a, b = ((m - centre) / scale for m in measured)
    # Like for like, with reference sets of the same size: every frame of one half of a part against the nearest frame of
    # the part's other half (variation inside), and against the nearest frame of a half of the other part (difference).
    halves = [(part[:len(part) // 2], part[len(part) // 2:]) for part in (a, b)]
    if any(min(len(h) for h in pair) < BLOCK_SECONDS * 100 for pair in halves):
        return _unknown('short')

    def nearest(frames, reference):
        distance = ((frames[:, None, :] - reference[None, :, :]) ** 2).sum(axis=2)
        return float(np.sqrt(distance.min(axis=1)).mean())

    (a1, a2), (b1, b2) = halves
    within = np.mean([nearest(a2, a1), nearest(a1, a2), nearest(b2, b1), nearest(b1, b2)])
    between = np.mean([nearest(a2, b1), nearest(a1, b2), nearest(b2, a1), nearest(b1, a2)])
    within, between = float(within), float(between)
    ratio = between / within if within > 0 else float('inf')
    relation = 'same' if ratio <= SAME_MAX else 'different' if ratio >= DIFFERENT_MIN else 'unknown'
    return dict(version=VOICE_VERSION, relation=relation, reason=None if relation != 'unknown' else 'undecided',
                published=False, ratio=round(ratio, 4), within=round(within, 4), between=round(between, 4))


def decide(ratio, same_max=SAME_MAX, different_min=DIFFERENT_MIN):
    if ratio is None or not math.isfinite(ratio):
        return 'unknown'
    return 'same' if ratio <= same_max else 'different' if ratio >= different_min else 'unknown'


def calibrate(pairs, margin=.9):
    same = [r for r, truth in pairs if truth == 'same' and r is not None and math.isfinite(r)]
    different = [r for r, truth in pairs if truth == 'different' and r is not None and math.isfinite(r)]
    if not same or not different:
        return None
    return dict(same_max=min(different) * margin, different_min=max(same) / margin,
                calibration_pairs=len(same) + len(different))


def evaluate(results):
    same = [m for m, truth in results if truth == 'same']
    different = [m for m, truth in results if truth == 'different']
    rate = lambda count, total: round(count / total, 4) if total else None
    false_merge = sum(m == 'same' for m in different)
    missed = sum(m != 'same' for m in same)
    unknown = sum(m == 'unknown' for m, _ in results)
    return dict(pairs=len(results), same_pairs=len(same), different_pairs=len(different),
                false_merge=false_merge, false_merge_rate=rate(false_merge, len(different)),
                false_split=sum(m == 'different' for m in same), missed=missed, missed_rate=rate(missed, len(same)),
                unknown=unknown, unknown_share=rate(unknown, len(results)))


def measure_neighbours(rows, samples, rate, *, thresholds=None, limit=64):
    from speech_intervals import speaker_relation
    from speech_timing import _safe_words
    pairs, counts, omitted = [], {}, 0
    for first, second in zip(rows, rows[1:]):
        words = [_safe_words(row) for row in (first, second)]
        supported = tuple(bool(w) and not row.get('source_unclear') for w, row in zip(words, (first, second)))
        if all(supported):
            parts = [(w[0]['start'], w[-1]['end']) for w in words]
            overlap = parts[1][0] < parts[0][1]
            result = compare(samples, rate, *(parts if not overlap else ((0, 0), (0, 0))), supported=supported,
                             overlap=overlap)
        else:
            result = _unknown('no_support')
        if thresholds and result.get('ratio') is not None:
            result['relation'] = decide(result['ratio'], thresholds['same_max'], thresholds['different_min'])
            result['reason'] = None if result['relation'] != 'unknown' else 'undecided'
        verified = speaker_relation(first, second)[0]
        counts[result['relation']] = counts.get(result['relation'], 0) + 1
        entry = dict(ids=[first.get('id'), second.get('id')], relation=result['relation'], reason=result['reason'],
                     ratio=result.get('ratio'), verified=verified)
        if len(pairs) < limit:
            pairs.append(entry)
        else:
            omitted += 1
    return dict(version=VOICE_VERSION, published=False, pairs=pairs, omitted=omitted, counts=counts)

def track_preview(rows, path, *, limit=64):
    import wave
    from speech_intervals import speaker_relation
    from speech_timing import _safe_words
    import numpy as np
    pairs, counts = [], {}
    with wave.open(str(path), 'rb') as wav:
        rate = wav.getframerate()
        if (rate, wav.getnchannels(), wav.getsampwidth()) != (16000,1,2):
            raise ValueError('Unexpected PCM profile')
        for first, second in zip(rows, rows[1:]):
            if len(pairs) == limit:
                break
            left, right = _safe_words(first), _safe_words(second)
            if (not left or not right or first.get('source_unclear') or second.get('source_unclear')):
                continue
            a, b = left[0]['start'], left[-1]['end']
            c, d = right[0]['start'], right[-1]['end']
            if not (0 <= a < b <= c < d <= wav.getnframes()/rate and c-b <= MAXIMUM_GAP_SECONDS and d-a <= 15):
                continue
            start = round(a*rate)
            wav.setpos(start)
            samples = np.frombuffer(wav.readframes(round(d*rate)-start), dtype='<i2').astype(float)/32768
            result = compare(samples, rate, (0,(round(b*rate)-start)/rate),
                             ((round(c*rate)-start)/rate, len(samples)/rate))
            relation = result['relation']
            counts[relation] = counts.get(relation,0)+1
            pairs.append(dict(ids=[first['id'], second['id']], relation=relation, reason=result['reason'],
                              verified=speaker_relation(first,second)[0], ratio=result.get('ratio')))
    return dict(version=VOICE_VERSION,published=False,counts=counts,pairs=pairs,
                omitted=max(0,len(rows)-1-len(pairs)), status='measured' if pairs else 'not_measured',
                reason=None if pairs else 'no_support')
