import hashlib
import os
import sys
from math import ceil, isfinite
from pathlib import Path
from time import monotonic

from asr_consensus import normalized
from cloud_runtime import CloudRequestError
from gap_words import read_window
from music_check import DIALOGUE_MAXIMUM_DB, MUSIC_MINIMUM
from language_readers import reader_for, timed_rows
from short_gaps import supported_words
from word_check import LOCAL_GPU, GpuUnverified, gpu_witness, local_gpu_block, model_device, qwen_on_gpu
from language_evidence import repetitive, usable
from language_gaps import whisper_language
from language_map import MIN_LANGUAGE_PROBABILITY
from language_packs import LanguagePackOff
from language_regions import QWEN_LANGUAGES, UNREAD_MINIMUM_SECONDS, fitting_rows
from model_pause import ModelPaused

MODES = ('off', 'report', 'apply')


def configured_mode(value):
    text = str(value if value is not None else 'off').strip().casefold()
    if text in ('', '0'):
        return 'off'
    if text in MODES:
        return text
    print('Ogiltigt SUBSYNQ_WEAK_SPEECH. Kontrollen av svagt tal är avstängd.', file=sys.stderr, flush=True)
    return 'off'


MODE = configured_mode(os.environ.get('SUBSYNQ_WEAK_SPEECH'))


def configured_guard(value):
    text = str(value if value is not None else '').strip()
    if text not in ('', '0', '1'):
        print('Ogiltigt SUBSYNQ_GAP_GUARD. Luckkontrollen är avstängd.', file=sys.stderr, flush=True)
    return text == '1'


GUARD_MODE = os.environ.get('SUBSYNQ_GAP_GUARD','0')
GAP_GUARD = GUARD_MODE in ('report','apply') or (GUARD_MODE != 'off' and configured_guard(GUARD_MODE))
if GAP_GUARD:
    MODE = 'report' if 'report' in (MODE,GUARD_MODE) else 'apply'
EMPTY_REASONS = ('silence', 'empty_transcript', 'interrupted', 'service_error', 'source_rejected')
PIANO_LANGUAGES = {'no': 'no', 'nb': 'no', 'nn': 'no', 'norwegian': 'no', 'bokmål': 'no', 'bokmal': 'no',
                   'nynorsk': 'no'}
PIANO_FAMILY = 'nemo'

JOB_LIMIT = 8
PER_BLOCK = 2                # per type and started block of audio
BLOCK_SECONDS = 180.
MIN_LOCAL_LANGUAGE = .7      # observation needed together with measured speech
STRONG_LANGUAGE = .9         # extra local support for a short read without VAD
MIN_VAD_OVERLAP = .1
MAX_SECONDS = 8.
MERGE_GAP = .5
NEIGHBOUR_GUARD = .08        # keep the windows this far from existing rows
PADS = (.3, .9)              # narrow and wide window around the observation
NO_VAD_MAX_SECONDS = 4.
MAX_LISTED = 24
SAMPLE_RATE = 16000

# A separate acoustic model family that decodes the audio itself. Fine-tuned
# Whisper readers and the whole-track Whisper map are one family.
FAMILIES = {'whisper': 'whisper', 'generalist': 'whisper', 'parakeet': 'nemo',
            'sensevoice': 'sensevoice', 'ctc': 'wav2vec2', 'qwen': 'qwen'}
WITNESS_FAMILY = 'qwen'
NEGATIONS = frozenset({
    'not', 'no', 'never', 'nothing', 'nobody', 'none', 'dont', 'cant', 'wont', 'isnt', 'arent', 'didnt',
    'inte', 'ej', 'aldrig', 'ingen', 'inget', 'inga', 'icke', 'ikke', 'ikkje', 'aldri', 'intet',
    'ne', 'pas', 'jamais', 'rien', 'personne', 'nicht', 'kein', 'keine', 'nie', 'nein', 'nichts',
    'non', 'mai', 'niente', 'nunca', 'nada', 'nadie', 'net', 'nyet', 'nee', 'niet', 'nooit'})


def _overlap(a, b, start, end):
    return min(b, end) - max(a, start)


def _sample(value):
    return round(value * SAMPLE_RATE) / SAMPLE_RATE


def _tokens(text):
    return normalized(text or '').split()


def _contains(tokens, other):
    n = len(tokens)
    return bool(n) and any(other[i:i + n] == tokens for i in range(len(other) - n + 1))


def budget(job, total):
    used = job.get('_extra_checks', 0)
    if isinstance(used, bool) or not isinstance(used, int) or used < 0:
        return 0, 'invalid_budget'
    if isinstance(total, bool) or not isinstance(total, (int, float)) or not total > 0:
        return 0, 'invalid_duration'
    return max(0, min(PER_BLOCK * ceil(total / BLOCK_SECONDS), JOB_LIMIT - used)), None


def _primary(record):
    return not any(record.get(key) for key in ('second_reading', 'alternative_only', 'generalist',
                                                'probe_only', 'skip_nonspeech', 'unresolved'))


def _assigned(plan, language, start, end):
    reader = reader_for(language)
    middle = (start + end) / 2
    for record in plan.get('readings') or []:
        own_a = record.get('owner_start', record.get('start'))
        own_b = record.get('owner_end', record.get('end'))
        if (not _primary(record) or record.get('status') != 'timed' or own_a is None or own_b is None
                or (record.get('reader') or {}).get('id') != reader['id']
                or not own_a <= middle < own_b):
            continue
        if any(_overlap(r['start'], r['end'], start, end) > 0 for r in record.get('rows') or []):
            return None
        return record
    return None


def _music(routing, start, end):
    for unit in routing.get('units') or []:
        if unit.get('music_evidence') and _overlap(unit['start'], unit['end'], start, end) > 0:
            return 'music_or_song'
    for item in (routing.get('music_evidence') or {}).get('checked') or []:
        if _overlap(item.get('start', 0.), item.get('end', 0.), start, end) <= 0:
            continue
        windows = item.get('windows') or []
        musical = [w for w in windows if (w.get('music') or 0.) >= MUSIC_MINIMUM]
        if musical and len(musical) == len(windows) and all(
                (w.get('dialogue_db') if w.get('dialogue_db') is not None else 0.) <= DIALOGUE_MAXIMUM_DB
                for w in windows):
            return 'music_or_song'
        if musical:
            return 'music_speech_uncertain'
    return None


def _already_checked(plan, start, end):
    for key in ('unread_language_checks', 'short_gap_checks'):
        for item in plan.get(key) or []:
            a = item.get('owner_start', item.get('start'))
            b = item.get('owner_end', item.get('end'))
            if a is not None and b is not None and _overlap(a, b, start, end) > 0:
                return True
    return False


def candidates(job, plan, routing, rows, total):
    observations = sorted(
        (o for o in (job.get('language_map') or {}).get('language_observations') or []
         if isinstance(o, dict) and isinstance(o.get('start'), (int, float)) and isinstance(o.get('end'), (int, float))
         and o['start'] < o['end']),
        key=lambda o: (o['start'], o['end']))
    groups = []
    for obs in observations:
        language = obs.get('language')
        probability = obs.get('language_probability') or 0.
        if (reader_for(language) is None or probability < MIN_LOCAL_LANGUAGE
                or any(_overlap(r['start'], r['end'], obs['start'], obs['end']) > 0 for r in rows)):
            continue
        record = _assigned(plan, language, obs['start'], obs['end'])
        if record is None:
            continue
        last = groups[-1] if groups else None
        if (last and last['language'] == language and last['record'] is record
                and obs['start'] - last['end'] <= MERGE_GAP and obs['end'] - last['start'] <= MAX_SECONDS
                and not any(_overlap(r['start'], r['end'], last['end'], obs['start']) > 0 for r in rows)):
            last['end'] = max(last['end'], obs['end'])
            last['probability'] = max(last['probability'], probability)
            continue
        groups.append({'start': obs['start'], 'end': obs['end'], 'language': language,
                       'probability': probability, 'record': record})
    speech = [*(routing.get('speech') or []), *(routing.get('strict_speech') or [])]
    result = []
    for group in groups:
        a, b, language = group['start'], group['end'], group['language']
        record, reader = group['record'], reader_for(language)
        vad = max((_overlap(s['start'], s['end'], a, b) for s in speech), default=0.)
        item = {'start': round(a, 3), 'end': round(b, 3), 'language': language, 'reader': dict(reader),
                'probability': group['probability'], 'vad_overlap': round(max(vad, 0.), 3),
                'assigned': {'start': record.get('owner_start', record.get('start')),
                             'end': record.get('owner_end', record.get('end')), 'reader': reader['id'],
                             'empty': True}}
        result.append(item)
        if not UNREAD_MINIMUM_SECONDS <= b - a <= MAX_SECONDS:
            item['skip'] = 'length'
            continue
        if any(o.get('language') and o['language'] != language
               and reader_for(o['language']) != reader
               and (o.get('language_probability') or 0.) >= MIN_LANGUAGE_PROBABILITY
               and _overlap(o['start'], o['end'], a, b) > 0 for o in observations):
            item['skip'] = 'language_conflict'
            continue
        music = _music(routing, a, b)
        if music:
            item['skip'] = music
            continue
        if vad < MIN_VAD_OVERLAP and group['probability'] < MIN_LANGUAGE_PROBABILITY:
            item['skip'] = 'no_voice_support'
            continue
        if _already_checked(plan, a, b):
            item['skip'] = 'already_checked'
            continue
        # Owned audio: inside the assigned reading, the track, and the free space between rows.
        first = max([0., item['assigned']['start'],
                     *(r['end'] + NEIGHBOUR_GUARD for r in rows if r['end'] <= a)])
        last = min([float(total), item['assigned']['end'],
                    *(r['start'] - NEIGHBOUR_GUARD for r in rows if r['start'] >= b)])
        first, last = _sample(first), _sample(last)
        if _overlap(first, last, a, b) < UNREAD_MINIMUM_SECONDS:
            item['skip'] = 'no_free_space'
            continue
        item['owner_start'], item['owner_end'] = first, last
        item['windows'] = []
        for pad in PADS:
            window = (_sample(max(first, a - pad)), _sample(min(last, b + pad)))
            if window not in item['windows']:   # two identical crops count once
                item['windows'].append(window)
        narrow = item['windows'][0]
        item['no_vad_allowed'] = (reader.get('kind') == 'whisper' and narrow[1] - narrow[0] <= NO_VAD_MAX_SECONDS
                                  and (vad >= MIN_VAD_OVERLAP or group['probability'] >= STRONG_LANGUAGE))
    result.sort(key=lambda c: ('skip' in c, -(c['vad_overlap'] >= MIN_VAD_OVERLAP), -c['probability'], c['start']))
    return result


def _number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def record_empty(plan, start, end, language, reader_id, reason):
    a, b = _number(start), _number(end)
    if a is None or b is None or not 0. <= a < b:
        return None
    entry = {'start': round(a, 3), 'end': round(b, 3), 'language': language, 'reader': reader_id,
             'reason': reason if reason in EMPTY_REASONS else 'unknown'}
    plan.setdefault('empty_readings', []).append(entry)
    return entry


def _subtract(parts, a, b):
    out = []
    for x, y in parts:
        if _overlap(x, y, a, b) <= 0:
            out.append((x, y))
            continue
        if a > x:
            out.append((x, a))
        if b < y:
            out.append((b, y))
    return out


def uncovered(plan, rows, total):
    covered = [(r['start'] - NEIGHBOUR_GUARD, r['end'] + NEIGHBOUR_GUARD) for r in rows]
    for key in ('unread_language_checks', 'short_gap_checks'):
        for item in plan.get(key) or []:
            a = _number(item.get('owner_start', item.get('start')))
            b = _number(item.get('owner_end', item.get('end')))
            if a is not None and b is not None:
                covered.append((a, b))
    result = []
    for entry in plan.get('empty_readings') or []:
        if not isinstance(entry, dict) or entry.get('reason') != 'empty_transcript':
            continue
        a, b = _number(entry.get('start')), _number(entry.get('end'))
        if a is None or b is None or not a < b:
            continue
        parts = [(max(0., a), min(float(total), b))]
        for x, y in covered:
            parts = _subtract(parts, x, y)
        for x, y in parts:
            if y - x >= UNREAD_MINIMUM_SECONDS:
                result.append({'start': _sample(x), 'end': _sample(y), 'language': entry.get('language'),
                               'reader_id': entry.get('reader'), 'empty_reason': entry.get('reason', 'unknown')})
    return sorted(result, key=lambda p: (p['start'], p['end']))


def gap_candidates(job, plan, routing, rows, total, existing=()):
    gaps = uncovered(plan, rows, total)
    observations = [o for o in (job.get('language_map') or {}).get('language_observations') or []
                    if isinstance(o, dict) and _number(o.get('start')) is not None
                    and _number(o.get('end')) is not None and o['start'] < o['end']]
    strict = [s for s in routing.get('strict_speech') or [] if isinstance(s, dict)]
    mild = [s for s in routing.get('speech') or [] if isinstance(s, dict)]
    result = []
    for gap in gaps:
        a, b, language = gap['start'], gap['end'], gap['language']
        if any(_overlap(c['start'], c['end'], a, b) > 0 for c in existing):
            gap['candidate'] = 'existing'
            continue
        reader = reader_for(language, gap['reader_id']) if gap['reader_id'] else reader_for(language)
        if reader is None:
            reader = reader_for(language)
        spans = []
        probability = 0.
        for o in observations:
            if (o.get('language') == language and (o.get('language_probability') or 0.) >= MIN_LOCAL_LANGUAGE
                    and _overlap(o['start'], o['end'], a, b) > 0):
                spans.append((max(a, o['start']), min(b, o['end'])))
                probability = max(probability, o.get('language_probability') or 0.)
        vad_spans = [(max(a, s['start']), min(b, s['end'])) for s in strict if _overlap(s['start'], s['end'], a, b) > 0]
        mild_only = False
        if not vad_spans:
            vad_spans = [(max(a, s['start']), min(b, s['end'])) for s in mild if _overlap(s['start'], s['end'], a, b) > 0]
            mild_only = bool(vad_spans)
        vad = max((y - x for x, y in vad_spans), default=0.)
        spans.extend(s for s in vad_spans if s[1] - s[0] >= MIN_VAD_OVERLAP)
        item = {'start': a, 'end': b, 'language': language, 'reader': dict(reader or {}), 'probability': probability,
                'vad_overlap': round(max(vad, 0.), 3), 'origin': 'empty_reading', 'empty_reason': gap['empty_reason'],
                'assigned': {'start': a, 'end': b, 'reader': (reader or {}).get('id'), 'empty': True}}
        if mild_only:
            item['mild_vad'] = True
        result.append(item)
        gap['candidate'] = item
        if reader is None:
            item['skip'] = 'no_reader'
            continue
        if not spans:
            item['skip'] = 'no_voice_support'
            continue
        first, last = min(x for x, _ in spans), max(y for _, y in spans)
        item['start'], item['end'] = round(first, 3), round(last, 3)
        if not UNREAD_MINIMUM_SECONDS <= last - first <= MAX_SECONDS:
            item['skip'] = 'length'
            continue
        if any(o.get('language') and o['language'] != language and reader_for(o['language']) != reader
               and (o.get('language_probability') or 0.) >= MIN_LANGUAGE_PROBABILITY
               and _overlap(o['start'], o['end'], first, last) > 0 for o in observations):
            item['skip'] = 'language_conflict'
            continue
        music = _music(routing, first, last)
        if music:
            item['skip'] = music
            continue
        item['owner_start'], item['owner_end'] = a, b    # already guarded against rows and checks
        item['windows'] = []
        for pad in PADS:
            window = (_sample(max(a, first - pad)), _sample(min(b, last + pad)))
            if window not in item['windows']:
                item['windows'].append(window)
        narrow = item['windows'][0]
        item['no_vad_allowed'] = (reader.get('kind') == 'whisper' and narrow[1] - narrow[0] <= NO_VAD_MAX_SECONDS
                                  and (vad >= MIN_VAD_OVERLAP or probability >= STRONG_LANGUAGE))
    result.sort(key=lambda c: ('skip' in c, -(c['vad_overlap'] >= MIN_VAD_OVERLAP), -c['probability'], c['start']))
    return result, gaps


def _piano_language(value):
    return PIANO_LANGUAGES.get(str(value or '').strip().casefold())


def _piano_witness(worker, job, device, clip, decoded, text):
    try:
        import pianissimo_reader
    except ImportError:
        return 'unresolved', 'witness_unavailable', None
    answer = pianissimo_reader.witness(worker, job, device, clip)
    if isinstance(answer,dict) and device!='cpu' and answer.get('device')!=device and 'text' in answer:
        return 'unresolved','witness_unavailable','piano_device'
    if not isinstance(answer, dict) or answer.get('reason') or 'text' not in answer:
        reason = answer.get('reason') if isinstance(answer, dict) else None
        return 'unresolved', 'witness_unavailable', str(reason or 'invalid_answer')
    heard = str(answer.get('text') or '')
    if _piano_language(answer.get('language')) != 'no' or not usable(heard):
        return 'unresolved', 'witness_language', heard
    words = [normalized(w['text']) for row in decoded for w in row['asr_words'] if normalized(w['text'])]
    if words != _tokens(heard):
        return 'unresolved', _conflict_kind(text, heard), heard
    return 'agreed', 'independent_agreement', heard


def _independent(reader, language):
    family = FAMILIES.get(reader.get('kind'))
    return family is not None and family != WITNESS_FAMILY and language in QWEN_LANGUAGES and language != 'ta'


def _same_words(first, second):
    a = [w for row in first for w in row['asr_words']]
    b = [w for row in second for w in row['asr_words']]
    return (len(a) == len(b) and bool(a) and all(
        normalized(x['text']) == normalized(y['text']) and _overlap(x['start'], x['end'], y['start'], y['end']) > 0
        for x, y in zip(a, b)))


def _valid_time(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def conflict_span(reads, witness_text, owner_start, owner_end):
    if not (_valid_time(owner_start) and _valid_time(owner_end)) or owner_end <= owner_start:
        return None
    heard = _tokens(witness_text)
    words = []
    for decoded in reads:
        flat = [w for row in decoded or () for w in row.get('asr_words') or ()]
        if not flat or len(flat) != len(heard):
            return None
        tokens = [_tokens(w.get('text')) for w in flat]
        if any(len(t) != 1 for t in tokens):
            return None
        words.append(([t[0] for t in tokens], flat))
    if len(words) != 2 or words[0][0] != words[1][0]:
        return None
    ours = words[0][0]
    differing = [i for i, (a, b) in enumerate(zip(ours, heard)) if a != b]
    if len(differing) != 1:
        return None
    index = differing[0]
    starts, ends = [], []
    for _, flat in words:
        word = flat[index]
        start, end = word.get('start'), word.get('end')
        if not (_valid_time(start) and _valid_time(end)) or end <= start:
            return None
        if start < owner_start - .00001 or end > owner_end + .00001:
            return None
        starts.append(start)
        ends.append(end)
    if _overlap(starts[0], ends[0], starts[1], ends[1]) <= 0:
        return None
    start = max(owner_start, round(min(starts), 3))
    end = min(owner_end, round(max(ends), 3))
    # ASR backends may return numpy.float64. Publish native seconds for the
    # strict numeric allowlist used by display_checks and the web report.
    return (float(start), float(end)) if end > start else None


def _conflict_kind(text, witness_text):
    ours, theirs = _tokens(text), _tokens(witness_text)
    differing = set(ours) ^ set(theirs)
    def negations(tokens):
        return [(i, token) for i, token in enumerate(tokens) if token in NEGATIONS]
    if negations(ours) != negations(theirs) or any(ch.isdigit() for ch in f'{text}{witness_text}'):
        return 'manual_check'
    names = set()
    for raw in (text, witness_text):
        pieces = str(raw or '').split()
        for previous, word in zip(pieces, pieces[1:]):
            if word[:1].isupper() and not previous.endswith(('.', '!', '?', '…')):
                names.update(_tokens(word))
    return 'manual_check' if names & differing else 'disagreement'


class _GpuReaders:

    def __init__(self, models):
        self._models = models
        self.devices = []

    def create_whisper(self, *args, **kwargs):
        reader = self._models.create_whisper(*args, **kwargs)
        self.devices.append(model_device(getattr(self._models, 'active', None)))
        return reader

    def __getattr__(self, name):
        return getattr(self._models, name)


def _verify_local_reader(worker, readers, reader):
    kind = reader.get('kind')
    if kind in ('whisper', 'generalist'):
        if not readers.devices or any(d != 'cuda' for d in readers.devices):
            raise GpuUnverified('gpu_reader_unverified', 'Specialisten byggdes inte på verifierad CUDA.')
    elif kind == 'qwen' and not qwen_on_gpu(worker):
        raise GpuUnverified('gpu_reader_unverified', 'Qwen-läsaren körs inte på verifierad CUDA.')


def _release_before_witness(models, device):
    if device != LOCAL_GPU:
        models.release_whisper()
        return
    active = getattr(models, 'active', None)
    models.release_whisper()
    if active is not None and getattr(getattr(active, 'model', None), 'model_is_loaded', None) is not False:
        raise GpuUnverified('gpu_release_unconfirmed', 'Specialisten frigjordes inte från GPU:n.')
    models.release_qwen()       # qwen_unload verifies model_loaded=False or raises


def _piano_independent(reader, language):
    family = FAMILIES.get(reader.get('kind'))
    return language == 'no' and family is not None and family != PIANO_FAMILY


def _check(worker, job, media, models, device, audio, rows, plan, folder, index, item, mode, measured, guard=False):
    reader, language = item['reader'], item['language']
    owner = {'owner_start': item['owner_start'], 'owner_end': item['owner_end']}
    diagnostic = {**job, 'language_reader_plan': {}}
    reads, regions = [], []
    plan_windows = [(window, False) for window in item['windows']]
    position = 0
    while position < len(plan_windows) and len(reads) < 2:
        (start, end), no_vad = plan_windows[position]
        position += 1
        worker.check_cancelled(job['id'])
        region = {'start': start, 'end': end, **owner, 'language': language, 'reader': dict(reader),
                  'allow_empty_specialist': True, 'weak_speech_check': True,
                  **({'measure_voice':True} if guard else {}),
                  **({'no_vad': True} if no_vad else {})}
        clip = Path(folder) / f'weak-{index}-{len(reads)}.wav'
        worker.update_job(job['id'], 'transcribing', 56, 'Kontrollerar svagt tal i tom specialistläsning',
                          model=reader['label'])
        session = _GpuReaders(models) if device == LOCAL_GPU else models
        raw = read_window(worker, diagnostic, media, session, device, audio, region, clip)
        if guard and region.get('measured_voice'):
            overlap = max(_overlap(a,b,item['start'],item['end']) for a,b in region['measured_voice'])
            if overlap >= MIN_VAD_OVERLAP:
                item.update(mild_vad=True, vad_overlap=max(item['vad_overlap'], round(overlap,3)))
        if device == LOCAL_GPU:
            _verify_local_reader(worker, session, reader)
        decoded = timed_rows(raw, region)
        measured['audio_seconds'] += end - start
        measured['model_reads'] += 1
        if decoded:
            worker.validate_episode_segments(decoded)
        no_vad = bool(region.get('no_vad'))
        reads.append(decoded)
        regions.append((region, clip))
        item.setdefault('reads', []).append({'start': start, 'end': end, 'vad': not no_vad,
                                             'words': sum(len(r['asr_words']) for r in decoded)})
        if len(reads) == 1 and not decoded and not no_vad and item['no_vad_allowed']:
            # Begin with the reader's own detector; only the short preset window may go without it.
            plan_windows[position:] = [(item['windows'][0], True)]
    with_words = [i for i, decoded in enumerate(reads) if decoded]
    if not with_words:
        return 'unresolved', 'no_specialist_words', None
    if len(with_words) == 2 and not _same_words(reads[0], reads[1]):
        return 'unresolved', 'specialist_unstable', None
    chosen = with_words[0]
    decoded, (region, clip) = reads[chosen], regions[chosen]
    text = ' '.join(row['source'] for row in decoded)
    evidence = {'specialist': text}
    words = [w for row in decoded for w in row['asr_words']]
    if repetitive(text) or not usable(text):
        return 'unresolved', 'repetition' if repetitive(text) else 'no_specialist_words', evidence
    if guard and (any(w.get('text','')[:1].isupper() for w in words[1:]) or any(c.isdigit() for c in text)
                  or any(r.get('speaker_conflict') or r.get('song') for r in decoded)):
        return 'unresolved','semantic_hazard',evidence
    if any(row['source_language'] != language for row in decoded) or any(w['end'] <= w['start'] for w in words):
        return 'unresolved', 'timing_or_language_invalid', evidence
    if not any(_overlap(w['start'], w['end'], item['start'], item['end']) > 0 for w in words):
        return 'unresolved', 'outside_observation', evidence
    ours = _tokens(text)
    before = max((r for r in rows if r['end'] <= item['owner_start']), key=lambda r: r['end'], default=None)
    after = min((r for r in rows if r['start'] >= item['owner_end']), key=lambda r: r['start'], default=None)
    if any(r is not None and _contains(ours, _tokens(r.get('source'))) for r in (before, after)):
        return 'unresolved', 'neighbour_repeat', evidence
    piano = guard and os.getenv('SUBSYNQ_PIANO') == '1' and _piano_independent(reader, language)
    if not piano and not _independent(reader, language):
        return 'unresolved', 'no_independent_reader', evidence
    if len(words) < 2:
        return 'unresolved', 'single_word', evidence
    if guard:
        # Extended apply: speech support, the same words at two margins, and the guarded free space.
        if item.get('vad_overlap', 0.) < MIN_VAD_OVERLAP:
            return 'unresolved', 'no_speech_support', evidence
        if len(with_words) < 2:
            return 'unresolved', 'placement_unverified', evidence
        if any(w['start'] < item['owner_start'] - .00001 or w['end'] > item['owner_end'] + .00001 for w in words):
            return 'unresolved', 'boundary_margin', evidence
        if any(_overlap(r['start'], r['end'], words[0]['start'], words[-1]['end']) > -NEIGHBOUR_GUARD + .00001
               for r in rows):
            return 'unresolved', 'boundary_margin', evidence
    _release_before_witness(models, device)
    if worker.release_cloud_gpu_memory() is None and device.startswith('cloud-'):
        return 'unresolved', 'cloud_unavailable', evidence
    worker.check_cancelled(job['id'])
    if piano:
        # Norwegian: an unhinted Parakeet-family witness; words only, never its token starts as times.
        status, reason, heard = _piano_witness(worker, job, device, clip, decoded, text)
        measured['audio_seconds'] += region['end'] - region['start']
        measured['model_reads'] += 1
        evidence['witness'] = heard or ''
        evidence['witness_reader'] = 'pianissimo_reader'
        if status != 'agreed':
            if reason in ('manual_check', 'disagreement') and len(with_words) == 2:
                span = conflict_span([reads[i] for i in with_words], heard, item['owner_start'], item['owner_end'])
                if span is not None:
                    # For listening only: the reason, the rows and the SRT stay as they are.
                    item['conflict_start'], item['conflict_end'] = span
            return status, reason, evidence
    else:
        if guard and getattr(worker,'QWEN_ASR_ENABLED',True) is False:
            return 'unresolved','model_unavailable',evidence
        # Unhinted: no language, no proposed text. Verified cuda on the local GPU.
        witness = gpu_witness(worker, models, device, worker.qwen_transcribe, clip)
        measured['audio_seconds'] += region['end'] - region['start']
        measured['model_reads'] += 1
        evidence['witness'] = str(witness.get('text') or '')
        if whisper_language(witness.get('language')) != language or not usable(witness.get('text')):
            return 'unresolved', 'witness_language', evidence
        if not supported_words(decoded, witness, region):
            return 'unresolved', _conflict_kind(text, witness.get('text')), evidence
    kept, dropped = fitting_rows(decoded, rows, tolerance=0.)
    if dropped or not kept:
        return 'unresolved', 'overlap', evidence
    worker.validate_episode_segments(sorted([*rows, *kept], key=lambda r: (r['start'], r['end'])))
    worker.check_cancelled(job['id'])
    if mode != 'apply':
        return 'supported_report', 'independent_agreement', evidence
    marks = {'weak_speech_recovered': True, **({'gap_recovered': True} if item.get('origin') == 'empty_reading' else {})}
    rows.extend({**row, **marks} for row in kept)
    plan['windows'] = [*plan.get('windows', ()), {**region, 'align_language': True}]
    return 'applied', 'independent_agreement', evidence


def _device_block(worker, models, device):
    if device == 'cpu':
        return None
    if device == LOCAL_GPU:
        return 'device_unsupported' if getattr(models, 'remote', None) is not None else local_gpu_block(worker)
    if isinstance(device, str) and device.startswith('cloud-'):
        cloud_cpu = getattr(worker, 'is_cloud_cpu', None)
        if cloud_cpu is not None and cloud_cpu(device):
            return 'device_unsupported'
        base = getattr(worker, 'cloud_base_url', None)
        if getattr(models, 'remote', None) is None or base is None or not base():
            return 'cloud_unavailable'
        return None
    return 'device_unsupported'


def _gap_warnings(gaps, checks):
    warnings = []
    for gap in gaps:
        item = gap.get('candidate')
        entry = {'start': gap['start'], 'end': gap['end'], 'language': gap['language'], 'reader': gap['reader_id'],
                 'empty_reason': gap['empty_reason'], 'status': 'gap'}
        matching = [c for c in checks if _overlap(c['start'], c['end'], gap['start'], gap['end']) > 0]
        if any(c['status'] == 'applied' for c in matching):
            continue
        if matching:
            entry['reason'] = matching[0]['reason']
        elif isinstance(item, dict):
            entry['reason'] = item.get('skip') or 'not_listed'
        else:
            entry['reason'] = 'not_listed'
        warnings.append(entry)
    return warnings


def recover(worker, job, media, models, device, audio, routing, rows, plan, folder, total, *, mode=None,
            unavailable=None, gap_guard=None):
    mode = MODE if mode is None else mode
    guard = GAP_GUARD if gap_guard is None else bool(gap_guard)
    if mode not in ('report', 'apply') or unavailable == 'off':
        return []
    started = monotonic()
    checks = plan['weak_checks'] = []
    evidence_list = plan['weak_evidence'] = []
    summary = plan['weak_speech'] = {'mode': mode, 'candidates': 0, 'checked': 0, 'applied': 0,
                                     'supported_report': 0, 'unresolved': 0, 'not_listed': 0, 'audio_seconds': 0.,
                                     'model_reads': 0, 'seconds': 0.}
    if guard:
        summary.update(gap_guard=True, gaps=0, gap_warnings=0)
        plan['gap_warnings'] = []
    gaps = []
    routing = routing or {}
    try:
        found = candidates(job, plan, routing, rows, total)
        if guard:
            extra, gaps = gap_candidates(job, plan, routing, rows, total, found)
            found = sorted([*found, *extra], key=lambda c: (
                'skip' in c, -(c['vad_overlap'] >= MIN_VAD_OVERLAP), -c['probability'], c['start']))
            summary['gaps'] = len(gaps)
        summary['candidates'] = len(found)

        def listed(item, status, reason):
            if len(checks) >= MAX_LISTED:
                summary['not_listed'] += 1
                return None
            entry = {'start': item['start'], 'end': item['end'], 'status': status, 'reason': reason,
                     'language': item['language'], 'reader': item['reader'].get('label'), 'mode': mode}
            for key in ('owner_start', 'owner_end', 'probability', 'vad_overlap', 'assigned', 'reads', 'origin',
                        'empty_reason', 'mild_vad', 'conflict_start', 'conflict_end'):
                if key in item:
                    entry[key] = item[key]
            checks.append(entry)
            return entry

        block = unavailable or _device_block(worker, models, device)
        if block is None:
            sources = {(job.get('language_map') or {}).get('audio_sha256'), plan.get('audio_sha256')}
            if routing.get('audio_sha256') is not None:
                sources.add(routing['audio_sha256'])
            if len(sources) != 1 or None in sources:
                block = 'audio_mismatch'
            elif found and any('skip' not in c for c in found):
                with Path(audio).open('rb') as source:
                    if hashlib.file_digest(source, 'sha256').hexdigest() not in sources:
                        block = 'audio_mismatch'
        remaining, budget_reason = budget(job, total)
        from speech_intervals import distribute, skip_selected
        stats = plan.setdefault('budgets', {})['weak'] = {}
        selected = distribute([f for f in found if 'skip' not in f], remaining, stats,
                              risk=lambda c:(c['vad_overlap'] >= MIN_VAD_OVERLAP, c['probability']), total=total)
        stats['excluded'] = [dict(start=i['start'], end=i['end'], language=i['language'], reason=i['skip'])
                             for i in found if 'skip' in i]
        selected_ids = {id(item) for item in selected}
        paused = False
        for item in [*selected, *(f for f in found if id(f) not in selected_ids)]:
            if 'skip' in item:
                listed(item, 'skipped', item['skip'])
                continue
            if block or paused:
                if id(item) in selected_ids:
                    skip_selected(stats, item, block or 'model_unavailable')
                listed(item, 'skipped', block or 'model_unavailable')
                continue
            if remaining <= 0:
                listed(item, 'skipped', budget_reason or 'budget')
                continue
            remaining -= 1
            job['_extra_checks'] = job.get('_extra_checks', 0) + 1
            summary['checked'] += 1
            stats['performed'] += 1
            index = summary['checked'] - 1
            status, reason, evidence = 'unresolved', 'check_failed', None
            try:
                status, reason, evidence = _check(worker, job, media, models, device, audio, rows, plan,
                                                  folder, index, item, mode, summary, guard)
            except (worker.JobCancelled, CloudRequestError):
                raise
            except GpuUnverified as error:
                reason = block = error.code
            except ModelPaused:
                reason, paused = 'model_unavailable', True
            except LanguagePackOff:
                reason = 'model_unavailable'
            except (ValueError, worker.SourceQualityError):
                reason = 'timing_or_source_invalid'
            except (OSError, RuntimeError):
                reason = 'check_failed'
            finally:
                models.release_whisper()
                models.release_qwen()
                worker.release_cloud_gpu_memory()
            stats['recovered'] += status == 'applied'
            if status in summary:
                summary[status] += 1
            entry = listed(item, status, reason)
            if entry is not None and evidence:
                if reason == 'witness_unavailable' and str(evidence.get('witness','')).startswith('piano_'):
                    entry['witness_reason'] = evidence['witness']
                evidence_list.append({'index': len(checks) - 1, **evidence})
    finally:
        if guard:
            plan['gap_warnings'] = _gap_warnings(gaps, checks)
            summary['gap_warnings'] = len(plan['gap_warnings'])
        summary['audio_seconds'] = round(summary['audio_seconds'], 3)
        summary['seconds'] = round(monotonic() - started, 2)
    return checks
