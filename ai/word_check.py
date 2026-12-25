from collections import Counter
from word_times import seconds as word_seconds
import gc
import hashlib
import math
from time import monotonic
import os
from pathlib import Path

from asr_consensus import normalized
from cloud_runtime import CloudRequestError
from region_routing import pcm_clip
from language_readers import READERS, GENERALIST
from specialist_reread import PROTECTED_KEYS, witness_allowed, _paused
from language_gaps import whisper_language
from source_vote import core, english_negation, vote_substitution
from meaning_guard import is_negation, meaning_change
from specialist_translation import language_code


def setting(name, allowed, default):
    value = os.getenv('SUBSYNQ_' + name, default)
    if value not in allowed:
        print(f'Ogiltigt värde för SUBSYNQ_{name}. Försöket är avstängt.', flush=True)
        return default
    return value


MODE = setting('WORD_CHECK', ('off', 'report', 'apply'), 'off')
READABLE = setting('READING_TIME', ('0', '1'), '1') == '1'
SV_REVIEW = setting('SV_REVIEW', ('0', '1'), '0') == '1'
# family, own validated times and the guarded single-word change. Default off. When active the
# word check applies (an explicit WORD_CHECK=report keeps the report mode for comparisons).
GUARD_MODE = setting('WORD_GUARD', ('0','1','off','report','apply'), 'off')
GUARD = GUARD_MODE in ('1','apply','report')
if GUARD:
    MODE = 'report' if 'report' in (MODE, GUARD_MODE) else 'apply'

# Acoustic families: one shared catalogue with the ordinary vote (app/model_families.py, E3/A09).
from model_families import FAMILIES, family  # noqa: E402  (re-exported)
NORWEGIAN = frozenset(('no', 'nb', 'nn', 'norwegian', 'bokmål', 'bokmal', 'nynorsk'))
RISK_ORDER = ('isolated', 'reply', 'conflict', 'language', 'edge', 'uncertain_word')
PER_TYPE = 2
SECTION = 180.

LOCAL_GPU = 'nvidia-cuda'
GPU_REASONS = ('device_unsupported', 'gpu_reader_unverified', 'gpu_witness_unverified', 'gpu_release_unconfirmed')


class GpuUnverified(RuntimeError):

    def __init__(self, code, message=None):
        super().__init__(message or code)
        self.code = code


def model_device(model):
    device = getattr(getattr(model, 'model', None), 'device', None)
    return device if isinstance(device, str) else None


def release_local(model):
    engine = getattr(model, 'model', None)
    try:
        engine.unload_model()
    except (AttributeError, RuntimeError):
        return False
    return getattr(engine, 'model_is_loaded', None) is False


def qwen_on_gpu(worker):
    health = worker.qwen_health()
    return isinstance(health, dict) and health.get('status') == 'ready' and health.get('device') == 'cuda'


def local_gpu_block(worker):
    if getattr(worker, 'NATIVE_CUDA_ENABLED', False) is not True:
        return 'device_unsupported'
    health = worker.gpu_health()
    if not isinstance(health, dict) or health.get('status') != 'ready' or health.get('device_id') != LOCAL_GPU:
        return 'gpu_reader_unverified'
    url = worker.QWEN_ASR_URL or ''
    if not url or url.startswith('https://') or worker.cloud_base_url():
        return 'gpu_witness_unverified'
    return None if qwen_on_gpu(worker) else 'gpu_witness_unverified'


def gpu_witness(worker, models, device, request, clip, *args):
    if device != LOCAL_GPU:
        return models.qwen(request, clip, *args)
    if not qwen_on_gpu(worker):
        raise GpuUnverified('gpu_witness_unverified', 'Qwen-vittnet körs inte på verifierad CUDA.')
    from model_response import InvalidResponse
    try:
        result = models.qwen(request, clip, *args)
    except InvalidResponse as error:
        raise GpuUnverified('gpu_witness_unverified', str(error)) from error
    stamped = result.get('device') if isinstance(result, dict) else None
    if (stamped is not None and stamped != 'cuda') or not qwen_on_gpu(worker):
        raise GpuUnverified('gpu_witness_unverified', 'Qwen-vittnets enhet kunde inte verifieras efter läsningen.')
    return result


def witness_whisper(worker, device):
    if device != LOCAL_GPU:
        if str(device).startswith('cloud-') and not worker.cloud_base_url():
            raise RuntimeError('Molnanslutning saknas för omläsning. Ingen lokal reserv används.')
        return worker.reread_whisper('large-v2')
    worker.require_active_model(model_id='whisper-large-v2')
    with worker.performance.stage('load', 'large-v2', 'loads'):
        return worker.native_whisper.load_model('large-v2', 'cuda')


def spoken_language(value):
    name = str(value or '').strip().lower()
    if name in NORWEGIAN:
        return 'no'
    return whisper_language(name) or (name if len(name) == 2 and name.isalpha() else None)


def choose_witness(worker, lang):
    if lang in NORWEGIAN:
        if os.getenv('SUBSYNQ_PIANO') != '1':
            return None, 'witness_disabled'
        try:
            import pianissimo_reader  # noqa: F401
        except ImportError:
            return None, 'witness_missing'
        return 'pianissimo', 'parakeet'
    if lang and lang in set((getattr(worker, 'QWEN_TO_WHISPER', None) or {}).values()):
        return 'qwen3-asr', 'qwen'
    return None, 'no_language_witness'


class WitnessUnavailable(RuntimeError):

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def gpu_job(device):
    return device == LOCAL_GPU or str(device or '').startswith('cloud-')


def read_witness(worker, job, models, device, name, clip, *, prepared=None):
    if name == 'pianissimo':
        import pianissimo_reader
        out = prepared if prepared is not None else pianissimo_reader.witness(worker, job, device, str(clip))
        if not isinstance(out, dict) or not out.get('text'):
            raise WitnessUnavailable(str((out or {}).get('reason') or 'empty') if isinstance(out, dict) else 'empty')
        stamped = str(out.get('device') or '')
        if gpu_job(device) and stamped != device:
            raise WitnessUnavailable('witness_device_mismatch')
        return dict(out, language=spoken_language(out.get('language')))
    if not worker.QWEN_ASR_ENABLED or not worker.QWEN_ASR_URL or _paused('qwen3-asr'):
        raise WitnessUnavailable('model_unavailable')
    request = worker.qwen_transcribe if name == 'qwen-timed' else worker.qwen_identify
    out = gpu_witness(worker, models, device, request, clip)
    out = out if isinstance(out, dict) else {}
    return dict(out, detected=out.get('language'), language=whisper_language(out.get('language')))


def _overlaps(item, start, end):
    return item.get('start', 0) < end and item.get('end', 0) > start


def guard_candidates(rows, routing):
    strict = routing.get('strict_speech')
    units = [u for u in routing.get('units') or () if isinstance(u, dict) and u.get('language')]
    ranked = []
    for i, row in enumerate(rows):
        if any(row.get(k) for k in PROTECTED_KEYS) or not row.get('asr_words') or not row.get('source_language'):
            continue
        a, b = row['start'], row['end']
        tokens = row['source'].split()
        if not .2 <= b-a <= 3 or not tokens:
            continue
        prev = rows[i-1] if i else None
        following = rows[i+1] if i+1 < len(rows) else None
        risks = set()
        if row.get('source_unclear') or row.get('pause_word_uncertain') or row.get('source_retry_fragment'):
            risks.add('conflict')
        local = {spoken_language(u['language']) for u in units if _overlaps(u, a, b)} - {None}
        lang = spoken_language(row['source_language'])
        sides = [spoken_language(r.get('source_language')) for r in (prev, following) if r]
        if (local and lang not in local) or (len(sides) == 2 and sides[0] == sides[1] and lang != sides[0]):
            risks.add('language')
        isolated = (not prev or a-prev['end'] > 3) and (not following or following['start']-b > 3)
        if isolated and strict and not any(_overlaps(s, a, b) for s in strict):
            risks.add('isolated')
        if (prev and 0 <= a-prev['end'] < .08) or (following and 0 <= following['start']-b < .08):
            risks.add('edge')
        if (prev and 0 <= a-prev['end'] <= 2 and len(prev['source'].split()) <= 3
                and sum(w[:1].isupper() for w in prev['source'].split()) >= 2):
            risks.add('reply')
        if any(isinstance(w,dict) and type(w.get('probability')) in (int,float) and w['probability'] < .5
               for w in row['asr_words']):
            risks.add('uncertain_word')
        if len(tokens) < 2:
            risks.discard('uncertain_word')
            risks.discard('reply')
        if risks:
            reason = min(risks, key=RISK_ORDER.index)
            ranked.append((RISK_ORDER.index(reason), i, reason))
    return sorted(ranked)


def select(ranked, rows, limit):
    sections = {}
    for item in ranked:
        sections.setdefault(int(rows[item[1]]['start']//SECTION), []).append(item)
    queues = sorted(sections.values(), key=lambda q: (q[0][0], rows[q[0][1]]['start']))
    chosen, used = [], Counter()
    while len(chosen) < limit and any(queues):
        progressed = False
        for queue in queues:
            while queue and used[queue[0][2]] >= PER_TYPE:
                queue.pop(0)
            if queue and len(chosen) < limit:
                item = queue.pop(0)
                used[item[2]] += 1
                chosen.append(item)
                progressed = True
        if not progressed:
            break
    return sorted(chosen, key=lambda item: rows[item[1]]['start'])


def guard_replacement(row, rows, evidence, other, witness, witness_family):
    text, lang, words = evidence
    old = row['source']
    if any(row.get(k) for k in PROTECTED_KEYS):
        return None, 'protected'
    if row.get('song') or row.get('music') or row.get('_word_music'):
        return None, 'music'
    if witness_family not in ('qwen','parakeet') or witness_family != family(witness):
        return None, 'same_family'
    if not text or not lang or other.get('language') != lang:
        return None, 'language_mismatch'
    language_change = spoken_language(row.get('source_language')) != lang
    if language_change and not other.get('timed_agreement'):
        return None, 'language_change'
    if normalized(text) != normalized(other.get('text') or ''):
        return None, 'disagreement'
    if normalized(text) == normalized(old):
        return None, 'unchanged'
    before, after = old.split(), text.split()
    asr = row.get('asr_words') or []
    if len(before) != len(after) or not words or len(words) != len(after) or len(asr) != len(after):
        return None, 'phrase_change'
    if normalized(' '.join(w['text'] for w in words)) != normalized(text):
        return None, 'timing'
    diff = [k for k, (x, y) in enumerate(zip(before, after)) if core(x) != core(y)]
    if len(diff) != 1:
        # A phrase needs two matching sets of fresh times, preserved outer anchors
        # and a single contiguous internal edit. Never infer inserted word times.
        if (not other.get('timed_agreement') or not diff or min(diff)==0 or max(diff)==len(before)-1
                or diff != list(range(diff[0],diff[-1]+1)) or len(diff)>2):
            return None, 'phrase_change'
    k = diff[0]
    if len(before)<2 or (k==0 and (before[k][:1].isupper() or after[k][:1].isupper())):
        return None, 'semantic_hazard'
    for token in [tok for j in diff for tok in (before[j],after[j])]:
        if (any(c.isdigit() for c in token) or english_negation(token) or core(token) in NEGATIONS
                or is_negation(token) or (k and token[:1].isupper())):
            return None, 'semantic_hazard'
    if any(t[:1].isupper() for t in before[1:]+after[1:]) or any(any(c.isdigit() for c in t) for t in after):
        return None, 'semantic_hazard'
    if any(normalized(text) == normalized(r['source']) for r in rows if r is not row):
        return None, 'duplicate'
    if (abs(words[0]['start']-row['start']) > .20 or abs(words[-1]['end']-row['end']) > .20
            or any(r is not row and r['start'] < row['end'] and r['end'] > row['start'] for r in rows)):
        return None, 'timing'
    for j in diff:
        new, ref = words[j], asr[j]
        middle = (new['start']+new['end'])/2
        if not (row['start']-.00001 <= ref['start'] < ref['end'] <= row['end']+.00001
                and row['start']-.00001 <= new['start'] < new['end'] <= row['end']+.00001
                and ref['start'] <= middle <= ref['end'] and new['start'] < ref['end'] and new['end'] > ref['start']):
            return None, 'timing'
    if any(not (row['start']-.00001 <= w['start'] < w['end'] <= row['end']+.00001) or (j and words[j-1]['end'] > w['start']) for j, w in enumerate(words)):
        return None, 'timing'
    if meaning_change(old, text, row.get('source_language')):
        return None, 'semantic_hazard'        # E3/A09: the shared meaning check, also for an agreeing phrase
    timed = [dict(w, text=t) for w, t in zip(words, after)]
    return dict(source=text, asr_words=timed, source_reader='whisper-large-v2',
                source_language=lang if language_change else row['source_language'],
                asr_source_sha256=hashlib.sha256(text.encode()).hexdigest(),
                word_evidence={'before': old, 'readers': ['whisper-large-v2', witness],
                               'families': ['whisper', witness_family], 'position': k, 'positions':diff,
                               'times': 'whisper-large-v2'}), None


NEGATIONS = frozenset("ikke inte nej nei ingen inga inget ingenting aldri aldrig no not never none without "
                      "only ei eit inkje".split())


def fingerprint(row):
    return hashlib.sha256(repr((row['start'], row['end'], row.get('source_language'),
                                row.get('source_reader'), row['source'])).encode()).hexdigest()


def candidates(rows, routing):
    strict = routing.get('strict_speech')
    ranked = []
    for i, row in enumerate(rows):
        if any(row.get(k) for k in PROTECTED_KEYS) or not row.get('asr_words'):
            continue
        a, b = row['start'], row['end']
        if not .3 <= b-a <= 3 or not row.get('source_language') or len(row['source'].split()) < 2:
            continue
        prev = rows[i-1] if i else None
        following = rows[i+1] if i+1 < len(rows) else None
        isolated = (not prev or a-prev['end'] > 3) and (not following or following['start']-b > 3)
        address = (prev and 0 <= a-prev['end'] <= 2 and len(prev['source'].split()) <= 3
                   and sum(w[:1].isupper() for w in prev['source'].split()) >= 2)
        if isolated and strict and not any(s['start'] < b and s['end'] > a for s in strict):
            ranked.append((0, i, 'isolated'))
        elif address:
            ranked.append((1, i, 'reply'))
        elif row.get('source_unclear') or row.get('pause_word_uncertain') or row.get('source_retry_fragment'):
            ranked.append((2, i, 'conflict'))
    return sorted(ranked)


def measured_words(segment, start, end, offset):
    words = []
    weak = False
    for w in segment.words or []:
        a, b = offset + word_seconds(w.start), offset + word_seconds(w.end)
        if not (start <= a < b <= end and (not words or words[-1]['end'] <= a)):
            return [], 'word_bounds'
        score = getattr(w, 'probability', None)
        if score is None or not .5 <= score <= 1:
            weak = True
        words.append(dict(text=w.word.strip(), start=a, end=b))
    if not words:
        return [], 'word_times_missing'
    return words, 'word_confidence' if weak else None


def aligned(segment, start, end, offset):
    words, reason = measured_words(segment, start, end, offset)
    return [] if reason else words


def replacement(row, rows, evidence, qwen):
    text, lang, words = evidence
    old = row['source']
    if (not text or not language_code(lang) or lang != whisper_language(qwen.get('language'))
            or normalized(text) != normalized(qwen.get('text') or '')
            or normalized(text) == normalized(old) or not words
            or len(words) != len(text.split()) or normalized(' '.join(w['text'] for w in words)) != normalized(text)
            or any(row.get(k) for k in PROTECTED_KEYS)):
        return None
    if row['source_language'] != lang and lang != 'en':
        return None
    # Prefer abstention on semantic hazards, even with agreeing readers.
    protected = set("ikke inte nej nei ingen inga inget aldri aldrig no not never none without only".split())
    def anchors(s):
        return Counter(core(w) for i,w in enumerate(s.split()) if core(w) in protected or english_negation(w) or is_negation(w)
                       or any(c.isdigit() for c in w) or (i and w[:1].isupper() and s == old))
    if anchors(old) != anchors(text) or meaning_change(old, text, row.get('source_language')) or any(t[:1].isupper() for t in old.split()[1:]):
        return None
    other = [r['source'] for r in rows if r is not row]
    if len(old.split()) == len(text.split()):
        voted, _ = vote_substitution(old, [dict(name='v2', text=text, confidence=.6),
                                          dict(name='qwen', text=qwen['text'], confidence=.5)], other, language=lang)
        if not voted or len(row['asr_words']) != len(words):
            return None
        text = voted
    else:
        # Restrict phrase edits to a single internal token with two preserved anchors.
        before, after = [list(map(core, s.split())) for s in (old, text)]
        small, large = sorted((before, after), key=len)
        if (lang != 'en' or lang != row['source_language'] or min(len(before), len(after)) < 3
                or abs(len(before)-len(after)) != 1 or before[0] != after[0] or before[-1] != after[-1]
                or not any(small == large[:k] + large[k+1:] for k in range(1, len(large)-1))
                or any(normalized(text) == normalized(s) for s in other)):
            return None
    if (abs(words[0]['start']-row['start']) > .20 or abs(words[-1]['end']-row['end']) > .20
            or any(r is not row and r['start'] < row['end'] and r['end'] > row['start'] for r in rows)):
        return None
    timed = [dict(w, text=t) for w,t in zip(words, text.split())]
    return dict(source=text, asr_words=timed, source_reader='whisper-large-v2', source_language=lang,
                asr_source_sha256=hashlib.sha256(text.encode()).hexdigest(),
                word_evidence={'before':old, 'readers':['whisper-large-v2','qwen3-asr']})


def block_reason(worker, device):
    if getattr(worker, 'STANDARD_PIPELINE', False) is not True:
        return 'off'
    if not worker.REREAD_ENABLED or not worker.SECOND_READER_ENABLED or not worker.SOURCE_VOTE_ENABLED:
        return 'no_independent_reader'
    if not worker.QWEN_ASR_ENABLED or not worker.QWEN_ASR_URL:
        if not ((GUARD or os.getenv('SUBSYNQ_GAP_GUARD') in ('1','apply','report')) and device == 'cpu' and not worker.cloud_base_url() and os.getenv('SUBSYNQ_PIANO') == '1'):
            return 'model_unavailable'
    if worker.review_paused():
        return 'paused'
    if device == LOCAL_GPU:
        reason = local_gpu_block(worker)
        if reason:
            return reason
    elif witness_allowed(worker, device):
        return 'device_unsupported'
    base = worker.cloud_base_url()
    if (bool(base) != device.startswith('cloud-') or (base and worker.QWEN_ASR_URL != base+'/qwen')
            or (not base and (worker.QWEN_ASR_URL or '').startswith('https://'))):
        raise RuntimeError('Fel anslutning för ordkontrollens valda enhet.')
    return None


def allowed(worker, device):
    return block_reason(worker, device) is None


def _skip(checks, status, code):
    for rec in checks or ():
        if rec.get('status') in ('not_read', 'unconfirmed'):
            rec['risk'] = rec.get('risk', rec.get('reason'))
            rec.update(status=status, reason=code)


def prepare(worker, job, device, audio, rows, plan, folder, total):
    if MODE == 'off':
        return
    # A state that changes between the two calls still counts as unavailable.
    blocked = None if allowed(worker, device) else (block_reason(worker, device) or 'unavailable')
    if blocked == 'off':
        return
    routing = job.get('language_routing') or {}
    if not plan.get('audio_sha256') or routing.get('audio_sha256') != plan['audio_sha256']:
        if not GUARD:
            return
        blocked = 'audio_mismatch'
    limit = min(2*math.ceil(total/180), 8-job.get('_extra_checks', 0))
    ranked = [item for item in (guard_candidates if GUARD else candidates)(rows, routing) if not any(
        c['start'] < rows[item[1]]['end'] and rows[item[1]]['start'] < c['end']
        for c in plan.get('weak_checks', []))]
    if GUARD:
        chosen = select(ranked, rows, max(limit, 0))
        plan['word_skipped'] = len(ranked)-len(chosen)
        plan['word_unchecked'] = [dict(id=rows[i].get('id'),status='skipped',start=rows[i]['start'], end=rows[i]['end'], risk=reason,
                                       reason='budget' if limit > 0 else 'budget_exhausted')
                                  for item in ranked if item not in chosen for _, i, reason in (item,)][:128]
        ranked, limit = chosen, len(chosen)
    else:
        plan['word_skipped'] = max(0, len(ranked)-limit)
    if not ranked or limit <= 0:
        return
    if blocked:
        # Visible in the quality view; nothing is read and no check budget is used.
        plan['word_summary'] = dict(mode=MODE, model_reads=0, audio_seconds=0., unavailable=blocked)
        plan['word_checks'] = [dict(start=rows[i]['start'], end=rows[i]['end'], risk=reason,
                                    reason=blocked, status='skipped') for _, i, reason in ranked[:limit]]
        return
    with Path(audio).open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != plan['audio_sha256']:
            plan['word_skipped'] = plan.get('word_skipped',0) + len(ranked)
            if GUARD:
                plan['word_checks'] = [dict(start=rows[i]['start'],end=rows[i]['end'],id=rows[i].get('id'),
                                             reason='audio_mismatch',status='skipped') for _,i,_ in ranked]
            return
    stats = plan['word_summary'] = dict(mode=MODE, model_reads=0, audio_seconds=0.)
    checks = plan['word_checks'] = []
    work = []
    for _, i, reason in ranked[:limit]:
        row = rows[i]
        rec = dict(start=row['start'], end=row['end'], reason=reason, status='not_read')
        if GUARD:
            rec.update(id=row.get('id'))
            from weak_speech import _music
            if _music(routing, row['start'], row['end']):
                rec['music'] = True
        checks.append(rec)
        job['_extra_checks'] = job.get('_extra_checks', 0)+1
        clip = Path(folder)/f'word-check-{i}.wav'
        start = max(0., row['start']-.3, rows[i-1]['end'] if i else 0.)
        end = min(total, row['end']+.3, rows[i+1]['start'] if i+1 < len(rows) else total)
        if start > row['start'] or end < row['end']:
            rec['status'] = 'overlap'
            continue
        offset, stop = pcm_clip(audio, clip, start, end)
        rec.update(window=[offset, stop], reads=0)
        if GUARD:
            rec['clip_sha256'] = hashlib.sha256(clip.read_bytes()).hexdigest()
        work.append((fingerprint(row), str(clip), rec))
    job['_word_clips'] = work


def pending(job):
    return MODE != 'off' and bool(job.get('_word_clips'))


def run(worker, job, models, device, rows, plan, second_state, *, shared=False):
    clips = job.pop('_word_clips', [])
    if not clips or MODE == 'off':
        return
    if not allowed(worker, device):
        blocked = block_reason(worker, device) or 'unavailable'
        if blocked != 'off':
            _skip(plan.get('word_checks'), 'skipped', blocked)
        return
    by_key = {fingerprint(r):r for r in rows if not any(r.get(k) for k in PROTECTED_KEYS)}
    work = [(Path(path), by_key[key], rec) for key,path,rec in clips if key in by_key]
    if GUARD:
        valid = []
        for clip, row, rec in work:
            if (not clip.is_file() or rec.get('clip_sha256') != hashlib.sha256(clip.read_bytes()).hexdigest()
                    or not plan.get('audio_sha256') or plan['audio_sha256'] != (job.get('language_routing') or {}).get('audio_sha256')):
                rec.update(status='skipped',reason='audio_mismatch')
            else:
                valid.append((clip,row,rec))
        work = valid
    if not work:
        return
    started = monotonic()
    stats = plan['word_summary']
    checks = plan['word_checks']
    base = worker.cloud_base_url()
    if _paused('whisper-large-v2') or (not GUARD and _paused('qwen3-asr')):
        for rec in checks:
            rec['status'] = 'paused'
        return
    worker.check_cancelled(job['id'])
    models.close()
    pending = []
    diagnostic_times = {}
    model = None
    try:
        completed = False
        try:
            model = second_state.pop('model', None)
            if model is not None and device == LOCAL_GPU and model_device(model) != 'cuda':
                release_local(model)
                model = None
            if model is None:
                if base and worker.release_cloud_gpu_memory() is None:
                    raise RuntimeError('Molnets avlastning kunde inte bekräftas före ordkontrollen.')
                model = witness_whisper(worker, device)
            if device == LOCAL_GPU and model_device(model) != 'cuda':
                raise GpuUnverified('gpu_reader_unverified', 'Whisper large-v2 rapporterar inte CUDA.')
            for clip, row, rec in work:
                start, end = rec['window']
                attempts = [(clip, start, end)]
                previous = None
                for path, left, right in attempts:
                    worker.check_cancelled(job['id'])
                    rec['reads'] += 1
                    stats['model_reads'] += 1
                    stats['audio_seconds'] += right-left
                    digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
                    from model_checks import guard
                    guard(worker, model_id='whisper-large-v2')
                    segments, info = model.transcribe(str(path), language=None, beam_size=5, temperature=0,
                                                      condition_on_previous_text=False, word_timestamps=True)
                    segments = list(segments)
                    rec['status'] = 'unconfirmed'
                    if len(segments) != 1 or (getattr(info, 'language_probability', 0) or 0) < .75:
                        break
                    seg, lang = segments[0], info.language
                    rec['language'] = lang
                    if GUARD:
                        witness, fam = choose_witness(worker, lang)
                        if witness is None:
                            rec.update(status='unsupported', witness_reason=fam)
                            break
                        rec.update(witness=witness, witness_family=fam)
                    elif lang not in worker.QWEN_TO_WHISPER.values():
                        rec['status'] = 'unsupported'
                        break
                    observed = (lang, normalized(seg.text))
                    if not observed[1] or previous and observed != previous:
                        rec['status'] = 'unstable'
                        if GUARD and previous and observed[1]:
                            if previous[0] != lang:
                                rec['decision'] = 'varying_language'
                            elif spoken_language(row.get('source_language')) != lang:
                                rec['decision'] = 'unstable_language_change'
                            else:
                                rec['decision'] = 'varying_words'
                        break
                    measured, issue = measured_words(seg, row['start'], row['end'], left)
                    words = [] if issue else measured
                    if GUARD and issue:
                        rec['measurement'] = issue
                    # A stable switch can merit diagnosis even if the word times fail.
                    if words or (previous and row['source_language'] != lang):
                        from specialist_reread import witness_validation
                        rec['validation'] = witness_validation(model, info, device, path, seg.text, digest)
                        rec['witness_window'] = [left,right]
                        if GUARD and not words and measured and previous:
                            # Only pass a complete, stable hypothesis to the timing diagnostic.
                            if normalized(' '.join(t['text'] for t in measured)) == observed[1]:
                                diagnostic_times[path] = measured
                        pending.append((path, row, rec, (seg.text.strip(), lang, words)))
                        break
                    if previous or (start == row['start'] and end == row['end']):
                        break
                    # An unhinted, tighter crop may clarify the word boundaries.
                    # Require the same language and words across both attempts.
                    exact = clip.with_suffix('.exact.wav')
                    a,b = pcm_clip(clip, exact, row['start']-start, row['end']-start)
                    attempts.append((exact,round(start+a,6),round(start+b,6)))
                    previous = observed
            completed = True
        finally:
            if model is not None:
                # Local GPU: the engine must confirm the release before Qwen may load.
                released = release_local(model) if device == LOCAL_GPU else True
                model = None
                gc.collect()
                worker.trim_cpu_allocator()
                if not released and completed:
                    raise GpuUnverified('gpu_release_unconfirmed', 'Whisper large-v2 frigjordes inte från GPU:n.')
                if base and worker.release_cloud_gpu_memory() is None:
                    raise RuntimeError('Molnets Whisper kunde inte avlastas före Qwen.')
        piano = [clip for clip,_,rec,_ in pending if GUARD and rec.get('witness')=='pianissimo']
        prepared = {}
        if piano:
            import pianissimo_reader
            prepared = dict(zip(piano, pianissimo_reader.batch(worker,job,device,piano),strict=True))
        for clip, row, rec, evidence in pending:
            worker.check_cancelled(job['id'])
            rec['reads'] += 1
            stats['model_reads'] += 1
            a, b = rec['witness_window']
            stats['audio_seconds'] += b-a
            if GUARD:
                guarded(worker, job, models, device, rows, row, rec, clip, evidence, prepared=prepared.get(clip),
                        diagnostic=diagnostic_times.get(clip))
                continue
            other = gpu_witness(worker, models, device, worker.qwen_identify, clip)
            if not evidence[2]:
                if (whisper_language(other.get('language')) == evidence[1]
                        and normalized(evidence[0]) == normalized(other.get('text') or '')):
                    rec['status'] = 'timing_uncertain'
                elif other.get('text'):
                    rec['status'] = 'disagreement'
                continue
            if other.get('text') and normalized(evidence[0]) != normalized(other['text']):
                rec['status'] = 'disagreement'
            proposal = replacement(row, rows, evidence, other)
            if proposal:
                rec['status'] = 'candidate'
                if MODE == 'apply':
                    save_proposal(job, row, proposal, rec, device, other)
            elif (evidence[1] == row['source_language']
                  and normalized(evidence[0]) == normalized(other.get('text') or '') == normalized(row['source'])
                  and whisper_language(other.get('language')) == evidence[1]):
                rec['status'] = 'confirmed'
    except (worker.JobCancelled, CloudRequestError):
        raise
    except GpuUnverified as error:
        _skip(checks, 'unavailable', error.code)
    except (OSError, ValueError, RuntimeError):
        for rec in checks:
            if rec['status'] in ('not_read', 'unconfirmed'):
                rec['status'] = 'unavailable'
    finally:
        stats['seconds'] = round(monotonic()-started, 2)
        stats['audio_seconds'] = round(stats['audio_seconds'], 3)
        if not shared:
            models.release_qwen()


def guarded(worker, job, models, device, rows, row, rec, clip, evidence, *, prepared=None, diagnostic=None):
    rec['proposal_language'] = evidence[1]
    if evidence[2] or os.getenv('SUBSYNQ_WORD_TIMING') != '1':
        diagnostic = None
    try:
        timed = (rec['witness']=='qwen3-asr' and bool(evidence[2] or diagnostic) and
                 (evidence[1]!=spoken_language(row.get('source_language')) or
                  sum(core(a)!=core(b) for a,b in zip(row['source'].split(),evidence[0].split()))>1))
        if timed and diagnostic and _paused('qwen3-aligner'):
            timed = False
            rec['decision'] = 'aligner_paused'
        other = read_witness(worker, job, models, device, 'qwen-timed' if timed else rec['witness'],
                             clip, prepared=prepared)
        if timed:
            from short_gaps import supported_words
            left,right = rec['witness_window']
            region = dict(owner_start=row['start'],owner_end=row['end'],start=left,end=right,language=evidence[1])
            primary = evidence[2] or diagnostic
            complete = len(other.get('items') or []) == len(primary) and not other.get('skipped_alignment')
            # Preserve the existing in-row comparison for strong readings. Only
            # the optional diagnostic requires a full, unfragmented witness.
            other['timed_agreement'] = bool((not diagnostic or complete) and supported_words([{'asr_words':primary}],
                dict(other,language=other.get('detected')), region))
            if not other['timed_agreement'] and other.get('language') == evidence[1] and (
                    normalized(evidence[0]) == normalized(other.get('text') or '')):
                rec['decision'] = 'times_disagree' if complete else 'times_incomplete'
    except WitnessUnavailable as error:
        rec.update(status='witness_unavailable', witness_reason=error.code)
        return
    same_text = normalized(evidence[0]) == normalized(other.get('text') or '')
    if not evidence[2]:
        if other.get('language') == evidence[1] and same_text:
            rec['status'] = 'timing_uncertain'
            if diagnostic and timed and other.get('timed_agreement'):
                rec['decision'] = 'matched_times_low_confidence'
            elif 'measurement' in rec:
                rec.setdefault('decision', rec['measurement'])
        elif other.get('text'):
            rec['status'] = 'disagreement'
        return
    if other.get('text') and not same_text:
        rec['status'] = 'disagreement'
    if rec.get('music'):
        rec.update(status='not_applied', decision='music')
        return
    proposal, why = guard_replacement(row, rows, evidence, other, rec['witness'], rec['witness_family'])
    if proposal:
        rec['status'] = 'candidate'
        if MODE == 'apply':
            save_proposal(job, row, proposal, rec, device, other, timed=timed)
        return
    if why != 'language_change' or rec.get('decision') not in ('times_incomplete', 'times_disagree'):
        rec['decision'] = why
    if rec.get('status') == 'unconfirmed' and why != 'unchanged':
        rec['status'] = 'not_applied'
    if (evidence[1] == spoken_language(row['source_language']) and other.get('language') == evidence[1]
            and same_text and normalized(evidence[0]) == normalized(row['source'])):
        rec['status'] = 'confirmed'


def save_proposal(job, row, proposal, record, device, other, *, timed=False):
    from model_families import verified_vote
    record['verified_support'] = verified_vote(
        row.get('source_reader'), proposal.get('source_language') or row.get('source_language'), device,
        dict(name='whisper-large-v2', validation=record.get('validation')),
        dict(other, name=record.get('witness', 'qwen3-asr')), timed=timed,
        original_language=row.get('source_language'))
    job.setdefault('_word_proposals', {})[fingerprint(row)] = (proposal, record)


def apply(job, rows, reviewed):
    proposals = job.pop('_word_proposals', {})
    if MODE != 'apply':
        return []
    changed = []
    for row in rows:
        item = proposals.get(fingerprint(row))
        if item and (row['id'] in reviewed or any(row.get(k) for k in PROTECTED_KEYS)):
            item[1]['status'] = 'not_applied'
        elif item and GUARD and any(r is not row and r['start'] < row['end'] and r['end'] > row['start']
                                    for r in rows):
            item[1].update(status='not_applied', decision='overlap')
        elif item and (item[1].get('verified_support') or {}).get('mode') != 'verified':
            item[1].update(status='report_only', decision='unverified_support')
        elif item:
            result, record = item
            row.update(result)
            if GUARD:
                # Translation, neighbour context and review of this row are stale after the change.
                row['word_invalidated'] = True
                record['applied_text'] = result['source']
            record['status'] = 'applied'
            changed.append(row['id'])
    for proposal, record in proposals.values():
        if record['status'] == 'candidate':
            record['status'] = 'not_applied'
    if GUARD and changed:
        job.pop('_repair_comparison_cache', None)
        for i, row in enumerate(rows):
            if any(r['id'] in changed for r in rows[max(0,i-1):i+2]):
                job.get('_standard_translation_languages', {}).pop(row['id'], None)
                row.pop('translation_context', None)
    return changed


def unresolved(job, rows):
    if MODE != 'apply':
        return set()
    intervals = {(c['start'],c['end']) for c in (job.get('language_reader_plan') or {}).get('word_checks', ())
                 if c['status'] in ('disagreement','not_applied','unstable','timing_uncertain')}
    return {r['id'] for r in rows if (r['start'], r['end']) in intervals and not r.get('word_evidence')}
