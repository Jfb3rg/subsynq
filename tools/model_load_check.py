"""Model load check for SubSynq."""
import json
from pathlib import Path
import re
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import job_performance

MATCH = ('pcm', 'track', 'map', 'cache', 'device', 'models', 'threads', 'precision')
QUALITY = ('words', 'languages', 'ids', 'support', 'times', 'decisions', 'repairs',
           'translation', 'display_times')
TRIALS = ('meter', 'defer_hit', 'defer_miss', 'text', 'nb', 'parakeet', 'qwen', 'combined')


PAIRS = {'558/559': ('0.8.558', '0.8.559'),
         '559/560': ('0.8.559', '0.8.560'),
         '560/560': ('0.8.560', '0.8.560'),
         '559/561': ('0.8.559', '0.8.561'),
         '560/561': ('0.8.560', '0.8.561'),
         '561/561': ('0.8.561', '0.8.561'),
         '561/562': ('0.8.561', '0.8.562'),
         '562/562': ('0.8.562', '0.8.562')}
CROSS_VERSION = ('559/560', '559/561', '560/561', '561/562')

NEW_PAIRS = ('561/562', '562/562')
# Versions whose records carry the verification flag; older records lack it and count as '0'.
VERIFY_VERSIONS = ('0.8.561', '0.8.562', '0.8.572', '0.8.573', '0.8.574', '0.8.575', '0.8.576', '0.8.577', '0.8.578', '0.8.579')
# Versions whose records must carry the token count flag; older records must not.
TOKEN_VERSIONS = ('0.8.562',)

# The first value is the ordinary path. Unknown keys or values are rejected, never defaulted.
VERIFY = 'SUBSYNQ_VERIFY_INPUT'
SETTINGS = {
    VERIFY: ('0', '1'),
    'SUBSYNQ_TRANSLATION_CONTEXT': ('0', '8192'),
    'SUBSYNQ_FINAL_CONTEXT': ('0', '8192'),
    'SUBSYNQ_CPU_GEMMA_CTX': ('0', '12288'),
    'SUBSYNQ_BATCH': ('0', '512', '1024'),
    'SUBSYNQ_LLM_SPEED': ('0', 'report', 'apply'),
    'SUBSYNQ_REUSE_NB': ('0', 'gap', 'retry', 'both'),
    'SUBSYNQ_REUSE_PARAKEET': ('0', '1'),
    'SUBSYNQ_DEFER_PRIMARY': ('0', '1'),
}
# Values that count as "variant off". LLM_SPEED=report only logs beside the old rule.
OFF = {key: ('0', 'report') if key == 'SUBSYNQ_LLM_SPEED' else ('0',) for key in SETTINGS}
OFF[VERIFY] = ('0', '1')

# diagnostic: it is never "off" and only allowed in B of 'token_shadow', which never passes.
# 'exact' steers and is only valid together with the full SUBSYNQ_CPU_GEMMA_CTX=12288.
TOKEN_COUNT = 'SUBSYNQ_TOKEN_COUNT'
SETTINGS_562 = dict(SETTINGS, **{TOKEN_COUNT: ('0', 'shadow', 'exact')})
OFF[TOKEN_COUNT] = ('0',)
COUNTS = ('count_exact', 'count_unknown', 'count_mismatch')
# The three context trials are mutually exclusive.
CONTEXTS = ('SUBSYNQ_TRANSLATION_CONTEXT', 'SUBSYNQ_FINAL_CONTEXT', 'SUBSYNQ_CPU_GEMMA_CTX')
# Settings that change the text engine's requests; any of them on needs engine evidence.
TEXT_KEYS = CONTEXTS + ('SUBSYNQ_BATCH',)

TRIALS_560 = {
    'translation_context': ('SUBSYNQ_TRANSLATION_CONTEXT', ('8192',), True),
    'final_context': ('SUBSYNQ_FINAL_CONTEXT', ('8192',), True),
    'gemma_ctx': ('SUBSYNQ_CPU_GEMMA_CTX', ('12288',), True),
    'speed': ('SUBSYNQ_LLM_SPEED', ('apply',), True),
    'nb_gap': ('SUBSYNQ_REUSE_NB', ('gap',), False),
    'nb_retry': ('SUBSYNQ_REUSE_NB', ('retry',), False),
    'nb_both': ('SUBSYNQ_REUSE_NB', ('both',), False),
    'parakeet': ('SUBSYNQ_REUSE_PARAKEET', ('1',), False),
    'defer_hit': ('SUBSYNQ_DEFER_PRIMARY', ('1',), False),
    'defer_miss': ('SUBSYNQ_DEFER_PRIMARY', ('1',), False),
    'combined': (None, None, None),
}

# that change together, with one tuple of accepted B values per key.
TRIALS_562 = dict(TRIALS_560, **{
    'gemma_exact': (('SUBSYNQ_CPU_GEMMA_CTX', TOKEN_COUNT), (('12288',), ('exact',)), True),
    'token_shadow': (TOKEN_COUNT, ('shadow',), True),
})
DIAGNOSTIC = ('token_shadow',)  # reported, never approved

TRIALS_559_560 = ('baseline', 'candidate')
ENGINE_REASONS = ('cold', 'context', 'release', 'speed', 'switch', 'memory', 'error', 'other', 'unknown')
ENGINE_KEYS = frozenset(('schema', 'engine', 'version', 'job_id', 'attempt', 'device', 'model', 'revision',
                         'coverage', 'starts', 'cleanup'))
COVERAGE_KEYS = frozenset(('started_before_first_load', 'ended_after_cleanup', 'complete', 'gaps', 'end_ms'))
START_KEYS = frozenset(('seq', 'at_ms', 'generation', 'instance', 'status', 'reason',
                        'ctx_requested', 'ctx_effective', 'batch', 'ubatch'))
CLEANUP_KEYS = frozenset(('confirmed', 'active_models_after', 'at_ms'))
MAX_STARTS = 64
MAX_CTX = 262144
TOKEN = re.compile(r'[A-Za-z0-9_-]{1,64}')
MODEL = re.compile(r'[a-z0-9][a-z0-9._:/-]{0,63}')
REVISION = re.compile(r'[0-9a-f]{12,64}')
SHA256 = re.compile(r'[0-9a-f]{64}')
# Fixed codes that the command line may print in the new modes; anything else stays 'invalid_input'.
CODES = frozenset(('pair', 'series', 'order', 'version', 'unmatched', 'mixed_series', 'settings', 'engine',
                   'engine_coverage', 'engine_conflict', 'missing_input', 'size', 'attempt', 'cleanup',
                   'coverage', 'observation', 'incomplete_quality', 'milestones', 'lock'))


def read(root, name, limit):
    path = root / name
    if root.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError('missing_input')
    with path.open('rb') as stream:
        raw = stream.read(limit+1)
    if not raw or len(raw) > limit:
        raise ValueError('size')
    return raw


def nonnegative(x):
    return type(x) is int and x >= 0


def _load(root, *, allow_stop=False):
    data = json.loads(read(root, 'report.json', job_performance.LIMIT))
    job_performance.validate(data)
    if data['schema'] != 2 or len(data['attempts']) != 1:
        raise ValueError('attempt')
    a = data['attempts'][0]
    m = a['metrics']
    stopped = allow_stop and a['outcome'] == 'quality_failed'
    if (not (stopped or a['outcome'] == 'completed') or a['cleanup'] not in ('confirmed', 'unused')
            or m.get('metrics_dropped') or a['memory'].get('oom_kill')):
        raise ValueError('cleanup')
    meta = json.loads(read(root, 'trial.json', 65536))
    if (not isinstance(meta, dict) or not all(meta.get(k) for k in MATCH if k != 'track')
            or not nonnegative(meta.get('track')) or meta['device'] != a['device']
            or meta['cache'] not in ('cold', 'warm', 'first', 'repeat') or meta.get('automatic_quality') is not True
            or meta.get('memory_ok') is not True or meta.get('restarted') is not False
            or meta.get('active_after') is not False or not nonnegative(meta.get('observed_ms'))
            or meta['observed_ms'] < 45000):
        raise ValueError('coverage')
    watch = json.loads(read(root, 'watch.json', 65536))
    if (watch.get('complete') is not True or watch.get('observed_ms') != meta['observed_ms']
            or not nonnegative(watch.get('samples')) or watch['samples'] < 46
            or not nonnegative(watch.get('min_available_bytes')) or not watch['min_available_bytes']
            or not isinstance(watch.get('owners'), dict) or 'worker' not in watch['owners']):
        raise ValueError('observation')
    for role, status in watch['owners'].items():
        if (role not in ('web','engine','service','worker') or status.get('missing')
                or not nonnegative(status.get('final_children')) or not nonnegative(status.get('initial_children'))
                or status['final_children'] > status['initial_children']
                or not nonnegative(status.get('final_rss_sum_bytes')) or not status['final_rss_sum_bytes']):
            raise ValueError('observation')
    quality = json.loads(read(root, 'quality.json', 32*1024**2))
    if not all(isinstance(quality.get(k), list) for k in QUALITY) or not all(
            quality[k] for k in (('words','ids','times') if stopped else ('words','ids','times','translation','display_times'))):
        raise ValueError('incomplete_quality')
    if stopped:
        if (not quality.get('stop_reason') or not SHA256.fullmatch(quality.get('previous_srt_sha256',''))
                or quality['previous_srt_sha256'] != quality.get('final_srt_sha256') or 'srt_ms' in m
                or (root/'output.srt').exists()):
            raise ValueError('incomplete_quality')
        return meta, quality, None, a, data['version'], data, watch
    srt = read(root, 'output.srt', 16*1024**2)
    if b'-->' not in srt or not 0 < m['raw_ms'] <= m['srt_ms'] <= a['elapsed_ms']:
        raise ValueError('milestones')
    return meta, quality, srt, a, data['version'], data, watch


def load(root):
    return _load(root)[:5]


def check(trial, pairs, pair='558/559'):
    if pair in PAIRS_573:
        return check573(pair,trial,pairs)
    if pair != '558/559':
        return check560(pair, trial, pairs)
    if trial not in TRIALS or len(pairs) < 3:
        raise ValueError('series')
    times = {key: [] for key in ('raw', 'srt', 'elapsed', 'text')}
    device_cache = None
    errors = set()
    for i, folder in enumerate(pairs):
        if folder.is_symlink() or read(folder, 'order.txt', 8).strip() != (b'BA' if i % 2 else b'AB'):
            raise ValueError('order')
        x, y = (load(folder / name) for name in ('A','B'))
        if x[-1] != '0.8.558' or y[-1] != '0.8.559':
            raise ValueError('version')
        if any(x[0][key] != y[0][key] for key in MATCH):
            raise ValueError('unmatched')
        signature = tuple(x[0][k] for k in MATCH)
        if device_cache is None:
            device_cache = signature
        if signature != device_cache:
            raise ValueError('mixed_series')
        if x[1] != y[1] or x[2] != y[2]:
            errors.add('quality')
        a, b = x[3], y[3]
        ma, mb = (z['metrics'] for z in (a, b))
        if trial in ('nb', 'parakeet', 'qwen', 'defer_hit'):
            field = 'large_v3_loads' if trial == 'defer_hit' else {
                'nb':'nb_whisper_loads','parakeet':'svc_parakeet_parakeet_loads','qwen':'svc_qwen_asr_loads'}[trial]
            if ma[field] <= mb[field]:
                errors.add('starts')
        if trial in ('defer_hit','defer_miss'):
            if not mb.get('deferred_primary') or any(bool(z.get('map_hits')) != (trial=='defer_hit') for z in (ma,mb)):
                errors.add('map')
        if trial == 'parakeet' and (not mb.get('parakeet_received') or mb.get('parakeet_missed')):
            errors.add('unconfirmed_reuse')
        if trial == 'text':
            if (not nonnegative(mb.get('ml_gemma_starts')) or not 1 <= mb['ml_gemma_starts'] <= 3
                    or y[0].get('batch_verified') is not True or y[0].get('slowdown_verified') is not True
                    or y[0].get('false_releases') != 0):
                errors.add('text_evidence')
        for z in (a,b):
            m = z['metrics']
            times['raw'].append(m['raw_ms'])
            times['srt'].append(m['srt_ms'])
            times['elapsed'].append(z['elapsed_ms'])
            times['text'].append(m['srt_ms'] - m['raw_ms'])
    results = {}
    for key, values in times.items():
        a, b = values[::2], values[1::2]
        diffs = [new-old for new, old in zip(b,a)]
        results[key] = dict(deltas_ms=diffs, median_ms=statistics.median(diffs),
                            spread_ms=max(diffs)-min(diffs))
        if key == 'text' and trial == 'text' and (not min(a) or max(diffs) >= 0 or statistics.median(b) > .9*statistics.median(a)):
            errors.add('text_time')
        if key == 'elapsed' and trial in ('meter','defer_miss'):
            if max(diffs) > 0:
                errors.add('regression')
        elif key == 'elapsed' or (key == 'srt' and trial == 'combined') or (
                key == 'raw' and trial in ('defer_hit','nb','parakeet','qwen')):
            if max(diffs) >= 0 or statistics.median(b) >= statistics.median(a):
                errors.add(key)
    return dict(passed=not errors, reasons=sorted(errors), results=results)




def validate_settings(settings, known=SETTINGS):
    if (not isinstance(settings, dict) or set(settings) != set(known)
            or any(type(settings[k]) is not str or settings[k] not in known[k] for k in known)):
        raise ValueError('settings')
    if sum(settings[k] != '0' for k in CONTEXTS) > 1:
        raise ValueError('settings')
    if settings.get(TOKEN_COUNT) == 'exact' and settings['SUBSYNQ_CPU_GEMMA_CTX'] != '12288':
        raise ValueError('settings')  # exact counting only together with the full 12288 context
    return settings


def is_off(settings, key):
    return settings[key] in OFF[key]


def text_active(settings):
    return (any(settings[k] != '0' for k in TEXT_KEYS) or settings['SUBSYNQ_LLM_SPEED'] == 'apply'
            or settings.get(TOKEN_COUNT, '0') != '0')


def trial_table(pair):
    if pair in CROSS_VERSION:
        return TRIALS_559_560
    return TRIALS_562 if pair == '562/562' else TRIALS_560


def allowed_settings(pair, trial, sa, sb):
    keys = SETTINGS_562  # older sides carry TOKEN_COUNT='0' after _side560
    if pair in NEW_PAIRS and trial not in DIAGNOSTIC and 'shadow' in (sa.get(TOKEN_COUNT), sb.get(TOKEN_COUNT)):
        raise ValueError('settings')  # shadow counting is diagnostic, never part of an approval
    if pair in CROSS_VERSION:
        # A is untouched older version with automatic batch: every trial off, no newer-only flag.
        if not all(is_off(sa, k) for k in keys):
            raise ValueError('settings')
        if trial == 'baseline':
            if sa != sb:
                raise ValueError('settings')
        else:
            changed = [k for k in keys if k != VERIFY and sa[k] != sb[k]]
            if not changed or any(is_off(sb, k) for k in changed):
                raise ValueError('settings')
        return
    key, values, text = trial_table(pair)[trial]
    if key is None:  # combined: A all off, B any valid combination with at least one variant on
        if not all(is_off(sa, k) for k in keys) or not any(sa[k] != sb[k] and not is_off(sb, k) for k in keys):
            raise ValueError('settings')
        return
    changes = dict(zip(key, values)) if isinstance(key, tuple) else {key: values}
    for changed, accepted in changes.items():
        if not is_off(sa, changed) or sb[changed] not in accepted:
            raise ValueError('settings')
    for other in keys:
        if other in changes:
            continue
        if sa[other] != sb[other]:
            raise ValueError('settings')
        # Isolated variants: the rest stays ordinary. A text trial may hold an equal fixed batch

        if not is_off(sa, other) and not (text and other == 'SUBSYNQ_BATCH'):
            raise ValueError('settings')




def _int(value, low=0, high=2**53):
    return type(value) is int and low <= value <= high


def validate_engine(engine, report, attempt):
    if not isinstance(engine, dict) or set(engine) != ENGINE_KEYS or engine['schema'] != 1 or type(engine['schema']) is not int:
        raise ValueError('engine')
    if (engine['engine'] != 'exclusive' or not isinstance(engine['model'], str) or not MODEL.fullmatch(engine['model'])
            or not isinstance(engine['revision'], str) or not REVISION.fullmatch(engine['revision'])
            or not isinstance(engine['version'], str) or not _int(engine['job_id'], 1) or not _int(engine['attempt'], 1, 2)
            or engine['device'] not in ('cpu', 'cuda', 'amd', 'cloud_cpu', 'cloud_gpu')):
        raise ValueError('engine')
    coverage, cleanup, starts = engine['coverage'], engine['cleanup'], engine['starts']
    if (not isinstance(coverage, dict) or set(coverage) != COVERAGE_KEYS or not _int(coverage['gaps'])
            or not _int(coverage['end_ms']) or any(type(coverage[k]) is not bool
                                                     for k in ('started_before_first_load', 'ended_after_cleanup', 'complete'))):
        raise ValueError('engine')
    if (not isinstance(cleanup, dict) or set(cleanup) != CLEANUP_KEYS or type(cleanup['confirmed']) is not bool
            or not _int(cleanup['active_models_after']) or not _int(cleanup['at_ms'])):
        raise ValueError('engine')
    if not isinstance(starts, list) or len(starts) > MAX_STARTS:
        raise ValueError('engine')
    previous = None
    instances = set()
    for index, start in enumerate(starts, 1):
        if (not isinstance(start, dict) or set(start) != START_KEYS or start['seq'] != index or type(start['seq']) is not int
                or not _int(start['at_ms']) or not _int(start['generation'], 1)
                or not isinstance(start['instance'], str) or not TOKEN.fullmatch(start['instance'])
                or start['status'] not in ('verified', 'unknown') or start['reason'] not in ENGINE_REASONS
                or not all(_int(start[k], 1, MAX_CTX) for k in ('ctx_requested', 'ctx_effective', 'batch', 'ubatch'))
                or start['ubatch'] > start['batch']):
            raise ValueError('engine')
        if previous is not None and (start['at_ms'] <= previous['at_ms'] or start['generation'] <= previous['generation']):
            raise ValueError('engine_conflict')
        if start['instance'] in instances:  # a process identity is never a second start
            raise ValueError('engine_conflict')
        instances.add(start['instance'])
        previous = start
    if (not coverage['complete'] or coverage['gaps'] or not coverage['started_before_first_load']
            or not coverage['ended_after_cleanup'] or cleanup['at_ms'] > coverage['end_ms']
            or (starts and starts[-1]['at_ms'] > cleanup['at_ms'])):
        raise ValueError('engine_coverage')
    if not cleanup['confirmed'] or cleanup['active_models_after']:
        raise ValueError('cleanup')
    if (engine['version'] != report['version'] or engine['job_id'] != report['job_id']
            or engine['attempt'] != attempt['number'] or engine['device'] != attempt['device']):
        raise ValueError('engine_conflict')
    reported = attempt['metrics'].get('ml_gemma_starts')
    if reported is not None and reported != len(starts):
        raise ValueError('engine_conflict')
    return starts


def load_engine(root, report, attempt):
    path = root / 'engine.json'
    if not path.exists() and not path.is_symlink():
        return None, None
    engine = json.loads(read(root, 'engine.json', 262144))
    return validate_engine(engine, report, attempt), (engine['model'], engine['revision'])


def _side560(root, expected):
    meta, quality, srt, attempt, version, report, watch = _load(root)
    if version != expected or meta.get('version') != version:
        raise ValueError('version')
    _observe560(watch, attempt)
    settings = meta.get('settings')
    if version not in VERIFY_VERSIONS and isinstance(settings, dict):
        if settings.get(VERIFY, '0') != '0':
            raise ValueError('settings')
        settings = {VERIFY: '0', **settings}
    if version in TOKEN_VERSIONS:
        settings = validate_settings(settings, SETTINGS_562)  # the key is required, never defaulted
    else:
        if isinstance(settings, dict) and TOKEN_COUNT in settings:
            raise ValueError('settings')
        settings = dict(validate_settings(settings), **{TOKEN_COUNT: '0'})
    if (not isinstance(meta.get('other_settings_sha256'), str) or not SHA256.fullmatch(meta['other_settings_sha256'])
            or type(meta.get('reference_sequence')) is not bool):
        raise ValueError('settings')
    if version == '0.8.559' and settings['SUBSYNQ_TRANSLATION_CONTEXT'] != '0':
        raise ValueError('settings')
    for key, role in (('SUBSYNQ_REUSE_NB','worker'), ('SUBSYNQ_REUSE_PARAKEET','service')):
        if settings[key] != '0':
            _reserve(watch, role)
    starts, identity = load_engine(root, report, attempt)
    return dict(meta=meta, quality=quality, srt=srt, attempt=attempt, report=report, watch=watch,
                settings=settings, starts=starts, identity=identity)


def _reserve(watch, role):
    cg = watch['owners'].get(role, {}).get('cgroup', {})
    if (not _int(cg.get('limit_bytes'), 1)
            or cg['reserve_bytes'] < max(512*1024**2, cg['limit_bytes']//10)):
        raise ValueError('observation')


def _observe560(watch, attempt):

    if (watch.get('schema') != 560 or watch.get('reasons') != [] or watch.get('attention') != []
            or watch['min_available_bytes'] < 2**30
            or not nonnegative(watch.get('trial_ms')) or watch['trial_ms'] < attempt['elapsed_ms']
            or not nonnegative(watch.get('max_gap_ms')) or watch['max_gap_ms'] > 1250
            or not nonnegative(watch.get('max_skew_ms')) or watch['max_skew_ms'] > 250):
        raise ValueError('observation')
    for owner in watch['owners'].values():
        group = owner.get('cgroup')
        if (not isinstance(group, dict) or group.get('generation_stable') is not True
                or not isinstance(group.get('delta'), dict)
                or any(group['delta'].get(k) != 0 for k in ('events_oom', 'events_oom_kill'))
                or not nonnegative(group.get('min_margin_bytes'))
                or not nonnegative(group.get('reserve_bytes'))
                or group['min_margin_bytes'] < group['reserve_bytes']):
            raise ValueError('observation')


def check560(pair, trial, pairs):
    if pair not in PAIRS or pair == '558/559':
        raise ValueError('pair')
    trials = trial_table(pair)
    if trial not in trials or len(pairs) < 3:
        raise ValueError('series')
    old, new = PAIRS[pair]
    strict = pair in NEW_PAIRS
    times = {key: [] for key in ('raw', 'srt', 'elapsed', 'text')}
    starts_a, starts_b = [], []
    counts = dict(a=[], b=[])
    shapes = dict(a=[], b=[])
    queue = []
    text_trial = False
    series = None
    jobs = set()
    errors = set()
    for i, folder in enumerate(pairs):
        if folder.is_symlink() or read(folder, 'order.txt', 8).strip() != (b'BA' if i % 2 else b'AB'):
            raise ValueError('order')
        x, y = _side560(folder / 'A', old), _side560(folder / 'B', new)
        if any(x['meta'][key] != y['meta'][key] for key in MATCH) or (
                x['meta']['other_settings_sha256'] != y['meta']['other_settings_sha256']
                or x['meta']['reference_sequence'] != y['meta']['reference_sequence']):
            raise ValueError('unmatched')
        allowed_settings(pair, trial, x['settings'], y['settings'])
        signature = (tuple(x['meta'][k] for k in MATCH), x['meta']['other_settings_sha256'],
                     x['meta']['reference_sequence'], tuple(sorted(x['settings'].items())),
                     tuple(sorted(y['settings'].items())))
        if series is None:
            series = signature
        if signature != series:
            raise ValueError('mixed_series')
        for side in (x, y):
            key = (side['report']['instance'], side['report']['job_id'])
            if key in jobs:
                raise ValueError('mixed_series')
            jobs.add(key)
        if x['quality'] != y['quality'] or x['srt'] != y['srt']:
            errors.add('quality')
        a, b = x['attempt'], y['attempt']
        ma, mb = a['metrics'], b['metrics']
        sb = y['settings']
        text = (trials[trial][2] if pair not in CROSS_VERSION and trials[trial][0] else text_active(sb))
        for side in (x, y):
            should_verify = side['report']['version'] in VERIFY_VERSIONS and text
            if (side['settings'][VERIFY] == '1') != should_verify:
                errors.add('settings')
        if text:
            text_trial = True
            evidence = _text_evidence(x, y, sb, trial, strict)
            errors |= evidence[0]
            starts_a.append(evidence[1])
            starts_b.append(evidence[2])
        if strict:
            for side, name in ((x, 'a'), (y, 'b')):
                found, problems = _strict_side(side)
                counts[name].append(found)
                if text:
                    shapes[name].append([[s['ctx_effective'], s['batch'], s['ubatch']] for s in side['starts'] or []])
                errors |= problems
            errors |= _strict_starts(trial, ma, mb)
        nb = sb['SUBSYNQ_REUSE_NB']
        if nb != '0':
            if ma['nb_whisper_loads'] <= mb['nb_whisper_loads']:
                errors.add('starts')
            done = [mb.get(f'nb_reuse_{kind}_done') for kind in (('gap', 'retry') if nb == 'both' else (nb,))]
            if not all(nonnegative(value) and value for value in done):
                errors.add('unconfirmed_reuse')
        if sb['SUBSYNQ_REUSE_PARAKEET'] == '1':
            if ma['svc_parakeet_parakeet_loads'] <= mb['svc_parakeet_parakeet_loads']:
                errors.add('starts')
            if not mb.get('parakeet_received') or mb.get('parakeet_missed'):
                errors.add('unconfirmed_reuse')
        if sb['SUBSYNQ_DEFER_PRIMARY'] == '1' and trial in ('defer_hit', 'defer_miss'):

            if trial == 'defer_hit' and not strict and ma['large_v3_loads'] <= mb['large_v3_loads']:
                errors.add('starts')
            if not mb.get('deferred_primary') or any(bool(z.get('map_hits')) != (trial == 'defer_hit') for z in (ma, mb)):
                errors.add('map')
        queue.append((a['queue_ms'], b['queue_ms']))
        for z in (a, b):
            m = z['metrics']
            times['raw'].append(m['raw_ms'])
            times['srt'].append(m['srt_ms'])
            times['elapsed'].append(z['elapsed_ms'])
            times['text'].append(m['srt_ms'] - m['raw_ms'])
    results = {}
    speech = trial in ('nb_gap', 'nb_retry', 'nb_both', 'parakeet', 'defer_hit')
    final = trial in ('combined', 'candidate')
    diagnostic = trial in DIAGNOSTIC

    steady = ('raw', 'srt', 'elapsed') if strict and trial == 'baseline' else (
        ('raw', 'elapsed') if strict and trial == 'defer_miss' else ('elapsed',))
    for key, values in times.items():
        a, b = values[::2], values[1::2]
        diffs = [new_ms-old_ms for new_ms, old_ms in zip(b, a)]
        results[key] = dict(deltas_ms=diffs, median_ms=statistics.median(diffs), spread_ms=max(diffs)-min(diffs))
        if diagnostic:
            continue  # times are shown, never judged
        if key == 'text' and text_trial and (not min(a) or max(diffs) >= 0 or statistics.median(b) > .9*statistics.median(a)):
            errors.add('text_time')
        if key in steady and trial in ('baseline', 'defer_miss'):
            if max(diffs) > 0:
                errors.add('regression')
        elif key == 'elapsed' or (key == 'srt' and final) or (key == 'raw' and speech):
            if max(diffs) >= 0 or statistics.median(b) >= statistics.median(a):
                errors.add(key)
    if diagnostic:
        errors.add('diagnostic')
    if text_trial:
        results['text_starts'] = dict(a=starts_a, b=starts_b)
    if strict:
        results['token_counts'] = counts
        if text_trial:
            results['engine_shapes'] = shapes
    if queue and all(nonnegative(q) for pair_queue in queue for q in pair_queue):
        # Queue time is reported apart from the gated times and never decides.
        results['queue'] = dict(deltas_ms=[b_ms-a_ms for a_ms, b_ms in queue])
    return dict(passed=not errors, pair=pair, reasons=sorted(errors), results=results)


def _load_counter(key):
    return (key in ('loads', 'reloads') or key.endswith(('_loads', '_reloads'))
            or re.fullmatch(r'ml_[a-z0-9]+_starts', key) is not None)


def _strict_starts(trial, ma, mb):
    errors = set()
    if trial in ('defer_hit', 'defer_miss'):
        a, b = ma.get('large_v3_loads'), mb.get('large_v3_loads')
        if not nonnegative(a) or not nonnegative(b) or (b >= a if trial == 'defer_hit' else b > a):
            errors.add('starts')
    if trial in ('baseline', 'defer_miss'):
        if any(mb.get(k, 0) > ma.get(k, 0) for k in set(ma) | set(mb) if _load_counter(k)):
            errors.add('starts')
    return errors


def _strict_side(side):
    metrics, mode = side['attempt']['metrics'], side['settings'][TOKEN_COUNT]
    problems = set()
    if metrics.get('input_budget') or metrics.get('ctx_budget'):
        problems.add('input_budget')  # a reference without full answer headroom never approves
    found = {key: metrics.get(key, 0) for key in COUNTS}
    if mode == '0':
        if any(found.values()):
            problems.add('count')  # counted without the setting: the record is mislabelled
    elif found['count_mismatch'] or found['count_unknown'] or not found['count_exact']:
        problems.add('count')  # every preflight count must match the engine; exact needs at least one
    elif (found['count_exact'] > metrics.get('llm_stops', 0)
          or mode == 'shadow' and found['count_exact'] != metrics.get('llm_stops')):
        problems.add('count')
    return found, problems


def _text_evidence(x, y, sb, trial, strict=False):
    errors = set()
    if x['starts'] is None or y['starts'] is None or not all('engine' in z['watch']['owners'] for z in (x, y)):
        return {'text_evidence'}, None, None
    if x['identity'] != y['identity']:
        raise ValueError('unmatched')  # same model name and revision in both legs
    for side in (x, y):
        metrics = side['attempt']['metrics']
        answers = side['quality'].get('answer_sha256')
        if side['report']['version'] in VERIFY_VERSIONS:
            stops = metrics.get('llm_stops')
            if (not _int(stops, 1) or metrics.get('engine_measured') != stops
                    or metrics.get('engine_unverified') or metrics.get('input_unknown')
                    or metrics.get('input_invalid') or metrics.get('input_unsupported') or metrics.get('input_budget')
                    or metrics.get('ctx_confirmed', 0) + metrics.get('input_confirmed', 0) != stops):
                errors.add('text_evidence')
        if (not isinstance(answers, list) or not answers or len(answers) != metrics.get('llm_stops')
                or any(not isinstance(d, str) or not SHA256.fullmatch(d) for d in answers)
                or any(metrics.get(k) for k in ('ctx_invalid', 'llm_truncated', 'llm_errors'))
                or side['meta'].get('full_inputs_verified') is not True):
            errors.add('text_evidence')
    if any(x['attempt']['metrics'].get(k) for k in ('ctx_raised','ctx_fits','ctx_confirmed','ctx_unknown')):
        errors.add('context')
    if any(y['settings'][k] != '0' for k in CONTEXTS):
        m = y['attempt']['metrics']
        raised, fits = m.get('ctx_raised', 0), m.get('ctx_fits', 0)
        if (not raised or m.get('ctx_budget') or m.get('ctx_unsupported') or m.get('ctx_unknown')
                or m.get('ctx_confirmed') != raised + fits or raised + fits > m.get('llm_stops', 0)):
            errors.add('context')
    if any(s['status'] != 'verified' or s['reason'] == 'unknown' for z in (x, y) for s in z['starts']):
        errors.add('unknown_start')
    count_a, count_b = len(x['starts']), len(y['starts'])
    if any(s['ctx_effective'] != s['ctx_requested'] for z in (x,y) for s in z['starts']):
        errors.add('context')
    if strict and trial in DIAGNOSTIC:
        if count_b != count_a:
            errors.add('starts')  # counting beside the ordinary path must not steer it
    elif not count_b or count_b > count_a or (y['meta']['reference_sequence'] and count_b > 3):
        errors.add('starts')
    fixed = sb['SUBSYNQ_BATCH']
    if strict:

        for z in (x, y):
            own = z['settings']['SUBSYNQ_BATCH']
            if own == '0' and any(s['batch'] not in (512, 1024) or s['ubatch'] != s['batch'] for s in z['starts']):
                errors.add('batch')
            if own != '0' and any((s['batch'], s['ubatch']) != (int(own), int(own)) for s in z['starts']):
                errors.add('batch')
        # A single-variable test cannot attribute a change to context or
        # speed if automatic batching changed too. A joint trial and the
        # final product comparison deliberately measure the whole change.
        if (trial not in ('combined', 'candidate', 'token_shadow') and fixed == '0'
                and len({(s['batch'], s['ubatch']) for z in (x, y) for s in z['starts']}) > 1):
            errors.add('batch')
        if trial == 'token_shadow' and count_a == count_b:
            def shapes(side):
                return [(s['ctx_effective'], s['batch'], s['ubatch']) for s in side['starts']]
            if shapes(x) != shapes(y):
                errors.add('batch')
    elif fixed != '0':
        if any((s['batch'], s['ubatch']) != (int(fixed), int(fixed)) for z in (x, y) for s in z['starts']):
            errors.add('batch')
    meta = y['meta']
    if meta.get('batch_verified') is not True or meta.get('slowdown_verified') is not True or not _int(meta.get('false_releases'), 0, 0):
        errors.add('text_evidence')
    if sb['SUBSYNQ_LLM_SPEED'] == 'apply' and meta.get('speed_profile_verified') is not True:
        errors.add('text_evidence')
    return errors, count_a, count_b


PAIRS_573 = {'572/573': ('0.8.572','0.8.573'), '573/573': ('0.8.573',)*2,
             '573/574': ('0.8.573','0.8.574'), '574/574': ('0.8.574',)*2,
             '574/575': ('0.8.574','0.8.575'), '575/575': ('0.8.575',)*2,
             '575/576': ('0.8.575','0.8.576'), '576/576': ('0.8.576',)*2,
             '576/577': ('0.8.576','0.8.577'), '577/577': ('0.8.577',)*2,
             '577/578': ('0.8.577','0.8.578'), '578/578': ('0.8.578',)*2,
             '578/579': ('0.8.578','0.8.579'), '579/579': ('0.8.579',)*2}
PAIRS.update(PAIRS_573)
EXPERIMENTS = {
    'defer': ('SUBSYNQ_DEFER_PRIMARY','1'),
    'unread': ('SUBSYNQ_REUSE_UNREAD','reuse'),
    'shadow': ('SUBSYNQ_REUSE_UNREAD','shadow'),
    'align': ('SUBSYNQ_REUSE_SERVICE','align'),
    'identify': ('SUBSYNQ_REUSE_SERVICE','identify'),
    'prefix': ('SUBSYNQ_TEXT_PREFIX','1')}
QUALITY_TRIALS = {'source': ('SUBSYNQ_REVIEW_TRIAL', 'source'),
                  'brief': ('SUBSYNQ_REVIEW_TRIAL', 'brief'),
                  'short_form': ('SUBSYNQ_SHORT_FORM', '1')}
EXPERIMENTS_574 = {**EXPERIMENTS, 'gap_index': ('SUBSYNQ_GAP_INDEX','1'), **QUALITY_TRIALS}
LOCK = ('reader_revision','engine_revision','route','context','batch','budget','file_cache','answer_cache',
        'model_state','start_state','other_settings_sha256','workload')


def check573(pair, trial, folders):
    from statistics import median
    current = pair.endswith(('/574','/575','/576','/577','/578'))
    experiments = EXPERIMENTS_574 if current else EXPERIMENTS
    if pair.endswith(('/575','/576','/577','/578')):
        experiments = {**experiments, 'passage':('SUBSYNQ_TEXT_PREFIX','passage')}
    if pair.endswith(('/576','/577','/578')):
        experiments.update(instructions=('SUBSYNQ_TEXT_PREFIX','instructions'),
                           handoff=('SUBSYNQ_DEFER_PRIMARY','handoff'))
    cross = pair in ('572/573','573/574','574/575','575/576','576/577','577/578')
    if len(folders) < 3 or trial not in (('baseline','active') if pair=='577/578' else ('baseline',) if cross else (*experiments, 'combined')):
        raise ValueError('series')
    off = {key:'0' for key, _ in experiments.values()}
    variant = dict(off)
    if pair == '573/574':
        off = {key:'0' for key, _ in EXPERIMENTS.values()}
    if trial in ('combined','active'):
        variant.update(dict(EXPERIMENTS.values()))
        variant.update(SUBSYNQ_REUSE_UNREAD='1',SUBSYNQ_REUSE_SERVICE='both')
        if current:
            variant['SUBSYNQ_GAP_INDEX'] = '1'
        if pair in ('577/577','578/578','577/578','578/579','579/579'):
            variant.update(SUBSYNQ_REUSE_UNREAD='reuse', SUBSYNQ_TEXT_PREFIX='instructions',
                           SUBSYNQ_REVIEW_TRIAL='brief', SUBSYNQ_SHORT_FORM='1')
        if trial == 'active':
            off = dict(variant)
    elif trial in experiments:
        key, value = experiments[trial]
        variant[key] = value
    differences = {}
    errors, seen, signature, ratios = set(), set(), None, []
    for i, folder in enumerate(folders):
        if folder.is_symlink() or read(folder,'order.txt',8).strip() != (b'AB' if i%2 == 0 else b'BA'):
            raise ValueError('order')
        sides = []
        for j, name in enumerate('AB'):
            path = folder/name
            meta, quality, srt, a, version, report, watch = _load(path, allow_stop=True)
            if version != PAIRS_573[pair][j] or meta.get('version') != version:
                raise ValueError('version')
            if meta.get('settings') != (off,variant)[j]:
                raise ValueError('settings')
            code = (report['instance'],report['job_id'],a['number'])
            if code in seen:
                raise ValueError('series')
            seen.add(code)
            _observe560(watch,a)
            for role in ('worker','service','engine'):
                _reserve(watch,role)
            if (not all(meta.get(k) for k in LOCK) or not SHA256.fullmatch(meta['other_settings_sha256'])
                    or not _int(meta.get('decode_samples'),1) or not _int(meta.get('starts'),0)
                    or meta.get('verified_starts') is not True or meta.get('memory_observed') is not True
                    or not all(isinstance(quality.get(k),list) for k in ('speakers','votes','checks','answer_sha256'))
                    or not all(SHA256.fullmatch(x) for x in quality['answer_sha256'])):
                raise ValueError('lock')
            lock = tuple(meta[k] for k in MATCH+LOCK)
            if signature is None:
                signature = lock
            if lock != signature:
                raise ValueError('unmatched')
            if meta.get('origin') not in ('isolated_model','user_job'):
                errors.add('simulation')
            if a['device'] != 'cpu' and meta.get('vram_observed') is not True:
                errors.add('memory')
            m = a['metrics']
            if (not _int(meta.get('decision_ms'),1)
                    or not m['raw_ms'] <= meta['decision_ms'] <= m.get('srt_ms',a['elapsed_ms'])):
                raise ValueError('milestones')
            if m.get('work_partial') or m.get('unread_skip_lost'):
                errors.add('coverage')
            if trial in ('prefix','combined','instructions'):
                starts, identity = load_engine(path,report,a)
                if (not starts or not _int(m.get('llm_stops'),1) or m.get('engine_measured') != m['llm_stops']
                        or m.get('text_prefix_unknown') or m.get('engine_unverified')
                        or len(quality['answer_sha256']) != m['llm_stops']
                        or meta.get('full_inputs_verified') is not True or meta.get('engine_log_verified') is not True
                        or not _int(meta.get('computed_tokens'),1) or not _int(meta.get('answer_margin'),64)
                        or any(s['batch'] != meta['batch'] or s['ctx_effective'] != meta['context'] for s in starts)):
                    errors.add('text_evidence')
                if j and identity != previous:
                    raise ValueError('unmatched')
                previous = identity
            sides.append((meta,quality,srt,a,m))
        (x,q,s,a,m),(y,r,t,b,n) = sides
        if (q,s,a['outcome']) != (r,t,b['outcome']):
            errors.add('quality')
            if current:
                # Only fixed field names and counts leave this tool. No dialogue, hashes or paths.
                for field in (*QUALITY, 'speakers','votes','checks','answer_sha256','stop_reason'):
                    if q.get(field) != r.get(field):
                        differences[field] = differences.get(field, 0) + 1
                for field,changed in (('srt',s != t),('outcome',a['outcome'] != b['outcome'])):
                    if changed:
                        differences[field] = differences.get(field, 0) + 1
        if current and trial in ('gap_index','combined'):
            if not _int(n.get('gap_index_hits'),1):
                errors.add('reuse')
            if n['raw_ms'] >= m['raw_ms']:
                errors.add('raw')
        if pair in ('577/577','578/578','577/578','578/579','579/579') and trial == 'combined':
            # Quality-affecting trials are diagnostic even when SRT bytes match.
            errors.add('diagnostic')
            if (not all(n.get(k) for k in ('deferred_primary', 'unread_reuse_verified',
                                           'trial_instructions', 'trial_brief', 'trial_short_requested'))
                    or not (n.get('pair_identify_reused') or n.get('pair_align_reused'))):
                errors.add('coverage')
        if current and trial in (*QUALITY_TRIALS, 'passage', 'instructions'):
            errors.add('diagnostic')
        if y['decode_samples'] > x['decode_samples']:
            errors.add('decode')
        if a['outcome'] != 'completed' and trial in ('prefix','combined','instructions'):
            errors.add('stopped')
        if trial in ('align','identify','defer','unread','combined','handoff') and y['starts'] >= x['starts']:
            errors.add('starts')
        if trial in ('align','identify') and not n.get('pair_'+trial+'_reused'):
            errors.add('reuse')
        if trial == 'unread' and not n.get('unread_reuse_verified'):
            errors.add('reuse')
        if trial == 'handoff' and not _int(n.get('primary_transferred'),1):
            errors.add('reuse')
        if trial in ('defer','unread','handoff') and n['raw_ms'] >= m['raw_ms']:
            errors.add('raw')
        if trial in ('align','identify') and y['decision_ms']-n['raw_ms'] >= x['decision_ms']-m['raw_ms']:
            errors.add('decision')
        if trial in ('prefix','combined','instructions') and 'srt_ms' in m and 'srt_ms' in n:
            old, new = m['srt_ms']-m['raw_ms'], n['srt_ms']-n['raw_ms']
            if old <= 0 or new >= old or y['computed_tokens'] >= x['computed_tokens']:
                errors.add('text')
            ratios.append(new/max(1,old))
            if trial == 'combined' and (n['srt_ms'] >= m['srt_ms'] or b['elapsed_ms'] >= a['elapsed_ms']):
                errors.add('elapsed')
        if trial in ('baseline','shadow','active'):
            errors.add('diagnostic')
    if trial in ('instructions','prefix','combined') and len(ratios)!=len(folders):
        errors.add('text')
    if ratios and median(ratios) > .9:
        errors.add('median')
    return dict(passed=not errors, reasons=sorted(errors), pairs=len(folders),
                **({'differences': differences} if current else {}))


def main(argv):
    pair = '558/559'
    if argv[:1] == ['--pair']:
        pair, argv = argv[1], argv[2:]
        if pair not in PAIRS:
            raise ValueError('pair')
    return check(argv[0], [Path(p) for p in argv[1:]], pair)


if __name__ == '__main__':
    try:
        answer = main(sys.argv[1:])
    except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, RecursionError, OverflowError) as error:
        answer = dict(passed=False, reasons=['invalid_input'])
        code = error.args[0] if isinstance(error, ValueError) and error.args else None
        if '--pair' in sys.argv[1:2] and isinstance(code, str) and code in CODES:
            answer['reasons'].append(code)
    print(json.dumps(answer))
    sys.exit(0 if answer['passed'] else 1)
