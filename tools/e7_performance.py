"""E7 performance for SubSynq."""
#!/usr/bin/env python3
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

PROXY_NOTE = ('Proxy: simulerade vikter och anrop genom ordinarie beslutskod. Visar beslut (laddningar, '
              'läsningar, grupper, avlastning), inte verklig tid, RAM eller VRAM.')
REAL_NOTE = ('Verklig mätning: från användarstartade jobb med prestandarapport. Endast dessa värden är '
             'tider och minne.')
MODES = (('0', frozenset()), ('retry', frozenset({'retry'})), ('gap', frozenset({'gap'})),
         ('both', frozenset({'retry', 'gap'})))
TRANSITIONS = ('retry', 'gap')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


def spread(values):
    values = list(values)
    if not values:
        return {'n': 0}
    return {'n': len(values), 'median': statistics.median(values), 'min': min(values), 'max': max(values)}


# ---------------------------------------------------------------- reuse summary

def reuse_summary(metrics):
    result = {}
    for transition in TRANSITIONS:
        row = {}
        for kind in ('holds', 'offered', 'done', 'rejected', 'held_ms', 'released_held_ms'):
            new, old = f'model_reuse_{transition}_{kind}', f'nb_reuse_{transition}_{kind}'
            if new in metrics:
                row[kind] = metrics[new]
            elif old in metrics:
                row[kind] = metrics[old]
                row['legacy_nb_only'] = True
        releases = {key.rsplit('_release_', 1)[1]: value for key, value in metrics.items()
                    if key.startswith(f'model_reuse_{transition}_release_')}
        if releases:
            row['releases'] = releases
        if row:
            verified = metrics.get(f'model_reuse_{transition}_verified')
            row['confirmed_next_read'] = (verified if verified and verified == row.get('done')
                                          and verified <= row.get('offered', 0) <= row.get('holds', 0)
                                          and not metrics.get('metrics_dropped') else UNKNOWN)
            result[transition] = row
    return result


# ---------------------------------------------------------------- groups (proxy)

def groups(rows=300):
    import cpu_performance
    import worker
    out = {'kind': 'proxy', 'note': PROXY_NOTE + ' Grupper är granskningsanrop vid full genomgång, '
           'inte modellstarter; LLM-start mäts bara i verklig körning.', 'rows': rows, 'cases': {}}
    data = [{'id': i, 'source': f'rad {i}', 'start': i * 2., 'end': i * 2. + 1.5} for i in range(1, rows + 1)]
    contexts = {
        'monolingual_sv': {'base_language': 'sv', 'verified_local_languages': {str(r['id']): 'sv' for r in data}},
        'alternating_sv_da': {'base_language': 'sv', 'verified_local_languages': {
            str(r['id']): ('sv' if r['id'] % 2 else 'da') for r in data}},
        'unverified': None,
    }
    for name, context in contexts.items():
        counted = {}
        with patch.object(cpu_performance, 'add', lambda key, value=1: counted.__setitem__(
                key, counted.get(key, 0) + value)):
            chunks = worker.counted_audit_chunks(data, context)
        out['cases'][name] = {'groups': len(chunks), 'sizes': sorted({len(c) for c in chunks}),
                              'rows_covered': sum(map(len, chunks)), 'counters': counted,
                              'model_starts': None}
    cases = out['cases']
    out['checks'] = {
        'monolingual_2_groups': cases['monolingual_sv']['groups'] == -(-rows // 150),
        'alternating_one_group_per_row': cases['alternating_sv_da']['groups'] == rows,
        'all_rows_once': all(case['rows_covered'] == rows for case in cases.values()),
        'counter_matches_groups': all(case['counters'].get('source_audit_groups') == case['groups']
                                      for case in cases.values()),
    }
    return out


# ---------------------------------------------------------------- matrix (proxy)

@contextlib.contextmanager
def harness(kind):
    import test_nb_reuse as t
    case = (t.RetryTransitionTests if kind == 'retry' else t.GapTransitionTests)('run')
    case.setUp()
    try:
        yield case, t
    finally:
        case.doCleanups()


def scenario(kind, mode, variant, runs=1):
    import cpu_performance
    import reader_reuse
    import worker
    counted = {}

    def count(key, value=1):
        counted[key] = counted.get(key, 0) + value

    with harness(kind) as (case, t), patch.object(cpu_performance, 'add', count):
        started = time.perf_counter()
        error = None
        rows = plan = windows = None
        try:
            if kind == 'retry':
                between = {'map_hit': lambda m: reader_reuse.finish_language_check(m, []),
                           'map_miss': lambda m: reader_reuse.finish_language_check(m, ['miss'])}.get(variant)
                rows, plan, windows = case.run_inventory(mode, between=between,
                                                         cancel_receiver=variant == 'cancelled')
            else:
                rows, plan, windows = case.run_gaps(mode, runs=runs, cancel_gap=variant == 'cancelled',
                                                    gaps=variant != 'no_receiver')
        except worker.JobCancelled:
            error = 'cancelled'
        wall = (time.perf_counter() - started) * 1000
        events = case.weights.events
        record = {
            'starts': case.weights.loads(),
            'unloads': sum(kind_ == 'unload' for kind_, _ in events),
            'most_resident': case.weights.most_resident(),
            'reads': len(windows) if windows is not None else None,
            'rows_digest': digest(rows) if rows is not None else None,
            'windows_digest': digest(windows) if windows is not None else None,
            'resident_after': case.models.active is not None,
            'open_windows_after': len(reader_reuse._windows),
            'stopped': error,
            'transitions': (plan or {}).get('model_reuse', {}).get('transitions', []),
            'reuse_counters': reuse_summary(counted),
            'legacy_nb_keys': sorted(k for k in counted if k.startswith('nb_reuse_')),
        }
    return record, wall


def quiet(fn, *args):
    import io
    with contextlib.redirect_stderr(io.StringIO()):
        return fn(*args)


def matrix(repeat=3):
    import reader_reuse
    out = {'kind': 'proxy', 'note': PROXY_NOTE, 'repeat': repeat,
           'default': {'env': os.environ.get('SUBSYNQ_REUSE_MODELS'),
                       'unset_is_off': reader_reuse.parse(None) == frozenset(),
                       'zero_is_off': reader_reuse.parse('0') == frozenset(),
                       'invalid_is_off': quiet(reader_reuse.parse, 'yes') == frozenset()},
           'cases': [], 'checks': {}}
    plan = [('retry', variant, 1) for variant in ('plain', 'map_hit', 'map_miss', 'cancelled')]
    plan += [('gap', variant, runs) for variant in ('plain', 'cancelled', 'no_receiver') for runs in (1, 2)]
    failures = []
    for kind, variant, runs in plan:
        baseline = None
        for name, mode in MODES:
            walls, records = [], []
            for _ in range(max(1, repeat)):
                record, wall = scenario(kind, mode, variant, runs)
                walls.append(round(wall, 3))
                records.append({k: v for k, v in record.items() if k not in ('transitions', 'reuse_counters')}
                               | {'reuse_counters': {t: {k: v for k, v in row.items() if not k.endswith('_ms')}
                                                     for t, row in record['reuse_counters'].items()}})
            stable = all(r == records[0] for r in records)
            record['proxy_wall_ms'] = spread(walls)
            record['repeat_identical'] = stable
            entry = {'path': kind, 'variant': variant, 'runs': runs, 'mode': name, **record}
            if baseline is None:
                baseline = entry
            else:
                entry['vs_reference'] = {
                    'same_rows': entry['rows_digest'] == baseline['rows_digest'],
                    'same_reads': entry['reads'] == baseline['reads'],
                    'same_windows': entry['windows_digest'] == baseline['windows_digest'],
                    'starts_saved': baseline['starts'] - entry['starts'],
                }
            problems = []
            if not stable:
                problems.append('not_repeatable')
            if entry['resident_after'] or entry['open_windows_after']:
                problems.append('weights_left_after_end')
            if entry['most_resident'] > 1:
                problems.append('two_models_resident')
            if 'vs_reference' in entry:
                ref = entry['vs_reference']
                if not (ref['same_rows'] and ref['same_reads'] and ref['same_windows']):
                    problems.append('changed_work_or_result')
                if ref['starts_saved'] < 0:
                    problems.append('extra_start')
            for transition, counters in entry['reuse_counters'].items():
                done = sum(1 for r in entry['transitions'] if r['transition'] == transition and r['outcome'] == 'done')
                if counters.get('done', 0) != done:
                    problems.append(f'{transition}_done_counted_{counters.get("done", 0)}_of_{done}')
            entry['problems'] = problems
            failures += [f'{kind}/{variant}/{runs}/{name}: {p}' for p in problems]
            out['cases'].append(entry)
    out['checks'] = {'default_off': all(out['default'][k] for k in ('unset_is_off', 'zero_is_off', 'invalid_is_off')),
                     'no_failures': not failures}
    out['failures'] = failures
    return out


# ---------------------------------------------------------------- supported paths (proxy)

def paths():
    import load_policy
    gib = 1024 ** 3
    table = {device + ('@remote' if remote and not device.startswith('cloud-') else ''):
             load_policy.backend(device, remote) for device, remote in (
        ('cpu', False), ('nvidia-cuda', False), ('amd-rocm', False), ('cloud-rtx4090', True),
        ('cloud-cpu-x', True), ('cpu', True))}
    margins = {name: load_policy.cuda_margin({'device_free_bytes': free, 'device_total_bytes': total})
               for name, free, total in (('8GiB_free_of_8GiB', 8 * gib, 8 * gib),
                                         ('1GiB_of_8GiB', gib, 8 * gib), ('1GiB-1_of_8GiB', gib - 1, 8 * gib),
                                         ('2.4GiB_of_24GiB', 24 * gib // 10, 24 * gib),
                                         ('2.4GiB-1_of_24GiB', 24 * gib // 10 - 1, 24 * gib),
                                         ('unknown', None, 24 * gib))}
    out = {'kind': 'proxy', 'note': 'Kodvägar utan hårdvara. Bevisar inget om fysisk GPU.', 'backend': table,
           'cuda_margin': margins}
    out['checks'] = {
        'cpu_and_local_nvidia_supported': table['cpu'] == 'cpu' and table['nvidia-cuda'] == 'cuda',
        'amd_and_cloud_cpu_unsupported': table['amd-rocm'] is None and table['cloud-cpu-x'] is None
                                         and table['cpu@remote'] is None,
        'cloud_gpu_supported': table['cloud-rtx4090'] == 'cuda',
        'margin_1GiB_and_10pct': (margins['1GiB_of_8GiB'] and not margins['1GiB-1_of_8GiB']
                                  and margins['2.4GiB_of_24GiB'] and not margins['2.4GiB-1_of_24GiB']
                                  and not margins['unknown']),
    }
    return out


# ---------------------------------------------------------------- real reports

STARTS = ('_starts', '_reused', '_load_ms', '_rejected')
KEEP = ('loads', 'reloads', 'unloads', 'reuses', 'calls', 'http', 'retries', 'timeouts', 'cache_hits', 'map_hits',
        'windows', 'audio_ms', 'unique_audio_ms', 'review_blocks', 'review_rows', 'unique_rows',
        'source_audit_groups', 'source_audit_rows', 'source_audit_edges', 'source_recheck_groups', 'source_recheck_rows', 'source_recheck_edges',
        'short_audit_groups', 'short_audit_rows', 'short_audit_edges', 'short_recheck_groups', 'short_recheck_rows',
        'short_recheck_edges', 'parakeet_received', 'parakeet_offered', 'parakeet_missed', 'load_ms', 'qwen', 'qwen_ms', 'http_ms',
        'http_active_ms', 'dispatch_ms', 'media_container_ms', 'media_track_ms', 'whisper_switches',
        'remote_load_unknown', 'unconfirmed_releases', 'slow_releases', 'llm_releases', 'host_min_available_bytes')
UNKNOWN = 'okänd'
# Which process owns a metric family. ml_other is ambiguous: worker specialists without their own
# ml_ group AND non-Gemma Ollama models both write it.
PROCESS = {'whisper': 'worker', 'nb': 'worker', 'qwen': 'qwen-asr', 'parakeet': 'qwen-asr', 'align': 'qwen-asr',
           'gemma': 'ollama', 'other': 'worker_eller_ollama'}
VRAM_FIELDS = ('allocated_bytes', 'reserved_bytes')
CACHE_FIELDS = ('read_bytes', 'majflt', 'refaults', 'io_stall_us')
COLD_READ_BYTES = 64 * 1024 ** 2   # below this a start is not called cold from read_bytes alone


def _num(value):
    return type(value) in (int, float) and value >= 0


def media_length(metrics, media_seconds=None):
    if media_seconds:
        return round(media_seconds * 1000), 'argument --media-seconds'
    for key, source in (('media_track_ms', 'valt ljudspår, PCM-längd (rapport)'),
                        ('media_container_ms', 'behållarens längd (rapport)')):
        if _num(metrics.get(key)) and metrics[key] > 0:
            return metrics[key], source
    return None, None


def per_model(metrics):
    families = {}
    for key, value in metrics.items():
        if key.startswith('ml_'):
            family, _, field = key[3:].partition('_')
            if family in PROCESS and field:
                families.setdefault(family, {})[field] = value
    out = {}
    for family, fields in sorted(families.items()):
        starts, reused = fields.get('starts'), fields.get('reused')
        row = {'process': PROCESS[family], 'starts': starts if starts is not None else UNKNOWN,
               'reused': reused if reused is not None else UNKNOWN,
               'rejected_load_or_handoff': fields.get('rejected', UNKNOWN),
               'load_wait_ms': fields.get('load_ms', UNKNOWN),
               'releases': {k[8:]: v for k, v in fields.items() if k.startswith('release_')}}
        if family in ('gemma', 'other'):
            # Ollama includes dispatch even for a warm request. This is not startup time.
            row['dispatch_and_load_ms'] = row['load_wait_ms']
            row['load_wait_ms'] = UNKNOWN
        vram = {k: fields[k] for k in VRAM_FIELDS if k in fields}
        row['vram_bytes'] = vram or UNKNOWN
        if not vram:
            row['vram_reason'] = ('rapporteras bara av qwen-asr-tjänsten; lokala/molnets Whisper-vikter mäter ej VRAM'
                                  if PROCESS[family] != 'qwen-asr' else 'tjänsten skickade inget cuda-fält (t.ex. CPU)')
        row['cache'] = weight_cache(fields)
        out[family] = row
    return out


def weight_cache(fields):
    starts = fields.get('starts') or 0
    evidence = {k: fields[k] for k in CACHE_FIELDS if k in fields}
    if not starts:
        return {'state': 'ingen_start', 'evidence': evidence}
    if 'read_bytes' not in evidence or (not evidence['read_bytes'] and 'majflt' not in evidence):
        return {'state': UNKNOWN, 'evidence': evidence,
                'reason': 'inga io-räknare (moln, AMD eller legacy-svar)'}
    read, faults = evidence.get('read_bytes', 0), evidence.get('majflt', 0)
    if read == 0 and faults == 0:
        state = 'varm'
    elif starts == 1 and read >= COLD_READ_BYTES:
        state = 'kall'
    else:
        state = 'blandad_eller_delvis' if starts > 1 else 'delvis'
    return {'state': state, 'estimate': True, 'evidence': evidence, 'starts': starts,
            'basis': 'read_bytes/majflt summerade över alla starter; sidcache, inte resultatcache'}


def _phases():
    try:
        import job_performance
        return job_performance.PHASES
    except Exception:  # tool must still read reports without app/ on the path
        return ('setup', 'audio', 'language_map', 'asr', 'load', 'decode', 'source', 'translate', 'review',
                'repair', 'reread', 'export', 'cleanup')


def per_stage_model(metrics):
    labels = {}
    for key, value in metrics.items():
        for suffix in ('_decode_calls', '_decode_ms', '_load_ms', '_audio_ms', '_window_ms', '_loads', '_reloads'):
            if key.endswith(suffix) and not key.startswith(('ml_', 'svc_', 'llm_', 'model_reuse_', 'nb_reuse_')):
                label = key[:-len(suffix)]
                # <label>_<phase>_<load|decode>_ms is a per-phase breakdown of the same calls.
                if (label and label not in ('http', 'dispatch', 'media_container', 'media_track', 'unique',
                                            'audio', 'load')
                        and not any(label.endswith('_' + phase) for phase in _phases())):
                    labels.setdefault(label, {})[suffix[1:]] = value
    for row in labels.values():
        if 'decode_calls' not in row:
            row['decode_calls'] = UNKNOWN
            row['decode_calls_reason'] = 'saknas i rapporten; före E7/A19 räknades inte anrop per modell'
    return labels


def services(metrics):
    out = {}
    for prefix, name in (('svc_qwen_', 'qwen'), ('svc_parakeet_', 'parakeet')):
        fields = {k[len(prefix):]: v for k, v in metrics.items() if k.startswith(prefix)}
        if not fields:
            continue
        calls = sum(fields.get(d, 0) for d in ('cpu', 'cuda')) if {'cpu', 'cuda'} & fields.keys() else UNKNOWN
        out[name] = {'process': 'qwen-asr', 'calls': calls, 'service_ms': fields.get('service_ms', UNKNOWN),
                     'wait_outside_service_ms': fields.get('outside_ms', UNKNOWN),
                     'load_ms': fields.get('load_ms', UNKNOWN), 'process_starts': fields.get('starts', UNKNOWN),
                     'vram_peak_bytes': {k: fields[k] for k in VRAM_FIELDS if k in fields} or UNKNOWN,
                     'ram_peak_bytes': {k: fields[k] for k in ('current_bytes', 'anon_bytes', 'file_bytes')
                                        if k in fields} or UNKNOWN}
    return out


def llm(metrics):
    gemma = {k: metrics.get(f'ml_gemma_{k}') for k in ('starts', 'reused')}
    known = sum(v for v in gemma.values() if v is not None) if any(v is not None for v in gemma.values()) else UNKNOWN
    return {'process': 'ollama', 'http_calls': metrics.get('http', UNKNOWN), 'logical_calls': metrics.get('calls', UNKNOWN),
            'gemma_replies_with_load_flag': known, 'load_ms': metrics.get('load_ms', UNKNOWN),
            'prompt_ms': metrics.get('prompt_ms', UNKNOWN), 'eval_ms': metrics.get('eval_ms', UNKNOWN),
            'note': 'Ollama-svar utan weights_loaded räknas inte per modell; ml_other kan vara icke-Gemma.'}


def memory_view(attempt):
    memory = attempt.get('memory') or {}
    lifetime, observed = memory.get('peak'), memory.get('observed')
    out = {'attempt_observed_peak_bytes': observed if _num(observed) else UNKNOWN,
           'cgroup_lifetime_peak_bytes': lifetime if _num(lifetime) else UNKNOWN,
           'note': ('cgroup memory.peak gäller hela containerns livstid (även tidigare jobb); '
                    'försökets topp är max av 1 s-sampel av memory.current.'),
           'per_phase_observed_peak_bytes': attempt.get('peaks') or {}}
    if _num(lifetime) and _num(observed) and lifetime > observed:
        out['lifetime_exceeds_attempt'] = True
    for key in ('current', 'limit', 'oom', 'oom_kill', 'before_release', 'after_release'):
        if key in memory:
            out[key] = memory[key]
    return out


def release_view(attempt, models, reuse):
    memory = attempt.get('memory') or {}
    before, after = memory.get('before_release'), memory.get('after_release')
    interrupted = attempt.get('outcome') in ('cancelled', 'interrupted')
    releases = {f: m['releases'] for f, m in models.items() if m['releases']}
    out = {'cleanup': attempt.get('cleanup', UNKNOWN), 'after_interruption': interrupted,
           'model_releases': releases,
           'reuse_releases': {t: r.get('releases', {}) for t, r in reuse.items() if r.get('releases')},
           'memory_before_release_bytes': before if _num(before) else UNKNOWN,
           'memory_after_release_bytes': after if _num(after) else UNKNOWN}
    if _num(before) and _num(after):
        out['freed_bytes'] = before - after
    out['scope'] = 'cleanup avser enbart Ollama. Minnesproven gäller den senaste avlastningen i workern.'
    starts = sum(m['starts'] for m in models.values() if isinstance(m['starts'], int))
    released = sum(sum(r.values()) for r in releases.values())
    if attempt.get('cleanup') == 'confirmed':
        out['ollama_unloaded'] = 'bekräftad'
    elif attempt.get('cleanup') == 'failed':
        out['ollama_unloaded'] = 'misslyckad'
    elif attempt.get('cleanup') == 'unused':
        out['ollama_unloaded'] = 'inga vikter användes'
    else:
        out['ollama_unloaded'] = UNKNOWN
        out['ollama_unloaded_reason'] = (f'cleanup={attempt.get("cleanup")!r}; {released} release-händelser mot {starts} '
                                  'starter. Räknare bevisar inte att minnet faktiskt återlämnades.')
    return out


def real_attempt(attempt, media_seconds=None):
    metrics = attempt.get('metrics') or {}
    elapsed, queue = attempt.get('elapsed_ms'), attempt.get('queue_ms')
    models = per_model(metrics)
    reuse = reuse_summary(metrics)
    media_ms, media_source = media_length(metrics, media_seconds)
    out = {
        'integrity': {'metrics_dropped': metrics.get('metrics_dropped', 0),
                      'events_dropped': metrics.get('events_dropped', attempt.get('dropped', 0)),
                      'serial_load_confirmed': metrics.get('load_serial') == 1,
                      'truncated': bool(metrics.get('metrics_dropped') or metrics.get('events_dropped') or attempt.get('dropped'))},
        'device': attempt.get('device'), 'outcome': attempt.get('outcome'), 'number': attempt.get('number'),
        'elapsed_ms': elapsed, 'queue_ms': queue if queue is not None else UNKNOWN,
        'wait_ms': {'queue_before_claim': queue if queue is not None else UNKNOWN,
                    'claim_to_setup': metrics.get('dispatch_ms', UNKNOWN),
                    'llm_http_total': metrics.get('http_ms', UNKNOWN), 'llm_http_active': metrics.get('http_active_ms', UNKNOWN),
                    'model_loads': {f: m['load_wait_ms'] for f, m in models.items() if _num(m['starts']) and m['starts']}},
        'model_starts': {k: v for k, v in metrics.items() if k.startswith('ml_') and k.endswith(STARTS)},
        'models': models,
        'stage_models': per_stage_model(metrics),
        'services': services(metrics),
        'llm': llm(metrics),
        'counts': {k: metrics[k] for k in KEEP if k in metrics},
        'result_cache': {'language_map_hits': metrics.get('map_hits', UNKNOWN), 'llm_cache_hits': metrics.get('cache_hits', UNKNOWN),
                         'note': 'Resultatcache (sparad karta/svar), inte sidcache för vikter.'},
        'reuse': reuse,
        'memory': memory_view(attempt),
        'phases_ms': attempt.get('phases'),
        'media_ms': media_ms if media_ms else UNKNOWN,
        'media_source': media_source or UNKNOWN,
    }
    out['release'] = release_view(attempt, models, reuse)
    vram = {f: m['vram_bytes'] for f, m in models.items() if m['vram_bytes'] != UNKNOWN}
    vram.update({f'svc_{n}': s['vram_peak_bytes'] for n, s in out['services'].items()
                 if s['vram_peak_bytes'] != UNKNOWN})
    out['vram'] = vram or UNKNOWN
    if not vram:
        out['vram_reason'] = ('CPU-försök: ingen VRAM' if attempt.get('device') == 'cpu'
                              else 'inget VRAM-fält i rapporten för detta försök')
    if media_ms and isinstance(elapsed, int):
        out['ms_per_media_minute'] = round(elapsed / (media_ms / 60000.), 1)
        out['realtime_factor'] = round(elapsed / media_ms, 3)
    else:
        out['ms_per_media_minute'] = out['realtime_factor'] = None
        out['ms_per_media_minute_reason'] = ('medielängd saknas i rapporten (jobb före 0.8.569 eller kartsteget '
                                             'nåddes inte); ange --media-seconds. unique_audio_ms är lästa fönster, '
                                             'inte mediets längd')
    return out


def real(paths, media_seconds=None):
    out = {'kind': 'real', 'note': REAL_NOTE, 'reports': [], 'aggregate': {}}
    series = {}
    paths = list(dict.fromkeys(Path(path).resolve() for path in paths))
    if media_seconds is not None and (len(paths) != 1 or not math.isfinite(media_seconds) or media_seconds <= 0):
        raise ValueError('Ange en positiv uppmätt längd för exakt en rapport.')
    for path in paths:
        try:
            data = json.loads(Path(path).read_text())
        except (OSError, ValueError) as error:
            out['reports'].append({'file': path.name, 'error': type(error).__name__})
            continue
        attempts = [real_attempt(a, media_seconds) for a in data.get('attempts', []) if isinstance(a, dict)]
        out['reports'].append({'file': Path(path).name, 'job_id': data.get('job_id'), 'version': data.get('version'),
                               'schema': data.get('schema'), 'attempts': attempts})
        for a in attempts:
            if a['outcome'] != 'completed' or a['integrity']['truncated']:
                continue
            for key in ('elapsed_ms', 'queue_ms', 'ms_per_media_minute', 'realtime_factor', 'media_ms'):
                if _num(a.get(key)):
                    series.setdefault(key, []).append(a[key])
            for key, value in {**a['model_starts'], **a['counts']}.items():
                if _num(value):
                    series.setdefault(key, []).append(value)
            peak = a['memory']['attempt_observed_peak_bytes']
            if _num(peak):
                series.setdefault('attempt_observed_peak_bytes', []).append(peak)
            for family, model in a['models'].items():
                for field, value in (model['vram_bytes'] if isinstance(model['vram_bytes'], dict) else {}).items():
                    series.setdefault(f'ml_{family}_{field}', []).append(value)
    out['aggregate'] = {key: spread(values) for key, values in sorted(series.items())}
    out['aggregate_note'] = ('Endast fullbordade försök utan rapporterade bortfall. Minnesserien är försökets observerade topp, aldrig '
                             'cgroup-livstidspeak. Jämför bara rapporter med samma material och inställningar.')
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('groups', 'paths', 'matrix', 'real', 'all'))
    parser.add_argument('files', nargs='*')
    parser.add_argument('--rows', type=int, default=300)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--media-seconds', type=float)
    parser.add_argument('--out')
    args = parser.parse_args(argv)
    result, ok = {}, True
    if args.command in ('groups', 'all'):
        result['groups'] = groups(args.rows)
        ok &= all(result['groups']['checks'].values())
    if args.command in ('paths', 'matrix', 'all'):
        result['paths'] = paths()
        ok &= all(result['paths']['checks'].values())
    if args.command in ('matrix', 'all'):
        result['matrix'] = matrix(args.repeat)
        ok &= all(result['matrix']['checks'].values())
    if args.command == 'real' or (args.command == 'all' and args.files):
        try:
            result['real'] = real(args.files, args.media_seconds)
        except ValueError as error:
            parser.error(str(error))
        ok &= bool(args.files) and all(r.get('attempts') for r in result['real']['reports'])
    result['ok'] = bool(ok)
    text = json.dumps(result, ensure_ascii=False, indent=1, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + '\n')
    print(text if not args.out else json.dumps({'ok': result['ok'], 'out': args.out}))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
