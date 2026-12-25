import inference_speed
import context_policy
import pipeline_text_speed

FORMAT = 'subsynq-model-load-replay'
ENGINE_FORMAT = 'subsynq-engine-prompts'
SUMMARY_FORMAT = 'subsynq-model-load-replay-summary'
FINAL_PHASES = ('final_review', 'english_final_review')
PHASES = ('source_review', 'translation', 'english_translation', 'final_review', 'english_final_review', 'cleanup', 'other')
VARIANTS = {'A': ('reported', False), 'B': ('computed', False), 'C': ('reported', True), 'D': ('computed', True)}
BATCHES = ('auto', '512', '1024')
FINAL_CONTEXT = 8192
FINAL_MODEL = 'gemma4:12b'
LEGACY_SHARE = .6               # worker.ENGINE_SLOW_SHARE
LEGACY_MINIMUM = 1500           # worker.log_model_timing: only a long prompt
BLOCK_LIST = 64


def _int(value, *, positive=False, optional=False):
    if value is None and optional:
        return True
    return type(value) is int and (value > 0 if positive else value >= 0)


def _problem(problems, code):
    problems[code] = problems.get(code, 0) + 1


def validate_case(case):
    problems = {}
    if not isinstance(case, dict) or not isinstance(case.get('events'), list):
        return None, [], {'invalid_case': 1}
    device = case.get('device')
    if not isinstance(device, str) or not device or len(device) > 64:
        _problem(problems, 'invalid_device')
        device = None
    events, keys = [], {}
    for event in case['events']:
        kind = event.get('kind') if isinstance(event, dict) else None
        if kind == 'block':
            events.append({'kind': 'block'})
        elif kind == 'unload':
            confirmed = event.get('confirmed')
            if type(confirmed) is not bool:
                _problem(problems, 'invalid_unload')
                continue
            events.append({'kind': 'unload', 'confirmed': confirmed, 'resets_legacy': event.get('resets_legacy', True) is not False})
        elif kind == 'call':
            ok = (isinstance(event.get('model'), str) and 0 < len(event['model']) <= 64
                  and _int(event.get('num_ctx'), positive=True) and _int(event.get('num_batch'), positive=True, optional=True)
                  and _int(event.get('reported_tokens')) and _int(event.get('prompt_ns'), positive=True)
                  and _int(event.get('computed_tokens'), optional=True)
                  and _int(event.get('engine_batch'), positive=True, optional=True) and _int(event.get('engine_ubatch'), positive=True, optional=True)
                  and (event.get('key') is None or (isinstance(event['key'], str) and 0 < len(event['key']) <= 64))
                  and type(event.get('concurrent', False)) is bool)
            if not ok:
                _problem(problems, 'invalid_call')
                continue
            phase = event.get('phase') if event.get('phase') in PHASES else 'other'
            call = {'kind': 'call', 'phase': phase, **{name: event.get(name) for name in (
                'model', 'num_ctx', 'num_batch', 'reported_tokens', 'prompt_ns', 'computed_tokens', 'key', 'engine_batch', 'engine_ubatch',
                'num_predict', 'prompt_bound', 'preflight_tokens', 'engine_restarted', 'context_profile_verified')},
                'concurrent': event.get('concurrent', False)}
            if call['key'] is not None:
                keys[call['key']] = keys.get(call['key'], 0) + 1
            events.append(call)
        else:
            _problem(problems, 'unknown_event')
    for call in events:
        if call['kind'] == 'call' and call['key'] is not None and keys[call['key']] > 1:
            _problem(problems, 'ambiguous_key')
            call['key'] = None
            call['ambiguous'] = True
    return device, events, problems


def link_engine(case_id, events, records, problems):
    matches = {}
    for record in records or ():
        if isinstance(record, dict) and record.get('case') == case_id and isinstance(record.get('key'), str):
            matches.setdefault(record['key'], []).append(record)
    for call in events:
        if call['kind'] != 'call':
            continue
        call['verified'], call['verify'] = None, 'missing'
        inline = None
        if call['computed_tokens'] is not None:
            inline, call['verify'] = inference_speed.check_prompt_pair(call['computed_tokens'], call['prompt_ns'], call['reported_tokens'], 'response')
        found = matches.get(call['key'], []) if call['key'] is not None else []
        if len(found) > 1:
            _problem(problems, 'ambiguous_engine_record')
            call['verify'] = 'ambiguous'
            continue
        if found:
            record = found[0]
            if record.get('reported_tokens') != call['reported_tokens']:
                _problem(problems, 'reported_mismatch')
                call['verify'] = 'mismatch'
                continue
            linked, reason = inference_speed.check_prompt_pair(record.get('computed_tokens'), record.get('prompt_ns'), record.get('reported_tokens'), 'engine')
            if linked is None:
                _problem(problems, 'invalid_engine_record')
                call['verify'] = reason
                continue
            if inline is not None and (inline.tokens, inline.nanoseconds) != (linked.tokens, linked.nanoseconds):
                _problem(problems, 'conflicting_sources')
                call['verify'] = 'conflict'
                continue
            call['verified'], call['verify'] = linked, 'engine'
        elif inline is not None:
            call['verified'] = inline
        elif call['computed_tokens'] is not None:
            _problem(problems, 'invalid_computed')
    for key, found in matches.items():
        if not any(call['kind'] == 'call' and call.get('key') == key for call in events):
            _problem(problems, 'unlinked_engine_record')
    return events


def final_context(call, device):
    if (call['phase'] in FINAL_PHASES and device == 'cpu' and call['model'] == FINAL_MODEL and call['num_ctx'] == 4096):
        return FINAL_CONTEXT, True
    return call['num_ctx'], False


def final_batch(call, device, ctx, batch):
    if batch == 'auto' or call['phase'] not in FINAL_PHASES:
        return call['num_batch']
    options = {'num_ctx': ctx, **({'num_batch': call['num_batch']} if call['num_batch'] is not None else {})}
    trial = inference_speed.batch_trial({'model': call['model'], 'options': options}, pipeline=True, job_id=1, device=device, cloud=False, value=batch)
    return (trial.get('options') or {}).get('num_batch')


def simulate(device, events, variant, *, batch='auto', problems=None):
    trial = variant if variant in ('translation', 'full', 'generation', 'exact') else None
    basis, fixed = VARIANTS['A' if trial else variant]
    loaded, uncertain = None, False
    best, engine_slow = 0.0, False
    counts = dict(starts=0, uncertain_starts=0, context_reloads=0, slow_releases=0, legacy_warnings=0, calls=0, long_calls=0,
                  unverified_long=0, final_context_changed=0, final_context_not_eligible=0, batch_changed=0,
                  batch_verified=0, batch_mismatch=0, batch_auto_observed=0, batch_not_observed=0)
    counts.update(budget_refused=0, unsupported=0, instance_changes=0)
    block_warnings, warnings_now = [], 0
    monitor = pipeline_text_speed.TextSpeedMonitor(mode='report', shared_engine=device != 'cpu', owner=0)
    for event in events:
        if event['kind'] == 'unload':
            if event['confirmed']:
                loaded = None
            else:
                uncertain = True
            if event['resets_legacy']:
                best, engine_slow = 0.0, False
            monitor.engine_released(None if loaded is None else loaded[0], confirmed=event['confirmed'])
            continue
        if event['kind'] == 'block':
            released = device == 'cpu' and engine_slow
            if released:
                counts['slow_releases'] += 1
                previous = loaded
                loaded, best, engine_slow = None, 0.0, False
                monitor.block_boundary(released=True)
                monitor.engine_released(previous[0] if previous else None, confirmed=True)
            else:
                monitor.block_boundary(released=False)
            block_warnings.append(warnings_now)
            warnings_now = 0
            continue
        call = event
        counts['calls'] += 1
        ctx, changed = final_context(call, device) if fixed else (call['num_ctx'], False)
        if trial and trial != 'generation':
            bound = call.get('prompt_bound')
            predicted = call.get('preflight_tokens')
            if (trial == 'exact' and type(predicted) is int and predicted == call['reported_tokens']
                    and type(bound) is int and 0 < predicted <= bound):
                bound = predicted
            ctx, reason = context_policy.decide(
                'full' if trial == 'exact' else trial, phase=call['phase'], model=call['model'], device=device, ctx=ctx,
                batch=call['num_batch'], bound=bound, predict=call.get('num_predict'),
                revision=context_policy.CPU.revision, capacity=call.get('context_profile_verified') is True)
            changed = reason == 'raised'
            counts['budget_refused'] += reason == 'budget'
            counts['unsupported'] += reason == 'unsupported'
        counts['final_context_changed'] += changed
        if fixed and call['phase'] in FINAL_PHASES and not changed and call['num_ctx'] == 4096:
            counts['final_context_not_eligible'] += 1
        requested_batch = final_batch(call, device, ctx, batch)
        if trial and batch != 'auto':

            # retain their original final-only batch semantics.
            options = {'num_ctx': ctx, 'num_batch': call['num_batch']}
            candidate = inference_speed.batch_trial({'model': call['model'], 'options': options},
                pipeline=True, job_id=1, device=device, cloud=False, value=batch)
            requested_batch = candidate['options']['num_batch']
        counts['batch_changed'] += requested_batch != call['num_batch']
        key = (call['model'], ctx, requested_batch)
        restart = call.get('engine_restarted') is True
        if key != loaded or uncertain or restart:
            if trial == 'generation':
                best, engine_slow = 0.0, False
            if restart:
                counts['instance_changes'] += 1
            counts['starts'] += 1
            counts['uncertain_starts'] += uncertain
            if loaded is not None and loaded[0] == call['model'] and not uncertain:
                counts['context_reloads'] += 1
            loaded, uncertain = key, False
            if changed or requested_batch != call['num_batch']:
                counts['batch_not_observed'] += 1
            elif call['engine_batch'] is None:
                counts['batch_not_observed'] += 1
            elif call['num_batch'] is None:
                counts['batch_auto_observed'] += 1
            else:
                counts['batch_verified' if call['engine_batch'] == call['num_batch'] else 'batch_mismatch'] += 1
        monitor.started({'model': call['model']})
        count = call['reported_tokens'] if basis == 'reported' else (call['verified'].tokens if call['verified'] else None)
        duration = call['prompt_ns'] if basis == 'reported' else (call['verified'].nanoseconds if call['verified'] else None)
        legacy_slow = None
        counts['long_calls'] += call['reported_tokens'] >= LEGACY_MINIMUM
        if basis == 'computed' and call['verified'] is None and call['reported_tokens'] >= LEGACY_MINIMUM:
            counts['unverified_long'] += 1
        if count is not None and count >= LEGACY_MINIMUM and duration:
            speed = count * 1e9 / duration
            best = max(best, speed)
            legacy_slow = engine_slow = speed < LEGACY_SHARE * best
            warnings_now += legacy_slow
        request = {'model': call['model'], 'options': {'num_ctx': ctx, **({'num_batch': requested_batch} if requested_batch is not None else {})}}
        result = {'prompt_eval_count': call['reported_tokens'], 'prompt_eval_duration': call['prompt_ns']}
        # The guarded alternative judges the old rule on the reported basis; in B and D the old limits already run on verified counts.
        monitor.observe(request, result, job_id=1, attempt=1, device=device, legacy_slow=legacy_slow if basis == 'reported' else None,
                        verified=call['verified'],
                        concurrent=call['concurrent'])
    if warnings_now or not block_warnings:
        block_warnings.append(warnings_now)
    counts['legacy_warnings'] = sum(block_warnings)
    reasons = []
    if trial:
        if counts['budget_refused']:
            reasons.append('budget')
        if counts['unsupported']:
            reasons.append('unsupported')
        if counts['batch_not_observed'] or counts['batch_mismatch']:
            reasons.append('batch_not_verified')
        if counts['uncertain_starts']:
            reasons.append('uncertain_starts')
    if basis == 'computed' and counts['unverified_long']:
        reasons.append('unverified_long_calls')
    if not any(event['kind'] == 'block' for event in events):
        reasons.append('no_block_markers')
    if device is None:
        reasons.append('unknown_device')
    if problems:
        reasons.extend(sorted(code for code in problems if code in ('invalid_call', 'ambiguous_key', 'ambiguous_engine_record', 'reported_mismatch',
                                                                     'conflicting_sources', 'invalid_engine_record', 'invalid_unload')))
    summary = monitor.summary()
    return {**counts, 'status': 'insufficient' if reasons else 'complete', 'reasons': reasons,
            'warnings_per_block': block_warnings[:BLOCK_LIST], 'blocks_listed_dropped': max(0, len(block_warnings) - BLOCK_LIST),
            'guard': summary['guards'], 'guard_suppressed_releases': summary['releases_guard_suppressed'],
            'new_rule': summary['outcomes'], 'cold_ratios': summary['cold_ratios']}


def budget_diagnostics(events):
    calls = (event for event in events if event['kind'] == 'call')
    gaps = []
    for index, call in enumerate(calls, 1):
        inputs, quota = call.get('reported_tokens'), call.get('num_predict')
        if (call.get('model') != context_policy.CPU.model or not _int(inputs, positive=True)
                or not _int(quota, positive=True) or call['num_ctx'] not in context_policy.SIZES):
            continue
        required = inputs + quota + context_policy.CPU.reserve
        if required > call['num_ctx']:
            gaps.append(dict(call=index, original=call['num_ctx'], required=required,
                             minimum=next((size for size in context_policy.SIZES if size >= required), None)))
    return dict(shortfalls=len(gaps), examples=gaps[:BLOCK_LIST])


def replay_case(case, *, index, engine_records=None, batch='auto', variants=tuple(VARIANTS)):
    device, events, problems = validate_case(case)
    case_id = case.get('id') if isinstance(case, dict) else None
    link_engine(case_id, events, engine_records, problems)
    out = {'case': f'case-{index}', 'synthetic': bool(isinstance(case, dict) and case.get('synthetic') is True),
           'device': device if device in ('cpu', 'cuda', 'amd', 'cloud_gpu', 'cloud_cpu') else ('other' if device else None),
           'batch': batch, 'problems': dict(sorted(problems.items())),
           'trials562': {'diagnostics': budget_diagnostics(events),
                         'exact': simulate(device, events, 'exact', batch=batch, problems=problems)},
           'trials560': {name: simulate(device, events, name, batch=batch, problems=problems)
                         for name in ('generation', 'translation', 'full')},
           'variants': {variant: simulate(device, events, variant, batch=batch, problems=problems) for variant in variants}}
    return out


def replay(document, *, engine=None, batch='auto'):
    if batch not in BATCHES:
        raise ValueError('batch')
    if not isinstance(document, dict) or document.get('format') != FORMAT or document.get('version') != 1 or not isinstance(document.get('cases'), list):
        raise ValueError('not a replay document')
    records = None
    if engine is not None:
        if not isinstance(engine, dict) or engine.get('format') != ENGINE_FORMAT or engine.get('version') != 1 or not isinstance(engine.get('records'), list):
            raise ValueError('not an engine document')
        keys = [case['id'] for case in document['cases'] if isinstance(case, dict) and isinstance(case.get('id'), str)]
        if len(set(keys)) != len(keys):
            raise ValueError('ambiguous_case')
        records = engine['records']
    cases = [replay_case(case, index=number, engine_records=records, batch=batch) for number, case in enumerate(document['cases'], 1)]
    totals = {variant: {field: sum(case['variants'][variant][field] for case in cases)
                        for field in ('starts', 'slow_releases', 'context_reloads', 'legacy_warnings', 'guard_suppressed_releases')}
              for variant in VARIANTS}
    for variant in VARIANTS:
        totals[variant]['insufficient_cases'] = sum(case['variants'][variant]['status'] != 'complete' for case in cases)
    return {'format': SUMMARY_FORMAT, 'version': 1, 'batch': batch, 'cases': cases, 'totals': totals}


def cases_from_worker_log(lines, *, device):
    import json
    jobs, counts = {}, {}
    for line in lines:
        try:
            record = json.loads(line)
        except (ValueError, TypeError):
            continue
        if not isinstance(record, dict) or type(record.get('job_id')) is not int:
            continue
        events = jobs.setdefault(record['job_id'], [])
        if record.get('event') == 'text_speed_block':
            events.append({'kind': 'block'})
        elif record.get('event') in ('model_complete', 'model_error') and record.get('done_reason') == 'unload':
            events.append({'kind': 'unload', 'confirmed': record.get('event') == 'model_complete', 'resets_legacy': False})
        elif record.get('event') in ('model_complete', 'model_error'):
            seconds, reported = record.get('prompt_eval_seconds'), record.get('prompt_eval_count')
            if type(reported) is not int or not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or seconds <= 0:
                continue
            ctx = record.get('requested_ctx') if type(record.get('requested_ctx')) is int else record.get('num_ctx')
            check = record.get('text_speed') if isinstance(record.get('text_speed'), dict) else {}
            computed = check.get('computed_tokens') if check.get('basis') in ('response', 'engine') else None
            ordinal = counts[record['job_id']] = counts.get(record['job_id'], 0) + 1
            events.append({'kind': 'call', 'phase': record.get('phase'), 'model': record.get('model'), 'num_ctx': ctx,
                           'num_batch': record.get('num_batch'), 'reported_tokens': reported, 'prompt_ns': round(seconds * 1e9),
                           'num_predict': record.get('num_predict'), 'prompt_bound': record.get('prompt_bound'),
                           'preflight_tokens': record.get('preflight_tokens'),
                           'context_profile_verified': record.get('context_profile_verified') is True,
                           'engine_restarted': record.get('engine_restarted') is True,
                           'computed_tokens': computed if type(computed) is int else None, 'key': f'n{ordinal}'})
    return {'format': FORMAT, 'version': 1, 'source': 'worker_log',
            'cases': [{'id': f'job-{job}', 'device': device, 'events': events} for job, events in sorted(jobs.items())]}


# ---------------------------------------------------------------------------------------------------------------------------------------------------


def _call(phase, ctx, reported, speed=None, *, computed=None, ns=None, batch=None):
    computed = reported if computed is None else computed
    ns = int(computed * 1e9 / speed) if ns is None else ns
    return {'kind': 'call', 'phase': phase, 'model': FINAL_MODEL, 'num_ctx': ctx, 'num_batch': batch,
            'reported_tokens': reported, 'prompt_ns': ns, 'computed_tokens': computed,
            'prompt_bound': len(('x' * reported).encode()) + context_policy.CPU.template_bytes, 'num_predict': 1024, 'context_profile_verified': True}


BLOCK = {'kind': 'block'}

SYNTHETIC_CASES = [
    {'id': 'reference-sequence', 'synthetic': True, 'device': 'cpu',
     'expected_starts': {'A': 5, 'B': 5, 'C': 4, 'D': 3},
     'events': [
         _call('source_review', 12288, 5200, 35.0), _call('source_review', 12288, 4800, 34.6),
         _call('translation', 2048, 900, 36.0), _call('translation', 2048, 950, 35.5),
         _call('final_review', 8192, 3000, 36.0), BLOCK, _call('final_review', 8192, 3100, 36.4), BLOCK,
         _call('final_review', 8192, 2900, 35.8),

         _call('final_review', 4096, 4079, computed=892, ns=26_441_000_000), _call('final_review', 4096, 2600, 36.5),
         # comparison: the old rule releases before it
         BLOCK, _call('final_review', 8192, 3000, 36.2), _call('final_review', 8192, 2800, 36.0)]},
    {'id': 'verified-collapse', 'synthetic': True, 'device': 'cpu',
     'events': [_call('final_review', 8192, 3000, 36.0), BLOCK, _call('final_review', 8192, 3000, 37.0), BLOCK,
                _call('final_review', 8192, 3000, 36.5), BLOCK, _call('final_review', 8192, 4000, 15.0), BLOCK,
                _call('final_review', 8192, 3000, 36.0)]},
    {'id': 'inflated-current', 'synthetic': True, 'device': 'cpu',
     'events': [_call('final_review', 8192, 3000, 36.0), _call('final_review', 8192, 3000, 36.5),
                _call('final_review', 8192, 4079, computed=892, ns=26_441_000_000),
                # a real collapse to 15 tokens/s whose reported count is inflated by a reused prefix: reported 40.0 tokens/s
                _call('final_review', 8192, 4000, computed=1500, ns=100_000_000_000), BLOCK, _call('final_review', 8192, 3000, 36.0)]},
]


def synthetic_document():
    return {'format': FORMAT, 'version': 1, 'source': 'synthetic', 'cases': [dict(case) for case in SYNTHETIC_CASES]}
