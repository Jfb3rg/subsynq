from contextlib import suppress
from math import ceil, floor
from pathlib import Path

import reader_reuse as model_reuse
from asr_consensus import normalized
from cloud_runtime import CloudRequestError
from gap_words import read_window
from language_readers import reader_for, timed_rows
from specialist_retry import contradicted
from forced_alignment import LANGUAGES
from language_evidence import usable
from language_gaps import whisper_language
from language_map import MIN_LANGUAGE_PROBABILITY
from speech_intervals import distribute, skip_selected, speaker
from language_packs import LanguagePackOff
from language_regions import QWEN_LANGUAGES, UNREAD_MINIMUM_SECONDS, fitting_rows
from model_pause import ModelPaused


MAX_SECONDS = 2.
MIN_STRICT_SPEECH = .25
MAX_CHECKS = 2
MIN_LOCAL_LANGUAGE = .7
MIN_WORD_OVERLAP = .05
CONTEXT_WINDOWS = ((.35, .35), (.22, .35))


QWENLESS_REASON = 'qwen_cannot_name_language'     # Qwen3-ASR has no language name for it (no, nn, ta ...): no equivalent independent check exists


def single_word_witness(language):
    return 'qwen' if language in QWEN_LANGUAGES else None


def locally_supported_gaps(routing, rows, unavailable=None):
    units = routing.get('units') or []
    for unit in units:
        start, end = unit['start'], unit['end']
        earlier = unit.get('previous_evidence') or {}
        whisper = earlier.get('whisper') or {}
        language = (unit.get('qwen') or {}).get('language') or whisper.get('language')
        reader = reader_for(language)
        missing = [reason for reason, absent in ((QWENLESS_REASON, language not in QWEN_LANGUAGES),
                                                 ('no_word_time_aligner', language not in LANGUAGES)) if absent]
        if (unit.get('status') != 'generalist' or not unit.get('strict_vad_speech')
                or not UNREAD_MINIMUM_SECONDS <= end - start <= 2.5
                or reader is None
                or language != whisper.get('language') or (whisper.get('probability') or 0.) < MIN_LOCAL_LANGUAGE
                or (language in QWEN_LANGUAGES                 # Qwen can name it: both of its answers must agree
                    and {(earlier.get('qwen') or {}).get('language'), (unit.get('qwen') or {}).get('language')} != {language})
                or contradicted(unit, language)
                or any(row['start'] < end and start < row['end'] for row in rows)
                or any(other is not unit and other['start'] < end and start < other['end'] for other in units)):
            continue
        strict = routing.get('strict_speech') or []
        if not any(min(end, item['end']) - max(start, item['start']) >= MIN_STRICT_SPEECH for item in strict):
            continue
        if missing:
            if unavailable is not None:
                unavailable.append({'owner_start': start, 'owner_end': end, 'language': language,
                                    'speaker': speaker(unit), 'reader': dict(reader), 'status': 'witness_unavailable', 'reasons': missing})
            continue
        # Use the local language probe's bounds and stop before other clips or rows.
        first = max((item['end'] for item in (*units, *rows) if item['end'] <= start),
                    default=0.)
        last = min((item['start'] for item in (*units, *rows) if item['start'] >= end),
                   default=end + CONTEXT_WINDOWS[0][1])
        first = max(first, earlier.get('context_start', start))
        last = min(last, earlier.get('context_end', end))
        # Round extensions inward to whole centiseconds, preserving the owned bounds.
        windows = list(dict.fromkeys(
            (min(start, ceil(max(first, start - lead) * 100 - 1e-8) / 100),
             max(end, floor(min(last, end + tail) * 100 + 1e-8) / 100))
            for lead, tail in CONTEXT_WINDOWS))
        windows = [window for window in windows if window != (start, end)]
        if windows:
            yield {'owner_start': start, 'owner_end': end, 'language': language, 'reader': dict(reader),
                   'speaker': speaker(unit), 'allow_empty_specialist': True}, windows


def supported_words(decoded, witness, region):
    from language_map import number

    start, end = region['owner_start'], region['owner_end']
    if whisper_language(witness.get('language')) != region['language'] or not usable(witness.get('text')):
        return False
    primary = [word for row in decoded for word in row['asr_words'] if normalized(word['text'])]
    independent = []
    previous = 0.
    for word in witness.get('items') or []:
        a, b = number(word.get('start')), number(word.get('end'))
        if a is None or b is None or not previous <= a <= b <= region['end'] - region['start'] + .00001:
            return False
        previous = b
        at, to = region['start'] + a, region['start'] + b
        text = normalized(word.get('text') or '')
        if text and start <= (at + to) / 2 < end:
            independent.append({'start': at, 'end': to, 'text': text})
    return len(primary) >= 2 and len(primary) == len(independent) and all(
        normalized(p['text']) == q['text']
        and start - .00001 <= min(p['start'], q['start'])
        and max(p['end'], q['end']) <= end + .00001
        and min(p['end'], q['end']) - max(p['start'], q['start']) >= MIN_WORD_OVERLAP - .00001
        for p, q in zip(primary, independent))


def recover_locally_supported_gaps(worker, job, media, models, device, audio, rows, plan, folder, checks, selected):
    _recover_local(worker, job, media, models, device, audio, rows, plan, folder, checks, selected)


def _recover_local(worker, job, media, models, device, audio, rows, plan, folder, checks, gaps):
    for index, (gap, windows) in enumerate(gaps):
        record = {**gap, 'status': 'unconfirmed', 'window_checks': []}
        checks.append(record)
        clip = Path(folder) / f'local-short-gap-{index}.wav'
        for start, end in windows:
            worker.check_cancelled(job['id'])
            region = {**gap, 'start': start, 'end': end, 'no_vad': True}
            probe = {'start': start, 'end': end}
            record['window_checks'].append(probe)
            try:
                worker.update_job(job['id'], 'transcribing', 56, 'Kontrollerar ordtider i kort ljudlucka',
                                  model=gap['reader']['label'])
                decoded = timed_rows(read_window(worker, job, media, models, device, audio, region, clip), region)
                probe['sent'] = True
                worker.validate_episode_segments(decoded)
                if not decoded or not usable(' '.join(row['source'] for row in decoded)):
                    probe['status'] = 'no_usable_specialist'
                    continue
                models.release_whisper()
                worker.release_cloud_gpu_memory()
                worker.check_cancelled(job['id'])
                witness = models.qwen(worker.qwen_transcribe, clip)
                probe.update(witness=witness, specialist_rows=decoded)
                if not supported_words(decoded, witness, region):
                    probe['status'] = 'disagreement'
                    continue
                kept, dropped = fitting_rows(decoded, rows, tolerance=0.)
                if dropped:
                    probe['status'] = 'overlap'
                    continue
                rows.extend(kept)
                plan['windows'] = [*plan.get('windows', ()), {**region, 'align_language': True}]
                record.update(status='recovered', word_timing_confirmed=True, rows=kept)
                probe['status'] = 'recovered'
                break
            except (worker.JobCancelled, CloudRequestError):
                raise
            except (ModelPaused, LanguagePackOff):
                record['status'] = probe['status'] = 'model_unavailable'
                break
            except (ValueError, worker.SourceQualityError):
                probe['status'] = 'timing_or_source_invalid'
            except (OSError, RuntimeError) as error:
                probe.update(status='check_failed', error_type=type(error).__name__)
            finally:
                models.release_whisper()
                models.release_qwen()
                worker.release_cloud_gpu_memory()


def short_gaps(routing, rows):
    speech = routing.get('speech') or []
    strict = routing.get('strict_speech') or []
    units = routing.get('units') or []
    candidates = []
    for unit in units:
        current = reader_for(unit.get('language'))
        if unit.get('status') != 'candidate' or current is None:
            continue
        contrary = [obs for obs in unit.get('native_observations') or []
                    if (obs.get('language_probability') or 0.) >= MIN_LANGUAGE_PROBABILITY
                    and (reader := reader_for(obs.get('language'))) and reader['id'] != current['id']]
        if not contrary:
            continue
        for span in speech:
            start, end = span['start'], span['end']
            if (not unit['start'] <= start < end <= unit['end']
                    or not UNREAD_MINIMUM_SECONDS <= end - start <= MAX_SECONDS
                    or any(row['start'] < end and start < row['end'] for row in rows)):
                continue
            support = [item for item in strict if item['start'] < end and start < item['end']]
            if not any(min(end, item['end']) - max(start, item['start']) >= MIN_STRICT_SPEECH
                       for item in support):
                continue
            matches = [obs for obs in contrary
                       if min(end, obs['end']) - max(start, obs['start']) >= MIN_STRICT_SPEECH]
            languages = {obs['language'] for obs in matches}
            if len(languages) != 1 or any(other is not unit and other['start'] < end and start < other['end']
                                          for other in units):
                continue
            language, = languages
            start, end = (round(value * 16000) / 16000 for value in (start, end))
            if start < unit['start'] or end > unit['end']:
                continue
            candidates.append({'start': start, 'end': end, 'owner_start': start, 'owner_end': end,
                               'language': language, 'reader': dict(reader_for(language)),
                               'previous_language': unit['language'], 'speech_spans': support,
                               **({'speaker': speaker(unit)} if speaker(unit) is not None else {}),
                               'allow_empty_specialist': True,
                               'native_probability': max(obs['language_probability'] for obs in matches)})
    return sorted(candidates, key=lambda gap: (-gap['native_probability'], gap['start']))


def available_readers(worker, device, candidates, excluded, *, witness=False):
    # Snapshot for selection only. The worker re-checks before load and reuse.
    if not candidates or getattr(worker, 'STANDARD_PIPELINE', False) is not True:
        return candidates
    import language_packs
    from model_pause import state
    config = getattr(worker, 'CONFIG', '/config')
    snapshot = language_packs.load(config)
    blocked = witness and state(config,model_id='qwen3-asr') in ('paused','unknown')
    available = []
    for item in candidates:
        reader = item.get('reader') or reader_for(item['language'])
        readiness = language_packs.reader_state(reader, snapshot, device)
        if blocked or readiness not in (None, 'ready'):
            excluded.append(dict(start=item['start'],end=item['end'],language=item['language'],speaker=speaker(item),
                                 reason='witness_unavailable' if blocked else readiness))
        else:
            available.append(item)
    return available


def recover_short_gaps(worker, job, media, models, device, audio, routing, rows, plan, folder):
    checks = plan['short_gap_checks'] = []
    candidates = short_gaps(routing, rows)
    # A native specialist observation nominates a new read. No text from the
    # foreign segment is copied. The reader and unhinted witness must agree.
    for obs in routing.get('observed_switches', []):
        from language_readers import GENERALIST
        a, b = obs['start'], obs['end']
        if any(r['start'] < b and r['end'] > a for r in rows):
            checks.append(dict(obs, status='overlap'))
            continue
        if not any(min(b,s['end'])-max(a,s['start']) >= MIN_STRICT_SPEECH
                   for s in routing.get('strict_speech', [])):
            checks.append(dict(obs, status='missing_speech_support'))
            continue
        if any(g['language']==obs['language'] and g['start'] < b and a < g['end'] for g in candidates):
            continue
        reader = reader_for(obs['language'])
        gap = dict(obs, owner_start=a, owner_end=b, reader=dict(reader or GENERALIST),
                   allow_empty_specialist=True, native_probability=0.)
        if not reader:
            gap.update(generalist=True, missing_specialist=obs['language'], allowed_languages=[obs['language']])
        candidates.append(gap)
    for gap in candidates:
        if single_word_witness(gap['language']) is None:
            checks.append({**gap, 'status': 'witness_unavailable', 'reasons': [QWENLESS_REASON]})
    stats = plan.setdefault('budgets', {})['short'] = {}
    local = [dict(start=g['owner_start'], end=g['owner_end'], language=g['language'], speaker=speaker(g), pair=(g,w))
             for g,w in locally_supported_gaps(routing, rows, checks)]
    pool = [g for g in candidates if single_word_witness(g['language'])] + local
    stats['excluded'] = [dict(start=g.get('start',g.get('owner_start')), end=g.get('end',g.get('owner_end')),
                              language=g['language'], speaker=speaker(g), reason=g['status']) for g in checks]
    pool = available_readers(worker, device, pool, stats['excluded'], witness=True)
    chosen = distribute(pool, MAX_CHECKS, stats, risk=lambda g:g.get('native_probability', 0.),
                        total=routing.get('duration_seconds'))
    supported = [g for g in chosen if 'pair' not in g]
    for index, gap in enumerate(supported):
        if any(row['start'] < gap['end'] and gap['start'] < row['end'] for row in rows):
            skip_selected(stats, gap, 'already_recovered')
            continue
        try:
            worker.check_cancelled(job['id'])
        except BaseException:
            with suppress(Exception):
                models.release_qwen()
            raise
        record = {**gap, 'status': 'pending'}
        checks.append(record)
        clip = Path(folder) / f'short-gap-{index}.wav'
        keep = False
        try:
            worker.update_job(job['id'], 'transcribing', 56,
                              'Kontrollerar kort tal på ett annat språk', model=gap['reader']['label'])
            stats['performed'] += 1
            reading = read_window(worker, job, media, models, device, audio, gap, clip)
            record['sent'] = True
            decoded = timed_rows(reading, gap)
            worker.validate_episode_segments(decoded)
            text = ' '.join(row['source'] for row in decoded)
            record['specialist_text'] = text
            if (not usable(text, 2) or any(row['source_language'] != gap['language']
                    or row['start'] < gap['start'] or row['end'] > gap['end']
                    or any(word['end'] <= word['start'] for word in row['asr_words']) for row in decoded)):
                record['status'] = 'no_usable_specialist'
                if index + 1 < len(supported) and hasattr(models, 'keep_for_next'):
                    keep = models.keep_for_next(job, device, gap['reader'], supported[index+1]['reader']) is True
                continue
            models.release_whisper()
            worker.release_cloud_gpu_memory()
            worker.check_cancelled(job['id'])
            if gap.get('generalist'):
                from region_routing import pcm_clip
                pcm_clip(audio, clip, gap['start'], gap['end'])
            witness = models.qwen(worker.qwen_identify, clip)
            record['witness'] = witness
            if ((witness.get('validation') or {}).get('status', 'valid') != 'valid'
                    or whisper_language(witness.get('language')) != gap['language']
                    or normalized(text) != normalized(witness.get('text') or '')):
                record['status'] = 'disagreement'
                continue
            kept, dropped = fitting_rows(decoded, rows, tolerance=0.)
            if dropped:
                record['status'] = 'overlap'
                continue
            rows.extend(kept)
            # Keep the new row's exact specialist clip available to later source reviews.
            plan['windows'] = [*plan.get('windows', ()), {**gap, 'align_language': True}]
            record.update(status='recovered', rows=kept)
            stats['recovered'] += 1
        except (worker.JobCancelled, CloudRequestError):
            raise
        except (ModelPaused, LanguagePackOff):
            record['status'] = 'model_paused'
        except (ValueError, worker.SourceQualityError):
            record['status'] = 'timing_or_source_invalid'
        except (OSError, RuntimeError) as error:
            record.update(status='check_failed', error_type=type(error).__name__)
        finally:
            models.release_whisper()
            if not keep:
                models.release_qwen()
                worker.release_cloud_gpu_memory()
    before = len(checks)
    remaining = []
    for item in chosen:
        if 'pair' not in item:
            continue
        if any(r['start'] < item['end'] and item['start'] < r['end'] for r in rows):
            skip_selected(stats, item, 'already_recovered')
        else:
            remaining.append(item['pair'])
    recover_locally_supported_gaps(worker, job, media, models, device, audio, rows, plan, folder,
                                   checks, remaining)
    stats['performed'] += len(checks)-before
    stats['recovered'] += sum(r['status']=='recovered' for r in checks[before:])


def uncovered_language_runs(unit, rows):
    run = []
    for obs in sorted(unit.get('native_observations') or [], key=lambda item: item['start']):
        lang = obs.get('language')
        a, b = obs['start'], obs['end']
        eligible = (lang != unit.get('language') and reader_for(lang)
                    and (obs.get('language_probability') or 0.) >= MIN_LOCAL_LANGUAGE
                    and not any(r['start'] < b and a < r['end'] for r in rows))
        if run and (not eligible or lang != run[-1]['language']
                    or a - run[-1]['end'] > .5 or b - run[0]['start'] > 12
                    or any(r['start'] < a and run[-1]['end'] < r['end'] for r in rows)):
            yield run
            run = []
        if eligible:
            run.append(obs)
    if run:
        yield run


def confirm_single_word_switch(worker, job, models, audio, folder, record, row, start, end):
    from region_routing import pcm_clip

    language = row['source_language']
    checks = record.setdefault('single_word_checks', [])
    entry = {'start': start, 'end': end, 'language': language, 'specialist': row['source']}
    worker.check_cancelled(job['id'])
    if single_word_witness(language) is None:
        checks.append({**entry, 'confirmed': False, 'status': 'equivalent_check_missing', 'reasons': [QWENLESS_REASON]})
        return False
    clip = Path(folder) / 'single-word-switch.wav'
    pcm_clip(audio, clip, start, end)       # invalid PCM still stops the whole run's check, as before
    try:
        witness = models.qwen(worker.qwen_identify, clip)
    except (worker.JobCancelled, CloudRequestError):
        raise
    except (ModelPaused, LanguagePackOff) as error:
        checks.append({**entry, 'confirmed': False, 'status': 'model_unavailable', 'error': type(error).__name__})
        return False
    except (OSError, RuntimeError, ValueError) as error:
        checks.append({**entry, 'confirmed': False, 'status': 'check_failed', 'error': type(error).__name__})
        return False
    agrees = (whisper_language(witness.get('language')) == language
              and normalized(witness.get('text', '')) == normalized(row['source']))
    checks.append({**entry, 'witness': witness, 'confirmed': agrees, 'status': 'confirmed' if agrees else 'disagreement'})
    return agrees


def recover_unread_language(worker, job, media, models, device, audio, routing, rows, plan, folder):
    checks = plan['unread_language_checks'] = []
    total = (routing.get('duration_seconds') or (job.get('language_map') or {}).get('duration_seconds'))
    candidates = []
    for unit in routing.get('units', []):
        if unit.get('status') != 'candidate' or not unit.get('strict_vad_speech'):
            continue
        for run in uncovered_language_runs(unit, rows):
            if not total:
                continue
            a, b = run[0]['start'], run[-1]['end']
            if not any(s['start'] < b and a < s['end'] for s in routing.get('strict_speech', [])):
                continue
            candidates.append(dict(start=a, end=b, language=run[0]['language'],
                                   speaker=speaker(unit), risk=max(o['language_probability'] for o in run)))
    stats = plan.setdefault('budgets', {})['unread_language'] = {}
    stats['excluded'] = []
    candidates = available_readers(worker, device, candidates, stats['excluded'])
    for selected in distribute(candidates, MAX_CHECKS, stats, risk=lambda g:g['risk'], total=total):
        a,b,lang = selected['start'], selected['end'], selected['language']
        if any(r['start'] < b and r['end'] > a for r in rows):
            skip_selected(stats, selected, 'already_recovered')
            continue
        stats['performed'] += 1
        record = {'owner_start': a, 'owner_end': b, 'language': lang, 'reader': reader_for(lang), 'rows': [],
                  'speaker': speaker(selected)}
        checks.append(record)
        evidence = []
        windows = []
        try:
            # SUBSYNQ_REUSE_MODELS=gap: only a clean last check may keep
            # the same specialist for check_gap_words; otherwise released as before.
            with model_reuse.attempt(models, 'gap', job, reader_for(lang)):
                for pad in (.5, 1.5):
                    worker.check_cancelled(job['id'])
                    region = {**record, 'reader': dict(reader_for(lang)), 'allow_empty_specialist': True,
                              'start': round(max(0., a-pad)*16000)/16000,
                              'end': round(min(total, b+pad)*16000)/16000}
                    region.pop('rows')
                    region.pop('window_checks', None)
                    windows.append(region)
                    clip = Path(folder)/'unread-language.wav'
                    result = read_window(worker, job, media, models, device, audio, region, clip)
                    record.setdefault('window_checks', []).append(dict(start=region['start'], end=region['end'], sent=True))
                    decoded = timed_rows(result, region)
                    worker.validate_episode_segments(decoded)
                    evidence.append(decoded)
                confirmed = []
                witness = [w for row in evidence[1] for w in row['asr_words']]
                for row in evidence[0]:
                    words = row['asr_words']
                    if not words or not usable(row['source'], 1):
                        continue
                    if any(all(normalized(w['text']) == normalized(v['text'])
                               and min(w['end'], v['end']) > max(w['start'], v['start'])
                               for w, v in zip(words, witness[i:i+len(words)]))
                           for i in range(len(witness)-len(words)+1)):
                        confirmed.append(row)
                accepted = []
                for row in confirmed:
                    if len(normalized(row['source']).split()) == 1:
                        left, right = (a, b) if len(confirmed) == 1 else (row['start'], row['end'])
                        if not confirm_single_word_switch(worker, job, models, audio, folder, record, row, left, right):
                            continue
                    accepted.append(row)
                kept, _ = fitting_rows(accepted, rows, tolerance=0.)
                rows.extend(kept)
                if kept:
                    stats['recovered'] += 1
                    plan.setdefault('windows', []).append(windows[0])
                record.update(status='recovered' if kept else 'unconfirmed', rows=kept)
        except (worker.JobCancelled, CloudRequestError):
            raise
        except (ModelPaused, LanguagePackOff, ValueError, worker.SourceQualityError) as error:
            record.update(status='unavailable_or_invalid', error_type=type(error).__name__)
        finally:
            models.release_qwen()
            model_reuse.release_cloud(worker, models)
