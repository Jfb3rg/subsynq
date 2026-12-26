import gc
import wave

import specialist_reread
from model_checks import Checks, failure_reason, guard
from language_readers import READERS
from word_check import gpu_witness
from language_evidence import (needs_confirmation, candidate_languages, decide_evidence, usable, similarity, MIN_SIMILARITY, RULE)

MODEL_LABEL = 'Specialist, Qwen3-ASR och Whisper large-v2 · ordbevis'
SAVE_EVERY = 20
SPLIT_MINIMUM = 2.0         # seconds: a shorter clip is not cut
PIECE_MINIMUM = .4          # seconds: a shorter stretch of speech is not a piece


def qwen_hint(worker, language):
    return (worker.QWEN_LANGUAGE_HINTS.get(language)
            or next((name.title() for name, code in worker.QWEN_TO_WHISPER.items() if code == language), None))


def skipped(worker, device):
    if not getattr(worker, 'WORD_EVIDENCE_ENABLED', False):
        return 'avstängd (SUBSYNQ_WORD_EVIDENCE=0)'
    if not worker.SECOND_READER_ENABLED:
        return 'avstängd (SUBSYNQ_SECOND_READER=0)'
    reason = specialist_reread.witness_allowed(worker, device)
    if reason:
        return reason
    for model_id in ('qwen3-asr', 'whisper-large-v2'):
        guard(worker, model_id=model_id)
        if not getattr(getattr(worker, 'MODEL_JOB', None), 'device', None):
            note = specialist_reread._paused(model_id)
            if note:
                from model_pause import ModelPaused, ModelStatusUnknown
                error = ModelPaused if 'pausad' in note else ModelStatusUnknown
                raise error(model_id=model_id)
    return None


def cached(cache, item, allowed=None):
    # A07: only the languages allowed today can be returned; saved readings of other languages never decide.
    saved = cache.get(item, 'evidence', allowed=allowed) if allowed is not None else cache.get(item, 'evidence')
    if not isinstance(saved, dict):
        return {'readings': {}, 'witness': None}
    readings = saved.get('readings') if isinstance(saved.get('readings'), dict) else {}
    # A failed request is not reusable acoustic evidence. Keep every successful
    successful = lambda reading: {k: v for k, v in reading.items() if k != 'error'}
    return {'readings': {str(language): successful(reading) for language, reading in readings.items() if isinstance(reading, dict)},
            'witness': successful(saved['witness']) if isinstance(saved.get('witness'), dict) else None}


def split_by_pauses(worker, audio, a, b):
    import numpy as np
    first, last = round(a * 16000), round(b * 16000)
    with wave.open(str(audio)) as handle:
        handle.setpos(first)
        data = handle.readframes(last - first)
    samples = np.frombuffer(data, dtype='<i2').astype(np.float32) / 32768
    spans = worker.get_speech_timestamps(samples, worker.VadOptions(threshold=.5, min_speech_duration_ms=250, min_silence_duration_ms=300, speech_pad_ms=100))
    return [((first + span['start']) / 16000, (first + span['end']) / 16000) for span in spans
            if isinstance(span.get('start'), int) and isinstance(span.get('end'), int) and 0 <= span['start'] < span['end'] <= len(samples)
            and span['end'] - span['start'] >= PIECE_MINIMUM * 16000]


def build_entry(item, key, folder, supported, cache):
    a, b = round(item['start'] * 16000) / 16000, round(item['end'] * 16000) / 16000
    candidates = candidate_languages(item, supported)
    saved = cached(cache, item, candidates)
    entry = {'key': key, 'item': item, 'a': a, 'b': b, 'clip': folder / f'evidence-{key}.wav', 'saved': saved,
             'candidates': candidates}
    for language in entry['candidates']:
        saved['readings'].setdefault(language, {})
    return entry


def witness_text(answer):
    if not isinstance(answer, dict) or not isinstance(answer.get('text'), str):
        raise ValueError('Ogiltigt vittnessvar.')
    verdict = answer.get('validation')
    if verdict is not None and verdict.get('status') not in ('valid', 'valid_empty'):
        raise ValueError(f"Vittnets svar får inte styrka ordvalet ({verdict.get('status')}, {verdict.get('language')}).")
    return str(answer.get('text') or '').strip()


def gather(worker, job, media, models, device, audio, entries, cache, clipper, progress, checks):
    counter = {'saved': 0}

    def remember(force=False):
        counter['saved'] += 1
        if force or counter['saved'] % SAVE_EVERY == 0:
            for entry in entries:
                # Permission failures while consulting a complete cache hit must
                # not overwrite the valid answer with a new failure record.
                saved = entry['saved']
                denied = entry.get('denied_cache', set())
                if denied:
                    saved = {'readings': {k: v for k, v in saved['readings'].items() if k not in denied},
                             'witness': None if None in denied else saved['witness']}
                cache.put(entry['item'], 'evidence', saved)
            cache.save()

    def record(entry, mid, outcome, reason=None, cached=False):
        checks.record(entry['item'], mid, outcome, reason, cached=cached, stage='word_evidence')

    def failed(entry, target, mid, error, *, loading=False):
        reason = failure_reason(error)
        if loading and reason == 'request_failed':
            reason = 'load_failed'
        target['error'] = reason
        record(entry, mid, 'failed', reason)
        if reason in ('load_failed', 'paused', 'unknown', 'disabled', 'installing', 'unsupported'):
            checks.blocked[mid] = reason
        technical(error)

    def permitted(entry, target, mid, **selector):
        if mid in checks.blocked:
            target['error'] = checks.blocked[mid]
            record(entry, mid, 'skipped_checks', target['error'])
            return False
        try:
            guard(worker, **(selector or {'model_id': mid}))
        except worker.JobCancelled:
            raise
        except Exception as error:
            failed(entry, target, mid, error)
            return False
        return True

    def technical(error):
        from cloud_runtime import CloudRequestError
        if isinstance(error, CloudRequestError):
            remember(force=True)
            raise error  # Do not pay for every remaining clip on a failed server.

    for entry in entries:
        clipper(audio, entry['clip'], entry['a'], entry['b'])
        # Permission is checked even when an earlier attempt already supplied the words.
        for language, target in [*entry['saved']['readings'].items(), (None, entry['saved']['witness'])]:
            if not target:
                continue
            for key, mid in (('specialist', READERS[language]['id'] if language else ''),
                             ('qwen', 'qwen3-asr'), ('v2', 'whisper-large-v2')):
                if key not in target or (key == 'v2' and language is None and 'v2_no_speech_prob' not in target):
                    continue
                selector = {'name': READERS[language]['name']} if key == 'specialist' else {}
                if not permitted(entry, target, mid, **selector):
                    entry.setdefault('denied_cache', set()).add(language)
                    break
                record(entry, mid, 'completed', cached=True)
    # 1. the specialists, one language at a time (one local Whisper at a time)
    by_language = {}
    for index, entry in enumerate(entries):
        for language in entry['candidates']:
            reading = entry['saved']['readings'][language]
            if 'specialist' not in reading and 'error' not in reading:
                by_language.setdefault(language, []).append(index)
    work = sum(len(indexes) for indexes in by_language.values())
    done = 0
    try:
        for language, indexes in by_language.items():
            for index in indexes:
                entry = entries[index]
                worker.check_cancelled(job['id'])
                done += 1
                progress(f'specialist · {done} av {work}')
                region = {'start': entry['a'], 'end': entry['b'], 'language': language, 'reader': dict(READERS[language])}
                mid = region['reader']['id']
                target = entry['saved']['readings'][language]
                if not permitted(entry, target, mid, name=region['reader']['name']):
                    continue
                try:
                    result = worker.read_language_region(job, media, models, device, region, entry['clip'], pcm_source=audio)
                    if not isinstance(result, dict) or not isinstance(result.get('text'), str):
                        raise ValueError('Ogiltigt specialistsvar.')
                    target['specialist'] = ' '.join(result['text'].split())
                    record(entry, mid, 'completed')
                except worker.JobCancelled:
                    raise
                except Exception as error:
                    failed(entry, target, mid, error)
                remember()
    finally:
        models.release_whisper()
        worker.release_cloud_gpu_memory()
    for entry in entries:
        # a clip with no strict speech, or where no specialist produced a word, also gets two readers told no language
        entry['witness_wanted'] = (not entry['item'].get('strict_vad_speech')
                                   or any(needs_confirmation(r.get('specialist')) for r in entry['saved']['readings'].values())
                                   or not any(usable(reading.get('specialist')) for reading in entry['saved']['readings'].values()))
    # 2. Qwen3-ASR: told the language where a specialist read words; told nothing where a witness is wanted
    try:
        import pair_client
        with pair_client.series(worker, job, device, 'identify'):
            for index, entry in enumerate(entries):
                for language in entry['candidates']:
                    reading = entry['saved']['readings'][language]
                    if 'qwen' in reading or 'error' in reading or not usable(reading.get('specialist')):
                        continue
                    worker.check_cancelled(job['id'])
                    progress(f'Qwen3-ASR · {index + 1} av {len(entries)}')
                    if not permitted(entry, reading, 'qwen3-asr'):
                        continue
                    try:
                        reading['qwen'] = witness_text(gpu_witness(worker, models, device, worker.qwen_identify, entry['clip'], qwen_hint(worker, language)))
                        record(entry, 'qwen3-asr', 'completed')
                    except worker.JobCancelled:
                        raise
                    except Exception as error:
                        failed(entry, reading, 'qwen3-asr', error)
                    remember()
                if entry['witness_wanted'] and (entry['saved']['witness'] is None or 'qwen' not in entry['saved']['witness']):
                    worker.check_cancelled(job['id'])
                    witness = entry['saved']['witness'] or {}
                    entry['saved']['witness'] = witness
                    if not permitted(entry, witness, 'qwen3-asr'):
                        continue
                    try:
                        answer = gpu_witness(worker, models, device, worker.qwen_identify, entry['clip'], None)
                        witness['qwen'] = witness_text(answer)
                        if answer.get('language'):
                            witness['qwen_language'] = answer['language']
                        record(entry, 'qwen3-asr', 'completed')
                    except worker.JobCancelled:
                        raise
                    except Exception as error:
                        failed(entry, witness, 'qwen3-asr', error)
                    remember()
    except worker.JobCancelled:
        try:
            remember(force=True)
        except Exception:
            print('Kunde inte spara delresultat vid avbrott.', flush=True)
        raise
    finally:
        pair_client.release_after_series(models, worker.release_cloud_gpu_memory)
    # 3. Whisper large-v2: told the language only where the specialist and Qwen already agree (nothing else can become evidence); told nothing for a witness
    model = None
    try:
        for index, entry in enumerate(entries):
            asks = []
            for language in entry['candidates']:
                reading = entry['saved']['readings'][language]
                if ('v2' not in reading and 'error' not in reading and usable(reading.get('qwen'))
                        and similarity(reading.get('specialist'), reading.get('qwen'), language) >= MIN_SIMILARITY):
                    asks.append((language, reading))
            witness = entry['saved']['witness']
            if (entry['witness_wanted'] and witness is not None and 'error' not in witness
                    and ('v2' not in witness or 'v2_no_speech_prob' not in witness)):       # a reading saved before the estimate existed is made again
                asks.append((None, witness))
            for language, target in asks:
                worker.check_cancelled(job['id'])
                progress(f'Whisper large-v2 · {index + 1} av {len(entries)}')
                if not permitted(entry, target, 'whisper-large-v2'):
                    continue
                try:
                    if model is None:
                        models.release_whisper()
                        model = specialist_reread.load_witness(worker, device)
                    options = {'no_speech_threshold': None, 'log_prob_threshold': None} if language is None else {}      # told no language: keep every segment, with its own estimate
                    segments, info = model.transcribe(str(entry['clip']), language=language, beam_size=5, condition_on_previous_text=False, temperature=0, **options)
                    segments = list(segments)
                    if language:
                        import model_response
                        observed = model_response.language_code(getattr(info, 'language', None))
                        if observed != model_response.language_code(language):
                            raise ValueError('Andraläsarens språk stämmer inte med begäran.')
                    response = {}
                    response['v2'] = ' '.join(segment.text.strip() for segment in segments).strip()
                    if language is None:
                        estimates = [getattr(segment, 'no_speech_prob', None) for segment in segments]
                        estimates = [value for value in estimates if isinstance(value, (int, float)) and not isinstance(value, bool)]
                        response['v2_no_speech_prob'] = round(max(estimates), 3) if estimates else None      # Whisper's own estimate that this is not speech (0.6 and over: not speech)
                        response['v2_language'] = getattr(info, 'language', None)
                        certainty = getattr(info, 'language_probability', None)
                        response['v2_language_probability'] = round(certainty, 3) if isinstance(certainty, (int, float)) else None
                    target.update(response)
                    record(entry, 'whisper-large-v2', 'completed')
                except worker.JobCancelled:
                    raise
                except Exception as error:
                    failed(entry, target, 'whisper-large-v2', error, loading=model is None)
                remember()
    finally:
        if model is not None:
            specialist_reread.unload_witness(model, device)
            model = None
            gc.collect()
            worker.trim_cpu_allocator()
    remember(force=True)


def settle(entry, qwenless=frozenset()):
    return decide_evidence(entry['item'], entry['saved']['readings'], entry['saved']['witness'], qwenless)


def short_context_proposal(unit):
    from language_regions import MIN_LANGUAGE_PROBABILITY, language_conflict
    from language_evidence import normalized
    if unit['status'] != 'unresolved' or not .3 <= unit['end'] - unit['start'] <= 1.2:
        return None
    evidence = unit.get('word_evidence', {}).get('readings', {})
    matches = []
    for language, reading in evidence.items():
        word = normalized(reading.get('specialist'), language)
        if (language in READERS and not reading.get('error') and usable(word) and len(word.split()) == 1
                and word == normalized(reading.get('qwen'), language)):
            matches.append((language, word))
    if len(matches) != 1:
        return None
    language, word = matches[0]
    if language_conflict(unit, language):
        return None
    if not any(o.get('language') == language and (o.get('language_probability') or 0) >= MIN_LANGUAGE_PROBABILITY
               and o['start'] < unit['end'] and o['end'] > unit['start']
               for o in unit.get('native_observations') or []):
        return None
    return language, word


def confirm_short_context(worker, job, media, models, device, audio, unit, folder, index):
    from language_readers import timed_rows
    from language_evidence import normalized
    proposal = short_context_proposal(unit)
    if proposal is None:
        return unit
    language, word = proposal
    a = max(0., unit['start'] - .3, unit['context_start'])
    b = min(unit['end'] + .3, unit['context_end'])
    a, b = (round(t * 16000) / 16000 for t in (a, b))
    if b - a <= unit['end'] - unit['start']:
        return unit
    region = {'start': a, 'end': b, 'owner_start': unit['start'], 'owner_end': unit['end'],
              'language': language, 'reader': dict(READERS[language]), 'no_vad': True}
    worker.check_cancelled(job['id'])
    clip = folder / f'evidence-context-{index}.wav'
    try:
        reading = worker.read_language_region(job, media, models, device, region, clip, pcm_source=audio)
        rows = timed_rows(reading, region)
    except (ValueError, worker.SourceQualityError):
        return unit
    finally:
        models.release_whisper()
        models.release_qwen()
        worker.release_cloud_gpu_memory()
    result = {**unit, 'short_context_reading': rows}
    if len(rows) == 1 and normalized(rows[0]['source'], language) == word:
        result.update(status='candidate', language=language, basis='specialist_context_word',
                      vad_missed=True, specialist_context=(a, b))
    return result


def confirm_local_language(worker, job, media, models, device, audio, unit, folder, index):
    from cloud_runtime import CloudRequestError
    from language_readers import timed_rows
    from language_evidence import normalized
    from language_regions import language_conflict

    if unit['status'] != 'unresolved' or not 1 <= unit['end'] - unit['start'] <= 2.5:
        return unit
    initial = unit.get('previous_evidence') or {}
    whisper = initial.get('whisper') or {}
    language = whisper.get('language')
    witness = (unit.get('word_evidence') or {}).get('witness') or {}
    absence = witness.get('v2_no_speech_prob')
    if (language not in READERS or not qwen_hint(worker, language)
            or not language_conflict(unit, language)
            or (whisper.get('probability') or 0) < .75
            or (initial.get('qwen') or {}).get('language') != language
            or (unit.get('qwen') or {}).get('language') != language
            or witness.get('error') or witness.get('v2_language') != language
            or (witness.get('v2_language_probability') or 0) < .6
            or not isinstance(absence, (int, float)) or not 0 <= absence < .3):
        return unit
    prefix = normalized(witness.get('qwen'), language).split()[:3]
    if len(prefix) < 3 or prefix != normalized(witness.get('v2'), language).split()[:3]:
        return unit

    start = max(unit['start'] - .2, unit['context_start'], 0.)
    end = min(unit['end'] + .2, unit['context_end'])
    a, b = (round(t * 16000) / 16000 for t in (start, end))
    region = {'start': a, 'end': b, 'owner_start': unit['start'], 'owner_end': unit['end'],
              'language': language, 'reader': dict(READERS[language]), 'no_vad': True}
    clip = folder / f'evidence-local-language-{index}.wav'
    worker.check_cancelled(job['id'])
    try:
        reading = worker.read_language_region(job, media, models, device, region, clip, pcm_source=audio)
        rows = timed_rows(reading, region)
        models.release_whisper()
        if (len(rows) != 1 or rows[0]['start'] < unit['start'] or rows[0]['end'] > unit['end']
                or not usable(rows[0]['source'])):
            return unit
        words = normalized(rows[0]['source'], language)
        if words.split()[:3] != prefix:
            return unit
        if region['reader']['kind'] == 'whisper':
            worker.release_cloud_gpu_memory()
        worker.check_cancelled(job['id'])
        other = gpu_witness(worker, models, device, worker.qwen_identify, clip, None)
        if (worker.QWEN_TO_WHISPER.get(str(other.get('language') or '').lower()) != language
                or normalized(other.get('text'), language) != words):
            return unit
    except (worker.JobCancelled, CloudRequestError):
        raise
    except (OSError, ValueError, RuntimeError, worker.SourceQualityError):
        return unit
    finally:
        models.release_whisper()
        models.release_qwen()
        worker.release_cloud_gpu_memory()
    return {**unit, 'status': 'candidate', 'language': language, 'basis': 'local_language_words',
            'vad_missed': True, 'specialist_context': (a, b),
            'local_language_reading': {'specialist': rows[0], 'qwen': other['text']}}


def resolve(worker, job, media, models, device, audio, state, indexes, cache, folder, clipper, save=lambda: None):
    from language_regions import UNVERIFIED_DIALOGUE
    info = state['word_evidence'] = {'rule': RULE, 'checked': 0, 'resolved': 0, 'no_speech': 0, 'unreadable': 0,
                                     'unverified_dialogue': 0, 'split': 0}
    from model_pause import ModelPaused, ModelStatusUnknown
    checks = Checks(info, device)
    blocked = None
    try:
        reason = skipped(worker, device)
        if reason:
            model_id = 'Ordbevis'
            if not getattr(worker, 'WORD_EVIDENCE_ENABLED', False):
                blocked = 'setting_off'
            elif not worker.SECOND_READER_ENABLED:
                model_id, blocked = 'whisper-large-v2', 'setting_off'
            elif reason in ('device_unsupported', 'gpu_reader_unverified', 'gpu_witness_unverified'):
                blocked = reason
            else:
                blocked = 'unsupported'
    except (ModelPaused, ModelStatusUnknown) as error:
        model_id = error.model_id or 'Ordbevis'
        blocked = failure_reason(error)
    if blocked:
        info.update(skipped=blocked, left=len(indexes))
        for index in indexes:
            if state['units'][index]['status'] == 'unresolved':
                checks.record(state['units'][index], model_id, 'skipped_checks', blocked)
        save()
        worker.check_cancelled(job['id'])
        checks.stop_if_needed(state['units'])
        return
    supported = {code for code in READERS if qwen_hint(worker, code)}
    qwenless = frozenset(code for code in READERS if code not in supported)       # languages with a specialist that Qwen3-ASR cannot be told (Norwegian, Swedish, Danish ...)
    entries = {i: build_entry(state['units'][i], str(i), folder, supported, cache) for i in indexes if state['units'][i].get('status') == 'unresolved'}
    info['checked'] = len(entries)
    if not entries:
        return
    counter = {'n': 0}

    def progress(label):
        counter['n'] += 1
        if counter['n'] % 5 == 1:
            worker.update_job(job['id'], 'transcribing', 9, f'Ordbevis i osäkra ljudpartier · {label}', model=MODEL_LABEL)

    gather(worker, job, media, models, device, audio, list(entries.values()), cache, clipper, progress, checks)
    for i, entry in entries.items():
        settled = settle(entry, qwenless)
        if (entry['item']['start'], entry['item']['end']) in checks.affected:
            state['units'][i] = settled
            continue
        settled = confirm_local_language(worker, job, media, models, device, audio, settled, folder, i)
        state['units'][i] = confirm_short_context(worker, job, media, models, device, audio, settled, folder, i)
    # A model failure is not acoustic disagreement. Never let a split or a
    # fallback turn an incomplete required check into silence.
    if checks.affected:
        save()
        worker.check_cancelled(job['id'])
        checks.stop_if_needed(state['units'])
    # a clip that did not settle as a whole is cut at its pauses and every piece is settled on its own
    pieces = {}
    for i, entry in entries.items():
        unit = state['units'][i]
        if checks.blocked or unit['status'] != 'unresolved' or unit['end'] - unit['start'] < SPLIT_MINIMUM:
            continue
        worker.check_cancelled(job['id'])
        spans = split_by_pauses(worker, audio, entry['a'], entry['b'])
        if len(spans) >= 2:
            inherited = {key: unit[key] for key in ('qwen', 'whisper', 'third', 'native_observations') if key in unit}
            pieces[i] = [{**inherited, 'start': a, 'end': b, 'context_start': a, 'context_end': b, 'vad_speech': True, 'strict_vad_speech': True,
                          'status': 'unresolved', 'language': None, 'confirmed_source_words': False, 'split_of': {'start': unit['start'], 'end': unit['end']}}
                         for a, b in spans]
    replaced = {}
    if pieces:
        piece_entries = {(i, n): build_entry(piece, f'{i}-{n}', folder, supported, cache) for i, listed in pieces.items() for n, piece in enumerate(listed)}
        gather(worker, job, media, models, device, audio, list(piece_entries.values()), cache, clipper, progress, checks)
        decided = {key: settle(entry, qwenless) for key, entry in piece_entries.items()}
        worker.check_cancelled(job['id'])
        save()
        checks.stop_if_needed(decided.values())
        for i, listed in pieces.items():
            results = [decided[(i, n)] for n in range(len(listed))]
            if all(result['status'] != 'unresolved' for result in results):
                replaced[i] = results
            else:
                state['units'][i] = {**state['units'][i], 'word_evidence': {**state['units'][i].get('word_evidence', {}),
                                     'split_attempt': [{'start': r['start'], 'end': r['end'], 'status': r['status']} for r in results]}}
    if replaced:
        rebuilt = []
        for index, unit in enumerate(state['units']):
            rebuilt.extend(replaced.get(index, [unit]))
        state['units'][:] = rebuilt
        info['split'] = len(replaced)
    final = [unit for index, unit in enumerate(state['units']) if unit.get('word_evidence') and unit.get('word_evidence', {}).get('rule')]
    for unit in final:
        info['resolved'] += unit['status'] == 'candidate'
        info['no_speech'] += unit['status'] == 'no_identified_speech' and unit.get('basis') not in (
            'no_reader_produced_words', UNVERIFIED_DIALOGUE)
        info['unreadable'] += unit.get('basis') == 'no_reader_produced_words'
        info['unverified_dialogue'] += unit.get('basis') == UNVERIFIED_DIALOGUE
    info['left'] = len([unit for unit in final if unit['status'] == 'unresolved'])
    save()
    worker.check_cancelled(job['id'])
    checks.stop_if_needed(final)
