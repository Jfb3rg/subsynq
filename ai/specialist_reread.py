import difflib
import gc
import hashlib
import source_units
from speech_intervals import speaker
import cpu_performance as performance
import subprocess
import tempfile
from pathlib import Path

SECOND_READER = {'id': 'whisper-large-v2', 'model': 'large-v2'}


PROTECTED_KEYS = ('confirmed_source_words', 'confirmed_prefix', 'confirmed_lead_onset', 'alternatives')


def witness_allowed(worker, device):
    from word_check import LOCAL_GPU, local_gpu_block
    if device == LOCAL_GPU:
        return local_gpu_block(worker)
    if device == 'cpu' or (str(device).startswith('cloud-') and not worker.is_cloud_cpu(device)):
        return None
    return 'Enheten stöder inte kontrolläsning'


def load_witness(worker, device):
    from word_check import LOCAL_GPU, witness_whisper, model_device, release_local, GpuUnverified
    model = witness_whisper(worker, device)
    if device == LOCAL_GPU and model_device(model) != 'cuda':
        release_local(model)
        raise GpuUnverified('gpu_reader_unverified')
    return model


def unload_witness(model, device):
    from word_check import LOCAL_GPU, release_local, GpuUnverified
    if device == LOCAL_GPU and not release_local(model):
        raise GpuUnverified('gpu_release_unconfirmed')


def witness_span(row):
    if 'start' in row and 'end' in row:
        return dict(zip(('start', 'end'), _span(row)))


def _span(row):
    margin = 0. if row.get('_exact_clip') else .3
    return max(0., float(row['start']) - margin), float(row['end']) + margin


def clip_path(job, row, folder):
    version = (job.get('id'), job.get('audio_stream'), row['id'], row['start'], row['end'], row['source'])
    return Path(folder) / ('second-' + source_units.digest(repr(version)) + '.wav')


def _clip(worker, job, row, folder):
    clip = clip_path(job, row, folder)
    if not clip.exists():
        import selected_audio
        start, end = _span(row)
        temporary = clip.with_suffix('.partial.wav')
        whole = selected_audio.kept(job)
        if whole is not None:
            selected_audio.cut(whole, temporary, start, end)
        else:
            subprocess.run(selected_audio.decode_command(job['media_path'], worker.audio_map(job), temporary, start, end - start),
                           capture_output=True, timeout=90, check=True)
        temporary.replace(clip)
    return clip


def _blocked(model_id):
    from model_pause import ModelPaused, ModelStatusUnknown, require
    try:
        require('/config', model_id=model_id)
    except (OSError, ValueError, KeyError, ModelStatusUnknown):
        return 'unavailable'
    except ModelPaused:
        return 'paused'
    return None


def _paused(model_id):
    status = _blocked(model_id)
    return {'unavailable': 'modellkatalogen kunde inte läsas',
            'paused': 'modellen är pausad under Modeller'}.get(status)


def witness_validation(model, info, device, clip, text, digest, language=None):
    import model_response
    from word_check import model_device
    validation = getattr(info, 'validation', None)
    if validation is not None or str(device).startswith('cloud-'):
        if not isinstance(validation, dict):
            return None
        observed = model_response.language_code(getattr(info, 'language', None))
        requested = model_response.language_code(language)
        if validation.get('status') == model_response.VALID and requested and requested != observed:
            return dict(validation, status=model_response.CONFLICT if observed else model_response.UNKNOWN,
                        reasons=['observed_language_differs' if observed else 'observed_language_missing'],
                        requested_language=requested, language=observed)
        return validation
    req = model_response.request('large-v2', 'clip', device, audio_sha256=digest, language=language)
    answer = dict(model='large-v2', device=model_device(model), role='clip', generator_exhausted=True,
                  transcribe_calls=1, text=text, language=getattr(info, 'language', None),
                  audio_sha256=hashlib.sha256(clip.read_bytes()).hexdigest() if digest else None)
    return dict(model_response.validate(req, answer), audio_sha256=digest)


def second_reading(worker, job, row, device, folder, state):
    if not worker.SECOND_READER_ENABLED:
        return None
    reason = witness_allowed(worker, device)
    if reason:
        return {'skipped': reason, 'skip_status': 'unavailable'}
    blocked = _blocked(SECOND_READER['id'])
    if blocked:
        return {'skip_status': blocked, 'skipped': ('Whisper large-v2 är pausad under Modeller' if blocked == 'paused'
                                                    else 'modellkatalogen kunde inte läsas')}
    try:
        from model_checks import guard
        guard(worker, model_id=SECOND_READER['id'])
        if state.get('model') is None:
            state['model'] = load_witness(worker, device)
        clip = _clip(worker, job, row, folder)
        worker.check_cancelled(job['id'])
        digest = hashlib.sha256(clip.read_bytes()).hexdigest() if clip.is_file() else None
        with performance.stage('decode', 'large-v2', audio=witness_span(row), operation='asr'):
            segments, info = state['model'].transcribe(str(clip), language=row.get('source_language') or None, beam_size=5, condition_on_previous_text=False,
                                                temperature=0, word_timestamps=True)
            segments = list(segments)
        text = ' '.join(segment.text.strip() for segment in segments).strip()
        validation = witness_validation(state['model'], info, device, clip, text, digest, row.get('source_language'))
        probabilities = [word.probability for segment in segments for word in (getattr(segment, 'words', None) or [])]
        ours, theirs = source_units.comparison(row['source']), source_units.comparison(text)
        return {'name': SECOND_READER['id'], 'validation': validation, 'clip_sha256': digest,
                **({'items': [dict(text=w.word, start=w.start, end=w.end) for s in segments for w in (getattr(s,'words',None) or ())]}
                   if row.get('_require_witness_times') else {}),
                'language': getattr(info, 'language', None), 'text': text, 'agrees': bool(theirs) and ours == theirs,
                'similarity': round(difflib.SequenceMatcher(None, ours, theirs).ratio(), 3),
                'min_probability': round(min(probabilities), 2) if probabilities else None}
    except worker.JobCancelled:
        raise
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'[:300]}


def qwen_reading(worker, job, row, device, folder, *, timed=False):
    if not worker.SECOND_READER_ENABLED or not worker.SOURCE_VOTE_ENABLED:
        return None
    reason = witness_allowed(worker, device)
    if reason:
        return {'skipped': reason, 'skip_status': 'unavailable'}
    blocked = _blocked('qwen3-asr')
    if blocked:
        return {'skip_status': blocked, 'skipped': ('Qwen3-ASR är pausad under Modeller' if blocked == 'paused'
                                                    else 'modellkatalogen kunde inte läsas')}
    try:
        language = row.get('source_language')
        if language not in worker.QWEN_TO_WHISPER.values():
            return {'skipped': 'Qwen3-ASR saknar språket', 'skip_status': 'unsupported'}
        hint = worker.QWEN_LANGUAGE_HINTS.get(language) or next((name.title() for name, code in worker.QWEN_TO_WHISPER.items() if code == language), None)
        if hint is None:
            return {'skipped': 'Qwen3-ASR saknar språket', 'skip_status': 'unsupported'}
        if not worker.qwen_health():
            return {'skipped': 'Qwen3-ASR svarar inte', 'skip_status': 'unavailable'}
        clip = _clip(worker, job, row, folder)
        worker.check_cancelled(job['id'])
        from word_check import LOCAL_GPU, qwen_on_gpu
        digest = hashlib.sha256(clip.read_bytes()).hexdigest() if clip.is_file() else None
        with performance.operation('combined', 'qwen3-asr', witness_span(row)):
            if timed:
                identified = worker.qwen_transcribe(clip, hint, attempts=1, device=device)
            else:
                identified = worker.qwen_identify(clip, hint)
        if device == LOCAL_GPU and (identified.get('device', 'cuda') != 'cuda' or not qwen_on_gpu(worker)):
            return {'skipped': 'gpu_witness_unverified', 'skip_status': 'unverified'}
        return {'name': 'qwen3-asr', 'clip_sha256': digest, 'validation': identified.get('validation'),
                **({'items': identified.get('items') if not identified.get('partial_alignment') else []} if timed else {}), 'text': str(identified.get('text') or '').strip(), 'language': identified.get('language')}
    except worker.JobCancelled:
        raise
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'[:300]}


def specialist_evidence(row, record, *, require_match):
    # The specialist uses a wider window. Only its owned, timed part is evidence.
    native = record.get('native_rows') or []
    if (record.get('error') or row.get('start') is None or row.get('end') is None or not native or record.get('current') != row.get('source')
            or record.get('reader') != row.get('source_reader') or record.get('id') != row.get('id')
            or any(record.get(k) != row.get(k) for k in ('start', 'end'))
            or speaker(row) != speaker(record)
            or any(part.get('source_reader') != row.get('source_reader')
                   or part.get('source_language') != row.get('source_language')
                   or speaker(part) != speaker(row) or not source_units.spans(part)
                   or any(not row['start'] <= (w['start'] + w['end']) / 2 < row['end']
                          for w in part['asr_words'])
                   for part in native)):
        return False
    if not require_match:
        return True
    heard = ' '.join(part['source'] for part in native)
    return source_units.comparison(heard) == source_units.comparison(row['source'])


def confirmed(row, record):
    vote = record.get('vote') or {}
    return (vote.get('status') == 'confirmed' and vote.get('confirmed') is True
            and not vote.get('applied') and not vote.get('report_only')
            and (vote.get('verified_support') or {}).get('would_apply') is True
            and vote.get('source_hash') == source_units.digest(row['source'])
            and bool(source_units.spans(row)) and specialist_evidence(row, record, require_match=True))


def apply_vote(worker, job, rows, row, record):
    if not (worker.SOURCE_VOTE_ENABLED and worker.SECOND_READER_ENABLED):
        return False
    v2, qwen = record.get('second_reader') or {}, record.get('qwen_reader') or {}
    if any(row.get(key) for key in PROTECTED_KEYS):
        return False
    if not (v2.get('text') and qwen.get('text')):
        # E3/A09: a missing independent reader (Norwegian has no Qwen support) is a visible gap, not silence.
        missing = {name: reading.get('skipped') or reading.get('error') or 'ingen läsning'
                   for name, reading in (('whisper-large-v2', v2), ('qwen3-asr', qwen)) if not reading.get('text')}
        if any(reading.get('skipped') or reading.get('error') for reading in (v2, qwen)):
            record['independent_support_missing'] = {'decision': 'oberoende läsare saknas: ursprunget behålls',
                                                     'current': row['source'], 'readers': missing,
                                                     'family_vote': __import__('model_families').independent_report(
                                                         row.get('source_reader'), [name for name, reading in
                                                         (('whisper-large-v2', v2), ('qwen3-asr', qwen)) if reading.get('text')],
                                                         row.get('source_language'))}
        return False
    from source_vote import vote_substitution
    others = [other['source'] for other in rows if other['id'] != row['id']]
    text, vote = vote_substitution(
        row['source'], [{'name': 'v2', 'text': v2['text'], 'confidence': .6, 'reader': SECOND_READER['id'],
                         'language': v2.get('language')},
                        {'name': 'qwen', 'text': qwen['text'], 'confidence': .5, 'reader': 'qwen3-asr',
                         **({'language': qwen['language']} if qwen.get('language') else {})}],
        others, language=row.get('source_language'), specialist=row.get('source_reader'),
        specialist_failed=bool(record.get('error')), timed_row=row, native_rows=record.get('native_rows'))
    from model_families import verified_vote
    proof = verified_vote(row.get('source_reader'), row.get('source_language'),
                          getattr(getattr(worker, 'MODEL_JOB', None), 'device', None), v2, qwen)
    if record.get('audio_stream') != job.get('audio_stream'):
        proof.update(would_apply=False, mode='report')
        proof['rejected']['track'] = 'wrong_audio_track'
    if any(not reading.get('language') for reading in (v2, qwen)):
        proof.update(would_apply=False, mode='report')
        proof['rejected']['language'] = 'missing_language'
    # Compare both receipts with the actual clip, including a cloud response.
    if any(not isinstance(reading.get('validation'),dict) or not reading.get('clip_sha256') or reading['clip_sha256'] !=
           (reading.get('validation') or {}).get('audio_sha256') for reading in (v2, qwen)):
        proof.update(would_apply=False, mode='report')
        proof['rejected']['clip'] = 'wrong_or_missing_clip'
    record['vote'] = {'status': 'unresolved', 'applied': False, 'confirmed': False, **vote, 'readers': [SECOND_READER['id'], 'qwen3-asr'], 'verified_support': proof}
    if vote.get('negation_conflict') or vote.get('meaning_conflict') or vote.get('language_conflict') or vote.get('specialist_failed'):
        row['source_unclear'] = True      # the original stays, with a note (E3/A09)
    outcome = record['vote']
    positions = source_units.spans(row)
    if positions is None:
        outcome.update(status='invalid_timing', report_only=True,
                       decision='ordtiderna passar inte radens ord: raden ändras inte')
        return False
    if not proof['would_apply']:
        outcome.update(status='unsupported', decision='Otillräckligt verifierat stöd. Ursprunget behålls.', report_only=True)
        return False
    if outcome['status'] != 'match' and text is None:
        outcome['report_only'] = True
        return False
    if not specialist_evidence(row, record, require_match=text is None):
        outcome.update(status='invalid_specialist', report_only=True, decision='Otillräckligt specialistunderlag.')
        return False
    if text is None:
        outcome.update(status='confirmed', confirmed=True, source_hash=source_units.digest(row['source']))
        return False
    proposed = source_units.project(row, text, vote['changed'], positions)
    if not proposed:
        outcome.update(status='invalid_timing', decision='Ordbytet saknar entydiga ordtider.', report_only=True)
        return False
    if not source_units.safe_edit(row, proposed, rows):
        outcome.update(status='unsafe_edit', report_only=True, decision='Otillräcklig lästid eller tvetydigt ljud.')
        return False
    before = row['source']
    row.pop('source_before_punctuation', None)
    row.pop('punctuated_source', None)
    row.update(proposed)
    row['source_voted'] = {'before': before, 'readers': outcome['readers'], 'agreement': vote['agreement'], 'changed': vote['changed']}
    outcome.update(before=before, after=text, status='corrected', applied=True, source_hash=row['asr_source_sha256'])
    return True


def reread(worker, job, rows, ids):
    from language_readers import reader_for, timed_rows
    requested = set(ids)
    selected = [row for row in rows if row['id'] in requested]
    job['reread_rows'] = []
    import word_check
    if not (requested or word_check.pending(job)) or not worker.REREAD_ENABLED:
        return []
    device = getattr(worker.MODEL_JOB, 'device', None)
    worker.require_standard_device(device)
    plan = job.get('language_reader_plan') or {}
    windows = plan.get('windows') or []
    worker.release_language_model_before_asr()
    session = None
    second_state = {}
    extra_models = None
    changed_rows = []
    witnessed = []          # (row, record) of every row the specialist was asked about: the witnesses read them AFTER all specialist readings (one model in memory at a time)
    try:
        with tempfile.TemporaryDirectory(prefix='subsynq-specialist-reread-') as folder:
            for row in selected:
                record = {'id':row['id'], 'start':row['start'], 'end':row['end'],
                          'current':row['source'], 'readings':[], 'speaker':speaker(row), 'audio_stream':job.get('audio_stream'),
                          'decision':'för få modellfamiljer läste stället',
                          'source_replaced':False, 'independent_confirmation':False}
                job['reread_rows'].append(record)
                reader = reader_for(row.get('source_language'),row.get('source_reader'))
                owners = [window for window in windows if (window.get('reader') or {}).get('id') == row.get('source_reader')
                          and (speaker(window) is None or speaker(window) == speaker(row))
                          and window['start'] <= row['start'] and window['end'] >= row['end']]
                if not reader or reader['id'] != row.get('source_reader') or not owners:
                    record['error'] = 'Källraden saknar sitt språkvalda specialistunderlag.'
                    continue
                owner = owners[0]
                region = {**owner, 'speaker':speaker(row), 'reader':dict(reader), 'language':row['source_language'],
                          'start':max(owner['start'], row['start']-2),
                          'end':min(owner['end'], row['end']+2),
                          'owner_start':row['start'], 'owner_end':row['end']}
                record['reader'] = reader['id']
                record['execution_device'] = device
                try:
                    if session is None:
                        remote = (worker.RemoteCloudWhisperModel(worker.cloud_base_url(), 'Språkspecialist', reader['name'])
                                  if device.startswith('cloud-') else None)
                        session = worker.SequentialASRModels(remote)
                    worker.check_cancelled(job['id'])
                    worker.update_job(job['id'], 'verifying', 60, 'Språkspecialisten läser om originalljudet', model=reader['label'])
                    result = worker.read_language_region(job, Path(job['media_path']), session, device, region,
                                                         Path(folder)/f"row-{row['id']}.wav")
                    record['raw_reading'] = result
                    if owner.get('align_language'):
                        from reader_timing import align_result
                        result = align_result(worker,job,session,device,region,Path(folder)/f"row-{row['id']}.wav",result)
                        record['timed_reading'] = result
                    decoded = timed_rows(result, region)
                    record['native_rows'] = decoded
                    record['readings'] = [{'name':reader['id'], 'text':' '.join(item['source'] for item in decoded),
                                          'words':[word for item in decoded for word in item['asr_words']]}]
                    # Another pass of the SAME specialist is not another model
                    # family and cannot independently prove or replace source words.
                except worker.JobCancelled:
                    raise
                except Exception as error:
                    record['error'] = str(error)
                finally:
                    if session is not None:
                        session.close()
                    worker.release_cloud_gpu_memory()
                witnessed.append((row, record))
            # the next row's French specialist (a large Whisper model of its own) was loaded beside it. Now every specialist reading is done and released first, large-v2 is
            # loaded ONCE for all rows and released, Qwen3-ASR (a separate service) reads, and only then are the votes counted.
            for row, record in witnessed:
                second = second_reading(worker, job, row, device, folder, second_state)
                if second is not None:
                    record['second_reader'] = second
            if word_check.pending(job):
                # Share the loaded witness, then release it before unhinted Qwen.
                extra_models = worker.SequentialASRModels(None)
                word_check.run(worker, job, extra_models, device, rows, plan, second_state, shared=True)
            if second_state.get('model') is not None:
                unload_witness(second_state.pop('model'), device)
                gc.collect()
                worker.trim_cpu_allocator()
            from pair_client import sequence
            with sequence(worker, 'identify', device) as advance:
                for index, (row, record) in enumerate(witnessed):
                    following = witnessed[index+1][0] if index+1 < len(witnessed) else {}
                    advance(row.get('source_language'), following.get('source_language'))
                    other = qwen_reading(worker, job, row, device, folder)
                    if other is not None:
                        record['qwen_reader'] = other
            for row, record in witnessed:
                # A pause can arrive between the two independent model phases.
                from model_checks import guard
                from model_pause import ModelPaused, ModelStatusUnknown
                for role, name in (('second_reader', SECOND_READER['id']), ('qwen_reader', 'qwen3-asr')):
                    if (record.get(role) or {}).get('text'):
                        try:
                            guard(worker, model_id=name)
                        except (ModelPaused, ModelStatusUnknown) as error:
                            status = 'unavailable' if isinstance(error, ModelStatusUnknown) else 'paused'
                            record[role].update(skipped=status, skip_status=status)
                note_evidence(job, row, record)
                if apply_vote(worker, job, rows, row, record):
                    changed_rows.append(row['id'])
    finally:
        if session is not None:
            session.close()
        if second_state.get('model') is not None:
            unload_witness(second_state.pop('model'), device)
            gc.collect()
            worker.trim_cpu_allocator()
        if ((extra_models is not None and extra_models.qwen_pending)
                or any((record.get('qwen_reader') or {}).get('text') for record in job['reread_rows'])):
            try:
                if worker.release_cloud_gpu_memory() is None:      # on a rented server this also hands Qwen's memory back to the card
                    worker.qwen_unload()
            except Exception:
                pass
    changed_rows.extend(word_check.apply(job, rows, changed_rows))
    return changed_rows


def note_evidence(job, row, record):
    from source_change import family_evidence
    key = (row['id'], job.get('audio_stream'), row['start'], row['end'], source_units.digest(row['source']))
    kept = job.setdefault('_source_evidence', {})
    readings = record.get('readings') or []
    record['family_evidence'] = kept[key] = family_evidence(
        record, row['source'], readings[0].get('text') or '' if readings else None, kept.get(key))
    return record['family_evidence']


def unresolved_specialist_rows(rows, records, ids):
    by_id = {row['id']:row for row in rows}
    unresolved = set()
    for row_id in ids:
        row = by_id.get(row_id)
        evidence = [r for r in records if r.get('id') == row_id]
        if not row or not evidence:
            unresolved.add(row_id)
            continue
        text_key = source_units.comparison
        for record in evidence:
            vote = record.get('vote') or {}
            if ((vote.get('status') in ('invalid_specialist', 'invalid_timing', 'unsafe_edit', 'unresolved') or vote.get('negation_conflict') or vote.get('meaning_conflict') or vote.get('language_conflict')
                 or vote.get('specialist_failed'))
                    and record.get('current') == row['source']):
                unresolved.add(row_id)
                continue
            if record.get('error'):
                unresolved.add(row_id)          # E3/A09: a failed specialist check is never settled by a vote
                continue
            if (vote.get('status') == 'corrected' and vote.get('applied') is True
                    and (vote.get('verified_support') or {}).get('would_apply') is True
                    and vote.get('before') == record.get('current') and vote.get('after') == row['source']
                    and vote.get('source_hash') == source_units.digest(row['source'])):
                continue          # two other model families agreed on these words (source_vote): settled by their evidence, not by the specialist's re-read
            from source_change import contradicted
            if record.get('current') == row['source'] and contradicted(record, row.get('source_reader')):
                unresolved.add(row_id)          # C6: another family heard something else; a failed second witness settles nothing
                continue
            readings = record.get('readings') or []
            if (not specialist_evidence(row, record, require_match=True)
                    or record.get('reader') != row.get('source_reader')
                    or not record.get('native_rows') or len(readings) != 1
                    or readings[0].get('name') != row.get('source_reader')
                    or not text_key(row['source'])
                    or text_key(readings[0].get('text','')) != text_key(row['source'])):
                unresolved.add(row_id)
    return unresolved




SUPPORT_CODES = ('support_three', 'support_two_one', 'support_two_change', 'support_split', 'support_missing',
                 'support_paused', 'support_error')
EDGE_CODES = ('edge_start_unsupported', 'edge_end_unsupported', 'edge_start_covered', 'edge_end_covered',
              'edge_start_disputed', 'edge_end_disputed')
MISSING_KINDS = ('specialist', 'whisper-large-v2', 'qwen3-asr', 'language', 'clip', 'family')


def _witness_state(record, role, name, proof, language):
    reading = record.get(role) if isinstance(record.get(role), dict) else None
    if reading is None:
        return 'missing', 'missing'
    if reading.get('skip_status') == 'paused' or reading.get('skipped') == 'paused':
        return 'paused', 'paused'
    if reading.get('error'):
        return 'error', 'error'
    if reading.get('skipped') or not isinstance(reading.get('text'), str):
        return 'missing', 'missing'
    rejected = (proof or {}).get('rejected') or {}
    if proof is None or name in rejected or rejected.get('audio') or rejected.get('track'):
        return 'missing', 'clip' if (rejected.get('clip') or rejected.get('audio') or rejected.get('track')) else 'unverified'
    if rejected.get('clip'):
        return 'missing', 'clip'
    if reading.get('language') is None or rejected.get('language'):
        return 'missing', 'language'
    return 'valid', None


def support(row, record):
    from model_families import family
    key = source_units.comparison
    current = key(row.get('source') or '')
    vote = record.get('vote') if isinstance(record.get('vote'), dict) else {}
    proof = vote.get('verified_support') if isinstance(vote.get('verified_support'), dict) else None
    voices, missing, states = {}, [], []
    if record.get('error'):
        states.append('error')
        missing.append('specialist')
    elif record.get('current') != row.get('source') or record.get('id') != row.get('id'):
        missing.append('specialist')          # a reread of another text version is no voice for this one
    else:
        readings = record.get('readings') or []
        if len(readings) == 1 and isinstance(readings[0].get('text'), str) and specialist_evidence(row, record, require_match=False):
            voices.setdefault(family(record.get('reader')), key(readings[0]['text']))
        else:
            missing.append('specialist')
    for role, name in (('second_reader', SECOND_READER['id']), ('qwen_reader', 'qwen3-asr')):
        state, why = _witness_state(record, role, name, proof, row.get('source_language'))
        states.append(state)
        if state == 'valid':
            fam = family(name)
            if fam in voices:
                missing.append('family')      # the same family again is no further voice
                continue
            voices[fam] = key(record[role]['text'])
        else:
            missing.append(name if why in ('missing', 'paused', 'error', 'unverified') else why)
    agree = sum(text == current for text in voices.values())
    differ = [text for text in voices.values() if text != current]
    if len(voices) == 3 and agree == 3:
        code = 'support_three'
    elif len(voices) == 3 and agree == 2:
        code = 'support_two_one'
    elif len(voices) == 3 and len(differ) == 2 and differ[0] == differ[1]:
        code = 'support_two_change'
    elif len(voices) >= 2 and len(set(voices.values())) > 1:
        code = 'support_split'
    elif 'paused' in states:
        code = 'support_paused'
    elif 'error' in states:
        code = 'support_error'
    else:
        code = 'support_missing'
    return {'code': code, 'families': len(voices), 'agree': agree,
            'missing': sorted({m for m in missing if m in MISSING_KINDS})}


def edge_finding(row, side, decision, source_sha256=None):
    if side not in ('start', 'end'):
        raise ValueError('side')
    state = {'covered_by_neighbor': 'covered', 'accepted': None, 'no_run': None}.get(decision, 'unsupported'
                                                                                      if decision != 'disputed' else 'disputed')
    if state is None:
        return None
    return {'id': row['id'], 'kind': 'boundary', 'side': side, 'reason': f'edge_{side}_{state}',
            'status': 'closed' if state == 'covered' else 'open', 'start': row.get('start'), 'end': row.get('end'),
            'source_hash': source_sha256 or row.get('asr_source_sha256')}


def close_finding(findings, finding, resolved_by):
    out, closed = [], False
    for item in findings:
        same = (not closed and item.get('id') == finding.get('id') and item.get('kind') == finding.get('kind')
                and item.get('reason') == finding.get('reason') and item.get('side') == finding.get('side')
                and item.get('boundary_id') == finding.get('boundary_id')
                and item.get('source_hash') == finding.get('source_hash')
                and item.get('status') in ('open', 'unresolved'))
        out.append({**item, 'status': 'closed', 'resolved_by': resolved_by} if same else item)
        closed |= same
    return out


def remaining_ids(findings, original_ids=None):
    return {item.get('id') for item in findings
            if isinstance(item, dict) and item.get('status') in ('open', 'unresolved') and item.get('id') is not None
            and (original_ids is None or item.get('id') in original_ids)}


def limit_refuses(findings, source_rows):
    return 3 * len(remaining_ids(findings)) > source_rows


def source_limit(findings, original_ids):
    original = set(original_ids)
    unresolved = remaining_ids(findings, original)
    unplaced = sum(1 for item in findings if isinstance(item, dict) and item.get('id') is None
                   and item.get('status') in ('unplaced', 'open', 'unresolved'))
    return {'unresolved': len(unresolved), 'unplaced': unplaced, 'original': len(original),
            'refuses': 3 * len(unresolved) > len(original), 'ids': sorted(unresolved, key=str)[:64]}
