import difflib
import gc
import hashlib
import subprocess
import tempfile
from pathlib import Path

SECOND_READER = {'id': 'whisper-large-v2', 'model': 'large-v2'}


PROTECTED_KEYS = ('confirmed_source_words', 'confirmed_prefix', 'confirmed_lead_onset', 'alternatives')


def witness_allowed(worker, device):
    if device == 'cpu' or (str(device).startswith('cloud-') and not worker.is_cloud_cpu(device)):
        return None
    return 'bara på lokal CPU eller hyrd GPU (ingen lokal reserv)'


def _clip(worker, job, row, folder):
    clip = Path(folder) / f"second-{row['id']}.wav"
    if not clip.exists():
        start = max(0.0, float(row['start']) - .3)
        subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(start), '-i', str(job['media_path']), '-t', str(float(row['end']) + .3 - start),
                        '-map', worker.audio_map(job), '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', '-y', str(clip)],
                       capture_output=True, timeout=90, check=True)
    return clip


def _paused(model_id):
    from model_pause import ModelPaused, require
    try:
        require('/config', model_id=model_id)
    except ModelPaused:
        return 'modellen är pausad under Modeller'
    except (OSError, ValueError, KeyError):
        return 'modellkatalogen kunde inte läsas'
    return None


def second_reading(worker, job, row, device, folder, state):
    if not worker.SECOND_READER_ENABLED:
        return None
    reason = witness_allowed(worker, device)
    if reason:
        return {'skipped': reason}
    paused = _paused(SECOND_READER['id'])
    if paused:
        return {'skipped': 'Whisper large-v2 är pausad under Modeller' if 'pausad' in paused else paused}
    try:
        from asr_consensus import normalized
        if state.get('model') is None:
            state['model'] = worker.reread_whisper(SECOND_READER['model'])
        clip = _clip(worker, job, row, folder)
        worker.check_cancelled(job['id'])
        segments, _ = state['model'].transcribe(str(clip), language=row.get('source_language') or None, beam_size=5, condition_on_previous_text=False,
                                                temperature=0, word_timestamps=True)
        segments = list(segments)
        text = ' '.join(segment.text.strip() for segment in segments).strip()
        probabilities = [word.probability for segment in segments for word in (getattr(segment, 'words', None) or [])]
        ours, theirs = normalized(row['source']), normalized(text)
        return {'name': SECOND_READER['id'], 'text': text, 'agrees': bool(theirs) and ours == theirs,
                'similarity': round(difflib.SequenceMatcher(None, ours, theirs).ratio(), 3),
                'min_probability': round(min(probabilities), 2) if probabilities else None}
    except worker.JobCancelled:
        raise
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'[:300]}


def qwen_reading(worker, job, row, device, folder):
    if not worker.SECOND_READER_ENABLED or not worker.SOURCE_VOTE_ENABLED:
        return None
    reason = witness_allowed(worker, device)
    if reason:
        return {'skipped': reason}
    paused = _paused('qwen3-asr')
    if paused:
        return {'skipped': 'Qwen3-ASR är pausad under Modeller' if 'pausad' in paused else paused}
    try:
        if not worker.qwen_health():
            return {'skipped': 'Qwen3-ASR svarar inte'}
        language = row.get('source_language')
        hint = worker.QWEN_LANGUAGE_HINTS.get(language) or next((name.title() for name, code in worker.QWEN_TO_WHISPER.items() if code == language), None)
        if hint is None:
            return {'skipped': 'Qwen3-ASR saknar språket'}
        clip = _clip(worker, job, row, folder)
        worker.check_cancelled(job['id'])
        identified = worker.qwen_identify(clip, hint)
        return {'name': 'qwen3-asr', 'text': str(identified.get('text') or '').strip(), 'language': identified.get('language')}
    except worker.JobCancelled:
        raise
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'[:300]}


def apply_vote(worker, job, rows, row, record):
    if not (worker.SOURCE_VOTE_ENABLED and worker.SECOND_READER_ENABLED):
        return False
    v2, qwen = record.get('second_reader') or {}, record.get('qwen_reader') or {}
    if not (v2.get('text') and qwen.get('text')) or any(row.get(key) for key in PROTECTED_KEYS):
        return False
    from source_vote import vote_substitution
    others = [other['source'] for other in rows if other['id'] != row['id']]
    text, vote = vote_substitution(
        row['source'], [{'name': 'v2', 'text': v2['text'], 'confidence': .6}, {'name': 'qwen', 'text': qwen['text'], 'confidence': .5}],
        others, language=row.get('source_language'))
    record['vote'] = {**vote, 'readers': [SECOND_READER['id'], 'qwen3-asr']}
    if vote.get('negation_conflict'):
        row['source_unclear'] = True
    if text is None:
        return False
    words = row.get('asr_words') or []
    if len(words) != len(row['source'].split()) or not all(isinstance(word, dict) for word in words):
        record['vote']['decision'] = 'ordtiderna passar inte radens ord: raden ändras inte'
        return False
    before = row['source']
    new_tokens = text.split()
    changed = {edit['index'] for edit in vote['changed']}
    row['asr_words'] = [{**word, 'text': new_tokens[i]} if i in changed else word for i, word in enumerate(words)]
    row['source'] = text
    row['asr_source_sha256'] = hashlib.sha256(text.encode()).hexdigest()
    row.pop('source_unclear', None)       # two other families agree on these words: the doubt is settled by evidence
    row['source_voted'] = {'before': before, 'readers': record['vote']['readers'], 'agreement': vote.get('agreement'), 'changed': vote['changed']}
    record['vote'].update(before=before, after=text)
    return True


def reread(worker, job, rows, ids):
    from dev1_readers import reader_for, timed_rows
    requested = set(ids)
    selected = [row for row in rows if row['id'] in requested]
    job['reread_rows'] = []
    import dev1_word_check
    if not (requested or dev1_word_check.pending(job)) or not worker.REREAD_ENABLED:
        return []
    device = getattr(worker.MODEL_JOB, 'device', None)
    worker.require_dev1_device(device)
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
                          'current':row['source'], 'readings':[],
                          'decision':'för få modellfamiljer läste stället',
                          'source_replaced':False, 'independent_confirmation':False}
                job['reread_rows'].append(record)
                reader = reader_for(row.get('source_language'),row.get('source_reader'))
                owners = [window for window in windows if (window.get('reader') or {}).get('id') == row.get('source_reader')
                          and window['start'] <= row['start'] and window['end'] >= row['end']]
                if not reader or reader['id'] != row.get('source_reader') or not owners:
                    record['error'] = 'Källraden saknar sitt språkvalda specialistunderlag.'
                    continue
                owner = owners[0]
                region = {**owner, 'reader':dict(reader), 'language':row['source_language'],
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
                        from dev1_timing import align_result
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
            if dev1_word_check.pending(job):
                # Share the loaded witness, then release it before unhinted Qwen.
                extra_models = worker.SequentialASRModels(None)
                dev1_word_check.run(worker, job, extra_models, device, rows, plan, second_state, shared=True)
            if second_state.get('model') is not None:
                second_state.clear()
                gc.collect()
                worker.trim_cpu_allocator()
            for row, record in witnessed:
                other = qwen_reading(worker, job, row, device, folder)
                if other is not None:
                    record['qwen_reader'] = other
            for row, record in witnessed:
                if apply_vote(worker, job, rows, row, record):
                    changed_rows.append(row['id'])
    finally:
        if session is not None:
            session.close()
        if second_state.get('model') is not None:
            second_state.clear()
            gc.collect()
            worker.trim_cpu_allocator()
        if ((extra_models is not None and extra_models.qwen_pending)
                or any((record.get('qwen_reader') or {}).get('text') for record in job['reread_rows'])):
            try:
                if worker.release_cloud_gpu_memory() is None:      # on a rented server this also hands Qwen's memory back to the card
                    worker.qwen_unload()
            except Exception:
                pass
    changed_rows.extend(dev1_word_check.apply(job, rows, changed_rows))
    return changed_rows


def unresolved_specialist_rows(rows, records, ids):
    from asr_consensus import normalized
    by_id = {row['id']:row for row in rows}
    unresolved = set()
    for row_id in ids:
        row = by_id.get(row_id)
        evidence = [r for r in records if r.get('id') == row_id]
        if not row or not evidence:
            unresolved.add(row_id)
            continue
        def text_key(text):
            if row.get('source_language') not in ('ta','hi'):return normalized(text)
            import unicodedata
            return ' '.join(''.join(c if unicodedata.category(c)[0] in ('L','M','N') else ' '
                                   for c in str(text).casefold()).split())
        for record in evidence:
            vote = record.get('vote') or {}
            if vote.get('negation_conflict') and record.get('current') == row['source']:
                unresolved.add(row_id)
                continue
            if vote.get('after') and vote.get('before') == record.get('current') and text_key(vote['after']) == text_key(row['source']):
                continue          # two other model families agreed on these words (source_vote): settled by their evidence, not by the specialist's re-read
            readings = record.get('readings') or []
            if (record.get('error') or record.get('current') != row['source']
                    or record.get('reader') != row.get('source_reader')
                    or not record.get('native_rows') or len(readings) != 1
                    or readings[0].get('name') != row.get('source_reader')
                    or not text_key(row['source'])
                    or text_key(readings[0].get('text','')) != text_key(row['source'])):
                unresolved.add(row_id)
    return unresolved
