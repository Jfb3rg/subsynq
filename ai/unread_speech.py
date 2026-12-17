from pathlib import Path

from language_readers import timed_rows
from reader_timing import align_result
from language_regions import fitting_rows, unread_speech_regions
from source_judge import complete_cut_off_rows
from translation_qa import source_is_cut_off


def timed_completion(fragment, candidates, rows):
    earlier = max((r for r in rows if r['end'] <= fragment['start']), key=lambda r: r['end'], default=None)
    later = min((r for r in rows if r['start'] >= fragment['end']), key=lambda r: r['start'], default=None)
    options = {r['source']: r for r in candidates if not source_is_cut_off([r], 0)}
    original = {**fragment, 'id': -1, 'alternatives': [
        {'text': text, 'completion_span': {'start': r['start'], 'end': r['end']}}
        for text, r in options.items()]}
    _, completed = complete_cut_off_rows([r for r in (earlier, original, later) if r is not None])
    return options[completed[0]['to']] if completed else None


def read_unread_speech(worker, job, media, models, device, audio, units, rows, plan, folder, total):
    fallback_by_language = {
        region['language']: {key: region[key] for key in ('reader', 'generalist', 'allowed_languages', 'missing_specialist', 'missing_pack')
                             if key in region}
        for region in plan.get('regions', []) if region.get('missing_specialist') or region.get('missing_pack')
    }
    regions = unread_speech_regions(units, rows, total, fallback_by_language)
    summary = {'regions': len(regions), 'seconds': round(sum(region['end'] - region['start'] for region in regions), 1),
               'rows': 0, 'empty': 0, 'rejected': 0, 'dropped_overlapping': 0,
               'english_unread': [], 'specialist_unread': [],
               'long_retries': 0, 'long_recovered': 0}
    plan['second_reading'] = summary
    for index, region in enumerate(regions):
        attempts = [region]
        if region.get('long_context'):
            start, end = region['long_context']
            attempts.append({**region, 'start': start, 'end': end, 'extended_context': True})
        kept = []
        fragment = None
        for attempt in attempts:
            worker.check_cancelled(job['id'])
            extended = attempt.get('extended_context', False)
            if extended:
                summary['long_retries'] += 1
            record = {**attempt, 'second_reading': True}
            plan['readings'].append(record)
            clip = Path(folder) / (f'unread-{index}-context.wav' if extended else f'unread-{index}.wav')
            label = attempt['reader']['label']
            action = 'läser med längre sammanhang' if extended else 'läser tal som saknar text'
            try:
                worker.update_job(job['id'], 'transcribing', 46 + int(10 * index / len(regions)),
                                  f'{label} {action} · stycke {index + 1} av {len(regions)}', model=label)
                record['reading'] = worker.read_language_region(job, media, models, device, attempt, clip, pcm_source=audio)
                reading = align_result(worker, job, models, device, attempt, clip, record['reading'])
                decoded = timed_rows(reading, attempt)
                if decoded:
                    worker.validate_episode_segments(decoded)
            except (ValueError, worker.SourceQualityError) as error:
                record.update(status='rejected', error=str(error))
                summary['rejected'] += 1
                continue
            finally:
                models.release_whisper()
                models.release_qwen()
                worker.release_cloud_gpu_memory()
            candidates, dropped = fitting_rows(decoded, rows)
            summary['dropped_overlapping'] += len(dropped)
            if not decoded:
                summary['empty'] += 1
            record.update(status='timed', rows=candidates)
            if fragment is not None:
                completion = timed_completion(fragment, candidates, rows)
                kept = [completion] if completion else []
                record['fragment_completed'] = bool(completion)
            elif (not extended and not region.get('generalist') and len(candidates) == 1
                  and source_is_cut_off(candidates, 0)):
                fragment = {**candidates[0], 'source_retry_fragment': candidates[0]['source']}
                record['fragment_held'] = True
            else:
                kept = candidates
            if kept:
                if extended:
                    summary['long_recovered'] += 1
                break
        if fragment is not None and not kept:
            kept = [fragment]
        rows.extend(kept)
        summary['rows'] += len(kept)
        if not region.get('generalist') and not kept:
            language = region['language']
            kind = 'english_unread' if language == 'en' else 'specialist_unread'
            summary[kind].append({'start': region['owner_start'], 'end': region['owner_end'], 'kind': kind,
                                  **({'language': language, 'reader': region['reader']['label']} if language != 'en' else {})})
    rows.sort(key=lambda row: (row['start'], row['end']))
    return summary
