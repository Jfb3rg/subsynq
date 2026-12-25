import hashlib
import re
import tempfile
from pathlib import Path

from asr_consensus import normalized
from cloud_runtime import CloudRequestError
from language_readers import reader_for, timed_rows
from specialist_reread import PROTECTED_KEYS, _paused, witness_allowed
from doubtful_report import overlaps, timed_span
from meaning_guard import meaning_change, protected_word


def plans(job, rows):
    routing = job.get('language_routing') or {}
    strict = routing.get('strict_speech')
    if (routing.get('status') != 'complete' or routing.get('whole_track_exhausted') is not True
            or not isinstance(strict, list) or not strict or any(timed_span(s) is None for s in strict)):
        return
    speech = [timed_span(span) for span in strict]
    windows = (job.get('language_reader_plan') or {}).get('windows') or []
    for left, row, right in zip(rows, rows[1:], rows[2:]):
        words = row.get('asr_words') or []
        language = row.get('source_language')
        reader_id = row.get('source_reader')
        if (len(words) < 5 or any(row.get(k) for k in (*PROTECTED_KEYS, 'reading_time_source_end'))
                or not all(cue.get('source_language') == language and cue.get('source_reader') == reader_id
                           for cue in (left, right))
                or not 0 <= right['start'] - row['end'] <= .25
                or not 0 <= row['start'] - left['end'] <= .5):
            continue
        prefix, extra, mark = words[:-2], words[-2], words[-1]
        if (not re.fullmatch(r'[.!?]+', mark['text']) or not re.fullmatch(r'[^\W\d_]{4,}', extra['text'])
                or normalized(' '.join(word['text'] for word in words)) != normalized(row['source'])
                or not (last := timed_span(prefix[-1])) or not (tail := timed_span(extra))
                or not row['start'] <= last[0] < last[1] <= tail[0] < tail[1] <= row['end'] + .001
                or not any(overlaps(last, span) for span in speech)
                or any(overlaps(tail, span) for span in speech)):
            continue
        # Preserve negations (every language: inte, ikke, nicht, jamais, not ...), numbers and proper names even if
        # the readers omit them; the shared meaning check (app/meaning_guard.py, E3/A09) decides, also when the
        # full stop has its own time.
        if (extra['text'][0].isupper() or protected_word(extra['text'])
                or meaning_change(row['source'], ' '.join(word['text'] for word in prefix), language)):
            continue
        reader = reader_for(language, reader_id)
        if not reader or reader['id'] != reader_id or reader['kind'] != 'whisper':
            continue
        start, end = max(0., round(left['start'] - .15, 3)), round(right['end'] + .15, 3)
        if end - start > 10 or not any(
                (window.get('reader') or {}).get('id') == reader_id and window['start'] <= start <= end <= window['end']
                for window in windows):
            continue
        yield left, row, right, prefix, {'start': start, 'end': end, 'reader': dict(reader), 'language': language}


def supported_tail(plan, primary, witness):
    left, row, right, prefix, region = plan
    kept = normalized(' '.join(word['text'] for word in prefix))
    expected = ' '.join((normalized(left['source']), kept, normalized(right['source'])))
    if not kept or any(normalized(reading.get('text') or '') != expected for reading in (primary, witness)):
        return None
    decoded = timed_rows(primary, region)
    if [normalized(cue['source']) for cue in decoded] != [normalized(left['source']), kept, normalized(right['source'])]:
        return None
    confirmation = decoded[1]
    if (abs(confirmation['start'] - row['start']) > .25
            or abs(confirmation['end'] - prefix[-1]['end']) > .3):
        return None
    ending = re.search(r'[.!?]+$', confirmation['source'])
    if not ending:
        return None
    final_word = prefix[-1]['text'].rstrip(',;:.!?') + ending.group()
    words = [*prefix[:-1], {**prefix[-1], 'text': final_word}]
    text = ' '.join(word['text'] for word in words)
    if meaning_change(row['source'], text, row.get('source_language')):
        return None                     # E3/A09: a deletion must keep the meaning
    return {'source': text, 'asr_words': words, 'end': round(prefix[-1]['end'], 3),
            'asr_source_sha256': hashlib.sha256(text.encode()).hexdigest()}


def unsettled_tail(plan, primary, witness):
    left, row, right, prefix, region = plan
    before = normalized(' '.join([left['source'], *(word['text'] for word in prefix)]))
    after = normalized(right['source'])
    if normalized(witness.get('text') or '') != f'{before} {after}':
        return False
    primary_text = normalized(primary.get('text') or '')
    if not primary_text.startswith(before + ' ') or not primary_text.endswith(' ' + after):
        return False
    middle = primary_text[len(before) + 1:-len(after) - 1]
    return bool(middle) and ' ' not in middle


def verify(worker, job, rows, device):
    if (not worker.REREAD_ENABLED or not worker.SECOND_READER_ENABLED
            or witness_allowed(worker, device) or _paused('qwen3-asr')):
        return []
    from speech_intervals import distribute, skip_selected
    stats = job.setdefault('language_reader_plan', {}).setdefault('budgets', {})['cue_tails'] = {}
    eligible, excluded = [], []
    for p in plans(job, rows):
        language = p[-1]['language']
        candidate = dict(start=p[1]['start'], end=p[1]['end'], language=language)
        if language not in worker.QWEN_TO_WHISPER.values():
            excluded.append(dict(candidate, reason='unsupported_language'))
        elif _paused(p[-1]['reader']['id']):
            excluded.append(dict(candidate, reason='paused'))
        else:
            eligible.append(dict(candidate, plan=p))
    stats['excluded'] = excluded
    selected = distribute(eligible, 6, stats, risk=lambda i: len(i['plan'][1]['asr_words']))
    if not selected or not worker.qwen_health():
        stats['reason'] = 'unavailable' if selected else 'no_candidates'
        for item in selected:
            skip_selected(stats, item, 'unavailable')
        return []
    candidates = [i['plan'] for i in selected]
    evidence = []
    media = Path(job['media_path'])
    worker.release_language_model_before_asr()
    with tempfile.TemporaryDirectory(prefix='subsynq-cue-tails-') as tmp:
        for plan in candidates:
            _, row, _, _, region = plan
            language = region['language']
            clip = Path(tmp) / f"tail-{row['id']}.wav"
            remote = worker.RemoteCloudWhisperModel(worker.cloud_base_url(), 'Språkspecialist', region['reader']['name']) if device.startswith('cloud-') else None
            models = worker.SequentialASRModels(remote)
            try:
                worker.check_cancelled(job['id'])
                stats['performed'] += 1
                primary = worker.read_language_region(job, media, models, device, region, clip)
                models.release_whisper()
                worker.release_cloud_gpu_memory()
                other = models.qwen(worker.qwen_identify, clip, None)
                if worker.QWEN_TO_WHISPER.get(str(other.get('language') or '').lower()) != language:
                    continue
                correction = supported_tail(plan, primary, other)
                unsettled = not correction and unsettled_tail(plan, primary, other)
            except (worker.JobCancelled, CloudRequestError):
                raise
            except (OSError, ValueError, RuntimeError, worker.SourceQualityError):
                continue
            finally:
                models.close()
                worker.release_cloud_gpu_memory()
            if correction or unsettled:
                evidence.append({'id': row['id'], 'before': row['source'],
                                 'window': [region['start'], region['end']], 'qwen': other['text'],
                                 'specialist': primary['text'],
                                 **({'after': correction['source']} if correction else {'unclear': True})})
                if correction:
                    stats['recovered'] += 1
                    row.update(correction)
    return evidence
