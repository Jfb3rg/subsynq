from pathlib import Path

import reader_reuse as nb_reuse
from asr_consensus import normalized
from language_readers import timed_rows
from region_routing import pcm_clip
from reader_timing import align_result
from forced_alignment import LANGUAGES
from language_evidence import usable
from language_gaps import QWEN_TO_WHISPER
from model_pause import ModelPaused, require


CONTEXT_SECONDS = 2.


def gap_windows(units, regions):
    primary = [r for r in regions if not (r.get('generalist') or r.get('alternative_only'))]
    for gap in (u for u in units if u['status'] == 'unconfirmed_gap'):
        start, end = gap['start'], gap['end']
        left = max((r for r in primary if r['owner_end'] <= start + 1/16000),
                   key=lambda r: r['owner_end'], default=None)
        right = min((r for r in primary if r['owner_start'] >= end - 1/16000),
                    key=lambda r: r['owner_start'], default=None)
        if (not left or not right or left['language'] != right['language']
                or left['reader']['id'] != right['reader']['id']):
            continue
        if start-left['owner_end'] > CONTEXT_SECONDS or right['owner_start']-end > CONTEXT_SECONDS:
            continue
        if any(u is not gap and u['start'] < right['owner_start'] and u['end'] > left['owner_end']
               and (u['status'] != 'candidate' or u.get('language') != left['language']) for u in units):
            continue
        # Pin the outer edges to the existing windows. Only the diagnostic can
        # listen across this gap, and only its in-gap words are compared.
        a = round(max(left['start'], start-CONTEXT_SECONDS)*16000)/16000
        b = round(min(right['end'], end+CONTEXT_SECONDS)*16000)/16000
        yield gap, ({**left, 'end': b}, {**right, 'start': a})


def gap_words(reading, window, gap):
    if not usable(reading.get('text'), 1):
        return []
    try:
        rows = timed_rows(reading, {**window, 'owner_start': gap['start'], 'owner_end': gap['end']})
    except ValueError:
        return []
    return [word for row in rows if row['source_language'] == window['language']
            for word in row['asr_words'] if word['end'] > word['start']]


def read_window(worker, job, media, models, device, audio, window, clip):
    reading = worker.read_language_region(job, media, models, device, window, clip, pcm_source=audio)
    if reading.get('items') or not usable(reading.get('text'), 1):
        return reading
    language = window['language']
    if language not in LANGUAGES and language != 'ta':
        return reading
    require('/config', model_id='ctc-tamil-aligner' if language == 'ta' else 'qwen3-aligner')
    return align_result(worker, job, models, device, window, clip, reading)


def matching_words(left, right):
    return [{**a, 'second_start': b['start'], 'second_end': b['end']}
            for a in left for b in right
            if normalized(a['text']) and normalized(a['text']) == normalized(b['text'])
            and max(a['start'], b['start']) < min(a['end'], b['end'])]


def check_gap_words(worker, job, media, models, device, audio, units, plan, folder):
    result = plan['gap_word_checks'] = []
    gaps = list(gap_windows(units, plan['regions']))
    # kept only when the first window has the same reader, else released now.
    nb_reuse.offer(models, 'gap', gaps[0][1][0]['reader'] if gaps else None)
    for index, (gap, windows) in enumerate(gaps):
        worker.check_cancelled(job['id'])
        record = {'start': gap['start'], 'end': gap['end'], 'language': windows[0]['language'],
                  'reader': windows[0]['reader']['label'], 'words': []}
        result.append(record)
        clip = Path(folder) / f'gap-word-{index}.wav'
        diagnostic_job = {**job, 'language_reader_plan': {}}
        try:
            worker.update_job(job['id'], 'transcribing', 56, 'Kontrollerar möjliga ord i luckor', model=record['reader'])
            reads = []
            for window in windows:
                reading = read_window(worker, diagnostic_job, media, models, device, audio, window, clip)
                nb_reuse.received(models)
                reads.append(gap_words(reading, window, gap))
            record['words'] = matching_words(*reads)
            if record['words'] and record['language'] in QWEN_TO_WHISPER.values():
                require('/config', model_id='qwen3-asr')
                require('/config', model_id='qwen3-aligner')
                start, end = pcm_clip(audio, clip, windows[1]['start'], windows[0]['end'])
                qwen = models.qwen(worker.qwen_transcribe, clip)
                record['qwen'] = {'text': qwen.get('text', ''), 'language': qwen.get('language'),
                                  'start': start, 'end': end, 'items': qwen.get('items') or []}
        except worker.JobCancelled:
            raise
        except (ModelPaused, OSError, RuntimeError, ValueError) as error:
            record['diagnostic_error'] = str(error)
        finally:
            models.release_whisper()
            models.release_qwen()
            worker.release_cloud_gpu_memory()
