from pathlib import Path

import reader_reuse as model_reuse
import gap_ledger
from asr_consensus import normalized
from language_readers import timed_rows
from region_routing import pcm_clip
from reader_timing import align_result
from forced_alignment import LANGUAGES
from language_evidence import usable
from language_gaps import QWEN_TO_WHISPER
from model_pause import ModelPaused, require


CONTEXT_SECONDS = 2.


def gap_windows(units, regions, index=None):
    primary = [r for r in regions if not (r.get('generalist') or r.get('alternative_only'))]
    tree = index.index(units, 'units') if index is not None else None
    queried = False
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
        if tree is not None:
            # Each later eligible gap uses this index instead of another full scan.
            if queried:
                index.hits += 1
            queried = True
        near = (tree.overlapping(left['owner_end'], right['owner_start']) if tree is not None
                else (u for u in units if u['start'] < right['owner_start'] and u['end'] > left['owner_end']))
        if any(u is not gap and (u['status'] != 'candidate' or u.get('language') != left['language']) for u in near):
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
    ledger = gap_ledger.Ledger(plan)
    with gap_ledger.phase((gap_ledger.source_identity(plan), 'gap_words')) as cache:
        gaps = list(gap_windows(units, plan['regions'], cache))
    # SUBSYNQ_REUSE_MODELS=gap: weights held from recover_unread_language are
    # kept only when the first window has the same reader, else released now.
    model_reuse.offer(models, 'gap', gaps[0][1][0]['reader'] if gaps else None)
    for index, (gap, windows) in enumerate(gaps):
        worker.check_cancelled(job['id'])
        record = {'start': gap['start'], 'end': gap['end'], 'language': windows[0]['language'],
                  'reader': windows[0]['reader']['label'], 'words': []}
        result.append(record)
        clip = Path(folder) / f'gap-word-{index}.wav'
        diagnostic_job = {**job, 'language_reader_plan': {}}
        try:
            worker.update_job(job['id'], 'transcribing', 56, 'Kontrollerar möjliga ord i luckor', model=record['reader'])
            reads, entry = [], None
            for window in windows:
                entry = ledger.begin('gap_words', window)
                reading = read_window(worker, diagnostic_job, media, models, device, audio, window, clip)
                record.setdefault('window_checks', []).append(dict(start=window['start'], end=window['end'], sent=True))
                model_reuse.received(models)
                reads.append(gap_words(reading, window, gap))
                ledger.end(entry, outcome='timed' if reads[-1] else 'empty')
                entry = None
            record['words'] = matching_words(*reads)
            ledger.added('gap_words', len(record['words']))
            if record['words'] and record['language'] in QWEN_TO_WHISPER.values():
                require('/config', model_id='qwen3-asr')
                require('/config', model_id='qwen3-aligner')
                start, end = pcm_clip(audio, clip, windows[1]['start'], windows[0]['end'])
                entry = ledger.begin('gap_words', dict(start=start, end=end, reader={'id':'qwen3-asr'}))
                qwen = models.qwen(worker.qwen_transcribe, clip)
                ledger.end(entry, outcome='timed' if qwen.get('text') else 'empty')
                entry = None
                record['qwen'] = {'text': qwen.get('text', ''), 'language': qwen.get('language'),
                                  'start': start, 'end': end, 'items': qwen.get('items') or []}
        except worker.JobCancelled:
            raise
        except (ModelPaused, OSError, RuntimeError, ValueError) as error:
            record['diagnostic_error'] = str(error)
            ledger.end(entry, outcome='rejected', error=True)
        finally:
            models.release_whisper()
            models.release_qwen()
            model_reuse.finish_batch(worker, models)
    ledger.findings('gap_words', sum(1 for r in result if not r['words']))
    ledger.publish('gap_words')
