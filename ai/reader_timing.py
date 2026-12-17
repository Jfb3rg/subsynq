from forced_alignment import LANGUAGES
from aligned_source import source_items
from language_readers import timed_rows
from asr_windows import validate_episode_segments


def align_result(worker, job, models, device, region, clip, reading):
    if region.get('generalist'):
        return reading          # the generalist's own native word times; never forced-aligned under a guessed language
    language = region['language']
    text = reading.get('text', '')
    if (language not in LANGUAGES and language!='ta') or not str(text).strip():
        return reading
    # Native times are primary when the unchanged reading validates for the words this region owns.
    full_region=region
    try:
        native_rows=timed_rows(reading,full_region)
        validate_episode_segments(native_rows)
    except ValueError:
        pass
    else:
        return reading
    if reading.get('alignment') in ('qwen3-forced-aligner','vakyansh-ctc'):
        return reading  # Japanese already uses this checked endpoint in its reader.
    record = {'reader':region['reader']['id'], 'language':language,
              'start':region['start'], 'end':region['end'], 'text':text,
              'native_items':reading.get('items', []), 'status':'pending'}
    job.setdefault('language_reader_plan', {}).setdefault('alignments', []).append(record)
    try:
        worker.check_cancelled(job['id'])
        worker.update_job(job['id'], 'transcribing', region.get('timing_progress', 58),
                          'Tidsätter specialistens oförändrade avskrift · '+language,
                          model='Vakyansh CTC (tamil)' if language=='ta' else 'Qwen3-ForcedAligner 0.6B')
        # ASR and aligner must never occupy the same memory budget together.
        models.release_whisper()
        models.release_qwen()
        worker.release_cloud_gpu_memory()
        result = (models.qwen(worker.ctc_align_tamil,clip,text,device) if language=='ta'
                  else models.qwen(worker.qwen_forced_align, clip, text, device, language))
        record['raw_alignment'] = result
        aligned = {**reading, 'items':source_items(text, result['items'],include_marks=language=='ta'),
                   'alignment':'vakyansh-ctc' if language=='ta' else 'qwen3-forced-aligner', 'raw_alignment':result}
        # Validate every word this region owns before translation (lead-in words of a neighbour are discarded).
        try:
            validate_episode_segments(timed_rows(aligned, full_region))
        except ValueError:
            # At a collapsed aligned word, try the specialist's measured prefix
            # and the aligner's measured suffix from the very same clip.
            items = aligned['items']
            collapsed = next((i for i, word in enumerate(items) if word['end'] == word['start']), None)
            if collapsed is None or collapsed + 1 >= len(items):
                raise
            suffix = items[collapsed + 1:]
            prefix_text = ' '.join(word['text'] for word in items[:collapsed + 1])
            native = reading.get('items', [])
            for cut in range(1, len(native) + 1):
                prefix = native[:cut]
                if prefix[-1]['end'] > suffix[0]['start']:
                    break
                if ''.join(w['text'].strip() for w in prefix) != prefix_text.replace(' ', ''):
                    continue
                candidate = {**aligned, 'items': prefix + suffix, 'alignment': 'native-prefix-aligned-suffix'}
                try:
                    validate_episode_segments(timed_rows(candidate, full_region))
                except ValueError:
                    continue
                aligned = candidate
                record['timing_source'] = candidate['alignment']
                break
            else:
                raise
            if aligned.get('alignment') != 'native-prefix-aligned-suffix':
                raise
        record['status'] = 'aligned'
        return aligned
    except Exception as error:
        record.update(status='failed', error=str(error))
        raise
