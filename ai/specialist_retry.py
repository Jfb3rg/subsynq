from pathlib import Path

import reader_reuse as model_reuse
from language_readers import reader_for, timed_rows
from language_evidence import MAX_DIALOGUE_GAP, MIN_MAP_SUPPORT, normalized, usable
from language_regions import MIN_LANGUAGE_PROBABILITY, THIRD_ABSTAINS_BELOW, language_conflict


MAX_NEIGHBOR_DISTANCE = 8.  # The same silence limit as normal specialist regions.
CONTEXT = 1.
SECOND_CONTEXT = .35


def contradicted(unit, language):
    if language_conflict(unit, language):
        return True
    witness = (unit.get('word_evidence') or {}).get('witness') or {}
    observations = (
        (unit.get('whisper') or {}, MIN_LANGUAGE_PROBABILITY),
        ((unit.get('previous_evidence') or {}).get('whisper') or {}, MIN_LANGUAGE_PROBABILITY),
        (unit.get('third') or {}, THIRD_ABSTAINS_BELOW),
        ({'language': witness.get('v2_language'), 'probability': witness.get('v2_language_probability')},
         MIN_LANGUAGE_PROBABILITY),
    )
    return any(answer.get('language') and answer['language'] != language
               and (answer.get('probability') or 0.) >= minimum for answer, minimum in observations)


def proposal(units, index):
    unit = units[index]
    start, end = unit['start'], unit['end']
    if unit['status'] != 'unresolved' or not .6 <= end - start <= MAX_DIALOGUE_GAP:
        return None
    supported = {obs.get('language') for obs in unit.get('native_observations') or []
                 if (obs.get('language_probability') or 0.) >= MIN_MAP_SUPPORT
                 and min(end, obs['end']) - max(start, obs['start']) >= .5 * (end - start)}
    if len(supported) != 1:
        return None
    language = next(iter(supported))
    reader = reader_for(language)
    if not reader or contradicted(unit, language):
        return None

    def nearest(neighbors, distance):
        for neighbor in neighbors:
            if distance(neighbor) > MAX_NEIGHBOR_DISTANCE or contradicted(neighbor, language):
                break
            if neighbor['status'] == 'candidate':
                return neighbor if neighbor.get('language') == language else None
        return None

    left = nearest(reversed(units[:index]), lambda u: start - u['end'])
    right = nearest(units[index + 1:], lambda u: u['start'] - end)
    if not left or not right or not left['end'] <= start < end <= right['start']:
        return None
    return reader, (max(left['end'], unit['context_start']), min(right['start'], unit['context_end']))


def words_in_clip(rows, start, end, language):
    words = [word for row in rows for word in row['asr_words'] if normalized(word['text'], language)]
    if len(words) < 2 or any(word['end'] <= word['start'] for word in words):
        return ''
    duration = sum(word['end'] - word['start'] for word in words)
    inside = sum(max(0., min(end, word['end']) - max(start, word['start'])) for word in words)
    if inside < .6 * duration:
        return ''
    text = ' '.join(row['source'] for row in rows)
    return normalized(text, language) if usable(text) else ''


def decode_span(start, end, bounds, padding):
    a, b = max(bounds[0], start - padding), min(bounds[1], end + padding)
    return round(a * 16000) / 16000, round(b * 16000) / 16000


def review(worker, job, media, models, device, audio, units, folder):
    from gap_words import read_window
    from language_packs import load, reader_ready
    from model_pause import ModelPaused

    revised = list(units)
    status = load(str(getattr(worker, 'CONFIG', '/config')))
    probe_job = {**job, 'language_reader_plan': {}}
    for index, unit in enumerate(units):
        attempt = proposal(units, index)
        if attempt is None:
            continue
        reader, bounds = attempt
        if reader_ready(reader, status, device) is False:
            continue
        language = reader['language']
        start, end = unit['start'], unit['end']
        heard_speech = unit.get('vad_speech') or unit.get('strict_vad_speech')
        witness = (unit.get('word_evidence') or {}).get('witness') or {}
        absence = witness.get('v2_no_speech_prob')
        if not heard_speech and (witness.get('error') or not isinstance(absence, (int, float))
                                 or not 0 <= absence < .3):
            continue
        context = decode_span(start, end, bounds, CONTEXT)
        region = {'start': context[0], 'end': context[1], 'owner_start': start, 'owner_end': end,
                  'language': language, 'reader': dict(reader), 'no_vad': True, 'allow_empty_specialist': True}
        worker.check_cancelled(job['id'])
        clip = Path(folder) / f'specialist-retry-{index}.wav'
        try:
            # SUBSYNQ_REUSE_MODELS=retry: a clean end may keep the reader for
            # read_batch(first); otherwise Whisper is released here as before.
            with model_reuse.attempt(models, 'retry', job, reader):
                reading = read_window(worker, probe_job, media, models, device, audio, region, clip)
                rows = timed_rows(reading, region)
                words = words_in_clip(rows, start, end, language)
                if not words:
                    continue
                if not heard_speech:
                    # With no VAD confirmation, the same words must survive a different window.
                    a, b = decode_span(start, end, bounds, SECOND_CONTEXT)
                    if (a, b) == context:
                        continue
                    shorter = {**region, 'start': a, 'end': b}
                    reading = read_window(worker, probe_job, media, models, device, audio, shorter, clip)
                    if words_in_clip(timed_rows(reading, shorter), start, end, language) != words:
                        continue
        except (ValueError, ModelPaused, worker.SourceQualityError):
            continue
        finally:
            models.release_qwen()
            model_reuse.release_cloud(worker, models)
        revised[index] = {**unit, 'status': 'candidate', 'language': language, 'basis': 'specialist_continuity',
                          'vad_missed': True, 'specialist_context': context, 'continuity_reader': reader['id']}
    return revised
