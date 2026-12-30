from contextlib import closing
import json
import re
import sqlite3

from source_units import comparison as normalized, digest


def audio_digest(job):
    digest = (job.get('language_map') or {}).get('audio_sha256')
    return digest if isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest) else None


def cue(row, text_key='source'):
    return row.get('start'), row.get('end'), row.get(text_key)


def reread_records(job):
    audit = job.get('source_reread') or {}
    return [*(audit.get('readings') or []), *(job.get('reread_rows') or [])]


def witness_words(record):
    second = record.get('second_reader') or {}
    qwen = record.get('qwen_reader') or {}
    if (second.get('name') == 'whisper-large-v2' and qwen.get('name') == 'qwen3-asr'
            and not second.get('error') and not qwen.get('error')):
        return normalized(second.get('text') or ''), normalized(qwen.get('text') or '')
    return '', ''


def acoustic_votes(job):
    for record in reread_records(job):
        vote = record.get('vote') or {}
        candidate = normalized(vote.get('candidate') or '')
        if vote.get('agreement') == 1 and candidate and witness_words(record) == (candidate, candidate):
            yield record, candidate


def conflicting_witnesses(job):
    for record in reread_records(job):
        vote = record.get('vote') or {}
        # A legacy conflict may remain unresolved, but old display text cannot clear it.
        if vote.get('conflict') == 'words' or ('status' not in vote and vote.get('decision') == 'läsarna hörde olika ord'):
            second, qwen = witness_words(record)
            if second and qwen and second != qwen:
                yield record


def confirmations(job):
    confirmed, disputed = set(), set()
    for record, candidate in acoustic_votes(job):
        key = cue(record, 'current')
        vote = record['vote']
        proof = vote.get('verified_support') or {}
        target = vote.get('after') if vote.get('applied') else key[2]
        valid = (proof.get('mode') == 'verified' and proof.get('would_apply') is True
                 and not proof.get('rejected') and not vote.get('report_only') and not record.get('error')
                 and bool(target) and vote.get('source_hash') == digest(target))
        if (valid and vote.get('status') == 'confirmed' and vote.get('confirmed') is True
                and not vote.get('applied') and candidate == normalized(key[2] or '')):
            confirmed.add(key)
        elif (valid and vote.get('status') == 'corrected' and vote.get('applied') is True
              and vote.get('before') == key[2] and candidate == normalized(vote.get('after') or '')):
            confirmed.add((*key[:2], vote['after']))
        elif key[2] and candidate != normalized(key[2]):
            disputed.add(key)
    return confirmed - disputed - {cue(record, 'current') for record in conflicting_witnesses(job)}


def speech_end(row):
    end = row.get('reading_time_source_end')
    return row.get('end') if end is None else end


def cues(row, text_key='source'):
    return {(row.get('start'), end, row.get(text_key)) for end in (row.get('end'), speech_end(row))}


def open_rows(job):
    rows = job.get('rows') or []
    alternatives = [record for record, candidate in acoustic_votes(job)
                    if candidate != normalized(record.get('current') or '')]
    records = [*alternatives, *conflicting_witnesses(job)]
    for index, row in enumerate(rows):
        if row.get('source_unclear') and row.get('source'):
            keys = cues(row)
            record = next((r for r in records if r.get('id') == row.get('id') and cue(r, 'current') in keys), None)
            if record:
                yield index, row, record


BLOCK_ROWS = 8


def _ms(value):
    return round(value * 1000)


def _joined(rows):
    return normalized(' '.join(row.get('source') or '' for row in rows))


def _other_voice(old, new):
    from speech_intervals import speaker, speaker_label, speaker_scope
    a, b = speaker_label(speaker(old)), speaker_label(speaker(new))
    if any(old.get(k) is not None and new.get(k) is not None and old[k] != new[k] for k in ('track', 'channel')):
        return True
    scopes = [(x, y) for x, y in zip(speaker_scope(old), speaker_scope(new)) if x is not None and y is not None]
    return a is not None and b is not None and all(x == y for x, y in scopes) and a != b


def same_speech(before, index, rows, *, voice=None):
    old = before[index]
    voice = {**old, **{k: v for k, v in (voice or {}).items() if v is not None}}
    found = []
    for size in range(1, BLOCK_ROWS + 1):
        for first in range(max(0, index - size + 1), index + 1):
            block = before[first:first + size]
            if len(block) < size or first + size <= index:
                continue
            start, end, text = _ms(block[0]['start']), _ms(speech_end(block[-1])), _joined(block)
            for i, row in enumerate(rows):
                if _ms(row['start']) != start or _other_voice(voice, row):
                    continue
                run = []
                for later in rows[i:]:
                    if len(run) == BLOCK_ROWS or _ms(later['start']) >= end:
                        break
                    if _other_voice(voice, later):
                        continue
                    run.append(later)
                    if _ms(speech_end(later)) == end and _joined(run) == text:
                        found.extend(r for r in run if r['start'] < speech_end(old) and old['start'] < speech_end(r))
                        break
        if found:
            return found
    return []


def dispute_links(job, rows, media, database, transcripts):
    from speech_intervals import speaker
    audio = audio_digest(job)
    if not audio:
        return []
    now = confirmations(job)
    rows = [row for row in rows if normalized(row.get('source') or '')]
    pending = {id(row) for row in rows if not cues(row) & now}
    if not pending:
        return []
    with closing(sqlite3.connect(database, timeout=5)) as db:
        history = db.execute(
            "SELECT id FROM subtitle_jobs WHERE media_path = ? AND id < ? AND status = 'completed' ORDER BY id DESC",
            (job['media_path'], job['id'])).fetchall()
    links = []
    for (job_id,) in history:
        try:
            previous = json.loads((transcripts / f'job-{job_id}.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if (not isinstance(previous, dict) or previous.get('job_id') != job_id
                or previous.get('media_path') != str(media) or audio_digest(previous) != audio):
            continue
        streams = previous.get('audio_stream'), job.get('audio_stream')
        if None not in streams and streams[0] != streams[1]:
            continue
        before = previous.get('rows') or []
        settled = confirmations(previous)
        for index, row in enumerate(before):
            if row.get('source') and cues(row) & settled:
                pending -= {id(r) for r in same_speech(before, index, rows)}

        pending -= {id(r) for r in rows if cues(r) & settled}
        for index, row, record in open_rows(previous):
            here = [r for r in same_speech(before, index, rows, voice={'speaker': record.get('speaker')}) if id(r) in pending]
            if not here:
                continue
            pending -= {id(r) for r in here}
            links.append({'job_id': job_id, 'audio_stream': job.get('audio_stream'), 'speaker': speaker(here[0]),
                          'start': row['start'], 'end': speech_end(row), 'source_sha256': digest(row['source']),
                          'ids': sorted({r['id'] for r in here})})
        if not pending:
            break
    return links


def prior_disputes(job, rows, media, database, transcripts):
    return {i: link['job_id'] for link in dispute_links(job, rows, media, database, transcripts) for i in link['ids']}


def settle(job, rows, media, database, transcripts):
    links = dispute_links(job, rows, media, database, transcripts)
    now = confirmations(job)
    known = {i for link in links for i in link['ids']}
    still = {row['id'] for row in rows if normalized(row.get('source') or '') and not cues(row) & now}
    for link in job.get('source_dispute_links') or []:
        ids = [i for i in link['ids'] if i in still and i not in known]
        if ids:
            same = next((new for new in links if (new['job_id'], new['start'], new['end']) ==
                         (link['job_id'], link['start'], link['end'])), None)
            if same:
                same['ids'] = sorted({*same['ids'], *ids})
            else:
                links.append({**link, 'ids': ids})
    job['source_dispute_links'] = links
    return {i: link['job_id'] for link in links for i in link['ids']}


def add_entries(job, rows, doubtful, generic=()):
    previous = job.get('prior_source_disputes') or {}
    links = list(job.get('source_dispute_links') or [])
    linked = {i for link in links for i in link['ids']}
    links += [{'job_id': job_id, 'ids': [i]} for i, job_id in previous.items() if i not in linked]
    for link in links:
        here = [row for row in rows if row['id'] in link['ids']]
        if not here:
            continue
        reason = f"Läsarna hörde olika ord i samma originalljud i jobb {link['job_id']}. Ingen ny ljudkontroll har rett ut skillnaden."
        ids = list(dict.fromkeys(row['id'] for row in here))
        listed = [item for item in doubtful if item['id'] in ids]
        entry = listed[0] if listed else None
        if entry is None:
            row = here[0]
            entry = {'id': row['id'], 'start': row['start'], 'end': row['end'], 'source': row['source'], 'sv': row.get('sv', '')}
            doubtful.append(entry)
        entry['reason'] = ' '.join(filter(None, (entry.get('reason'), reason)))
        entry['source_dispute_job_id'] = link['job_id']
        entry['source_dispute_rows'] = ids
        drop = {id(item) for item in listed[1:] if item.get('reason') in generic}
        doubtful[:] = [item for item in doubtful if id(item) not in drop]
    return doubtful


def mark_cues(job, target_key, owners):
    for link in job.get('source_dispute_links') or []:
        link.setdefault('cues', {})[target_key] = [n for n, ids in enumerate(owners, 1) if set(ids) & set(link['ids'])]


def describe_cues(job, entries, target_key):
    links = {i: link for link in job.get('source_dispute_links') or [] for i in link['ids']}
    for entry in entries:
        numbers = next((links[i].get('cues', {}).get(target_key) for i in entry.get('source_dispute_rows') or () if i in links), None)
        if numbers:
            entry['source_dispute_cues'] = numbers
            entry['reason'] = re.sub(r' Berörda rutor: [\d, ]+\.', '', entry['reason']) + f" Berörda rutor: {', '.join(map(str, numbers))}."
