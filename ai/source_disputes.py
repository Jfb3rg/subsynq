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


def unresolved(job):
    unclear = {cue(row): row['id'] for row in job.get('rows') or [] if row.get('source_unclear')}
    matching_alternatives = (record for record, candidate in acoustic_votes(job)
                             if candidate != normalized(record.get('current') or ''))
    return {key for record in (*matching_alternatives, *conflicting_witnesses(job))
            if (key := cue(record, 'current')) in unclear and unclear[key] == record.get('id') and key[2]}


def prior_disputes(job, rows, media, database, transcripts):
    digest = audio_digest(job)
    if not digest:
        return {}
    pending = {cue(row): row['id'] for row in rows if normalized(row['source'])}
    pending = {key: row_id for key, row_id in pending.items() if key not in confirmations(job)}
    if not pending:
        return {}
    with closing(sqlite3.connect(database, timeout=5)) as db:
        history = db.execute(
            "SELECT id FROM subtitle_jobs WHERE media_path = ? AND id < ? AND status = 'completed' ORDER BY id DESC",
            (job['media_path'], job['id'])).fetchall()
    disputes = {}
    for (job_id,) in history:
        try:
            previous = json.loads((transcripts / f'job-{job_id}.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if (not isinstance(previous, dict) or previous.get('job_id') != job_id
                or previous.get('media_path') != str(media) or audio_digest(previous) != digest):
            continue
        for key in confirmations(previous):
            pending.pop(key, None)
        for key in unresolved(previous):
            if key in pending:
                disputes[pending.pop(key)] = job_id
        if not pending:
            break
    return disputes
