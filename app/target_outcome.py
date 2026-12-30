import contextlib
import hashlib
import json
from pathlib import Path
import sqlite3

LABELS = {'approved': ('Godkänd', 'Approved'), 'uncertain': ('Osäker', 'Uncertain'),
          'unrated': ('Ej bedömd', 'Unrated'), 'rejected': ('Stoppad', 'Blocked')}


def version(rows, key):

    items = [(row['id'], row.get('source'), row.get(key), row.get('speaker'), row.get('source_language'), row.get('language'))
             for row in rows]
    return hashlib.sha256(json.dumps(items, ensure_ascii=False, default=str).encode()).hexdigest()


def prepare(job, rows, key, check):
    counts = job.get('review_counts', {}).get(key, {})
    reasons = []
    plan = job.get('language_reader_plan') or {}
    risks = plan.get('residual_speech') or {}
    statuses = risks.get('statuses') or {}
    facts = job.get('review_decisions', {}).get(key, {}).get('facts') or {}
    if (counts.get('state') != 'complete' or not rows or counts.get('planned') != len(rows)
            or counts.get('current') != len(rows) or counts.get('trial_invalid')
            or job.get('_review_text', {}).get(key) != version(rows, key)):
        reasons.append('incomplete_review')
    if counts.get('remaining') or any(job.get(k, {}).get(key) for k in ('review_findings', 'review_gaps')):
        reasons.append('open_findings')
    written = check.get('facts') or {}
    if any(f.get('supported') is False or any(f.get(k) for k in (
            'findings', 'unsupported_precision', 'uncertain', 'unmapped', 'unverified', 'unsupported'))
            for f in (facts, written)):
        reasons.append('meaning')
    forced = plan.get('forced_language') or {}
    if any(forced.get(field) for field in ('skipped', 'unavailable', 'unconfirmed')):
        reasons.append('local_language_unverified')
    if plan.get('untimed_words'):
        reasons.append('untimed_words')
    if (job.get('speech_coverage', {}).get(key, {}).get('gaps')
            or any(v and k not in ('inserted', 'no_speech', 'silence', 'noise', 'occupied')
                   for k,v in statuses.items())):
        reasons.append('unverified_speech')
    if job.get('_source_doubts') or any(row.get('source_unclear') or row.get('pause_word_uncertain') for row in rows):
        reasons.append('source')
    switch = (job.get('language_routing') or {}).get('switch_report')
    if switch and (switch.get('status') != 'complete'
                   or not isinstance(switch.get('checks'), list)
                   or switch.get('available_scopes', 0) > len(switch['checks']) or any(
            c.get('status') != 'proposed' or c.get('word_check_result') == 'unclear'
            or (c.get('word_check_result') == 'timed' and not c.get('used_for_routing'))
            for c in switch.get('checks', ()))):
        reasons.append('language')
    if check.get('blocked'):
        grade, reasons = 'rejected', [check.get('reason') or 'invalid_export']
    elif counts.get('state') == 'off':
        grade, reasons = 'unrated', ['review_off']
    else:
        grade = 'uncertain' if reasons else 'approved'
    value = dict(phase='computed', grade=grade, reasons=reasons)
    job.setdefault('target_outcomes', {})[key] = value
    return value


def protected(db, target, old):
    row = db.execute("""SELECT r.quality FROM subtitle_outputs o JOIN subtitle_results r
        USING(job_id,language,attempt) WHERE o.target=? AND o.state='published'
        AND o.new_sha=? AND r.sha=o.new_sha ORDER BY o.job_id DESC,o.attempt DESC LIMIT 1""",
        (str(target), old)).fetchone()
    if not row:
        return False
    quality = json.loads(row[0])
    if 'decision' in quality:
        return quality['decision']['grade'] == 'approved'

    review = quality.get('review') or {}
    return bool(review.get('state') == 'complete' and review.get('planned')
                and review.get('current') == review['planned'] and not quality.get('findings'))


def current(db, job_id):
    import subtitle_publication as pub
    from file_generation import same_generation
    result = {}
    for key, media, video, target, sha, raw, attempt in db.execute("""
            SELECT o.language,o.media,o.video,o.target,o.new_sha,r.quality,o.attempt
            FROM subtitle_outputs o JOIN subtitle_results r USING(job_id,language,attempt)
            WHERE o.job_id=? AND o.state='published' AND o.new_sha=r.sha ORDER BY o.attempt""", (job_id,)):
        result.pop(key, None)
        decision = json.loads(raw).get('decision')
        if not decision:
            continue
        try:
            proof = pub.proof_of(db, job_id)
            ok = (video and proof and pub.digest(Path(target)) == sha
                  and proof == pub.content_proof(Path(media))
                  and same_generation(video, pub.video_id(Path(media)), proof, proof) is True)
        except (ValueError, OSError):
            ok = False
        result[key] = (dict(decision, phase='verified', attempt=attempt) if ok else
                       dict(grade='unrated', phase='stale', reasons=['changed_file']))
    return result


def lookup(config, job_id, *, published_path=None):
    try:
        uri = (Path(config) / 'subsynq.db').absolute().as_uri() + '?mode=ro'
        with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=.2)) as db:
            if published_path:
                row = db.execute("""SELECT job_id FROM subtitle_outputs WHERE target=? AND language='sv'
                    AND state='published' ORDER BY job_id DESC,attempt DESC LIMIT 1""", (str(published_path),)).fetchone()
                if not row:
                    return {}
                job_id = row[0]
            return current(db, job_id)
    except (OSError, sqlite3.Error, ValueError, TypeError):
        return {}
