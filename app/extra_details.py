"""Read-only lookups for library details and review labels."""
import hashlib
import json
from threading import Lock
from pathlib import Path
import re

import doubtful_report
import job_performance
from extra_library import media_key

PAGE_SIZE = 8


# Only retain the few fields needed by these endpoints. The full scan can be very
# large. Reuse an index while the stored snapshot is byte-for-byte identical.
_index_lock = Lock()
_index_version = None
_index = {}


def lookup(db, keys, root, kind='media'):
    """Match opaque keys against the current scan. Never accept a path from the browser."""
    global _index_version, _index
    roots = tuple(Path(r) for r in root) if isinstance(root, tuple) else (Path(root),)
    if not keys or len(keys) > 24 or not all(re.fullmatch('[a-f0-9]{24}', key) for key in keys):
        raise ValueError('Invalid keys')
    with _index_lock:
        row = db.execute("SELECT CAST(value AS BLOB) FROM metadata WHERE key='library_scan'").fetchone()
        if not row:
            return {}
        version = (roots, hashlib.sha256(row[0]).digest())
        if version != _index_version:
            index = {}
            for item in json.loads(row[0]).get('items', []):
                item_kind = item.get('kind', 'media')
                if item_kind not in ('media', 'movie', 'episode'):
                    continue
                path = Path(item['path'])
                # A kind override changes the view, never the physical mount.
                mount = next((r for r in roots if path.is_relative_to(r)), None)
                if '..' in path.parts or mount is None:
                    continue
                record = {field: item.get(field) for field in
                          ('kind', 'path', 'name', 'mtime_ns', 'size_bytes', 'ai_sv_exists', 'ai_sv_path')}
                record.update(kind=item_kind, mount=mount)
                record['probe'] = {'duration_seconds': (item.get('probe') or {}).get('duration_seconds')}
                index[item_kind, media_key(item['path'])] = record
            _index_version, _index = version, index
        return {key: _index[kind, key] for key in keys if (kind, key) in _index}


def review(config, item, job):
    """Summarise the saved export, without reading large ASR traces or guessing from messages."""
    if job['status'] in ('quality_failed', 'failed'):
        if item.get('ai_sv_exists') and item.get('ai_sv_path'):
            from target_outcome import lookup
            prior = lookup(config, job['id'], published_path=item['ai_sv_path']).get('sv')
            if prior and prior['phase'] == 'verified':
                return prior['grade']
        return 'rejected' if job['status'] == 'quality_failed' else 'failed'
    if job['status'] != 'completed':
        return ''
    if (not item.get('ai_sv_exists') or not job['output_path'] or job['output_path'] != item.get('ai_sv_path')
            or any(job['media_'+field] is None or job['media_'+field] != item.get(field)
                   for field in ('size_bytes', 'mtime_ns'))):
        return 'unrated'
    from target_outcome import lookup
    current = lookup(config, job['id']).get('sv')
    if current:
        return current['grade']
    try:
        path = doubtful_report.report_path(config, job['id'])
        report = json.loads(job_performance.bounded(path, limit=1024*1024))
        if (not isinstance(report, dict) or report.get('job_id') != job['id']
                or report.get('media_name') != item['name'] or not isinstance(report.get('rows'), list)):
            return 'unrated'
        if report.get('target_outcomes') or report.get('review_counts'):
            return 'unrated'
        checks = report.get('quality_checks', [])
        clips = report.get('no_speech_clips', [])
        gaps = report.get('gap_word_checks', [])
        if not all(isinstance(group, list) and all(isinstance(entry, dict) for entry in group)
                   for group in (checks, clips, gaps, report['rows'])):
            return 'unrated'
        switches = report.get('switch_report')
        if switches is not None:
            if not isinstance(switches, dict) or not isinstance(switches.get('checks', []), list):
                return 'unrated'
            if (switches.get('status') != 'complete' or 'checks' not in switches
                    or any(not isinstance(c, dict) or c.get('status') != 'proposed'
                           or c.get('word_check_result') == 'unclear'
                           or (c.get('word_check_result') == 'timed' and not c.get('used_for_routing'))
                           for c in switches['checks'])):
                return 'uncertain'
        if (report['rows'] or gaps or any(c.get('kind') != 'no_speech' for c in clips)
                or any(c.get('omitted') or c.get('status') not in
                       ('confirmed', 'matched', 'verified', 'accepted', 'redivided', 'protected')
                       for c in checks)):
            return 'uncertain'
        return 'unrated'
    except (OSError, ValueError, TypeError, RecursionError):
        return 'unrated'


def reviews(db, config, items):
    results = {}
    for key, item in items.items():
        job = db.execute('SELECT * FROM subtitle_jobs WHERE media_path=? ORDER BY id DESC LIMIT 1',
                         (item['path'],)).fetchone()
        if job:
            results[key] = dict(job=job['id'], state=review(config, item, job))
    return results


def history(db, config, item, before, label):
    """Keyset pagination keeps all runs reachable, even as new jobs arrive."""
    if not 0 < before <= 2**63-1:
        raise ValueError('Invalid page')
    instance = db.execute("SELECT value FROM metadata WHERE key='instance_id'").fetchone()
    jobs = db.execute('SELECT * FROM subtitle_jobs WHERE media_path=? AND id<? ORDER BY id DESC LIMIT ?',
                      (item['path'], before, PAGE_SIZE+1)).fetchall()
    results = []
    for row in jobs[:PAGE_SIZE]:
        job = dict(row)
        try:
            perf = job_performance.load(config, job, instance[0]) if instance else None
        except (ValueError, TypeError, OSError, RecursionError):
            perf = None
        attempts = (perf or {}).get('attempts', [])
        models = [job.get('model')]
        for attempt in attempts:
            models.extend(event.get('model') for event in attempt['events'])
        status = job['status']
        elapsed = sum(a['elapsed_ms'] for a in attempts) if attempts and attempts[-1]['outcome'] == status else None
        results.append(dict(id=job['id'], status=label(status), created=job['created_at'],
                            elapsed=elapsed, hardware=job['hardware'], models=list(dict.fromkeys(filter(None, models))),
                            error=job['message'][:800] if status in ('failed', 'quality_failed') else '',
                            report=status == 'completed' and doubtful_report.has_report(config, job['id'])))
    return dict(jobs=results, before=results[-1]['id'] if len(jobs) > PAGE_SIZE else None)
