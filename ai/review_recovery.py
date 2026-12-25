from collections import Counter, deque
from hashlib import sha256
import json
import sqlite3
from contextlib import closing
from threading import Event, Lock

BLOCK_LIMIT = 13
TARGET_LIMIT = 26


def charge(database, job_id, target, root, owner=None):
    with closing(sqlite3.connect(database, timeout=3)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        if owner:
            row = db.execute('SELECT owner FROM subtitle_attempts WHERE job_id=?',(job_id,)).fetchone()
            if not row or row[0] != owner:
                raise RuntimeError('Granskningsförsöket har förlorat ägarskapet.')
        db.execute('''CREATE TABLE IF NOT EXISTS review_retries_v1 (
            job INTEGER, target TEXT, root TEXT, calls INTEGER NOT NULL,
            PRIMARY KEY(job,target,root))''')
        args = job_id, target, root
        total, used = db.execute('''SELECT coalesce(sum(calls),0),
            coalesce(sum(CASE WHEN root=? THEN calls ELSE 0 END),0)
            FROM review_retries_v1 WHERE job=? AND target=?''', (root, job_id, target)).fetchone()
        if total >= TARGET_LIMIT or used >= BLOCK_LIMIT:
            return False
        db.execute('''INSERT INTO review_retries_v1 VALUES (?,?,?,1)
            ON CONFLICT(job,target,root) DO UPDATE SET calls=calls+1''', args)
        return True


class Recovery:
    def __init__(self, database=None, job_id=None, target='sv', owner=None):
        self.owner = owner
        self.db, self.job_id, self.target = database, job_id, target
        self.lock = Lock()
        self.transport_stopped = Event()
        self.pending = deque()
        self.checked = set()
        self.isolated = set()
        self.tried = set()
        self.used = Counter()
        self.reasons = {}
        self.warnings = []

    def accepted(self, ids):
        with self.lock:
            self.checked.update(ids)

    def failed(self, sample, group, error, code, *, split=False):
        with self.lock:
            ids = tuple(r['id'] for r in sample)
            root = group.get('root', ids)
            self.reasons.update(dict.fromkeys(ids, code))
            if not split and not group.get('retry'):
                self.pending.append((sample, root, (error, code)))
            elif len(sample) == 1:
                self.isolated.add(ids[0])
            else:
                mid = len(sample) // 2
                self.pending.extend((part, root, None) for part in (sample[:mid], sample[mid:]))

    def unavailable(self, sample):
        with self.lock:
            self.reasons.update({r['id']:'transport' for r in sample})

    def next_block(self):
        while self.pending:
            sample, root, retry = self.pending.popleft()
            ids = [r['id'] for r in sample]
            if all(i in self.checked or i in self.isolated for i in ids):
                continue
            cut = next((p for p, i in enumerate(ids) if i in self.isolated), None)
            if cut is not None:
                self.pending.extend((part, root, None) for part in (sample[:cut], sample[cut+1:]) if part)
                continue
            yield sample, dict(size=len(sample), root=root, retry=retry, bad=set(), reasons=[])

    def permit(self, sample, group, request):
        root = group['root']
        key = sha256(json.dumps(request, ensure_ascii=False, sort_keys=True).encode()).digest()
        if key in self.tried:
            return False
        reason = 'review_budget'
        allowed = self.used[root] < BLOCK_LIMIT and sum(self.used.values()) < TARGET_LIMIT
        if allowed and self.db is not None:
            try:
                allowed = charge(self.db, self.job_id, self.target, json.dumps(root), self.owner)
            except sqlite3.Error:
                reason, allowed = 'review_budget_unavailable', False
        if not allowed:
            self.reasons.update({r['id']: reason for r in sample})
            return False
        self.tried.add(key)
        self.used[root] += 1
        return True

    def summary(self):
        return dict(extra=sum(self.used.values()), warnings=self.warnings,
                    missing=[dict(id=i, reason=self.reasons[i]) for i in sorted(self.reasons.keys()-self.checked)])


def too_large(request):
    options = request['options']
    return options['num_predict'] + 64 >= options['num_ctx']


def _version(row, key):
    from translation_retry_evidence import identity
    basis = identity(dict(row, end=row.get('reading_time_source_end', row.get('end'))), key)
    return sha256(json.dumps([basis,row[key]], ensure_ascii=False).encode()).hexdigest()


def remember(job, before, rows, key, reviewed, reviews):
    from repair_comparison import edit_groups
    job.get('_export_baseline', {}).pop(key, None)
    if any(not r.get(key) for r in (*before,*rows)):
        return
    if [r['id'] for r in before] != [r['id'] for r in rows]:
        return
    changes = {}
    for component in edit_groups(before, rows, key):
        for i in component:
            old, row = before[i], rows[i]
            changes[row['id']] = (old[key], component[0],
                                  _version(dict(row, **{key:old[key]}), key) == _version(old,key))
    if changes:
        job.setdefault('_export_baseline', {})[key] = (
            job.get('_owner'), [_version(r, key) for r in rows], changes, sorted(reviewed),
            [flag for step in reviews for flag in step.get('flags',())])


def restore(job, rows, key, conflicts, check):
    from quality_notes import dialogue_only
    baseline = job.get('_export_baseline', {}).pop(key, None)
    if not baseline:
        return False
    owner, versions, changes, reviewed, flags = baseline
    if owner != job.get('_owner') or len(rows) != len(versions):
        return False
    if any(c['id'] not in changes for c in conflicts):
        return False
    groups = {changes[c['id']][1] for c in conflicts}
    revert = {i:text for i, (text,g,_) in changes.items() if g in groups}
    positions = [pos for pos,r in enumerate(rows) if r['id'] in revert]
    if len(positions) != len(revert) or any(not changes[i][2] for i in revert):
        return False
    drift = {p for p,r in enumerate(rows) if versions[p] != _version(r,key)}
    if any(p+d in drift for p in positions for d in (-1,0,1)):
        return False
    for row in rows:
        if row['id'] not in revert:
            continue
        text = revert[row['id']]
        if (not text or dialogue_only(text,row['source']) != text.strip() or
                check(row, text, key)['status'] == 'contradiction'):
            return False
        if any(c['id']==row['id'] for c in conflicts) and check(row,text,key)['status'] != 'consistent':
            return False
    for row in rows:
        if row['id'] in revert:
            row[key] = revert[row['id']]
    job.get('_reviewed_578', {}).pop(key, None)
    counts = job['review_counts'][key]
    counts['restored'] = len(revert)
    changed = (changes.keys()-revert.keys()) | {rows[p]['id'] for p in drift}
    from translation_qa import outstanding_findings, deterministic_flags
    from sentence_facts import finding
    by_id = {r['id']:r for r in rows}
    previous = [dict(r, **{key:changes[r['id']][0]}) if r['id'] in changes else r for r in rows]
    reopened = outstanding_findings([dict(flags=[f for f in flags if f['id'] in revert])],
                                    rows,key,deterministic_flags(rows,key),previous)
    remaining = job['review_findings'][key]
    for f in reopened:
        if f['id'] in revert and not any(all(old.get(k)==f.get(k) for k in ('id','category','reason')) for old in remaining):
            remaining.append(finding(f, by_id[f['id']],key))
    counts['remaining'] = len(remaining)
    stale = {r['id'] for i,r in enumerate(rows) if r['id'] in reviewed and r['id'] not in changed
             and any(rows[j]['id'] in changed for j in (i-1,i+1) if 0 <= j < len(rows))}
    counts.update(changed=len(changed.intersection(reviewed)), stale_context=len(stale),
                  current=len(set(reviewed)-changed-stale))
    job.setdefault('review_reverted', {})[key] = sorted(revert)
    return True
