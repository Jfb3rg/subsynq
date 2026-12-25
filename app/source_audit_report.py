import errno
import json
import os
import re
import secrets
import stat
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

SCHEMA = 1
KIND = 'subsynq-source-audit'
FOLDER = 'source-audits'
STATE = 'source_audit'
LIMIT = 256 * 1024                 # bytes per report file
MAX_ROWS = 120                     # per-row reread records kept in full
MAX_FINDINGS = 400
MAX_READERS = 4                    # per row: specialist witnesses (v2, Qwen, ...)
MAX_STAGES = 24
MAX_SEQUENCE = 999
MAX_ATTEMPT = 99
MAX_TEXT = 240                     # characters per stored reader/source text
KEEP_JOBS = 100
KEEP_RUNS = 8
STALE_TEMP_SECONDS = 3600
TERMINAL = frozenset(('completed', 'failed', 'quality_failed', 'cancelled', 'skipped', 'deleted'))
OUTCOMES = frozenset(('passed', 'quality_failed', 'failed', 'cancelled'))
READER_STATUSES = ('valid', 'valid_empty', 'unverified', 'invalid', 'error', 'paused', 'unsupported',
                   'unavailable', 'not_run')
CODE = re.compile(r'[a-z][a-z0-9_.-]{0,47}')
HEX64 = re.compile(r'[0-9a-f]{64}')
RUN = re.compile(r'[0-9a-f]{32}')
NAME = re.compile(r'job-([1-9][0-9]{0,17})-([1-9][0-9]?)-([0-9]{3})\.json')
TEMP = re.compile(r'\.job-[0-9]+-[0-9]+-[0-9]{3}\.json\.[0-9a-f]{16}\.tmp')
ISO = re.compile(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d{1,6})?Z')
VERSION = re.compile(r'[0-9A-Za-z][0-9A-Za-z._+-]{0,39}')

TOP = frozenset("""schema kind instance job_id attempt sequence run version device track source started_at
    updated_at stage stages complete outcome counts limit findings rows omitted""".split())
SOURCE = frozenset(('rows', 'sha256_start', 'sha256'))
COUNTS = frozenset("""source_rows findings_total finding_ids open_ids cache_hits flagged changed read_again
    reread_records confirmed_by_three_readers withdrawn late_flagged late_changed not_read_again
    by_kind by_status by_reason readers votes""".split())
LIMIT_FIELDS = frozenset(('decided', 'denominator', 'unresolved', 'refused', 'empty_source', 'review_paused'))
FINDING = frozenset(('id', 'kind', 'stage', 'status', 'reason', 'cache_hit', 'source_sha256'))
ROW = frozenset("""id pass start end speaker language reader family before after candidate specialist readers timing
    vote replaced unresolved open_kinds cache_hit""".split())
READER = frozenset(('role', 'model', 'family', 'status', 'language', 'text', 'clip_match', 'validation'))
VOTE = frozenset(('status', 'applied', 'confirmed', 'report_only', 'would_apply', 'conflicts', 'rejected'))
SPECIALIST = frozenset(('status', 'text'))
OMITTED = frozenset(('findings', 'rows', 'readers', 'texts', 'reasons', 'stages'))
CONFLICTS = ('words', 'negation', 'meaning', 'language', 'specialist')
COUNT_MAPS = ('by_kind', 'by_status', 'by_reason', 'readers', 'votes')

SUPPORT_REASONS = ('support_three', 'support_two_one', 'support_two_change', 'support_split', 'support_missing',
                   'support_paused', 'support_error')
EDGE_REASONS = ('edge_start_unsupported', 'edge_end_unsupported', 'edge_start_covered', 'edge_end_covered',
                'edge_start_disputed', 'edge_end_disputed')
MISSING_SUPPORT = frozenset(('support_two_one', 'support_two_change', 'support_split', 'support_missing', 'support_paused',
                             'support_error', 'edge_start_unsupported', 'edge_end_unsupported', 'edge_start_disputed',
                             'edge_end_disputed'))


class AuditError(ValueError):
    pass


def check(ok, why):
    if not ok:
        raise AuditError(why)


def enabled():
    return os.getenv('SUBSYNQ_SOURCE_AUDITS', '1') == '1'


# ---------------------------------------------------------------- sanitising

def _now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')


def _int(value, low=0, high=2**62):
    return value if type(value) is int and low <= value <= high else None


def _seconds(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return round(value, 3) if 0 <= value < 10**7 else None


def _code(value, fallback=None):
    if isinstance(value, str):
        value = value.strip().lower()
        if CODE.fullmatch(value):
            return value
    return fallback


def _ident(value):
    if type(value) is int and -2**62 <= value <= 2**62:
        return value
    if isinstance(value, str) and 0 < len(value) <= 64 and value.isprintable() and not set(value) & set('/\\'):
        return value
    return None


def _text(value, omitted):
    if not isinstance(value, str):
        return None
    clean = ''.join(c if c.isprintable() else ' ' for c in value).strip()
    if len(clean) > MAX_TEXT:
        omitted['texts'] += 1
        clean = clean[:MAX_TEXT - 1] + '…'
    return clean


def _bool(value):
    return value if isinstance(value, bool) else None


def _source_sha(rows):
    h = sha256()
    for row in rows or ():
        if isinstance(row, dict):
            h.update(json.dumps([row.get('id') if _ident(row.get('id')) is not None else None,
                                 row.get('source') if isinstance(row.get('source'), str) else None],
                                ensure_ascii=False).encode())
            h.update(b'\n')
    return h.hexdigest()


def _family(reader):
    try:
        from model_families import family
        return _code(family(reader))
    except Exception:
        return None


# ---------------------------------------------------------------- building

def _reader_status(reading):
    if not isinstance(reading, dict):
        return 'not_run'
    if reading.get('error'):
        return 'error'
    skipped = reading.get('skipped')
    if skipped:
        code = reading.get('skip_status')
        return code if code in ('paused', 'unsupported', 'unverified') else 'unavailable'
    validation = reading.get('validation') if isinstance(reading.get('validation'), dict) else {}
    state = validation.get('status')
    text = reading.get('text')
    if not isinstance(text, str):
        return 'invalid'
    if state == 'valid_empty' or (state == 'valid' and not text.strip()):
        return 'valid_empty'
    if state == 'valid':
        return 'valid'
    return 'invalid' if state else 'unverified'


def _reader(role, reading, omitted):
    reading = reading if isinstance(reading, dict) else {}
    validation = reading.get('validation') if isinstance(reading.get('validation'), dict) else {}
    model = _code(reading.get('name')) or _code(validation.get('model'))
    clip, receipt = reading.get('clip_sha256'), validation.get('audio_sha256')
    status = _reader_status(reading if reading else None)
    return dict(role=role, model=model, family=_family(model) if model else None, status=status,
                language=_code(reading.get('language')),
                text=_text(reading.get('text'), omitted) if status in ('valid', 'unverified', 'invalid') else None,
                clip_match=(clip == receipt) if isinstance(clip, str) and isinstance(receipt, str) else None,
                validation=_code(validation.get('status')))


def _specialist(record, omitted):
    if record.get('error'):
        return dict(status='error', text=None)
    readings = record.get('readings')
    if not isinstance(readings, list) or not readings or not isinstance(readings[0], dict):
        return dict(status='not_run', text=None)
    text = readings[0].get('text')
    if not isinstance(text, str):
        return dict(status='invalid', text=None)
    return dict(status='valid' if text.strip() else 'valid_empty', text=_text(text, omitted) or None)


def _vote(record):
    vote = record.get('vote')
    if not isinstance(vote, dict):
        return None
    support = vote.get('verified_support') if isinstance(vote.get('verified_support'), dict) else {}
    rejected = support.get('rejected') if isinstance(support.get('rejected'), dict) else {}
    conflicts = [name for name, key in (('words', 'conflict'), ('negation', 'negation_conflict'),
                                         ('meaning', 'meaning_conflict'), ('language', 'language_conflict'),
                                         ('specialist', 'specialist_failed')) if vote.get(key)]
    return dict(status=_code(vote.get('status'), 'unknown'), applied=vote.get('applied') is True,
                confirmed=vote.get('confirmed') is True, report_only=vote.get('report_only') is True,
                would_apply=_bool(support.get('would_apply')), conflicts=conflicts,
                rejected=sorted({c for c in (_code(k) for k in rejected) if c})[:12])


def _timing(record, vote):
    if vote and vote['status'] == 'invalid_timing':
        return 'invalid'
    if record.get('error'):
        return 'unknown'
    native = record.get('native_rows')
    return 'measured' if isinstance(native, list) and native else 'unknown'


def _records(job):
    out, seen = [], set()
    record = job.get('source_reread') if isinstance(job.get('source_reread'), dict) else {}
    for group in (record.get('readings'), job.get('reread_rows')):
        for item in group if isinstance(group, list) else ():
            if isinstance(item, dict) and id(item) not in seen:
                seen.add(id(item))
                out.append(item)
    return out


def _findings(job, omitted):
    items = job.get('source_audit_findings')
    result = []
    for item in items if isinstance(items, list) else ():
        if not isinstance(item, dict) or _ident(item.get('id')) is None:
            continue
        reason = item.get('reason')
        code = _code(reason)
        if reason not in (None, '') and code is None:
            omitted['reasons'] += 1          # free text (for example a model's wording) is never stored
            code = 'free_text'
        sha = item.get('source_hash') or item.get('source_sha256')
        result.append(dict(id=item['id'], kind=_code(item.get('kind'), 'unknown'),
                           stage=_code(item.get('stage'), 'unknown'), status=_code(item.get('status'), 'unknown'),
                           reason=code, cache_hit=item.get('cache_hit') is True,
                           source_sha256=sha if isinstance(sha, str) and HEX64.fullmatch(sha) else None))
    return result


def _ids(value):
    return [v for v in (value if isinstance(value, (list, tuple, set, frozenset)) else ()) if _ident(v) is not None]


def _tally(values):
    out = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return dict(sorted(out.items()))


def build(job, rows, state, stage, outcome=None):
    check(isinstance(state, dict) and RUN.fullmatch(str(state.get('run'))), 'state')
    known = rows is not None              # begin() has no rows yet: unknown, not an empty source
    rows = [row for row in rows if isinstance(row, dict)] if isinstance(rows, (list, tuple)) else []
    omitted = dict.fromkeys(OMITTED, 0)
    record = job.get('source_reread') if isinstance(job.get('source_reread'), dict) else {}
    current = {row.get('id'): row for row in rows if _ident(row.get('id')) is not None}
    findings = _findings(job, omitted)
    still = record.get('still_unclear') if isinstance(record.get('still_unclear'), list) else None
    unresolved = set(_ids(still)) if still is not None else None
    open_ids = {f['id'] for f in findings if f['status'] in ('open', 'unresolved')}
    open_kinds = {}
    for f in findings:
        if f['status'] in ('open', 'unresolved'):
            open_kinds.setdefault(f['id'], set()).add(f['kind'])
    cache = {f['id'] for f in findings if f['cache_hit']}

    built, passes, reader_states, votes = [], {}, [], []
    for item in _records(job):
        key = _ident(item.get('id'))
        if key is None:
            continue
        passes[key] = passes.get(key, 0) + 1
        vote = _vote(item)
        readers = [_reader(role, item.get(name), omitted)
                   for role, name in (('second', 'second_reader'), ('qwen', 'qwen_reader')) if name in item or 'execution_device' in item]
        extra = item.get('witnesses')
        for reading in extra if isinstance(extra, list) else ():
            readers.append(_reader('other', reading, omitted))
        if len(readers) > MAX_READERS:
            omitted['readers'] += len(readers) - MAX_READERS
            readers = readers[:MAX_READERS]
        reader_states += [r['status'] for r in readers]
        if vote:
            votes.append(vote['status'])
        row = current.get(key, {})
        before = item.get('current')
        after = row.get('source') if isinstance(row.get('source'), str) else None
        candidate = vote and (item['vote'].get('proposal') or item['vote'].get('candidate'))
        reader = _code(item.get('reader')) or _code(row.get('source_reader'))
        built.append(dict(
            id=key, **{'pass': passes[key]}, start=_seconds(item.get('start')), end=_seconds(item.get('end')),
            speaker=_int(item.get('speaker'), 0, 10**6), language=_code(row.get('source_language')),
            reader=reader, family=_family(reader) if reader else None,
            before=_text(before, omitted), after=_text(after, omitted) if after != before else None,
            candidate=_text(candidate, omitted) if isinstance(candidate, str) else None,
            specialist=_specialist(item, omitted), readers=readers, timing=_timing(item, vote), vote=vote,
            replaced=item.get('source_replaced') is True or bool(vote and vote['applied']),
            unresolved=None if unresolved is None else key in unresolved,
            open_kinds=sorted(open_kinds.get(key, ())), cache_hit=key in cache))

    total = len(current) if current else len(rows)
    paused = job.get('source_review_paused') is True
    if (unresolved is None and _code(stage) == 'final' and outcome == 'passed' and not paused
            and not record and not open_ids):
        unresolved = set()          # passed without any flag: the source_reread record is never built
    decided = unresolved is not None
    limit = dict(decided=decided, denominator=total, unresolved=len(unresolved) if decided else None,
                 refused=(3 * len(unresolved) > total) if decided and total else False,
                 empty_source=known and total == 0, review_paused=paused)
    read = {r['id'] for r in built}
    counts = dict(
        source_rows=total, findings_total=len(findings), finding_ids=len({f['id'] for f in findings}),
        open_ids=len(open_ids), cache_hits=sum(f['cache_hit'] for f in findings),
        flagged=len(_ids(record.get('flagged'))), changed=len(_ids(record.get('changed'))), read_again=len(read),
        reread_records=len(built), confirmed_by_three_readers=len(_ids(record.get('confirmed_by_three_readers'))),
        withdrawn=len(_ids(record.get('withdrawn_text_findings'))), late_flagged=len(_ids(record.get('late_flagged'))),
        late_changed=len(_ids(record.get('late_changed'))), not_read_again=len(_ids(record.get('not_read_again'))),
        by_kind=_tally(f['kind'] for f in findings), by_status=_tally(f['status'] for f in findings),
        by_reason=_tally(f['reason'] for f in findings if f['reason']), readers=_tally(reader_states),
        votes=_tally(votes))

    # Decisive material first: open findings and unresolved rows survive truncation.
    findings.sort(key=lambda f: f['status'] not in ('open', 'unresolved'))
    built.sort(key=lambda r: (not r['unresolved'], not r['open_kinds']))
    if len(findings) > MAX_FINDINGS:
        omitted['findings'] += len(findings) - MAX_FINDINGS
        findings = findings[:MAX_FINDINGS]
    if len(built) > MAX_ROWS:
        omitted['rows'] += len(built) - MAX_ROWS
        built = built[:MAX_ROWS]

    stages = list(state.get('stages') or [])
    now = _now()
    stages.append(dict(stage=_code(stage, 'unknown'), at=now))
    if len(stages) > MAX_STAGES:
        omitted['stages'] += len(stages) - MAX_STAGES
        stages = stages[:1] + stages[-(MAX_STAGES - 1):]
    final = _code(stage) == 'final'
    report = dict(
        schema=SCHEMA, kind=KIND, instance=state['instance'], job_id=state['job_id'], attempt=state['attempt'],
        sequence=state['sequence'], run=state['run'], version=state['version'], device=state['device'],
        track=state.get('track'), source=dict(rows=total, sha256_start=state.get('source_sha256') or _source_sha(rows),
                                              sha256=_source_sha(rows)),
        started_at=state['started_at'], updated_at=now, stage=_code(stage, 'unknown'), stages=stages,
        complete=final, outcome=(outcome if outcome in OUTCOMES else 'failed') if final else None,
        counts=counts, limit=limit, findings=findings, rows=built, omitted=omitted)
    return _fit(report)


def _encode(report):
    return json.dumps(report, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _fit(report):
    raw = _encode(report)
    while len(raw) > LIMIT:
        if report['rows']:
            cut = max(1, len(report['rows']) // 4)
            report['rows'] = report['rows'][:-cut]
            report['omitted']['rows'] += cut
        elif len(report['findings']) > 1:
            cut = max(1, len(report['findings']) // 4)
            report['findings'] = report['findings'][:-cut]
            report['omitted']['findings'] += cut
        else:
            raise AuditError('too large')
        raw = _encode(report)
    return report


# ---------------------------------------------------------------- validation

def _valid_text(value, size):
    return value is None or (isinstance(value, str) and len(value) <= size and value.isprintable())


def _valid_counts(value):
    return isinstance(value, dict) and len(value) <= 64 and all(
        isinstance(k, str) and CODE.fullmatch(k) and _int(n) is not None for k, n in value.items())


def validate(r):
    check(isinstance(r, dict) and set(r) == TOP and r['schema'] == SCHEMA and type(r['schema']) is int
          and r['kind'] == KIND, 'schema')
    check(isinstance(r['instance'], str) and 0 < len(r['instance']) <= 64 and r['instance'].isprintable()
          and not set(r['instance']) & set('/\\'), 'instance')
    check(_int(r['job_id'], 1) is not None and _int(r['attempt'], 1, MAX_ATTEMPT) is not None
          and _int(r['sequence'], 1, MAX_SEQUENCE) is not None and isinstance(r['run'], str)
          and RUN.fullmatch(r['run']), 'identity')
    check(isinstance(r['version'], str) and VERSION.fullmatch(r['version']) and isinstance(r['device'], str)
          and CODE.fullmatch(r['device']) and (r['track'] is None or _int(r['track'], 0, 10**6) is not None), 'run')
    source = r['source']
    check(isinstance(source, dict) and set(source) == SOURCE and _int(source['rows']) is not None
          and all(isinstance(source[k], str) and HEX64.fullmatch(source[k]) for k in ('sha256_start', 'sha256')),
          'source')
    check(all(isinstance(r[k], str) and ISO.fullmatch(r[k]) for k in ('started_at', 'updated_at'))
          and isinstance(r['stage'], str) and CODE.fullmatch(r['stage']), 'time')
    check(isinstance(r['stages'], list) and 1 <= len(r['stages']) <= MAX_STAGES and all(
        isinstance(s, dict) and set(s) == {'stage', 'at'} and isinstance(s['stage'], str) and CODE.fullmatch(s['stage'])
        and isinstance(s['at'], str) and ISO.fullmatch(s['at']) for s in r['stages']), 'stages')
    check(type(r['complete']) is bool and (r['outcome'] in OUTCOMES if r['complete'] else r['outcome'] is None),
          'outcome')
    counts = r['counts']
    check(isinstance(counts, dict) and set(counts) == COUNTS and all(
        _valid_counts(counts[k]) if k in COUNT_MAPS else _int(counts[k]) is not None for k in COUNTS), 'counts')
    limit = r['limit']
    check(isinstance(limit, dict) and set(limit) == LIMIT_FIELDS and type(limit['decided']) is bool
          and _int(limit['denominator']) is not None and type(limit['refused']) is bool
          and type(limit['empty_source']) is bool and type(limit['review_paused']) is bool
          and (_int(limit['unresolved']) is not None if limit['decided'] else limit['unresolved'] is None), 'limit')
    check(isinstance(r['omitted'], dict) and set(r['omitted']) == OMITTED
          and all(_int(v) is not None for v in r['omitted'].values()), 'omitted')
    check(isinstance(r['findings'], list) and len(r['findings']) <= MAX_FINDINGS, 'findings')
    for f in r['findings']:
        check(isinstance(f, dict) and set(f) == FINDING and _ident(f['id']) is not None
              and all(isinstance(f[k], str) and CODE.fullmatch(f[k]) for k in ('kind', 'stage', 'status'))
              and (f['reason'] is None or (isinstance(f['reason'], str) and CODE.fullmatch(f['reason'])))
              and type(f['cache_hit']) is bool
              and (f['source_sha256'] is None or (isinstance(f['source_sha256'], str)
                                                   and HEX64.fullmatch(f['source_sha256']))), 'finding')
    check(isinstance(r['rows'], list) and len(r['rows']) <= MAX_ROWS, 'rows')
    for row in r['rows']:
        check(isinstance(row, dict) and set(row) == ROW and _ident(row['id']) is not None
              and _int(row['pass'], 1) is not None
              and all(row[k] is None or (type(row[k]) in (int, float) and 0 <= row[k] < 10**7) for k in ('start', 'end'))
              and (row['speaker'] is None or _int(row['speaker']) is not None)
              and all(row[k] is None or (isinstance(row[k], str) and CODE.fullmatch(row[k]))
                      for k in ('language', 'reader', 'family'))
              and all(_valid_text(row[k], MAX_TEXT) for k in ('before', 'after', 'candidate'))
              and row['timing'] in ('measured', 'invalid', 'unknown')
              and type(row['replaced']) is bool and row['unresolved'] in (None, True, False)
              and type(row['cache_hit']) is bool and isinstance(row['open_kinds'], list) and len(row['open_kinds']) <= 16
              and all(isinstance(k, str) and CODE.fullmatch(k) for k in row['open_kinds']), 'row')
        spec = row['specialist']
        check(isinstance(spec, dict) and set(spec) == SPECIALIST and spec['status'] in READER_STATUSES
              and _valid_text(spec['text'], MAX_TEXT), 'specialist')
        check(isinstance(row['readers'], list) and len(row['readers']) <= MAX_READERS, 'readers')
        for reader in row['readers']:
            check(isinstance(reader, dict) and set(reader) == READER and reader['role'] in ('second', 'qwen', 'other')
                  and reader['status'] in READER_STATUSES and _valid_text(reader['text'], MAX_TEXT)
                  and reader['clip_match'] in (None, True, False)
                  and all(reader[k] is None or (isinstance(reader[k], str) and CODE.fullmatch(reader[k]))
                          for k in ('model', 'family', 'language', 'validation')), 'reader')
        vote = row['vote']
        check(vote is None or (isinstance(vote, dict) and set(vote) == VOTE and isinstance(vote['status'], str)
              and CODE.fullmatch(vote['status'])
              and all(type(vote[k]) is bool for k in ('applied', 'confirmed', 'report_only'))
              and vote['would_apply'] in (None, True, False)
              and isinstance(vote['conflicts'], list) and set(vote['conflicts']) <= set(CONFLICTS)
              and isinstance(vote['rejected'], list) and len(vote['rejected']) <= 12
              and all(isinstance(k, str) and CODE.fullmatch(k) for k in vote['rejected'])), 'vote')
    return r


# ---------------------------------------------------------------- files

def _directory(config, create):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, 'O_CLOEXEC', 0)
    base = os.open(Path(config), flags)
    try:
        if create:
            try:
                os.mkdir(FOLDER, 0o700, dir_fd=base)
            except FileExistsError:
                pass
        fd = os.open(FOLDER, flags, dir_fd=base)
    finally:
        os.close(base)
    try:
        info = os.fstat(fd)
        check(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid(), 'directory owner')
        if create and info.st_mode & 0o077:
            os.fchmod(fd, 0o700)
            info = os.fstat(fd)
        check(not info.st_mode & 0o022, 'directory permissions')
        return fd
    except BaseException:
        os.close(fd)
        raise


def _read(dfd, name):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, 'O_CLOEXEC', 0), dir_fd=dfd)
    with os.fdopen(fd, 'rb') as f:
        info = os.fstat(fd)
        check(stat.S_ISREG(info.st_mode) and info.st_size <= LIMIT, 'file')
        raw = f.read(LIMIT + 1)
    check(len(raw) <= LIMIT, 'too large')
    return raw


def _parse(raw, name):
    match = NAME.fullmatch(name)
    check(match is not None, 'name')
    report = validate(json.loads(raw.decode('utf-8')))
    check((report['job_id'], report['attempt'], report['sequence'])
          == (int(match[1]), int(match[2]), int(match[3])), 'name mismatch')
    return report


def _publish(dfd, name, raw, *, run=None):
    check(len(raw) <= LIMIT, 'too large')
    temp = f'.{name}.{secrets.token_hex(8)}.tmp'
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, 'O_CLOEXEC', 0), 0o600,
                 dir_fd=dfd)
    try:
        try:
            os.fchmod(fd, 0o600)
            view = memoryview(raw)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
        if run is None:
            try:
                os.link(temp, name, src_dir_fd=dfd, dst_dir_fd=dfd, follow_symlinks=False)
            except FileExistsError:
                raise
            except OSError as error:
                if error.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV, errno.EMLINK):
                    raise
                # Filesystems without hard links: reserve the name exclusively, then rename over it.
                os.close(os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dfd))
                os.replace(temp, name, src_dir_fd=dfd, dst_dir_fd=dfd)
        else:
            try:
                existing = _parse(_read(dfd, name), name)
            except FileNotFoundError:
                existing = None          # removed by delete/prune while running: recreate it
            check(existing is None or existing['run'] == run, 'foreign writer')
            if existing is None:
                return _publish(dfd, name, raw)
            os.replace(temp, name, src_dir_fd=dfd, dst_dir_fd=dfd)
        try:
            os.fsync(dfd)
        except OSError:
            pass
    finally:
        try:
            os.unlink(temp, dir_fd=dfd)
        except FileNotFoundError:
            pass


def file_name(job_id, attempt, sequence):
    return f'job-{job_id}-{attempt}-{sequence:03d}.json'


def begin(config, instance, job, attempt=1, version='', device='cpu'):
    job.pop(STATE, None)
    if not enabled():
        return None
    check(isinstance(instance, str) and 0 < len(instance) <= 64 and instance.isprintable()
          and not set(instance) & set('/\\'), 'instance')
    job_id = _int(job.get('id'), 1)
    check(job_id is not None, 'job')
    attempt = attempt if _int(attempt, 1, MAX_ATTEMPT) is not None else 1
    version = version if isinstance(version, str) and VERSION.fullmatch(version) else 'unknown'
    track = job.get('audio_stream', job.get('audio_track'))
    state = dict(schema=SCHEMA, run=secrets.token_hex(16), job_id=job_id, attempt=attempt, sequence=0,
                 instance=instance, version=version, device=_code(device, 'unknown'),
                 track=_int(track, 0, 10**6), config=str(config), started_at=_now(), stages=[],
                 source_sha256=None, writes=0, failed_writes=0)
    dfd = _directory(config, True)
    try:


        previous = max((x[2] for x in _names(dfd, job_id)), default=0)
        for sequence in range(previous + 1, MAX_SEQUENCE + 1):
            state['sequence'] = sequence
            report = build(job, None, state, 'begin')
            try:
                _publish(dfd, file_name(job_id, attempt, sequence), _encode(report))
            except FileExistsError:
                continue
            state['stages'] = report['stages']
            state['writes'] = 1
            job[STATE] = state
            return state
        raise AuditError('no free sequence')
    finally:
        os.close(dfd)


def checkpoint(job, rows, stage, outcome=None):
    state = job.get(STATE)
    if not isinstance(state, dict) or not RUN.fullmatch(str(state.get('run'))):
        return None
    if state.get('source_sha256') is None and rows:
        state['source_sha256'] = _source_sha(rows)
    try:
        report = build(job, rows, state, stage, outcome)
        raw = _encode(report)
        dfd = _directory(state['config'], True)
        try:
            _publish(dfd, file_name(state['job_id'], state['attempt'], state['sequence']), raw, run=state['run'])
        finally:
            os.close(dfd)
    except BaseException:
        state['failed_writes'] = int(state.get('failed_writes') or 0) + 1
        raise
    state['stages'] = report['stages']
    state['writes'] = int(state.get('writes') or 0) + 1
    return report


# ---------------------------------------------------------------- reading, deletion, retention

def _names(dfd, job_id=None):
    found = []
    for name in os.listdir(dfd):
        match = NAME.fullmatch(name)
        if match and (job_id is None or int(match[1]) == job_id):
            found.append((int(match[1]), int(match[2]), int(match[3]), name))
    return sorted(found, key=lambda x: (x[0], x[2], x[1]))


def load(config, job, instance, *, attempt=None, run=None):
    job_id = _int(job.get('id') if isinstance(job, dict) else None, 1)
    check(job_id is not None, 'job')
    try:
        dfd = _directory(config, False)
    except FileNotFoundError:
        return None
    try:
        names = [n for n in _names(dfd, job_id) if attempt is None or n[1] == attempt]
        if not names:
            return None
        report = _parse(_read(dfd, names[-1][3]), names[-1][3])
    finally:
        os.close(dfd)
    check(report['instance'] == instance and report['job_id'] == job_id, 'wrong job')
    check(run is None or report['run'] == run, 'other run')
    return report


def current(job, report):
    status = job.get('status') if isinstance(job, dict) else None
    if report['stage'] == 'claimed':
        return 'incomplete'
    if not report['complete']:
        return 'incomplete' if status in TERMINAL or status is None else 'current'

    return 'current' if status in TERMINAL or status is None else 'previous'


def delete(config, job_id):
    check(_int(job_id, 1) is not None, 'job')
    try:
        dfd = _directory(config, False)
    except FileNotFoundError:
        return 0
    removed = 0
    try:
        for name in os.listdir(dfd):
            match = NAME.fullmatch(name)
            temp = TEMP.fullmatch(name) and name.startswith(f'.job-{job_id}-')
            if (match and int(match[1]) == job_id) or temp:
                try:
                    os.unlink(name, dir_fd=dfd)
                    removed += 1
                except FileNotFoundError:
                    pass
    finally:
        os.close(dfd)
    return removed


def prune(config, statuses, *, keep_jobs=KEEP_JOBS, keep_runs=KEEP_RUNS, now=None):
    try:
        dfd = _directory(config, False)
    except FileNotFoundError:
        return 0
    removed = 0
    try:
        names = _names(dfd)
        jobs = sorted({n[0] for n in names})
        terminal = sorted((str(statuses[j][1] or ''), j) for j in jobs
                          if j in statuses and statuses[j][0] in TERMINAL)
        drop = {j for j in jobs if j not in statuses}
        drop |= {j for _, j in terminal[:max(0, len(terminal) - keep_jobs)]}
        doomed = [n for n in names if n[0] in drop]
        for job_id in jobs:
            runs = [n for n in names if n[0] == job_id and n[0] not in drop]
            if job_id in statuses and statuses[job_id][0] in TERMINAL and len(runs) > keep_runs:
                doomed += runs[:len(runs) - keep_runs]
        for *_, name in doomed:
            try:
                os.unlink(name, dir_fd=dfd)
                removed += 1
            except FileNotFoundError:
                pass
        limit = (now if now is not None else time.time()) - STALE_TEMP_SECONDS
        for name in os.listdir(dfd):
            if TEMP.fullmatch(name):
                try:
                    if os.stat(name, dir_fd=dfd, follow_symlinks=False).st_mtime < limit:
                        os.unlink(name, dir_fd=dfd)
                        removed += 1
                except FileNotFoundError:
                    pass
    finally:
        os.close(dfd)
    return removed


def database_statuses(database):
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(f'file:{database}?mode=ro', uri=True, timeout=1)) as db:
        return {row[0]: (row[1], row[2]) for row in db.execute('SELECT id,status,updated_at FROM subtitle_jobs')}
