import contextlib
import ctypes
import errno
import fcntl
import hashlib
import json
import os
import secrets
import sqlite3
import stat
import time
from pathlib import Path

import subtitle_paths
from file_generation import content_proof, remounted, same_generation
from subtitle_layout import parse_srt, validate_cues
from subtitle_paths import NameIndex, existing_targets, is_target, subtitle_candidates


class VideoChanged(ValueError):
    pass


class VideoGone(VideoChanged):

    def __init__(self, message='Videon eller dess mapp har flyttats eller tagits bort. Bevarade filer rörs inte.'):
        super().__init__(message)


class StorageWait(OSError):
    """The published file cannot be inspected right now. No outcome may be stored before it can."""


class AlreadyGone(ValueError):
    pass


class LanguageKept(FileExistsError):
    pass


class ViewChanged(ValueError):
    pass


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS subtitle_intents (
        job_id INTEGER PRIMARY KEY, origin TEXT NOT NULL, video TEXT,
        approved_path TEXT, approved_sha TEXT)""")
    if not any(row[1] == 'english_planned' for row in db.execute('PRAGMA table_info(subtitle_intents)')):
        db.execute('ALTER TABLE subtitle_intents ADD COLUMN english_planned INTEGER')
    if not any(row[1] == 'auto_tracks' for row in db.execute('PRAGMA table_info(subtitle_intents)')):
        db.execute('ALTER TABLE subtitle_intents ADD COLUMN auto_tracks TEXT')
    if not any(row[1] == 'delete_version' for row in db.execute('PRAGMA table_info(subtitle_intents)')):
        db.execute('ALTER TABLE subtitle_intents ADD COLUMN delete_version TEXT')
    db.execute("""CREATE TABLE IF NOT EXISTS subtitle_outputs (
        job_id INTEGER NOT NULL, language TEXT NOT NULL, attempt INTEGER NOT NULL,
        media TEXT NOT NULL, video TEXT, track INTEGER, target TEXT NOT NULL,
        old_sha TEXT, new_sha TEXT NOT NULL, temporary TEXT, state TEXT NOT NULL,
        review_mode TEXT, reviewed INTEGER, planned INTEGER,
        PRIMARY KEY(job_id, language, attempt))""")
    db.execute("CREATE INDEX IF NOT EXISTS outputs_by_media ON subtitle_outputs(media,language,job_id)")

    db.execute("CREATE TABLE IF NOT EXISTS subtitle_proofs (job_id INTEGER PRIMARY KEY, proof TEXT)")
    db.execute("""CREATE TABLE IF NOT EXISTS subtitle_results (
        job_id INTEGER NOT NULL, language TEXT NOT NULL, attempt INTEGER NOT NULL,
        sha TEXT NOT NULL, quality TEXT, report TEXT NOT NULL DEFAULT 'pending', cleanup TEXT,
        PRIMARY KEY(job_id, language, attempt))""")
    db.execute("""CREATE TABLE IF NOT EXISTS subtitle_conflicts (
        job_id INTEGER NOT NULL, language TEXT NOT NULL, attempt INTEGER NOT NULL,
        scope TEXT NOT NULL, state TEXT NOT NULL, evidence TEXT, reason TEXT NOT NULL,
        PRIMARY KEY(job_id, language, attempt))""")
    db.execute("""CREATE TABLE IF NOT EXISTS subtitle_removals (
        id INTEGER PRIMARY KEY AUTOINCREMENT, job_id INTEGER, media TEXT NOT NULL, name TEXT NOT NULL,
        target TEXT NOT NULL, held TEXT NOT NULL, video TEXT, sha TEXT NOT NULL, state TEXT NOT NULL)""")
    known = {row[1] for row in db.execute('PRAGMA table_info(subtitle_removals)')}
    for column in ('proof', 'scope', 'reason', 'moved', 'place'):
        if column not in known:
            db.execute(f'ALTER TABLE subtitle_removals ADD COLUMN {column} TEXT')
    # The inode of the working file this process created. Without it an unfinished file under that name is not ours.
    db.execute("""CREATE TABLE IF NOT EXISTS subtitle_staging (
        job_id INTEGER NOT NULL, language TEXT NOT NULL, attempt INTEGER NOT NULL, inode INTEGER NOT NULL,
        PRIMARY KEY(job_id, language, attempt))""")

    db.execute("""CREATE TABLE IF NOT EXISTS subtitle_places (
        job_id INTEGER NOT NULL, language TEXT NOT NULL, attempt INTEGER NOT NULL, place TEXT, gone INTEGER,
        PRIMARY KEY(job_id, language, attempt))""")
    db.execute("""CREATE TABLE IF NOT EXISTS subtitle_approvals (
        job_id INTEGER NOT NULL, language TEXT NOT NULL, video TEXT, path TEXT, sha TEXT, made_by INTEGER, reason TEXT,
        PRIMARY KEY(job_id, language))""")


@contextlib.contextmanager
def connection(database):
    with contextlib.closing(sqlite3.connect(database, timeout=10)) as db, db:
        db.row_factory = sqlite3.Row
        yield db


@contextlib.contextmanager
def locked(directory):
    fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield fd
    finally:
        os.close(fd)


def video_id(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError('Ogiltig videofil.')
    return json.dumps([info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns])


def same_metadata(left, right):
    try:
        a, b = json.loads(left), json.loads(right)
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) == 4 and a[2:] == b[2:]
    except (TypeError, ValueError):
        return False


def read_file(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError('Undertexten är ingen vanlig fil.')
        return stream.read()


def digest(path):
    try:
        return hashlib.sha256(read_file(path)).hexdigest()
    except FileNotFoundError:
        return None


def _spot(path):
    info = os.stat(path)
    if not stat.S_ISDIR(info.st_mode):
        raise NotADirectoryError(errno.ENOTDIR, 'Ingen mapp', str(path))


    return [info.st_dev, info.st_ino, os.statvfs(path).f_fsid]


def _filled(path):
    with os.scandir(path) as entries:
        return any(entries)


def place_of(media):
    folder = Path(media).parent
    root = next((Path(root) for root in subtitle_paths.MEDIA_ROOTS if folder.is_relative_to(root)), None)
    if root is None or '..' in folder.parts:
        return None
    try:
        chain, path = [_spot(root)], root
        for part in folder.relative_to(root).parts:
            path = path / part
            chain.append(_spot(path))
    except OSError:
        return None
    return json.dumps([str(root), chain])


def _witness(db, path, device):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='metadata'").fetchone():
        return False
    saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
    prefix, looked = str(path).rstrip('/') + '/', 0
    for item in json.loads(saved[0]).get('items', []) if saved else ():
        known = str(item.get('path', ''))
        if not known.startswith(prefix) or not item.get('video_id') or not item.get('content_proof'):
            continue
        looked += 1
        if looked > 50:
            break
        try:
            current = video_id(Path(known))
        except (OSError, ValueError):
            continue
        if (json.loads(current)[0] == device and content_proof(known) == item['content_proof']):
            return True
    return False


def proven_gone(db, media, place):
    try:
        root, chain = json.loads(place)
        root, media = Path(root), Path(media)
        parts = media.parent.relative_to(root).parts
        if len(chain) != len(parts) + 1:
            return False
    except (TypeError, ValueError):
        return False

    def look():
        path, above = root, None
        for index, (device, inode, system) in enumerate(chain):
            path = path / parts[index - 1] if index else path
            mounted = not index or device != chain[index - 1][0]
            try:
                found = _spot(path)
            except (FileNotFoundError, NotADirectoryError):
                return not mounted
            if mounted:
                same = found == [device, inode, system] and _filled(path)
                if not same and not _witness(db, path, found[0]):
                    return False
            elif found[0] != above:
                return False
            elif found[1] != inode:
                return True
            above = found[0]
        return True
    try:

        return not _present(media) and look() and not _present(media) and look()
    except OSError:
        return False


def _place(db, row):
    saved = db.execute('SELECT place FROM subtitle_places WHERE job_id=? AND language=? AND attempt=?',
                       (row['job_id'], row['language'], row['attempt'])).fetchone()
    return saved[0] if saved else None


def _token(media, video, video_ctime, proof, targets):
    return hashlib.sha256(json.dumps(['view.v2', str(media), video, video_ctime, proof, targets]).encode()).hexdigest()


def item_view(item):
    if (not item.get('video_id') or item.get('video_ctime_ns') is None or not item.get('content_proof')
            or item.get('unavailable')):
        return ''
    targets = {'sv': [], 'en': []}
    for name, entry in item.get('sidecar_versions', {}).items():
        if entry.get('ai'):
            if not entry.get('sha256') or entry.get('lang') not in targets:
                return ''
            targets[entry['lang']].append([name, entry['file'], entry.get('ctime_ns'), entry['sha256']])
    if any(bool(item.get(f'ai_{lang}_exists')) != bool(found) for lang, found in targets.items()):
        return ''
    return _token(item['path'], item['video_id'], item['video_ctime_ns'], item['content_proof'],
                  {k: sorted(v) for k, v in targets.items()})


def disk_view(media):
    media = Path(media)
    targets = {lang: [[path.name, video_id(path), path.lstat().st_ctime_ns, digest(path)]
                      for path in sorted(existing_targets(media, lang))] for lang in ('sv', 'en')}
    version, changed, proof = video_id(media), media.lstat().st_ctime_ns, content_proof(media)
    if not proof or (video_id(media), media.lstat().st_ctime_ns) != (version, changed):
        raise ValueError('Videon kunde inte bekräftas.')
    return _token(media, version, changed, proof, targets)


def confirm_view(media, shown):
    if shown is None:
        return
    try:
        current = disk_view(media)
    except (OSError, ValueError) as error:
        raise ViewChanged('Videon eller undertexten kunde inte bekräftas. Läs in biblioteket igen.') from error
    if current not in shown:
        raise ViewChanged('Videon eller undertexten har ändrats sedan sidan visades. Kontrollera den uppdaterade raden.')


def proof_of(db, job_id):
    row = db.execute('SELECT proof FROM subtitle_proofs WHERE job_id=?', (job_id,)).fetchone()
    return row[0] if row else None


def remember(db, job_id, media, origin, approved=None):
    media = Path(media)
    version = video_id(media) if media.exists() else None
    old_sha = None
    if approved and version and os.path.lexists(approved):
        path = Path(approved)
        if not version or not is_target(path, media) or path.is_symlink():
            raise ValueError('Ogiltig undertext för omkörning.')
        content = read_file(path)
        if not parse_srt(content.decode('utf-8-sig')):
            raise ValueError('Befintlig undertext är ofullständig och skyddas mot ersättning.')
        old_sha = hashlib.sha256(content).hexdigest()
    db.execute('INSERT INTO subtitle_intents(job_id,origin,video,approved_path,approved_sha) VALUES (?,?,?,?,?)',
               (job_id, origin, version, str(approved) if approved else None, old_sha))
    if version:
        db.execute('INSERT OR REPLACE INTO subtitle_proofs VALUES (?,?)', (job_id, content_proof(media)))
        if origin == 'restart':
            _approve_own(db, job_id, media, 'en', version)


def _approve_own(db, job_id, media, language, version):
    present = existing_targets(media, language)
    if not present:
        return
    path, sha, made_by, reason = present[0], None, None, None
    row = db.execute("""SELECT job_id,video,new_sha,state FROM subtitle_outputs WHERE media=? AND language=?
                        AND state IN ('published','staging','prepared','conflict')
                        ORDER BY job_id DESC,attempt DESC LIMIT 1""", (str(media), language)).fetchone()
    try:
        current = digest(path)
    except (OSError, ValueError):
        current = None
    if len(present) > 1:
        reason = 'flera AI-filer finns för språket'
    elif current is None:
        reason = 'filen kunde inte läsas'
    elif not row or not row[1]:
        reason = 'filen saknar publiceringsbevis från SubSynq'
    elif row[3] != 'published':
        reason = 'ett tidigare filbyte är inte avstämt'
    elif row[2] != current:
        reason = 'filen har ändrats sedan SubSynq skrev den'
    else:
        sha, made_by = current, row[0]
    db.execute('INSERT OR REPLACE INTO subtitle_approvals VALUES (?,?,?,?,?,?,?)',
               (job_id, language, version, str(path), sha, made_by, reason))


def _approval(db, job_id, language):
    cursor = db.cursor()
    cursor.row_factory = sqlite3.Row
    return cursor.execute('SELECT * FROM subtitle_approvals WHERE job_id=? AND language=?', (job_id, language)).fetchone()


def _kept(approval):
    reason = approval['reason'] if approval and approval['reason'] else 'filen ändrades under jobbet'
    return LanguageKept(f'engelsk undertext behölls: {reason}')


def language_ready(database, job, media, language):
    with connection(database) as db:
        initialize(db)
        ensure_settled(db, media, language)
        intent, approval = _intent(db, job['id']), _approval(db, job['id'], language)
        if not approval:
            if existing_targets(media, language):
                raise FileExistsError('Befintlig undertext skyddades.')
            return
        try:
            _verify(media, language, intent, intent and intent['video'], approval)
        except FileExistsError:
            if not approval['reason']:
                db.execute('UPDATE subtitle_approvals SET reason=? WHERE job_id=? AND language=?',
                           ('filen ändrades under jobbet', job['id'], language))
                db.commit()
            raise


def _intent(db, job_id):
    return db.execute('SELECT * FROM subtitle_intents WHERE job_id=?', (job_id,)).fetchone()


def _verify(media, language, intent, version, approval=None):
    from subtitle_paths import ambiguous_target
    if ambiguous_target(media):
        raise ValueError('Flera videor delar undertextens filnamn.')
    paths = subtitle_candidates(media, language)
    present = existing_targets(media, language)
    approved = intent and intent['origin'] == 'restart' and language == 'sv'
    target = Path(intent['approved_path']) if approved else paths[0]
    old = intent['approved_sha'] if approved else None
    if language != 'sv' and approval and approval['sha'] and intent and intent['origin'] == 'restart':

        if approval['video'] != intent['video']:
            raise ValueError('Bekräftelsen gäller en annan videoversion.')
        approved, target, old = True, Path(approval['path']), approval['sha']
    if approved and (not old or not is_target(target, media, language) or not version):
        raise ValueError('Ingen bekräftad fil att ersätta.')
    if any(p != target for p in present) or digest(target) != old:
        if language != 'sv' and approval:
            raise _kept(approval)
        raise FileExistsError('Befintlig eller ändrad undertext skyddades mot överskrivning.')
    if version and video_id(media) != version:
        raise ValueError('Videon har ändrats under jobbet.')
    return target, old


def _conflict(db, row):
    return db.execute('SELECT * FROM subtitle_conflicts WHERE job_id=? AND language=? AND attempt=?',
                      (row['job_id'], row['language'], row['attempt'])).fetchone()


def _archive_replaced(db, row):
    if row['state'] != 'conflict' or not row['video']:
        return False
    media = Path(row['media'])
    try:
        current = video_id(media)
    except (OSError, ValueError):
        return False
    if same_generation(row['video'], current, proof_of(db, row['job_id']), lambda: content_proof(media)) is not False:
        return False
    _state(db, (row['job_id'], row['language'], row['attempt']), 'archived')
    return True


def ensure_settled(db, media, language='sv'):
    cursor = db.cursor()
    cursor.row_factory = sqlite3.Row
    rows = cursor.execute("SELECT * FROM subtitle_outputs WHERE media=? AND state IN ('staging','prepared','conflict')",
                          (str(media),)).fetchall()
    for row in rows:
        saved = cursor.execute('SELECT scope FROM subtitle_conflicts WHERE job_id=? AND language=? AND attempt=?',
                               (row['job_id'], row['language'], row['attempt'])).fetchone()
        if row['language'] != language and not (row['state'] == 'conflict' and saved and saved['scope'] == 'video'):
            continue
        if not _archive_replaced(db, row) and not _returned(db, row):
            raise ValueError('Tidigare filbyte behöver stämmas av.')
    for row in cursor.execute("SELECT * FROM subtitle_removals WHERE media=? AND state IN ('planned','conflict')",
                              (str(media),)).fetchall():
        if row['state'] == 'conflict':
            if row['scope'] != 'video' and _removal_language(row) != language:
                continue
            if _same_film(row) is False:      # a proven new film leaves the old conflict behind, and every file in place
                db.execute("UPDATE subtitle_removals SET state='kept' WHERE id=?", (row['id'],))
                continue
        raise ValueError('Tidigare borttagning behöver stämmas av.')


def language_settled(database, media, language):
    with connection(database) as db:
        initialize(db)
        ensure_settled(db, media, language)


def preflight(database, job, media):
    with connection(database) as db:
        initialize(db)
        ensure_settled(db, media)
        intent = _intent(db, job['id'])
        version = video_id(media)
        if intent and intent['origin'] in ('scan', 'webhook'):
            from library import needs_swedish_subtitle, refresh_external_tracks
            saved = json.loads(intent['auto_tracks'] or '{}')
            setting = db.execute("SELECT value FROM metadata WHERE key='ignore_existing_subtitle'").fetchone()
            if not (saved.get('ignore') and setting and setting[0] == '1'):
                item = {'path': str(media), 'sidecar_versions': saved.get('versions', {})}
                if not needs_swedish_subtitle(refresh_external_tracks(item)):
                    raise ValueError('Svensk text tillkom efter köning. Ingen modell startas.')
        if intent and intent['video'] and intent['video'] != version:
            raise ValueError('Videon byttes efter köning.')
        queued = proof_of(db, job['id'])
        if intent and intent['video'] and queued and content_proof(media) != queued:
            raise ValueError('Videon byttes efter köning.')
        if job.get('status') == 'restart_queued' and not intent:
            raise ValueError('Äldre omkörning saknar bekräftad kontrollsumma.')
        job['_publication_video'] = version
        _verify(media, 'sv', intent, version)


def _present(path):
    # Permission and I/O errors must not be interpreted as a missing file.
    try:
        path.lstat()
        return True
    except (FileNotFoundError, NotADirectoryError):
        return False


def _finish_link_swap(temp, target):
    folder = temp.with_suffix('.swap')
    held = folder / 'previous'
    if not _present(folder):
        return
    info = folder.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
        raise ValueError('Ogiltig mapp för återställning.')
    with locked(folder) as private:
        probe = folder / 'probe'
        if _present(probe):
            if not stat.S_ISREG(probe.lstat().st_mode) or not os.path.samefile(probe, temp):
                raise ValueError('Oväntad länk vid filbyte.')
            probe.unlink()
        if _present(held):
            if not stat.S_ISREG(held.lstat().st_mode):
                raise ValueError('Oväntad filtyp vid filbyte. Filerna bevaras.')
            if not _present(target):
                os.link(held, target, follow_symlinks=False)
            if not stat.S_ISREG(target.lstat().st_mode):
                raise ValueError('Oväntad målfil vid filbyte.')
            if not os.path.samefile(target, held):
                if _present(temp):
                    if not stat.S_ISREG(temp.lstat().st_mode):
                        raise ValueError('Oväntad arbetsfil vid filbyte.')
                    if os.path.samefile(temp, target):
                        temp.unlink()
                    elif not os.path.samefile(temp, held):
                        raise ValueError('En annan fil har tillkommit. Alla versioner bevaras.')
                if not _present(temp):
                    os.link(held, temp, follow_symlinks=False)
            _sync_parent(target)
            if not any(_present(path) and stat.S_ISREG(path.lstat().st_mode)
                       and os.path.samefile(path, held) for path in (target, temp)):
                raise ValueError('Återställningskopian saknar bekräftad länk. Den bevaras.')
            held.unlink()
            os.fsync(private)
    folder.rmdir()
    _sync_parent(target)


def _sync_parent(path):
    fd = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _link_swap(temp, target):
    # The caller holds the directory lock and has committed a prepared journal.
    # Prove hard-link support before moving anything out of the way.
    folder = temp.with_suffix('.swap')
    folder.mkdir(mode=0o700)
    try:
        with locked(folder) as private:
            probe = folder / 'probe'
            os.link(temp, probe, follow_symlinks=False)
            probe.unlink()
            os.fsync(private)
            _sync_parent(target)
            held = folder / 'previous'
            before = video_id(target)
            target.rename(held)
            os.fsync(private)
            _sync_parent(target)
            if video_id(held) != before:
                raise ValueError('Målfilen ändrades vid filbytet.')
            os.link(temp, target, follow_symlinks=False)
            _sync_parent(target)
    finally:
        _finish_link_swap(temp, target)


def give_back(held, target):
    if _present(target):
        if (not stat.S_ISREG(held.lstat().st_mode) or not stat.S_ISREG(target.lstat().st_mode)
                or not os.path.samefile(held, target)):
            raise FileExistsError(errno.EEXIST, 'Målet är upptaget', str(target))
        held.unlink()
    else:
        _swap(held, target, False)
    _sync_parent(target)


def folder_empty(folder):
    with os.scandir(folder) as listing:
        return next(listing, None) is None


def _swap(new, target, replace):
    # Prefer a single atomic exchange. Never use an unconditional replace.
    rename = getattr(ctypes.CDLL(None, use_errno=True), 'renameat2', None)
    flag = 2 if replace else 1  # RENAME_EXCHANGE or RENAME_NOREPLACE
    if rename is not None and rename(-100, os.fsencode(new), -100, os.fsencode(target), flag) == 0:
        return
    code = ctypes.get_errno() if rename is not None else errno.ENOSYS
    if replace and code == errno.EINVAL:
        return _link_swap(new, target)
    if not replace and code in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
        os.link(new, target, follow_symlinks=False)
        new.unlink()
        return
    raise OSError(code, os.strerror(code), str(target))


def _stage(path, content, count, previous, created=None):
    fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        if created:
            created(os.fstat(fd).st_ino)
        stream.write(content)
        stream.flush()
        info = os.fstat(fd)
        if previous and (info.st_uid, info.st_gid) != (previous.st_uid, previous.st_gid):
            os.fchown(fd, previous.st_uid, previous.st_gid)
        os.fchmod(fd, previous.st_mode & 0o777 if previous else 0o664)
        os.fsync(fd)
    actual = read_file(path)
    cues = parse_srt(actual.decode('utf-8'))
    if actual != content or not cues or len(cues) != count:
        raise ValueError('Ofullständig SRT före publicering.')
    validate_cues(cues)


def _own_text(path, content):
    try:
        return content.startswith(read_file(path))
    except (OSError, ValueError):
        return False


def _own_stage(db, key, path):
    row = db.execute('SELECT inode FROM subtitle_staging WHERE job_id=? AND language=? AND attempt=?', key).fetchone()
    return bool(row) and row[0] == path.lstat().st_ino


def review_summary(rows, mode, reviews, *, detailed=False):
    ids = {row['id'] for row in rows}
    checked = {r['id'] for review in reviews for r in review.get('reviewed_rows', [])}
    summary = dict(mode=mode, reviewed=len(ids & checked), planned=len(ids))
    sourced = {r['id'] for review in reviews for r in review.get('source_checked_rows', [])}
    if detailed or sourced or any(review.get('trial') == 'source' for review in reviews):
        seen = {}
        for review in reviews:
            for row_id in {r['id'] for r in (*review.get('reviewed_rows', ()), *review.get('source_checked_rows', ()))}:
                seen[row_id] = seen.get(row_id, 0) + 1
        summary.update(source_checked=len(ids & sourced), source_only=len(ids & (sourced - checked)),
                       overlap=len({row_id for row_id, count in seen.items() if count > 1} & ids),
                       missing=len(ids - checked - sourced))
    return summary


def _record(db, job, media, language, target, old, content, temp, version):
    job_id = job['id']
    if language == 'sv' and '_english_requested' in job:
        db.execute('UPDATE subtitle_intents SET english_planned=? WHERE job_id=?',
                   (int(job['_english_requested']), job_id))
    attempt = db.execute('SELECT COALESCE(MAX(attempt),0)+1 FROM subtitle_outputs WHERE job_id=? AND language=?',
                         (job_id, language)).fetchone()[0]
    review = job.get('review_counts', {}).get(language, {})
    key = (job_id, language, attempt)
    quality = {'review': review or None, 'export': job.get('export_checks', {}).get(language),
               'findings': len(job.get('review_findings', {}).get(language, []))}
    decision = job.get('target_outcomes', {}).get(language)
    if decision:
        quality['decision'] = dict(decision, attempt=attempt)
    db.execute('INSERT INTO subtitle_results(job_id,language,attempt,sha,quality) VALUES (?,?,?,?,?)',
               (*key, hashlib.sha256(content).hexdigest(), json.dumps(quality, ensure_ascii=False, default=str)))
    db.execute("""INSERT INTO subtitle_outputs VALUES
               (?,?,?,?,?,?,?,?,?,?,'staging',?,?,?)""",
               (*key, str(media), version, (job.get('audio_choice') or {}).get('index', job.get('audio_track')),
                str(target), old,
                hashlib.sha256(content).hexdigest(), str(temp), review.get('mode'),
                review.get('reviewed'), review.get('planned')))
    db.execute('INSERT INTO subtitle_places VALUES (?,?,?,?,NULL)', (*key, place_of(media)))
    return key


def _earlier_film(db, media, language, sha, version):
    row = db.execute("""SELECT video,job_id FROM subtitle_outputs WHERE media=? AND language=? AND state='published'
                        AND new_sha=? ORDER BY job_id DESC,attempt DESC LIMIT 1""", (str(media), language, sha)).fetchone()
    return bool(row and row[0] and version and same_generation(
        row[0], version, proof_of(db, row[1]), lambda: content_proof(media)) is False)


def _state(db, key, state):
    db.execute('UPDATE subtitle_outputs SET state=? WHERE job_id=? AND language=? AND attempt=?', (state, *key))


def _refresh(db, media, language, target, version):
    saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
    if saved:
        library = json.loads(saved[0])
        for item in library.get('items', []):
            if item.get('path') == str(media):
                item[f'ai_{language}_exists'] = True
                item[f'ai_{language}_path'] = str(target)
                item[f'ai_{language}_state'] = 'current'
                if version:
                    changed = Path(media).lstat().st_ctime_ns
                    if (item.get('video_id'), item.get('video_ctime_ns')) != (version, changed) or not item.get('content_proof'):
                        item['content_proof'] = content_proof(media)
                    item.update(video_id=version, video_ctime_ns=changed)
                    item.setdefault('sidecar_versions', {})[Path(target).name] = {
                        'file': video_id(Path(target)), 'video': version,
                        'ctime_ns': Path(target).lstat().st_ctime_ns, 'sha256': digest(Path(target)),
                        'ai': True, 'lang': language}
                    annotate(db, [item])
        db.execute("UPDATE metadata SET value=? WHERE key='library_scan'", (json.dumps(library),))


def annotate(db, items):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='subtitle_outputs'").fetchone():
        return
    latest = {}
    if not items:
        return
    query = """SELECT o.media,o.language,o.video,o.target,o.new_sha,p.proof FROM subtitle_outputs o
               LEFT JOIN subtitle_proofs p ON p.job_id=o.job_id WHERE o.state='published'"""
    params = ()
    if len(items) == 1:
        query += ' AND o.media=?'
        params = (items[0].get('path'),)
    db.execute('CREATE TABLE IF NOT EXISTS subtitle_proofs (job_id INTEGER PRIMARY KEY, proof TEXT)')
    for media, lang, version, target, sha, proof in db.execute(query + ' ORDER BY o.job_id,o.attempt', params):
        latest[media, lang] = version, target, sha, proof
    conflicts = {}
    for media, lang in db.execute("SELECT media,language FROM subtitle_outputs WHERE state='conflict' ORDER BY language DESC"):
        conflicts.setdefault(media, [])
        if lang not in conflicts[media]:
            conflicts[media].append(lang)
    if any(row[1] == 'scope' for row in db.execute('PRAGMA table_info(subtitle_removals)')):
        for media, target in db.execute("SELECT media,target FROM subtitle_removals WHERE state='conflict'"):
            lang = _removal_language({'media': media, 'target': target})
            if lang not in conflicts.setdefault(media, []):
                conflicts[media].append(lang)
    folders = {}
    for item in items:
        media = item.get('path')
        if media in conflicts:
            item['conflicts'] = conflicts[media]
        else:
            item.pop('conflicts', None)
        if item.get('unavailable'):
            continue      # nothing new is known about a folder that could not be read
        for lang in ('sv', 'en'):
            record = latest.get((media, lang))
            if record and media:
                try:
                    folder = Path(media).parent
                    if len(items) > 1 and folder not in folders:      # one listing serves every video in the folder
                        try:
                            folders[folder] = NameIndex.of_folder(folder)
                        except FileNotFoundError:
                            folders[folder] = NameIndex(())
                    existing = next((p for p in existing_targets(media, lang, folders.get(folder)) if p.is_file()), None)
                    item[f'ai_{lang}_exists'] = existing is not None
                    item[f'ai_{lang}_path'] = str(existing) if existing else None
                except (ValueError, OSError):
                    item[f'ai_{lang}_state'] = 'unknown'
                    continue
            if not item.get(f'ai_{lang}_exists'):
                item.pop(f'ai_{lang}_state', None)
                continue
            state = 'stale' if item.get(f'ai_{lang}_state') == 'stale' else 'unknown'
            if record and record[0] and record[1] == item.get(f'ai_{lang}_path'):
                try:
                    current = video_id(Path(media))
                    same = same_generation(record[0], current, record[3],
                                           item.get('content_proof') if item.get('video_id') == current else None)
                    if same is False:
                        state = 'stale'
                    elif same and digest(Path(record[1])) == record[2]:
                        state = 'current'
                except (OSError, ValueError):
                    pass
            item[f'ai_{lang}_state'] = state


def _finish(db, key, row):
    _state(db, key, 'published')
    if row['language'] == 'sv':
        db.execute("UPDATE subtitle_jobs SET output_path=? WHERE id=?", (row['target'], key[0]))
    _refresh(db, row['media'], row['language'], row['target'], row['video'])


def _row(db, key):
    return db.execute("SELECT * FROM subtitle_outputs WHERE job_id=? AND language=? AND attempt=?", key).fetchone()


def _cleanup(db, key, row, directory):
    path = Path(row['temporary'])
    if os.path.lexists(path):
        if not row['old_sha'] or digest(path) != row['old_sha']:
            raise ValueError('Återställningskopian avviker och bevaras.')
        path.unlink()
        os.fsync(directory)
    db.execute("UPDATE subtitle_outputs SET temporary=NULL WHERE job_id=? AND language=? AND attempt=?", key)


def _pending(db, job_id):
    return db.execute("SELECT 1 FROM sqlite_master WHERE name='subtitle_jobs'").fetchone() and db.execute(
        'SELECT status,media_path FROM subtitle_jobs WHERE id=?', (job_id,)).fetchone()


def _still_owner(db, job, cancelled):
    if job.get('_owner'):
        row = db.execute('SELECT owner FROM subtitle_attempts WHERE job_id=?', (job['id'],)).fetchone()
        if not row or row[0] != job['_owner']:
            raise cancelled('Jobbet har tagits över av ett senare försök')


def publish(database, job, media, language, text, count, cancelled):
    content = text.encode('utf-8')
    with locked(media.parent) as directory, connection(database) as db:
        db.execute('BEGIN IMMEDIATE')
        initialize(db)
        _still_owner(db, job, cancelled)
        intent = _intent(db, job['id'])
        active = _pending(db, job['id'])
        version = job.get('_publication_video') or (intent and intent['video'])
        if intent and intent['video'] and version != intent['video']:
            raise ValueError('Videon har ändrats efter köning.')
        if active:
            if active['media_path'] != str(media):
                raise ValueError('Videon tillhör inte det aktiva jobbet.')
            version = version or video_id(media)
        approval = _approval(db, job['id'], language) if language != 'sv' else None
        target, old = _verify(media, language, intent, version, approval)
        queued_proof = proof_of(db, job['id'])
        if queued_proof and content_proof(media) != queued_proof:
            raise ValueError('Videon har ändrats under jobbet.')
        ensure_settled(db, media, language)
        from target_outcome import protected
        decision = job.get('target_outcomes', {}).get(language)
        if (decision and old and decision['grade'] != 'approved' and protected(db, target, old)
                and not _earlier_film(db, media, language, old, version)):
            decision.update(grade='rejected', reasons=['protected_result'])
            raise ValueError('En tidigare verifierad undertext skyddades mot en osäkrare version.')
        temp = media.parent / ('.subsynq-' + secrets.token_hex(16) + '.part')
        key = _record(db, job, media, language, target, old, content, temp, version)
        db.commit()
        try:
            def created(inode):
                db.execute('INSERT OR REPLACE INTO subtitle_staging VALUES (?,?,?,?)', (*key, inode))
                db.commit()
            _stage(temp, content, count, target.stat() if old else None, created)
            os.fsync(directory)
            _state(db, key, 'prepared')
            db.commit()
            db.execute('BEGIN IMMEDIATE')
            _still_owner(db, job, cancelled)
            if active:
                current = _pending(db, job['id'])
                if not current or current['status'] in ('cancel_requested', 'cancelled'):
                    raise cancelled('Avbruten av användaren')
                if current['status'] != 'writing':
                    raise ValueError('Jobbet är inte längre i skrivläge.')
            _verify(media, language, intent, version, approval)
            if queued_proof and content_proof(media) != queued_proof:
                raise ValueError('Videon har ändrats under publiceringen.')
            row = _row(db, key)
            if digest(temp) != row['new_sha']:
                raise ValueError('Arbetsfilen ändrades före publicering.')
            _swap(temp, target, bool(old))
            if decision:
                decision.update(phase='written', attempt=key[2])
        except BaseException as error:
            db.rollback()
            # A failed syscall leaves the prepared name intact. Never remove
            # a displaced file after a successful exchange.
            if old and _present(temp.with_suffix('.swap')):
                # A conflict or unavailable mount can leave three distinct files.
                # Preserve the prepared row and all files until reconciliation.
                raise
            # A file under the working name that does not hold our text is someone else's and stays.
            staging = _row(db, key)['state'] == 'staging'
            try:
                own = (_own_text(temp, content) and _own_stage(db, key, temp) if staging
                       else digest(temp) == hashlib.sha256(content).hexdigest())
            except (OSError, ValueError):
                own = False
            if own and not (staging and isinstance(error, FileExistsError)):
                temp.unlink()
            if staging or own:
                _state(db, key, 'aborted')
            db.commit()
            raise
        os.fsync(directory)
        if ((old and digest(temp) != old) or digest(target) != row['new_sha']
                or (version and video_id(media) != version)
                or any(p != target for p in existing_targets(media, language))):
            changed = bool(version and video_id(media) != version)
            _mark_conflict(db, row, 'Filkonflikt vid publicering.', 'video' if changed else 'target')
            db.commit()
            raise ValueError('Filkonflikt vid publicering. Båda versionerna bevaras.')
        if decision:
            decision.update(phase='read_back')
        _still_owner(db, job, cancelled)
        if active:
            _finish(db, key, row)
        else:
            _state(db, key, 'published')
            _refresh(db, media, language, target, version)
        db.commit()
        if decision:
            decision.update(phase='verified', sha=row['new_sha'])
        # The new text is in place and registered. A leftover copy is a cleaning error, never a failed subtitle.
        try:
            _settle_cleanup(db, _row(db, key), directory)
            db.commit()
        except sqlite3.Error as error:
            # The journal keeps the name of the copy, so the next reconciliation cleans up.
            db.rollback()
            print(f'VARNING: städningen efter publicering väntar på databasen ({type(error).__name__}).', flush=True)
        return target


def _settle_cleanup(db, row, directory):
    key = row['job_id'], row['language'], row['attempt']
    temp = Path(row['temporary'])
    try:
        if _present(temp.with_suffix('.swap')):
            _finish_link_swap(temp, Path(row['target']))
        newer = db.execute("""SELECT 1 FROM subtitle_outputs WHERE media=? AND language=? AND state='published'
                              AND (job_id>? OR (job_id=? AND attempt>?))""",
                           (row['media'], row['language'], row['job_id'], row['job_id'], row['attempt'])).fetchone()
        if _present(temp) and not newer and digest(Path(row['target'])) != row['new_sha']:
            raise ValueError('Den publicerade filen har ändrats. Den tidigare versionen bevaras.')
        _cleanup(db, key, row, directory)
        db.execute('UPDATE subtitle_results SET cleanup=NULL WHERE job_id=? AND language=? AND attempt=?', key)
    except ValueError as error:
        db.execute('UPDATE subtitle_outputs SET temporary=NULL WHERE job_id=? AND language=? AND attempt=?', key)
        db.execute('UPDATE subtitle_results SET cleanup=? WHERE job_id=? AND language=? AND attempt=?',
                   (f'{error} ({temp.name})', *key))
    except OSError as error:
        # The journal keeps the name, so the next reconciliation tries again.
        db.execute('UPDATE subtitle_results SET cleanup=? WHERE job_id=? AND language=? AND attempt=?',
                   (f'Städningen väntar på lagring: {type(error).__name__}', *key))


def _evidence(row):
    media, target, temp = Path(row['media']), Path(row['target']), Path(row['temporary'])
    def seen(path):
        try:
            return digest(path)
        except (OSError, ValueError) as error:
            return type(error).__name__
    try:
        video = video_id(media)
    except (OSError, ValueError) as error:
        video = type(error).__name__
    try:
        variants = [str(path) for path in existing_targets(media, row['language'])]
    except (OSError, ValueError) as error:
        variants = [type(error).__name__]
    names = {str(target), str(temp), str(temp.with_suffix('.swap') / 'previous'), *variants}
    return json.dumps([video, {name: seen(Path(name)) for name in sorted(names)}])


def _mark_conflict(db, row, reason, scope):
    key = row['job_id'], row['language'], row['attempt']
    saved = _conflict(db, row)
    state = saved['state'] if saved else row['state'] if row['state'] != 'conflict' else 'prepared'
    _state(db, key, 'conflict')
    db.execute('INSERT OR REPLACE INTO subtitle_conflicts VALUES (?,?,?,?,?,?,?)',
               (*key, scope, state, _evidence(row) if row['temporary'] else None, str(reason)[:300]))
    db.execute('UPDATE subtitle_places SET gone=? WHERE job_id=? AND language=? AND attempt=?',
               (1 if isinstance(reason, VideoGone) else None, *key))
    _show_conflicts(db, row['media'])


def _show_conflicts(db, media):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='metadata'").fetchone():
        return
    saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
    if saved:
        library = json.loads(saved[0])
        for item in library.get('items', []):
            if item.get('path') == str(media):
                annotate(db, [item])
        db.execute("UPDATE metadata SET value=? WHERE key='library_scan'", (json.dumps(library),))


def keep_current_file(database, media, language):
    media = Path(media)
    if language not in ('sv', 'en'):
        raise ValueError('Ogiltigt undertextspråk.')
    with locked(media.parent), connection(database) as db:
        db.execute('BEGIN IMMEDIATE')
        rows = db.execute("SELECT * FROM subtitle_outputs WHERE media=? AND language=? AND state='conflict'",
                          (str(media), language)).fetchall()
        removals = [row for row in db.execute("SELECT * FROM subtitle_removals WHERE media=? AND state='conflict'",
                                              (str(media),)).fetchall() if _removal_language(row) == language]
        if not rows and not removals:
            raise ValueError('Det finns ingen filkonflikt för språket.')
        kept = []
        for row in rows:
            _state(db, (row['job_id'], row['language'], row['attempt']), 'archived')
            if row['temporary']:
                temp = Path(row['temporary'])
                kept.extend(path.name for path in (temp, temp.with_suffix('.swap')) if _present(path))
        for row in removals:
            db.execute("UPDATE subtitle_removals SET state='kept' WHERE id=?", (row['id'],))
            held = Path(row['held'])
            if _present(held):
                kept.append(f'{held.parent.name}/{held.name}')
        _show_conflicts(db, media)
        return kept


def report_result(database, job_id, language, error=None, *, attempt=None):
    with connection(database) as db:
        db.execute("""UPDATE subtitle_results SET report=? WHERE job_id=? AND language=? AND (? IS NULL OR attempt=?) AND attempt=
                      (SELECT MAX(attempt) FROM subtitle_results WHERE job_id=? AND language=?)""",
                   (f'Rapportfel: {error}'[:300] if error else 'done', job_id, language, attempt, attempt, job_id, language))


def results(db, job_id):
    found = {}
    for row in db.execute("""SELECT o.language,o.state,o.target,o.video,o.new_sha,r.sha,r.quality,r.report,r.cleanup
                             FROM subtitle_outputs o LEFT JOIN subtitle_results r ON r.job_id=o.job_id
                             AND r.language=o.language AND r.attempt=o.attempt WHERE o.job_id=? ORDER BY o.attempt""", (job_id,)):
        language, state, target, video, sha, bound, quality, report, cleanup = row
        if state != 'published' and found.get(language, {}).get('state') == 'published' and state != 'conflict':
            continue
        # A quality verdict only describes the exact text it was made for.
        found[language] = dict(state=state, target=target, video=video, sha=sha, report=report, cleanup=cleanup,
                               quality=json.loads(quality) if quality and bound == sha else None)
    return found


def _resolve(db, row):
    key = row['job_id'], row['language'], row['attempt']
    target, temp = Path(row['target']), Path(row['temporary'])
    media = Path(row['media'])
    if (not is_target(target, media, key[1]) or temp.parent != media.parent
            or not temp.name.startswith('.subsynq-') or temp.suffix != '.part'):
        raise ValueError('Ogiltiga sökvägar i publiceringsjournalen.')
    with locked(media.parent) as directory:
        db.execute('BEGIN IMMEDIATE')
        row = _row(db, key)
        state = row['state']
        if not row['temporary'] or state not in ('staging', 'prepared', 'published', 'conflict'):
            return
        if state == 'published':
            _settle_cleanup(db, row, directory)
            return
        retry = state == 'conflict'
        if retry:
            saved = _conflict(db, row)
            if saved and saved['evidence'] == _evidence(row):
                return      # nothing has changed since the files were found in conflict
            state = saved['state'] if saved else 'prepared'
        old, new = row['old_sha'], row['new_sha']
        if _present(temp) and not stat.S_ISREG(temp.lstat().st_mode):
            raise ValueError('Arbetsfilens namn används av något annat. Det bevaras.')
        current, staged = digest(target), digest(temp)
        if row['video']:
            actual = video_id(media)
            queued_proof = proof_of(db, row['job_id'])
            if queued_proof and content_proof(media) != queued_proof:
                raise VideoChanged('Videon har ändrats under publiceringen.')
            if actual != row['video']:
                # Only reconcile the two already written, digest-verified names across
                # a remount. A new publication still needs an exact video identity.
                same = same_generation(row['video'], actual, proof_of(db, row['job_id']), lambda: content_proof(media))
                if same is None:
                    same = (same_metadata(actual, row['video'])
                            and json.loads(actual)[0] != json.loads(row['video'])[0])
                if not same:
                    raise VideoChanged('Videon har ändrats under publiceringen.')
                if state == 'staging' and staged not in (None, new):
                    raise OSError('Ofullständig arbetsfil efter ommontering.')
        if old and state == 'prepared' and _present(temp.with_suffix('.swap')):
            _finish_link_swap(temp, target)
            current, staged = digest(target), digest(temp)
        if not old and current == staged == new and os.path.samefile(temp, target):
            temp.unlink()
            staged = None
        variants = [path for path in existing_targets(media, key[1]) if path != target]
        if state == 'prepared' and current is None and len(variants) == 1:
            # One of our two known texts was renamed to the target's other spelling. Both are accounted for.
            renamed = digest(variants[0])
            if old and renamed == old != new and staged == new:
                temp.unlink()
                os.fsync(directory)
                _state(db, key, 'aborted')
                return
            if renamed == new and staged == old:
                target, current, variants = variants[0], new, []
                db.execute('UPDATE subtitle_outputs SET target=? WHERE job_id=? AND language=? AND attempt=?', (str(target), *key))
                row = _row(db, key)
        if state == 'staging' or (state == 'prepared' and current == old != new and staged in (new, None)):
            if current != old and not (retry and staged is None):
                raise ValueError('Undertexten har ändrats.')
            if state == 'staging' and staged is not None and not _own_stage(db, key, temp):
                raise ValueError('En främmande fil har arbetsfilens namn. Den bevaras.')
            temp.unlink(missing_ok=True)
            os.fsync(directory)
            _state(db, key, 'aborted')
        elif current == new and not variants and (staged == old or (retry and staged is None)):
            os.fsync(directory)
            _finish(db, key, row)
            db.commit()
            _settle_cleanup(db, _row(db, key), directory)
        elif retry and staged is None:
            # Someone else decided by hand and none of our versions remains. Their file is left alone.
            _state(db, key, 'aborted')
        elif variants:
            raise ValueError('Flera undertextfiler för samma språk vid återställning.')
        else:
            raise ValueError('Filkonflikt vid återställning.')


def reconcile(database, job_id=None):
    """Run before queue recovery, including after a crash between exchange and commit.

    A conflict is tried again only when one of the files involved has changed. Each language is settled on its own.
    With job_id only that job's own file operations are settled, as when it ends without a restart."""
    deferred = set()
    with connection(database) as db:
        initialize(db)
        rows = db.execute("""SELECT * FROM subtitle_outputs WHERE temporary IS NOT NULL AND
                             state IN ('staging','prepared','published','conflict') AND (? IS NULL OR job_id=?)""",
                          (job_id, job_id)).fetchall()
        db.commit()
        for row in rows:
            was_conflict = row['state'] == 'conflict'
            try:
                if not _archive_replaced(db, row):
                    _resolve(db, row)
            except OSError:
                # A mount or directory sync can fail temporarily. Retain the journal

                db.rollback()
                if not was_conflict:
                    if proven_gone(db, row['media'], _place(db, row)):

                        _mark_conflict(db, row, VideoGone(), 'video')
                    else:
                        deferred.add(row['job_id'])
            except ValueError as error:
                db.rollback()
                _mark_conflict(db, row, error, 'video' if isinstance(error, VideoChanged) else 'target')
            else:
                if was_conflict and _row(db, (row['job_id'], row['language'], row['attempt']))['state'] != 'conflict':
                    _show_conflicts(db, row['media'])
            db.commit()
    if job_id is None:
        settle_returned(database)
        settle_removals(database)
    return deferred


def _returned(db, row):
    if row['temporary']:
        return False
    key = row['job_id'], row['language'], row['attempt']
    gone = db.execute('SELECT gone FROM subtitle_places WHERE job_id=? AND language=? AND attempt=?', key).fetchone()
    if not gone or not gone[0]:
        return False
    try:
        if _check_published(db, row) != 'ok':
            return False
    except (OSError, ValueError):
        return False
    _state(db, key, 'published')
    db.execute('DELETE FROM subtitle_conflicts WHERE job_id=? AND language=? AND attempt=?', key)
    db.execute('UPDATE subtitle_places SET gone=NULL WHERE job_id=? AND language=? AND attempt=?', key)
    return True


def settle_returned(database):
    settled = 0
    with connection(database) as db:
        initialize(db)
        rows = db.execute("""SELECT o.* FROM subtitle_outputs o JOIN subtitle_places p USING(job_id,language,attempt)
                             WHERE o.state='conflict' AND p.gone=1""").fetchall()
        db.commit()
        for row in rows:
            key = row['job_id'], row['language'], row['attempt']
            try:
                if not _present(Path(row['media'])):
                    continue
                if not _archive_replaced(db, row):
                    if row['temporary']:
                        _resolve(db, row)
                    else:
                        db.execute('BEGIN IMMEDIATE')
                        _returned(db, _row(db, key))
            except OSError:
                db.rollback()
                continue
            except ValueError as error:
                db.rollback()
                _mark_conflict(db, row, error, 'video' if isinstance(error, VideoChanged) else 'target')
            if _row(db, key)['state'] != 'conflict':
                db.execute('UPDATE subtitle_places SET gone=NULL WHERE job_id=? AND language=? AND attempt=?', key)
                _show_conflicts(db, row['media'])
                settled += 1
            db.commit()
    return settled


def plan_removal(db, media, target, held, video, sha, job_id, name, proof):
    return db.execute("""INSERT INTO subtitle_removals(job_id,media,name,target,held,video,sha,state,proof,place)
                         VALUES (?,?,?,?,?,?,?,'planned',?,?)""",
                      (job_id, str(media), name, str(target), str(held), video, sha, proof, place_of(media))).lastrowid


def _removal_language(row):
    try:
        return 'en' if is_target(row['target'], row['media'], 'en') else 'sv'
    except ValueError:
        return 'sv'


def _same_film(row):
    media = Path(row['media'])
    try:
        current = video_id(media)
    except (FileNotFoundError, ValueError):
        return None
    proof = content_proof(media)
    if row['proof'] and not proof:
        return None
    same = same_generation(row['video'], current, row['proof'], proof)
    return True if same is None and remounted(row['video'], current) else same


def _removal_outcome(row, live):
    media, target, held = Path(row['media']), Path(row['target']), Path(row['held'])

    def seen(path):
        return digest(path) if stat.S_ISREG(path.lstat().st_mode) else 'ingen vanlig fil'
    others = [path for path in existing_targets(media, _removal_language(row)) if path != target]
    if _present(held):
        if seen(held) != row['sha']:
            return 'conflict', 'target', 'Den undanflyttade texten avviker från den som skulle tas bort.'
        if _present(target):
            if (stat.S_ISREG(target.lstat().st_mode) and not others and os.path.samefile(held, target)
                    and _same_film(row) is True):
                give_back(held, target)
                return 'aborted', None, None
            return 'conflict', 'target', 'En annan undertext har tagit namnet.'
        if others:
            return 'conflict', 'target', 'En annan undertext finns för samma språk.'
        same = _same_film(row)
        if not same:
            return ('conflict', 'video' if same is None else 'target',
                    'Videon är inte bekräftad som den undertexten hörde till.')
        give_back(held, target)
        return 'aborted', None, None
    if _present(target):
        # The running process knows that it gave the file back. After a stop, another text is a file nobody has approved.
        if live or seen(target) == row['sha']:
            return 'aborted', None, None
        return 'conflict', 'target', 'Undertexten har ändrats under den avbrutna borttagningen.'
    if not _present(media) and folder_empty(target.parent):
        raise OSError('Mappen är tom. Lagringen kan vara frånkopplad.')
    if any(seen(path) == row['sha'] for path in others):
        return 'aborted', None, None

    return 'done' if row['moved'] else 'absent', None, None


def _settle_removal(db, row, stamp, live=False):
    target, held = Path(row['target']), Path(row['held'])
    state, scope, reason = _removal_outcome(row, live)
    if state != 'conflict':
        with contextlib.suppress(OSError):
            held.parent.rmdir()
    db.execute('UPDATE subtitle_removals SET state=?,scope=?,reason=? WHERE id=?', (state, scope, reason, row['id']))
    if state == 'done':
        job_id = row['job_id']
        if job_id is None:
            job_id = db.execute("""INSERT INTO subtitle_jobs(media_path,media_name,status,progress,message,output_path,created_at,updated_at)
                VALUES (?,?,'deleted',100,'AI-undertexten är borttagen · Avstämd efter omstart',?,?,?)""",
                (row['media'], row['name'], row['target'], stamp, stamp)).lastrowid
            db.execute("INSERT INTO subtitle_intents(job_id,origin,video) VALUES (?,'delete',?)", (job_id, row['video']))
            db.execute('UPDATE subtitle_removals SET job_id=? WHERE id=?', (job_id, row['id']))
    if state in ('done', 'absent'):
        forget_target(db, row['media'], target.name)
    if 'conflict' in (state, row['state']):
        _show_conflicts(db, row['media'])
    return state


def forget_target(db, media, name):
    saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
    if saved:
        library = json.loads(saved[0])
        for item in library.get('items', []):
            if item.get('path') == str(media):
                left = next(iter(existing_targets(media)), None)
                item['ai_sv_exists'] = left is not None
                item['ai_sv_path'] = str(left) if left else None
                if not os.path.lexists(Path(media).with_name(name)):
                    item.get('sidecar_versions', {}).pop(name, None)
        db.execute("INSERT OR REPLACE INTO metadata VALUES ('library_scan', ?)", (json.dumps(library, ensure_ascii=False),))


def settle_removals(database, media=None):
    from datetime import datetime, timezone
    waiting = 0
    with connection(database) as db:
        initialize(db)
        rows = db.execute("SELECT * FROM subtitle_removals WHERE state IN ('planned','conflict')").fetchall()
        db.commit()
        for row in rows:
            if media is not None and row['media'] != str(media):
                continue
            try:
                with locked(Path(row['target']).parent):
                    db.execute('BEGIN IMMEDIATE')
                    row = db.execute("SELECT * FROM subtitle_removals WHERE id=? AND state IN ('planned','conflict')", (row['id'],)).fetchone()
                    if row:
                        _settle_removal(db, row, datetime.now(timezone.utc).isoformat())
                    db.commit()
            except (OSError, ValueError) as error:
                db.rollback()
                if isinstance(error, OSError) and row and proven_gone(db, row['media'], row['place']):
                    if row['state'] == 'planned':
                        db.execute("UPDATE subtitle_removals SET state='conflict',scope='video',reason=? WHERE id=?",
                                   (str(VideoGone()), row['id']))
                        db.commit()
                    continue
                waiting += 1
    return waiting


def status_note(db, job_id):
    found = {}
    for language, state in db.execute("""SELECT language,state FROM subtitle_outputs
                                         WHERE job_id=? ORDER BY attempt""", (job_id,)):
        if found.get(language) != 'published' or state in ('conflict', 'archived'):
            found[language] = state
    conflict = ('conflict', 'archived')
    if db.execute("""SELECT 1 FROM sqlite_master WHERE name='subtitle_places'""").fetchone() and db.execute(
            """SELECT 1 FROM subtitle_places JOIN subtitle_outputs USING(job_id,language,attempt)
               WHERE job_id=? AND gone=1 AND state='conflict'""", (job_id,)).fetchone():
        return 'Filkonflikt. Videon eller dess mapp har flyttats eller tagits bort. Bevarade filer behöver stämmas av.'
    if found.get('sv') in conflict or (found.get('sv') != 'published' and found.get('en') in conflict):
        return 'Filkonflikt vid publicering. Bevarade filer behöver stämmas av.'
    if found.get('sv') != 'published':
        return ''
    if found.get('en') == 'published':
        note = 'Svenska klar · Engelska klar'
    elif found.get('en') in conflict:
        note = 'Svenska klar · Engelska har en filkonflikt, bevarade filer behöver stämmas av'
    else:
        intent = db.execute('SELECT english_planned FROM subtitle_intents WHERE job_id=?', (job_id,)).fetchone()
        kept = db.execute("SELECT 1 FROM sqlite_master WHERE name='subtitle_approvals'").fetchone() and db.execute(
            "SELECT reason FROM subtitle_approvals WHERE job_id=? AND language='en' AND reason IS NOT NULL", (job_id,)).fetchone()
        if kept and intent and intent[0] and 'en' not in found:
            note = f'Svenska klar · Engelska behölls, {kept[0]}'
        else:
            note = 'Svenska klar · Engelska avbruten' if 'en' in found or (intent and intent[0]) else 'Svenska klar'
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='subtitle_results'").fetchone():
        rows = db.execute('SELECT report,cleanup FROM subtitle_results WHERE job_id=?', (job_id,)).fetchall()
        if any(str(row[0]).startswith('Rapportfel') for row in rows):
            note += ' · Rapporten blev inte klar'
        if any(row[1] for row in rows):
            note += ' · En tidigare arbetsfil återstår att städa'
    return note


ENDED = ('completed', 'cancelled', 'failed', 'quality_failed')
MISSING = 'Den publicerade svenska filen saknas.'
CANCELLED_OFFLINE = 'Avbruten av användaren · den publicerade filen kunde inte kontrolleras medan lagringen var otillgänglig.'
# Outcomes beside the file itself. They are shown on their own and never fail the text.
SEPARATE = (' · Rapporten blev inte klar', ' · En tidigare arbetsfil återstår att städa', ' · Rapporten hann inte sparas')
CHANGED = 'Den publicerade undertexten har ändrats.'


def _check_published(db, row):
    """'ok' only while the exact published text still lies beside the video it was made for.

    Raises OSError when that cannot be decided yet. The path or the journal row alone proves nothing."""
    media, target = Path(row['media']), Path(row['target'])
    try:
        actual = video_id(media)
    except (FileNotFoundError, NotADirectoryError):
        place = _place(db, row)
        if place:
            if proven_gone(db, media, place):
                raise VideoGone() from None
            raise StorageWait('Biblioteket är inte anslutet eller kan inte bekräftas.') from None


        with os.scandir(media.parent) as entries:
            if not any(entries):
                raise
        raise VideoChanged('Videon saknas.') from None
    if row['video']:
        saved = proof_of(db, row['job_id'])
        found = content_proof(media) if saved else None
        if saved and not found:
            raise StorageWait('Videon kan inte läsas just nu.')
        same = found == saved if saved else (
            actual == row['video'] or (same_metadata(actual, row['video'])
                                       and json.loads(actual)[0] != json.loads(row['video'])[0]))
        if not same:
            raise VideoChanged('Videon har ändrats efter publiceringen.')
    if os.path.lexists(target) and not stat.S_ISREG(target.lstat().st_mode):
        raise ValueError(CHANGED)
    current = digest(target)
    if current == row['new_sha']:
        return 'ok'
    if current is not None:
        raise ValueError(CHANGED)
    others = [path for path in existing_targets(media, row['language']) if path != target]
    if len(others) == 1 and stat.S_ISREG(others[0].lstat().st_mode) and digest(others[0]) == row['new_sha']:
        # The same text under the target's other known spelling.
        db.execute('UPDATE subtitle_outputs SET target=? WHERE job_id=? AND language=? AND attempt=?',
                   (str(others[0]), row['job_id'], row['language'], row['attempt']))
        return 'ok'
    return 'missing'


def _verify_job(db, job_id):
    """Check the newest published file of each language. Returns what was found, per language."""
    cursor = db.cursor()
    cursor.row_factory = sqlite3.Row
    rows = cursor.execute("""SELECT * FROM subtitle_outputs o WHERE job_id=? AND state='published' AND attempt=
                             (SELECT MAX(attempt) FROM subtitle_outputs WHERE job_id=o.job_id AND language=o.language
                              AND state='published')""", (job_id,)).fetchall()
    found = {}
    # Every file is read before a conflict is marked, so unreachable storage leaves no half-made decision.
    for row in rows:
        try:
            found[row['language']] = _check_published(db, row)
        except ValueError as error:
            found[row['language']] = error
    for row in rows:
        error = found[row['language']]
        if isinstance(error, ValueError):
            previous, db.row_factory = db.row_factory, sqlite3.Row
            try:
                _mark_conflict(db, row, error, 'video' if isinstance(error, VideoChanged) else 'target')
            finally:
                db.row_factory = previous
            found[row['language']] = 'conflict'
    return found


def _ending(db, job_id, status, found):
    """The one judgement of a job with files: (status, note), or None when nothing was published.

    A verified Swedish file decides. Neither English nor a report can fail it, and cancellation stays a cancellation."""
    note = status_note(db, job_id)
    if not note:
        return None
    cancelled = status in ('cancelled', 'cancel_requested')
    if note.startswith('Filkonflikt') or found.get('sv') == 'missing':
        return 'cancelled' if cancelled else 'failed', MISSING if found.get('sv') == 'missing' else note
    if found.get('en') == 'missing':
        note = note.replace('Engelska klar', 'Engelska filen saknas')
    if any(entry['report'] == 'pending' for entry in results(db, job_id).values() if entry['state'] == 'published'):
        note += ' · Rapporten hann inte sparas'
    return 'cancelled' if cancelled else 'completed', note


_waits = {}


def _wait_seconds(count):
    return 0 if count < 3 else min(30, 2 ** count)


def settle_end(database, job_id, status, message, owner=None):
    key = str(database), job_id
    count, earliest = _waits.get(key, (0, 0))
    if time.monotonic() < earliest and status != 'cancelled':
        with connection(database) as db:
            current = db.execute('SELECT status FROM subtitle_jobs WHERE id=?', (job_id,)).fetchone()
        if current and current[0] != 'cancel_requested':
            raise StorageWait('Väntar på lagring före nästa kontroll.')
    try:
        result = _settle_end(database, job_id, status, message, owner)
    except StorageWait:
        _waits[key] = count + 1, time.monotonic() + _wait_seconds(count + 1)
        raise
    _waits.pop(key, None)
    return result


def _settle_end(database, job_id, status, message, owner=None):
    """How a run that ends without a restart is stored: (status, message, path of the Swedish file or None).

    Uses the same evidence as a restart. Raises StorageWait while the files cannot be inspected."""
    with connection(database) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='subtitle_outputs'").fetchone() or not db.execute(
                'SELECT 1 FROM subtitle_outputs WHERE job_id=?', (job_id,)).fetchone():
            return status, message, None
        initialize(db)
        if owner:
            held = db.execute('SELECT owner FROM subtitle_attempts WHERE job_id=?', (job_id,)).fetchone()
            if not held or held[0] != owner:
                return status, message, None      # a later attempt decides, and this one is refused by the status write
        current = db.execute('SELECT status FROM subtitle_jobs WHERE id=?', (job_id,)).fetchone()
        if not current or current[0] in (*ENDED, 'deleted'):
            return status, message, None
    if job_id in reconcile(database, job_id):
        raise StorageWait('Filbytet kan inte kontrolleras just nu.')
    with connection(database) as db:
        try:
            found = _verify_job(db, job_id)
        except OSError as error:
            # Reconciliation above already ruled out an outstanding file exchange.
            # Cancellation needs no positive proof of a file and must not report one.
            if status == 'cancelled' or current[0] == 'cancel_requested':
                return 'cancelled', CANCELLED_OFFLINE, None
            raise StorageWait('Den publicerade filen kan inte kontrolleras just nu.') from error
        ending = _ending(db, job_id, status, found)
        if not ending:
            return status, message, None
        result, note = ending
        row = db.execute("""SELECT target FROM subtitle_outputs WHERE job_id=? AND language='sv' AND state='published'
                            ORDER BY attempt DESC""", (job_id,)).fetchone()
        path = row[0] if row and found.get('sv') == 'ok' else None
        if status == 'completed':
            if result != 'completed':
                message = note
            elif found.get('en') in ('missing', 'conflict'):
                message = note + ' · ' + message
            else:
                extra = ''.join(part for part in SEPARATE if part in note)
                message = message[:500 - len(extra)] + extra
        elif result == 'completed':
            message = f'{note} · Ett senare steg blev inte klart: {message}'
        else:
            message = f'{note} · {message}'
        return result, message, path


def settle_jobs(db, stamp, deferred=()):
    """An interrupted bonus translation never restarts the entire Swedish job. Returns jobs that still wait for storage."""
    pending = db.execute("""SELECT DISTINCT j.id,j.status FROM subtitle_jobs j
                          JOIN subtitle_outputs o ON o.job_id=j.id
                          WHERE j.status IN ('transcribing','translating','verifying','writing','cancel_requested')""").fetchall()
    waiting = set()
    for job_id, status in pending:
        if job_id in deferred:
            continue
        try:
            found = _verify_job(db, job_id)
        except OSError:
            if status == 'cancel_requested':
                db.execute("""UPDATE subtitle_jobs SET status='cancelled',progress=0,message=?,updated_at=?
                              WHERE id=? AND status='cancel_requested'""", (CANCELLED_OFFLINE, stamp, job_id))
            else:
                waiting.add(job_id)
            continue
        ending = _ending(db, job_id, status, found)
        if not ending:
            continue
        result, note = ending
        if found.get('sv') == 'ok':
            if 'Engelska' not in note and not _intent(db, job_id) and status in ('translating', 'verifying'):
                note += ' · Engelska avbruten'
            note += ' · Avbruten av användaren' if result == 'cancelled' else ' · Avstämd efter omstart'
        elif result == 'cancelled':
            note += ' · Avbruten av användaren'
        db.execute("UPDATE subtitle_jobs SET status=?,progress=?,message=?,updated_at=? WHERE id=?",
                   (result, 100 if result == 'completed' else 0, note, stamp, job_id))
        if found.get('sv') == 'ok':
            db.execute("""UPDATE subtitle_jobs SET output_path=(SELECT target FROM subtitle_outputs WHERE job_id=?
                          AND language='sv' AND state='published' ORDER BY attempt DESC LIMIT 1) WHERE id=?""", (job_id, job_id))
    return waiting
