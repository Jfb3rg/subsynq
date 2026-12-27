"""Private, durable drafts of base translation answers. Never a decision, a source text or a way around a check.

One small database per installation, apart from the queue and the file journal, which are only ever read here.
A generation is a random name for one run's right to a media file and target. Every operation compares it, so an
answer that arrives after a removal or a takeover is refused, also when the owner is the same. Nothing is
remembered about removed generations: an unknown name is a refused name, even after the whole file is lost.

Errors reach the caller as OSError, ValueError or sqlite3.Error. The job then translates as usual.
"""
import contextlib
import fcntl
import hashlib
import os
import re
import secrets
import sqlite3
import stat
import time
from datetime import datetime
from pathlib import Path

import job_attempts

FOLDER = 'translation-drafts'
SCHEMA = 1
LIMIT = 64 * 1024 * 1024            # everything in the folder, journal included
JOURNAL = 8 * 1024 * 1024           # left free for the rollback journal; removals are batched to fit in it
MAX_TEXT = 8 * 1024
RETENTION = 7 * 86400
LOCK_SECONDS = 2
BATCH = 128
TARGETS = ('sv', 'en')
SIDECARS = ('-journal', '-wal', '-shm')
# Outcomes after which a wording may never return. 'failed' is the technical stop that drafts exist for.
ENDED = ('completed', 'cancelled', 'quality_failed', 'deleted', 'cancel_requested', 'delete_queued', 'deleting')
WAITING = ('queued', 'restart_queued')
UNSETTLED = ('staging', 'prepared', 'conflict')

_HEX = re.compile('[0-9a-f]{64}')
_FILE = re.compile(r'[0-9a-f]{32}\.sqlite3')


class Refused(ValueError):
    """The queue or the file journal does not confirm this run's right to the drafts."""


class Damaged(sqlite3.DatabaseError):
    """The draft file cannot be trusted. It is removed; every generation in it ends."""


def _hash(*parts):
    value = hashlib.sha256()
    for part in parts:
        raw = part if isinstance(part, bytes) else str(part).encode('utf-8')
        value.update(b'%d:' % len(raw) + raw)
    return value.hexdigest()


def _hex(value, name):
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        raise ValueError(f'Ogiltigt kontrollvärde: {name}.')
    return value


def _target(value):
    if value not in TARGETS:
        raise ValueError('Ogiltigt målspråk.')
    return value


def _broken(error):
    return isinstance(error, Damaged) or (getattr(error, 'sqlite_errorcode', None) or 0) & 0xff in (
        sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB)


def _full(error):
    return (getattr(error, 'sqlite_errorcode', None) or 0) & 0xff == sqlite3.SQLITE_FULL


def _sync(folder):
    handle = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def _stopped(value):
    """The queue's own time for the last change of the job."""
    try:
        return datetime.fromisoformat(value).timestamp()
    except (TypeError, ValueError, OverflowError):
        return 0


def marker_key(job_id, target):
    return f'translation_draft.{target}.{job_id}'


class Store:
    def __init__(self, config, database, instance):
        if not isinstance(instance, str) or not instance.strip():
            raise ValueError('Installationens identitet saknas.')
        self.queue_path = Path(database).absolute()
        self.config = Path(config)
        self.folder = self.config / FOLDER
        self.instance = _hash('instance', instance)
        self.path = self.folder / (self.instance[:32] + '.sqlite3')

    # Files and locks

    def _folder(self, create):
        """True when the private folder exists and is ours. A link or another owner is never repaired."""
        try:
            info = os.lstat(self.folder)
        except FileNotFoundError:
            if not create:
                return False
            with contextlib.suppress(FileExistsError):
                os.mkdir(self.folder, 0o700)
                _sync(self.config)
            info = os.lstat(self.folder)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
            raise PermissionError('Mappen för utkast är inte en egen, vanlig mapp.')
        if stat.S_IMODE(info.st_mode) != 0o700:
            os.chmod(self.folder, 0o700)
        return True

    @staticmethod
    def _file(path):
        """Checked by name. Opening and closing a database file would drop SQLite's own locks in this process."""
        try:
            info = os.lstat(path)
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1:
            raise PermissionError('En utkastfil är en länk, har en annan ägare eller fel filtyp.')
        if stat.S_IMODE(info.st_mode) != 0o600:
            os.chmod(path, 0o600)
        return info

    @contextlib.contextmanager
    def _locked(self, create):
        """One operation at a time, over threads and processes. Yields False when there is nothing to work on."""
        if not self._folder(create):
            yield False
            return
        path = self.folder / 'lock'
        self._file(path)
        handle = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            until = time.monotonic() + LOCK_SECONDS
            while True:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= until:
                        raise TimeoutError('Utkastlagringen är upptagen.') from None
                    time.sleep(.02)
            yield True
        finally:
            os.close(handle)

    def _erase(self, path):
        """Caller holds the lock. The database goes first: a journal without one is never replayed."""
        for item in (path, *(Path(str(path) + end) for end in SIDECARS)):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(item)
        _sync(self.folder)

    def _used(self, own=True):
        total = 0
        with os.scandir(self.folder) as entries:
            for entry in entries:
                if own or not entry.name.startswith(self.path.name):
                    with contextlib.suppress(FileNotFoundError):
                        total += entry.stat(follow_symlinks=False).st_size
        return total

    def _connect(self, create):
        """Caller holds the lock. None when there is no file and none is wanted."""
        if self._file(self.path) is None:
            if not create:
                return None
            self._erase(self.path)      # sidecars left by an interrupted removal
            os.close(os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600))
            _sync(self.folder)
        for end in SIDECARS:
            self._file(str(self.path) + end)
        db = sqlite3.connect(self.path.absolute().as_uri() + '?mode=rw', uri=True, timeout=1, isolation_level=None)
        try:
            db.execute('PRAGMA trusted_schema=OFF')
            db.execute('PRAGMA cell_size_check=ON')
            db.execute('PRAGMA temp_store=MEMORY')
            db.execute('PRAGMA secure_delete=ON')
            db.execute('PRAGMA synchronous=EXTRA')
            version = db.execute('PRAGMA user_version').fetchone()[0]
            if version == 0 and not db.execute('SELECT 1 FROM sqlite_master').fetchone():
                db.execute('PRAGMA auto_vacuum=FULL')
                if db.execute('PRAGMA journal_mode=DELETE').fetchone()[0] != 'delete':
                    raise sqlite3.OperationalError('Volymen saknar stöd för beständiga transaktioner.')
                db.execute('BEGIN IMMEDIATE')
                db.execute("""CREATE TABLE works (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, media TEXT NOT NULL, target TEXT NOT NULL,
                    scope TEXT NOT NULL, generation TEXT NOT NULL UNIQUE, job_id INTEGER NOT NULL,
                    owner TEXT NOT NULL, touched REAL NOT NULL, UNIQUE(media,target))""")
                # A work id is never used twice, so drafts awaiting removal cannot be adopted by a later work.
                db.execute("""CREATE TABLE drafts (
                    work INTEGER NOT NULL, key TEXT NOT NULL, text BLOB NOT NULL, proof TEXT NOT NULL,
                    PRIMARY KEY(work,key))""")
                db.execute(f'PRAGMA user_version={SCHEMA}')
                db.execute('COMMIT')
            elif version != SCHEMA:
                raise Damaged('Okänd version av utkastlagringen.')
            page = db.execute('PRAGMA page_size').fetchone()[0]
            db.execute(f'PRAGMA max_page_count={max(1, (LIMIT - JOURNAL - self._used(own=False)) // page)}')
            return db
        except BaseException:
            db.close()
            raise

    def _run(self, work, *, create=False, missing=None, again=True):
        """One short transaction under the lock. A damaged file is removed; `again` then starts over without it."""
        with self._locked(create) as ready:
            if not ready:
                return missing
            for last in (not again, True):
                try:
                    db = self._connect(create)
                    if db is None:
                        return missing
                    with contextlib.closing(db):
                        db.execute('BEGIN IMMEDIATE')
                        result = work(db)
                        db.execute('COMMIT')
                        return result
                except sqlite3.DatabaseError as error:
                    if not _broken(error):
                        raise
                    self._erase(self.path)
                    if last:
                        raise

    # The queue, read only

    @contextlib.contextmanager
    def _queue(self):
        """One view of the queue. Released before the drafts commit, so a slow disk never holds up the queue."""
        with contextlib.closing(sqlite3.connect(self.queue_path.as_uri() + '?mode=ro', uri=True, timeout=1,
                                                isolation_level=None)) as db:
            db.execute('BEGIN')
            yield db

    @staticmethod
    def _running(queue, job_id, owner):
        row = queue.execute('SELECT status FROM subtitle_jobs WHERE id=?', (job_id,)).fetchone()
        return bool(row) and row[0] in job_attempts.RUNNING and job_attempts.owns(queue, job_id, owner)

    def _fate(self, queue, work, now):
        """'drop', 'wait' (an unsettled file change), 'live' (running or queued) or 'idle' (stopped, may be reused)."""
        _, job_id, _, target, touched, _ = work
        job = queue.execute('SELECT status,updated_at,media_path FROM subtitle_jobs WHERE id=?', (job_id,)).fetchone()
        if not job:
            return 'drop'
        # The queue records the exact generation before a review can refuse it.
        # A lock or crash while physically deleting the draft cannot undo this.
        marker = None
        if queue.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'").fetchone():
            marker = queue.execute('SELECT value FROM metadata WHERE key=?',
                                   (marker_key(job_id, target),)).fetchone()
        generation = work[5]
        if marker and marker[0] == 'blocked.' + generation:
            return 'drop'
        if job[0] in ENDED and not (job[0] == 'completed' and target == 'en'
                                    and marker and marker[0] == 'open.' + generation):
            return 'drop'
        # A later job on the same film may have been refused or removed while the drafts could not be reached.
        marks = ','.join('?' * len(ENDED))
        if queue.execute(f'SELECT 1 FROM subtitle_jobs WHERE media_path=? AND id>? AND status IN ({marks})',
                         (job[2], job_id, *ENDED)).fetchone():
            return 'drop'
        states = set()
        if queue.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='subtitle_outputs'").fetchone():
            states = {row[0] for row in queue.execute(
                'SELECT state FROM subtitle_outputs WHERE job_id=? AND language=?', (job_id, target))}
        if 'published' in states:
            return 'drop'
        live = job[0] in job_attempts.RUNNING or job[0] in WAITING
        if not live and not -86400 <= now - max(touched, _stopped(job[1])) <= RETENTION:
            return 'drop'
        if states.intersection(UNSETTLED):
            return 'wait'
        return 'live' if live else 'idle'

    # Removal: the generation ends in one small transaction, the text follows in batches that fit in the journal

    def _sweep(self, again=True):
        def batch(db):
            return db.execute("""DELETE FROM drafts WHERE rowid IN (SELECT rowid FROM drafts
                                 WHERE work NOT IN (SELECT id FROM works) LIMIT ?)""", (BATCH,)).rowcount
        while self._run(batch, missing=0, again=again):
            pass

    def _evict(self):
        """Give up the oldest stopped work. Running and queued jobs are never touched."""
        def oldest(db):
            now = time.time()
            with self._queue() as queue:
                for work in db.execute('SELECT id,job_id,owner,target,touched,generation FROM works ORDER BY touched').fetchall():
                    if self._fate(queue, work, now) in ('drop', 'idle'):
                        db.execute('DELETE FROM works WHERE id=?', (work[0],))
                        return True
            return False
        found = self._run(oldest, missing=False, again=False)
        if found:
            self._sweep(again=False)
        return found

    # Public

    def begin(self, job_id, owner, media, target, scope):
        """Take over what an earlier stopped run confirmed for exactly this scope. Every earlier handle ends here."""
        if type(job_id) is not int or job_id < 1 or not isinstance(owner, str) or not owner:
            raise ValueError('Körningens ägare saknas.')
        _hex(media, 'media'), _target(target), _hex(scope, 'scope')
        generation = secrets.token_hex(16)

        def take(db):
            now = time.time()
            old = db.execute('SELECT id,job_id,owner,target,touched,generation,scope FROM works WHERE media=? AND target=?',
                             (media, target)).fetchone()
            with self._queue() as queue:
                if not self._running(queue, job_id, owner):
                    raise Refused('Körningen äger inte längre jobbet.')
                fate = self._fate(queue, old[:6], now) if old else None
            if fate == 'wait':
                raise Refused('Ett tidigare filbyte är inte avstämt.')
            if fate == 'live' and old[1] != job_id:
                raise Refused('Ett annat jobb har redan utkast för samma arbete.')
            if old and (fate == 'drop' or old[6] != scope):
                db.execute('DELETE FROM works WHERE id=?', (old[0],))
                old = None
            if old:
                db.execute('UPDATE works SET generation=?,job_id=?,owner=?,touched=? WHERE id=?',
                           (generation, job_id, owner, now, old[0]))
            else:
                db.execute('INSERT INTO works(media,target,scope,generation,job_id,owner,touched) VALUES (?,?,?,?,?,?,?)',
                           (media, target, scope, generation, job_id, owner, now))

        try:
            self._run(take, create=True)
        except sqlite3.OperationalError as error:
            if not _full(error) or not self._evict():
                raise
            self._run(take, create=True)
        self._sweep()
        return Handle(self, job_id, owner, media, target, scope, generation)

    def discard(self, media, target=None):
        """Remove every generation for the media file, or for one of its targets."""
        _hex(media, 'media')
        targets = TARGETS if target is None else (_target(target),)

        def end(db):
            for item in targets:
                db.execute('DELETE FROM works WHERE media=? AND target=?', (media, item))
        self._run(end)
        self._sweep()

    def discard_all(self):
        """Remove the whole file. Works on a damaged one too, and no handle can write into its successor."""
        with self._locked(create=False) as ready:
            if ready:
                self._erase(self.path)

    def prune(self):
        """Settle every work against the queue and the file journal. Returns counts only: removed, kept and bytes."""
        def settle(db):
            if db.execute('PRAGMA quick_check(1)').fetchone()[0] != 'ok':
                raise Damaged('Utkastlagringen är skadad.')
            now, removed = time.time(), 0
            works = db.execute('SELECT id,job_id,owner,target,touched,generation FROM works').fetchall()
            if works:
                with self._queue() as queue:
                    gone = [(work[0],) for work in works if self._fate(queue, work, now) == 'drop']
                db.executemany('DELETE FROM works WHERE id=?', gone)
                removed = len(gone)
            return removed, len(works) - removed
        removed, kept = self._run(settle, missing=(0, 0))
        self._sweep()
        with self._locked(create=False) as ready:
            if not ready:
                return dict(removed=0, kept=0, bytes=0)
            # A replaced queue has a new identity, and nothing else would ever remove its predecessor's text.
            for name in os.listdir(self.folder):
                path = self.folder / name
                if _FILE.fullmatch(name) and path != self.path and time.time() - os.lstat(path).st_mtime > RETENTION:
                    self._erase(path)
            return dict(removed=removed, kept=kept, bytes=self._used())


class Handle:
    """One run's right to the drafts of one media file and target. Safe to use from several threads."""

    def __init__(self, store, job_id, owner, media, target, scope, generation):
        self.store, self.job_id, self.owner = store, job_id, owner
        self.media, self.target, self.scope, self.generation = media, target, scope, generation

    def _proof(self, key, raw):
        return _hash('draft', SCHEMA, self.store.instance, self.media, self.target, self.scope, key, raw)

    def _work(self, db):
        row = db.execute("""SELECT id FROM works WHERE generation=? AND media=? AND target=? AND scope=?
                            AND job_id=? AND owner=?""", (self.generation, self.media, self.target, self.scope,
                                                          self.job_id, self.owner)).fetchone()
        return row and row[0]

    def _allowed(self):
        with self.store._queue() as queue:
            if not self.store._running(queue, self.job_id, self.owner):
                return False
            if queue.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'").fetchone():
                marker = queue.execute('SELECT value FROM metadata WHERE key=?',
                                       (marker_key(self.job_id, self.target),)).fetchone()
                if marker and marker[0] == 'blocked.' + self.generation:
                    return False
            return True

    def get(self, key):
        """The confirmed answer, or None. An altered record is removed and never returned."""
        _hex(key, 'key')

        def read(db):
            work = self._work(db)
            row = work and db.execute('SELECT text,proof FROM drafts WHERE work=? AND key=?', (work, key)).fetchone()
            if not row or not self._allowed():
                return None
            raw, proof = row
            if isinstance(raw, bytes) and 0 < len(raw) <= MAX_TEXT and proof == self._proof(key, raw):
                with contextlib.suppress(UnicodeDecodeError):
                    return raw.decode('utf-8')
            db.execute('DELETE FROM drafts WHERE work=? AND key=?', (work, key))
            return None
        return self.store._run(read, again=False)

    def put(self, key, text):
        """True only after a durable commit. False when the run is blocked, the text is unfit or the space is used up."""
        _hex(key, 'key')
        if not isinstance(text, str):
            raise ValueError('Utkastet är inte text.')
        raw = text.encode('utf-8')
        if not text.strip() or len(raw) > MAX_TEXT:
            return False

        def write(db):
            work = self._work(db)
            if not work:
                return False
            db.execute('INSERT OR REPLACE INTO drafts(work,key,text,proof) VALUES (?,?,?,?)',
                       (work, key, raw, self._proof(key, raw)))
            db.execute('UPDATE works SET touched=? WHERE id=?', (time.time(), work))
            # Last before the commit. The connection is closed without one when the queue says no.
            if not self._allowed():
                db.execute('ROLLBACK')
                db.execute('BEGIN')
                return False
            return True

        while True:
            try:
                return self.store._run(write, missing=False, again=False)
            except sqlite3.OperationalError as error:
                if not _full(error):
                    raise
            try:
                if not self.store._evict():
                    return False
            except sqlite3.OperationalError as error:
                if _full(error):
                    return False
                raise

    def mark(self, state, *, initial=False, timeout=5):
        """Fence in the queue independently of access to the private draft file."""
        if state not in ('open', 'blocked'):
            raise ValueError('Ogiltigt utkastläge.')
        key = marker_key(self.job_id, self.target)
        with contextlib.closing(sqlite3.connect(self.store.queue_path, timeout=timeout)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            if not job_attempts.owns(db, self.job_id, self.owner):
                raise Refused('Körningen har bytt ägare.')
            value = state + '.' + self.generation
            if initial:
                db.execute('INSERT OR REPLACE INTO metadata(key,value) VALUES (?,?)', (key, value))
            elif not db.execute('UPDATE metadata SET value=? WHERE key=? AND value IN (?,?)',
                                (value, key, 'open.' + self.generation, 'blocked.' + self.generation)).rowcount:
                raise Refused('Utkasten tillhör en annan körning.')

    def discard(self):
        """Automatic cleanup is scoped to one owner and generation. Global removal is explicit."""
        def remove(db):
            work = self._work(db)
            if work:
                with self.store._queue() as queue:
                    if job_attempts.owns(queue, self.job_id, self.owner):
                        db.execute('DELETE FROM works WHERE id=?', (work,))
        self.store._run(remove)
        self.store._sweep()
