from contextlib import closing
import errno
import http.client
import secrets
import socket
import sqlite3
import ssl
import urllib.error

MAX_EXTRA = 24
MAX_ROW = 4
EXTRA_KEY = ('*', -1)


class ComparisonUnavailable(RuntimeError):
    pass


class DeliveryUncertain(ComparisonUnavailable):
    """The engine may have received the question. It is not sent again; the current text stays."""


class RecoverableTransport(ComparisonUnavailable):
    """The question provably never left, or the model process ended. A new, separately charged attempt may solve it."""

    def __init__(self, message, pause=2):
        super().__init__(message)
        self.pause = pause


class BudgetRefused(ComparisonUnavailable):
    pass


class AnswerCutOff(ComparisonUnavailable):
    pass


class OwnerLost(RuntimeError):
    pass


def connection_lost(error):
    """True only for a known, passing connection failure. Certificates and anything unknown are not.

    It says nothing about whether the question was received: translation_recovery.may_resend decides that."""
    seen, queue = [], [error]
    while queue:
        item = queue.pop()
        if not isinstance(item, BaseException) or any(item is known for known in seen):
            continue
        seen.append(item)
        queue += [getattr(item, 'reason', None), item.__cause__, item.__context__]
    if any(isinstance(item, ssl.SSLError) for item in seen):
        return False
    cause = error.reason if isinstance(error, urllib.error.URLError) else error
    return (isinstance(cause, (ConnectionError, http.client.IncompleteRead, socket.gaierror))
            or isinstance(cause, OSError) and cause.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN, errno.EHOSTDOWN))


def _begin(db):
    db.execute("BEGIN IMMEDIATE")
    db.execute("""CREATE TABLE IF NOT EXISTS comparison_calls_v1 (
        job INTEGER, target TEXT, row_id INTEGER, calls INTEGER NOT NULL,
        PRIMARY KEY(job,target,row_id))""")
    db.execute("""CREATE TABLE IF NOT EXISTS comparison_reserved_v1 (
        token TEXT, job INTEGER, owner TEXT NOT NULL, target TEXT, row_id INTEGER, places INTEGER NOT NULL,
        PRIMARY KEY(token,target,row_id))""")


def _check_owner(db, job, owner):
    if not owner or not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='subtitle_attempts'").fetchone():
        return
    row = db.execute('SELECT owner FROM subtitle_attempts WHERE job_id=?', (job,)).fetchone()
    if not row or row[0] != owner:
        raise OwnerLost('Jobbet har tagits över av ett senare försök')


def _room(db, job, keys, needed):
    for key in keys:
        used = db.execute("SELECT calls FROM comparison_calls_v1 WHERE job=? AND target=? AND row_id=?", (job, *key)).fetchone()
        counts = [used[0] if used else 0] + [row[0] for row in db.execute(
            "SELECT places FROM comparison_reserved_v1 WHERE job=? AND target=? AND row_id=?", (job, *key))]
        if (any(type(n) is not int or n < 0 for n in counts)
                or sum(counts) + needed > (MAX_EXTRA if key == EXTRA_KEY else MAX_ROW)):
            return False
    return True


def _spend(db, job, keys):
    db.executemany("""INSERT INTO comparison_calls_v1 VALUES (?,?,?,1)
        ON CONFLICT(job,target,row_id) DO UPDATE SET calls=calls+1""", [(job, *key) for key in keys])


def charge(path, job, target, ids, *, extra, needed=1):
    if not ids or needed not in (1, 2):
        return False
    try:
        with closing(sqlite3.connect(path, timeout=3)) as db, db:
            _begin(db)

            keys = [(target, i) for i in set(ids)] + ([EXTRA_KEY] if extra else [])
            if not _room(db, job, keys, needed):
                return False
            _spend(db, job, keys)
            return True
    except sqlite3.Error:
        return False


def reserve(path, job, target, ids, *, extra=False, needed=2, owner=''):
    ids = set(ids)
    if not ids or any(type(i) is not int for i in ids) or target == EXTRA_KEY[0] or needed not in (1, 2):
        return None
    ticket = Reservation(path, job, target, ids, owner)
    return ticket if ticket.extend(needed, extra=extra) else None


class Reservation:

    def __init__(self, path, job, target, ids, owner=''):
        self.path, self.job, self.owner = path, job, owner or ''
        self.rows = [(target, i) for i in sorted(ids)]
        self.token = secrets.token_hex(12)
        self.base = self.extra = self.spent = 0

    @property
    def left(self):
        return self.base + self.extra

    def extend(self, count=1, *, extra=True):
        keys = self.rows + ([EXTRA_KEY] if extra else [])
        try:
            with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
                _begin(db)
                _check_owner(db, self.job, self.owner)
                if self.owner:
                    # An earlier attempt cannot send on these any more: spending needs the reservation to exist.
                    db.execute('DELETE FROM comparison_reserved_v1 WHERE job=? AND owner<>?', (self.job, self.owner))
                if not _room(db, self.job, keys, count):
                    return False
                db.executemany("""INSERT INTO comparison_reserved_v1 VALUES (?,?,?,?,?,?)
                    ON CONFLICT(token,target,row_id) DO UPDATE SET places=places+excluded.places""",
                               [(self.token, self.job, self.owner, *key, count) for key in keys])
        except sqlite3.Error:
            return False
        if extra:
            self.extra += count
        else:
            self.base += count
        return True

    def spend(self):
        if not self.left:
            raise BudgetRefused('Jämförelsen saknar reserverad plats.')
        extra = self.extra > 0
        keys = self.rows + ([EXTRA_KEY] if extra else [])
        try:
            with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
                _begin(db)
                _check_owner(db, self.job, self.owner)
                for key in keys:
                    if db.execute("""UPDATE comparison_reserved_v1 SET places=places-1
                                     WHERE token=? AND target=? AND row_id=? AND places>0""", (self.token, *key)).rowcount != 1:
                        raise BudgetRefused('Jämförelsens reservation finns inte kvar.')
                _spend(db, self.job, keys)
        except sqlite3.Error as error:
            raise BudgetRefused('Jämförelsens räknare kunde inte uppdateras.') from error
        if extra:
            self.extra -= 1
        else:
            self.base -= 1
        self.spent += 1

    def release(self):
        self.base = self.extra = 0
        try:
            with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
                db.execute('DELETE FROM comparison_reserved_v1 WHERE token=?', (self.token,))
        except sqlite3.Error:
            pass


def source_ids(rows):
    import hashlib
    ids = set()
    for row in rows:
        ids.add(row['id'])
        for parent in row.get('reading_parents') or ():
            if type(parent) is int and parent >= 0:
                ids.add(parent)
            elif isinstance(parent,str) and parent:
                ids.add(-2-int(hashlib.sha256(parent.encode()).hexdigest()[:15],16))
            else:
                return set()
    return ids
