import json
import contextlib
import sqlite3

KEY = 'job_history_hidden_ids'
MAXIMUM = 5000


def hidden_ids(database):
    try:
        with contextlib.closing(sqlite3.connect(database, timeout=5)) as connection, connection as db:
            row = db.execute('SELECT value FROM metadata WHERE key=?', (KEY,)).fetchone()
        values = json.loads(row[0]) if row else []
    except (sqlite3.Error, ValueError, TypeError):
        return frozenset()
    return frozenset(v for v in values if isinstance(v, int) and not isinstance(v, bool)) if isinstance(values, list) else frozenset()


def hide(database, job_ids):
    ids = sorted(set(hidden_ids(database)) | {int(i) for i in job_ids})[-MAXIMUM:]
    with contextlib.closing(sqlite3.connect(database, timeout=5)) as connection, connection as db:
        db.execute('INSERT OR REPLACE INTO metadata VALUES (?, ?)', (KEY, json.dumps(ids)))


def show_all(database):
    with contextlib.closing(sqlite3.connect(database, timeout=5)) as connection, connection as db:
        db.execute('DELETE FROM metadata WHERE key=?', (KEY,))
