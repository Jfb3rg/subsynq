"""Pending local unload survives the worker. No cloud requests or model starts here."""
import contextlib
import hashlib
import json
import sqlite3
import time
import urllib.error
import urllib.request

import strict_json
import translation_recovery as transport

KEY = 'local_engine_pending'
WAITING = 'Väntar på bekräftad avlastning av den lokala översättningsmotorn'
MOVED = ('Motoradressen har ändrats innan avlastningen bekräftades. '
         'Återställ den tidigare adressen tills den lokala motorn är tom')
BUSY = 'Databasen är upptagen. Den lokala motorns spärr kunde inte sparas i tid.'
MESSAGES = {'cleanup': WAITING, 'address': MOVED}      # what waiting() answers -> the queue's text
# The built-in local address (worker.TRANSLATE_URL without an override). Besides the current address, the only one ever asked.
DEFAULT_URL = 'http://translate-engine:11434/api/generate'
BUSY_SECONDS = 30


class EngineHeld(RuntimeError):
    """The unload or its record is unsettled. Nothing may be loaded."""


class StorageBusy(EngineHeld):
    """The database stayed locked for the whole time limit."""


def local(url):
    return url.endswith('/api/generate') and not url.endswith('/ollama/api/generate')


def snapshot(url, model):
    return json.dumps([hashlib.sha256(url.encode()).hexdigest(), model])


def locked(error):
    code = getattr(error, 'sqlite_errorcode', None)
    if code is None:
        return 'locked' in str(error)
    return code & 0xff in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def patiently(action, deadline):
    """Repeat only while another connection holds the database. Every other error passes through at once."""
    last = None
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            raise StorageBusy(BUSY) from last
        try:
            return action(min(.25,left))
        except sqlite3.OperationalError as error:
            if not locked(error):
                raise
            last = error
        time.sleep(max(0,min(.05,deadline-time.monotonic())))


def mark(database, url, model, *, check=None, deadline=None):
    """Must return before anything is sent to the engine; any exception means that nothing may be sent.

    `check()` raises to stop. It runs before every attempt and once more after the record is stored. A stop at that point leaves the
    record: a parallel question may rely on it, and waiting() removes it as soon as the engine is proved empty. `deadline` is an
    absolute time.monotonic() value."""
    if not local(url):
        raise EngineHeld(WAITING)
    if deadline is None:
        deadline = time.monotonic()+BUSY_SECONDS
    value = snapshot(url, model)

    def store(timeout):
        if check:
            check()
        with contextlib.closing(sqlite3.connect(database, timeout=timeout)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            old = db.execute("SELECT value FROM metadata WHERE key=?", (KEY,)).fetchone()
            if old and old[0] != value:
                raise EngineHeld(WAITING)
            if not old:
                db.execute("INSERT INTO metadata(key,value) VALUES (?,?)", (KEY,value))
    patiently(store, deadline)
    if check:
        patiently(lambda timeout: check(), deadline)


def clear(database, url, model, deadline=None):
    """Only after the engine is proved empty. At least a second, also when the unload itself used up the time."""
    def forget(timeout):
        with contextlib.closing(sqlite3.connect(database,timeout=timeout)) as db, db:
            db.execute("DELETE FROM metadata WHERE key=? AND value=?", (KEY,snapshot(url,model)))
    patiently(forget, max(deadline or 0, time.monotonic()+1))


def request(req, deadline):
    try:
        with transport.open_request(req, deadline=deadline) as response:
            return strict_json.loads(response.read(1024*1024))
    except urllib.error.HTTPError as error:
        error.close()
        raise


def resident(url, deadline):
    if not local(url):
        raise EngineHeld(WAITING)
    status = request(url[:-len('generate')]+'ps', deadline)
    models = status.get('models') if isinstance(status,dict) and not status.get('error') else None
    if not isinstance(models,list):
        raise EngineHeld(WAITING)
    return models


def release(database, url, model, deadline):
    if not local(url):
        raise EngineHeld(WAITING)
    req = urllib.request.Request(url, data=json.dumps(dict(model=model,keep_alive=0)).encode(),
                                 headers={'Content-Type':'application/json'})
    reply = request(req, deadline)
    if (not isinstance(reply,dict) or reply.get('error') or reply.get('done') is not True
            or reply.get('done_reason') != 'unload' or reply.get('model') not in (model,model+':latest')):
        raise EngineHeld(WAITING)
    while resident(url,deadline):
        left = deadline - time.monotonic()
        if left <= 0:
            raise EngineHeld(WAITING)
        time.sleep(min(.25,left))
    clear(database,url,model,deadline)
    return reply


def waiting(database, url, job):
    """False when local jobs may start, otherwise a key of MESSAGES. Short idle probes keep deletion and cloud work eligible.

    The record holds only a hash of the address, so it can never name a place to send to. After a change of address, the engine that
    was used is asked only if it is the built-in local one. An empty engine at the new address says nothing about the old one."""
    blocked = 'cleanup'
    try:
        with contextlib.closing(sqlite3.connect(database,timeout=1)) as db:
            row = db.execute("SELECT value FROM metadata WHERE key=?", (KEY,)).fetchone()
        if not row:
            return False
        engine, model = strict_json.loads(row[0])
        if not isinstance(model,str) or not model:
            return blocked
        if snapshot(url,model) != row[0]:
            blocked = 'address'
            url = DEFAULT_URL
            if snapshot(url,model) != row[0]:
                return blocked
        deadline = time.monotonic()+2
        loaded = resident(url,deadline)
        if not loaded:
            clear(database,url,model,deadline)
        elif len(loaded)==1 and isinstance(loaded[0],dict) and (
                loaded[0].get('model') or loaded[0].get('name')) in (model,model+':latest'):
            release(database,url,model,deadline)
        else:
            return blocked
        job.cleanup_pending = None
        return False
    except Exception:
        return blocked
