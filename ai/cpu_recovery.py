import sqlite3
from contextlib import closing, suppress

PREFIX = 'cpu_recovery_state.'
UNMARKED = """NOT EXISTS (SELECT 1 FROM metadata
              WHERE key='cpu_recovery_state.' || subtitle_jobs.id)"""


def marked(db, job_id):
    return db.execute('SELECT value FROM metadata WHERE key=?', (PREFIX + str(job_id),)).fetchone()


def start(database, job_id):
    with closing(sqlite3.connect(database, timeout=10)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        if not db.execute("""SELECT 1 FROM subtitle_jobs WHERE id=? AND status='transcribing'
                             AND cloud_instance_id IS NULL""", (job_id,)).fetchone():
            return None
        row = marked(db, job_id)
        if row and row[0] != 'cpu.v1.2':
            raise RuntimeError('Ogiltig återstartsmarkering för CPU-jobbet.')
        if not row:
            db.execute('INSERT INTO metadata(key,value) VALUES (?,?)', (PREFIX + str(job_id), 'cpu.v1.1'))
        return 2 if row else 1


def prune(db):
    db.execute("""DELETE FROM metadata WHERE key GLOB 'cpu_recovery_state.[0-9]*'
                  AND NOT EXISTS (SELECT 1 FROM subtitle_jobs j
                  WHERE 'cpu_recovery_state.' || j.id=metadata.key
                  AND j.status IN ('queued','transcribing','translating','verifying','writing','cancel_requested'))""")


def recover(db, now, deferred=()):
    rows = db.execute("""SELECT j.id,j.status,m.value FROM subtitle_jobs j JOIN metadata m
                         ON m.key='cpu_recovery_state.' || j.id WHERE j.cloud_instance_id IS NULL
                         AND j.status IN ('transcribing','translating','verifying','writing')""").fetchall()
    for job_id, status, marker in rows:
        if job_id in deferred:
            continue
        result = 'failed'
        if status == 'writing':
            note = 'Workern avbröts när undertexten sparades. Kontrollera filen innan du kör igen.'
        elif marker == 'cpu.v1.1':
            db.execute('UPDATE metadata SET value=? WHERE key=?', ('cpu.v1.2', PREFIX + str(job_id)))
            result = 'queued'
            note = 'Workern startade om. Ett sista automatiskt försök på CPU återstår.'
        elif marker == 'cpu.v1.2':
            note = 'Workern avbröts två gånger under samma jobb. Automatisk omkörning stoppad.'
        else:
            note = 'Ogiltig återstartsmarkering. Automatisk omkörning stoppad.'
        db.execute('UPDATE subtitle_jobs SET status=?,progress=0,message=?,updated_at=? WHERE id=? AND status=?',
                   (result, note, now, job_id, status))
    prune(db)



def clear_finished(database, job_id):
    # A crash here is harmless. Startup prunes any stale terminal markers.
    with suppress(sqlite3.Error), closing(sqlite3.connect(database, timeout=1)) as db, db:
        db.execute("""DELETE FROM metadata WHERE key=? AND EXISTS
                      (SELECT 1 FROM subtitle_jobs WHERE id=? AND status IN
                       ('failed','completed','cancelled','quality_failed'))""", (PREFIX + str(job_id), job_id))
