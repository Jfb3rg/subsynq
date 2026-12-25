import secrets

LIMIT = 1
# An interrupted removal is not a re-run. Its own journal already says what remains to be done.
RUNNING = ('transcribing', 'translating', 'verifying', 'writing', 'restarting')
FINAL = ('completed', 'cancelled', 'failed', 'quality_failed', 'deleted')
STOPPED = 'Workern avbröts två gånger under samma jobb. Automatisk omkörning stoppad.'


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS subtitle_attempts (
        job_id INTEGER PRIMARY KEY, attempt INTEGER NOT NULL DEFAULT 0, owner TEXT,
        interruptions INTEGER NOT NULL DEFAULT 0)""")


def claim(db, job_id):
    initialize(db)
    owner = secrets.token_hex(12)
    db.execute('INSERT OR IGNORE INTO subtitle_attempts(job_id) VALUES (?)', (job_id,))
    db.execute('UPDATE subtitle_attempts SET attempt=attempt+1,owner=? WHERE job_id=?', (owner, job_id))
    return owner


def owns(db, job_id, owner):
    row = db.execute('SELECT owner FROM subtitle_attempts WHERE job_id=?', (job_id,)).fetchone()
    return bool(row) and row[0] == owner


def stop_repeated(db, now, deferred=()):
    initialize(db)
    marks = ','.join('?' * len(RUNNING))
    rows = db.execute(f"""SELECT j.id,j.status,COALESCE(a.interruptions,0) FROM subtitle_jobs j
                          LEFT JOIN subtitle_attempts a ON a.job_id=j.id WHERE j.status IN ({marks})""", RUNNING).fetchall()
    stopped = []
    for job_id, status, count in rows:
        if job_id in deferred:
            continue
        db.execute('INSERT OR IGNORE INTO subtitle_attempts(job_id) VALUES (?)', (job_id,))
        db.execute('UPDATE subtitle_attempts SET interruptions=interruptions+1,owner=NULL WHERE job_id=?', (job_id,))
        if count >= LIMIT:
            db.execute("UPDATE subtitle_jobs SET status='failed',progress=0,message=?,updated_at=? WHERE id=? AND status=?",
                       (STOPPED, now, job_id, status))
            stopped.append(job_id)
    return stopped
