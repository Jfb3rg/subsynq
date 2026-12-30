"""Persistent subtitle job queue shared by the read-only web UI and AI worker."""
import json
import hashlib
import subtitle_publication as publication
import track_choice
import os
import secrets
import sqlite3
import contextlib
from datetime import datetime, timezone
from pathlib import Path
from file_generation import content_proof, same_generation
from subtitle_paths import ambiguous_target, existing_targets, is_target, subtitle_candidates  # noqa: F401 - re-exported

ACTIVE = ("queued", "transcribing", "translating", "verifying", "writing",
          "cancel_requested", "delete_queued", "deleting", "restart_queued", "restarting")

CANCELLABLE_WAITING = ("queued", "restart_queued", "delete_queued")
CANCELLABLE_RUNNING = ("transcribing", "translating", "verifying", "writing")
CANCELLABLE = CANCELLABLE_WAITING + CANCELLABLE_RUNNING


def now():
    return datetime.now(timezone.utc).isoformat()


def initialize_jobs(database):
    with contextlib.closing(sqlite3.connect(database)) as connection, connection as db:
        db.execute("""CREATE TABLE IF NOT EXISTS subtitle_jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            media_path TEXT NOT NULL,
            media_name TEXT NOT NULL,
            status TEXT NOT NULL,
            progress INTEGER NOT NULL DEFAULT 0,
            message TEXT NOT NULL DEFAULT '',
            output_path TEXT,
            hardware TEXT,
            model TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )""")
        publication.initialize(db)
        existing = {row[1] for row in db.execute("PRAGMA table_info(subtitle_jobs)")}
        # The fingerprint the media file had when THIS job wrote its subtitle --
        # compared against a later library scan's own size/mtime to detect a
        # replaced/re-encoded file still sitting under the same filename.
        for column in ("media_size_bytes", "media_mtime_ns"):
            if column not in existing:
                db.execute(f"ALTER TABLE subtitle_jobs ADD COLUMN {column} INTEGER")
        # Set only while a real, billable cloud-GPU instance is rented for
        # this job -- lets a restarted worker find and destroy any instance
        # left running by a crash mid-job, instead of leaking cost forever.
        if "cloud_instance_id" not in existing:
            db.execute("ALTER TABLE subtitle_jobs ADD COLUMN cloud_instance_id INTEGER")
        # The audio track (ffprobe stream index) the user picked by hand; NULL = the worker chooses (English first).
        if "audio_track" not in existing:
            db.execute("ALTER TABLE subtitle_jobs ADD COLUMN audio_track INTEGER")
        if 'execution_mode' not in existing:
            db.execute('ALTER TABLE subtitle_jobs ADD COLUMN execution_mode TEXT')
        db.execute("CREATE INDEX IF NOT EXISTS subtitle_jobs_media_id ON subtitle_jobs(media_path, id)")
        # Recreate it because SQLite cannot alter an index predicate in place.
        db.execute("DROP INDEX IF EXISTS one_active_subtitle_job")
        db.execute("""CREATE UNIQUE INDEX one_active_subtitle_job
                    ON subtitle_jobs(media_path)
                    WHERE status IN ('queued','transcribing','translating','verifying','writing',
                                     'cancel_requested','delete_queued','deleting',
                                     'restart_queued','restarting')""")


def track_video(media_path):
    try:
        return publication.video_id(Path(media_path))
    except (OSError, ValueError):
        return None


def enqueue_job(database, media_path, media_name, audio_track=None, *, origin='manual', expected_video=None, ignore_existing=False, scanned_item=None, shown=None):
    media_path = str(media_path)
    stamp = now()
    try:
        with contextlib.closing(sqlite3.connect(database, timeout=5)) as connection, connection as db:
            db.execute("BEGIN IMMEDIATE")
            publication.confirm_view(media_path, shown)
            publication.ensure_settled(db, media_path)
            automatic = origin in ('scan', 'webhook')
            if automatic:
                settings = dict(db.execute("SELECT key,value FROM metadata WHERE key IN ('auto_start_jobs','ignore_existing_subtitle')"))
                if settings.get('auto_start_jobs') != '1':
                    raise ValueError('Automatisk jobbstart är avstängd.')
                if ignore_existing and settings.get('ignore_existing_subtitle') != '1':
                    raise ValueError('Inställningen för befintliga undertexter har ändrats.')
                version = publication.video_id(Path(media_path))
                if not ignore_existing:
                    from library import refresh_external_tracks, needs_swedish_subtitle
                    item = refresh_external_tracks(scanned_item or {'path': str(media_path)})
                    if not needs_swedish_subtitle(item):
                        raise ValueError('Filen har redan en svensk undertext.')
                previous = db.execute("""SELECT i.video,p.proof FROM subtitle_jobs j LEFT JOIN subtitle_intents i ON j.id=i.job_id
                                         LEFT JOIN subtitle_proofs p ON p.job_id=j.id
                                         WHERE j.media_path=? AND NOT (j.status='deleted' AND i.origin IS 'delete' AND i.video IS NULL)""", (media_path,))

                previous = previous.fetchall()
                current_proof = content_proof(media_path) if previous else None
                if any(not old or same_generation(old, version, proof, current_proof) is not False
                       for old, proof in previous):
                    raise ValueError('Videon har redan ett tidigare försök. Starta manuellt för att försöka igen.')
                if existing_targets(media_path):
                    raise ValueError('En AI-undertext finns redan för filen.')
            if expected_video and ambiguous_target(media_path):
                raise ValueError('Flera videor delar undertextens filnamn.')
            execution_mode = None
            if os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard':
                from job_execution import read_mode
                execution_mode = read_mode(db)
            wanted_track = None
            if origin == 'retry':
                audio_track, wanted_track = track_choice.inherited(db, media_path, track_video(media_path))
            elif audio_track is not None and scanned_item:
                tracks = (scanned_item.get('probe') or {}).get('audio') or ()
                picked = next((t for t in tracks if t.get('index') == audio_track), None)
                if picked:
                    wanted_track = track_choice.identity(picked)
            cursor = db.execute(
                "INSERT INTO subtitle_jobs(media_path,media_name,status,progress,message,created_at,updated_at,"
                "audio_track,execution_mode) VALUES (?,?, 'queued',0,'Väntar på AI-worker',?,?,?,?)",
                (media_path, media_name, stamp, stamp, audio_track, execution_mode),
            )
            publication.remember(db, cursor.lastrowid, media_path, origin)
            publication.confirm_view(media_path, shown)
            track_choice.request(db, cursor.lastrowid, wanted_track)
            if automatic:
                snapshot = {'ignore': bool(ignore_existing),
                            'versions': (scanned_item or {}).get('sidecar_versions', {})}
                db.execute('UPDATE subtitle_intents SET auto_tracks=? WHERE job_id=?',
                           (json.dumps(snapshot), cursor.lastrowid))
            if expected_video or automatic:
                queued = db.execute('SELECT video FROM subtitle_intents WHERE job_id=?', (cursor.lastrowid,)).fetchone()[0]
                if (expected_video and queued != expected_video) or (automatic and queued != version):
                    raise ValueError('Videon har ändrats. Skanna om biblioteket.')
            return cursor.lastrowid
    except sqlite3.IntegrityError as error:
        raise ValueError("Ett jobb för avsnittet är redan köat eller arbetar.") from error


def enqueue_delete(database, media_path, media_name, subtitle_path):
    stamp = now()
    try:
        with contextlib.closing(sqlite3.connect(database, timeout=5)) as connection, connection as db:
            cursor = db.execute(
                "INSERT INTO subtitle_jobs(media_path,media_name,status,progress,message,output_path,created_at,updated_at) "
                "VALUES (?,?, 'delete_queued',0,'Väntar på säker borttagning',?,?,?)",
                (media_path, media_name, subtitle_path, stamp, stamp),
            )
            publication.ensure_settled(db, media_path)
            media, target = Path(media_path), Path(subtitle_path)
            if not is_target(target, media) or target.is_symlink():
                raise ValueError("Ogiltigt mål för borttagning.")
            if media.exists() and target.exists():
                version = deletion_version(media, target, publication.video_id(media), publication.video_id(target),
                                           media.lstat().st_ctime_ns, target.lstat().st_ctime_ns,
                                           publication.digest(target), publication.content_proof(media))
            else:
                version = None
            publication.remember(db, cursor.lastrowid, media_path, 'delete', subtitle_path)
            db.execute('UPDATE subtitle_intents SET delete_version=? WHERE job_id=?', (version, cursor.lastrowid))
            return cursor.lastrowid
    except sqlite3.IntegrityError as error:
        raise ValueError("Ett jobb för avsnittet är redan köat eller arbetar.") from error


MEDIA_ROOTS = (Path('/tv'), Path('/movies'), Path('/extra'))


def deletion_version(media, target, video, subtitle, video_ctime, subtitle_ctime, digest, proof):
    if not video or not proof or not subtitle or video_ctime is None or subtitle_ctime is None or not digest:
        return ''
    pair = json.dumps(['delete.v2', str(media), str(target), video, subtitle, video_ctime, subtitle_ctime, digest, proof])
    return hashlib.sha256(pair.encode()).hexdigest()


ALREADY_GONE = 'Undertexten saknades redan. Ingen fil togs bort.'


def remove_with_journal(db, media, target, video, subtitle, digest, directory, *, proof, change_times=None, job_id=None, name=''):
    held = media.parent / ('.subsynq-delete-' + secrets.token_hex(8)) / 'subtitle'
    removal = publication.plan_removal(db, media, target, held, video, digest, job_id, name or media.name, proof)
    db.commit()
    db.execute('BEGIN IMMEDIATE')

    def moved():

        db.execute('UPDATE subtitle_removals SET moved=1 WHERE id=?', (removal,))
        db.commit()
        db.execute('BEGIN IMMEDIATE')
    try:
        _remove_confirmed(media, target, video, subtitle, digest, directory, proof=proof, change_times=change_times,
                          private=held.parent, moved=moved)
    except Exception as error:
        row = db.execute('SELECT * FROM subtitle_removals WHERE id=?', (removal,)).fetchone()
        state = None
        with contextlib.suppress(OSError):      # storage is away: startup or the scan loop settles it later
            state = publication._settle_removal(db, row, now(), live=True)
        db.commit()
        if state == 'absent':
            raise publication.AlreadyGone(ALREADY_GONE) from error
        raise
    db.execute("UPDATE subtitle_removals SET state='done' WHERE id=?", (removal,))
    return removal


def _remove_confirmed(media, target, video, subtitle, digest, directory, *, proof, change_times=None, private=None, moved=None):


    if (not proof or publication.content_proof(media) != proof
            or ambiguous_target(media) or publication.video_id(media) != video or publication.video_id(target) != subtitle
            or (change_times and (media.lstat().st_ctime_ns, target.lstat().st_ctime_ns) != change_times)):
        raise publication.ViewChanged('Videon eller undertexten ändrades. Läs in biblioteket igen.')
    private = private or media.parent / ('.subsynq-delete-' + secrets.token_hex(8))
    private.mkdir(mode=0o700)
    held = private / 'subtitle'
    try:
        target.rename(held)
        try:
            if (publication.video_id(held) != subtitle or publication.digest(held) != digest
                    or publication.video_id(media) != video or ambiguous_target(media)
                    or publication.content_proof(media) != proof
                    or (change_times and media.lstat().st_ctime_ns != change_times[0])):
                raise publication.ViewChanged('Filbyte under borttagningen. Ingen undertext raderades.')
            publication._sync_parent(held)
            if moved:
                moved()
            held.unlink()
        except Exception:
            # If the video changed, leave the held text to the journal. Putting
            # it beside a replacement would bind it to a different film.
            if publication.content_proof(media) != proof or publication.video_id(media) != video:
                raise
            # Never replace a third party's new file when returning a displaced file.
            try:
                publication._swap(held, target, False)
            except OSError as error:
                raise ValueError(f'Filkonflikt. Kontrollera bevarad fil i {private.name}.') from error
            raise
    finally:
        with contextlib.suppress(OSError):
            private.rmdir()
    os.fsync(directory)


def delete_subtitle_now(database, media_path, media_name, subtitle_path, roots=MEDIA_ROOTS, *, confirmed=None):
    media = Path(media_path).resolve()
    if not any(media.is_relative_to(root) for root in roots) or Path(media_path).is_symlink():
        raise ValueError('Borttagningen avvisades: videon ligger utanför de anslutna biblioteken.')
    if not media.is_file():

        raise publication.ViewChanged('Videon kunde inte bekräftas. Ingen undertext togs bort.')
    if ambiguous_target(media):
        raise ValueError('Flera videor delar undertextens filnamn.')
    requested = Path(subtitle_path or '')
    if not is_target(requested, media):
        raise ValueError('Borttagningen avvisades: filnamnet är inte en SubSynq-undertext.')
    if requested.is_symlink():
        raise ValueError('Borttagningen avvisades: symboliska länkar är inte tillåtna.')
    stamp = now()
    video = publication.video_id(media)
    subtitle = publication.video_id(requested) if os.path.lexists(requested) else None
    times = (media.lstat().st_ctime_ns, requested.lstat().st_ctime_ns) if subtitle else None
    digest = publication.digest(requested) if subtitle else None
    proof = publication.content_proof(media)
    if not proof or (subtitle and confirmed is not None and
            deletion_version(media, requested, video, subtitle, *times, digest, proof) not in confirmed):
        raise publication.ViewChanged('Videon eller undertexten ändrades. Läs in biblioteket igen.')
    with publication.locked(media.parent) as directory, publication.connection(database) as db:
        db.execute("BEGIN IMMEDIATE")
        publication.ensure_settled(db, media)
        if db.execute("SELECT 1 FROM subtitle_jobs WHERE media_path=? AND status IN (" +
                      ",".join("?" for _ in ACTIVE) + ")", (str(media_path), *ACTIVE)).fetchone():
            raise ValueError("Ett jobb för videon pågår.")
        if subtitle:
            if requested.is_symlink() or not digest:
                raise ValueError('Borttagningen avvisades. Filen har ändrats.')
        elif os.path.lexists(requested):
            raise ValueError('En ny undertext har tillkommit.')
        if not subtitle:
            if confirmed is not None and not _confirmed_absent(db, media_path, requested, video,
                                                               media.lstat().st_ctime_ns, proof, confirmed):
                raise publication.ViewChanged('Videon eller undertexten ändrades. Läs in biblioteket igen.')
            publication.forget_target(db, media_path, requested.name)
            return None
        try:
            removal = remove_with_journal(db, media, requested, video, subtitle, digest, directory,
                                          proof=proof, change_times=times, name=media_name)
        except publication.AlreadyGone:
            return None
        publication.forget_target(db, media_path, requested.name)
        cursor = db.execute(
            "INSERT INTO subtitle_jobs(media_path,media_name,status,progress,message,output_path,created_at,updated_at) "
            "VALUES (?,?,'deleted',100,'AI-undertexten är borttagen',?,?,?)", (str(media_path), media_name, str(subtitle_path), stamp, stamp))
        db.execute("INSERT INTO subtitle_intents(job_id,origin,video) VALUES (?,'delete',?)",
                   (cursor.lastrowid, video))
        db.execute('UPDATE subtitle_removals SET job_id=? WHERE id=?', (cursor.lastrowid, removal))
        return cursor.lastrowid


def _confirmed_absent(db, media_path, requested, video, video_ctime, proof, confirmed):
    saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
    item = next((item for item in (json.loads(saved[0]).get('items', []) if saved else ())
                 if item.get('path') == str(media_path)), None)
    if not item or existing_targets(media_path):
        return False
    if (item.get('video_id'), item.get('video_ctime_ns'), item.get('content_proof')) != (video, video_ctime, proof):
        return False
    entry = item.get('sidecar_versions', {}).get(requested.name, {})
    shown = deletion_version(media_path, requested, video, entry.get('file'), video_ctime, entry.get('ctime_ns'),
                             entry.get('sha256'), proof)
    return bool(shown) and shown in confirmed


def enqueue_restart(database, media_path, media_name, subtitle_path, *, shown=None):
    media_path = str(media_path)
    stamp = now()
    try:
        with contextlib.closing(sqlite3.connect(database, timeout=5)) as connection, connection as db:
            db.execute("BEGIN IMMEDIATE")
            execution_mode = None
            if os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard':
                from job_execution import read_mode
                execution_mode = read_mode(db)
            publication.confirm_view(media_path, shown)
            if shown is not None and len(existing_targets(media_path)) > 1:
                raise ValueError('Flera AI-undertexter finns för videon. Behåll en av dem innan filen körs om.')
            publication.ensure_settled(db, media_path)

            audio_track, wanted_track = track_choice.inherited(db, media_path, track_video(media_path))
            cursor = db.execute(
                "INSERT INTO subtitle_jobs(media_path,media_name,status,progress,message,output_path,created_at,"
                "updated_at,audio_track,execution_mode) "
                "VALUES (?,?, 'restart_queued',0,'Omkörning köad · befintlig text sparas tills den nya är klar',?,?,?,?,?)",
                (media_path, media_name, subtitle_path, stamp, stamp, audio_track, execution_mode),
            )
            publication.remember(db, cursor.lastrowid, media_path, 'restart', subtitle_path)
            publication.confirm_view(media_path, shown)      # nothing changed while the approval was read
            track_choice.request(db, cursor.lastrowid, wanted_track)
            return cursor.lastrowid
    except sqlite3.IntegrityError as error:
        raise ValueError("Ett jobb för avsnittet är redan köat eller arbetar.") from error


def request_cancel(database, job_id, media_path):
    stamp = now()
    with contextlib.closing(sqlite3.connect(database, timeout=5)) as connection, connection as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT status FROM subtitle_jobs WHERE id=? AND media_path=?",
                         (job_id, media_path)).fetchone()
        if not row or row[0] not in CANCELLABLE:
            raise ValueError('Jobbet arbetar inte längre och kan därför inte avbrytas.')
        status = 'cancelled' if row[0] in CANCELLABLE_WAITING else 'cancel_requested'
        message = ('Avbruten innan bearbetningen startade' if status == 'cancelled'
                   else 'Avbryter efter den pågående AI-delen · färdiga undertexter behålls')
        db.execute("UPDATE subtitle_jobs SET status=?,message=?,updated_at=? WHERE id=?",
                   (status, message, stamp, job_id))
    return status


def recent_events(database, page=1, per_page=5):
    page = max(1, page)
    with contextlib.closing(sqlite3.connect(database, timeout=5)) as connection, connection as db:
        db.row_factory = sqlite3.Row
        total = db.execute("SELECT COUNT(*) FROM subtitle_jobs").fetchone()[0]
        total_pages = max(1, (total + per_page - 1) // per_page)
        page = min(page, total_pages)
        rows = db.execute(
            "SELECT * FROM subtitle_jobs ORDER BY updated_at DESC LIMIT ? OFFSET ?",
            (per_page, (page - 1) * per_page))
        return [dict(row) for row in rows], page, total_pages


def latest_events(database, limit=30):
    with contextlib.closing(sqlite3.connect(database, timeout=5)) as connection, connection as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            "SELECT id,media_name,status,message,updated_at FROM subtitle_jobs "
            "ORDER BY updated_at DESC LIMIT ?", (limit,))
        return [dict(row) for row in rows]


def latest_jobs(database):
    with contextlib.closing(sqlite3.connect(database, timeout=5)) as connection, connection as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""SELECT j.*, i.video AS queued_video, p.proof AS queued_proof FROM subtitle_jobs j
            LEFT JOIN subtitle_intents i ON i.job_id=j.id LEFT JOIN subtitle_proofs p ON p.job_id=j.id JOIN (
            SELECT media_path, MAX(id) id FROM subtitle_jobs GROUP BY media_path
        ) latest ON latest.id=j.id""")
        return {row["media_path"]: dict(row) for row in rows}
