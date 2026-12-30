import contextlib
import json
import sqlite3

from file_generation import content_proof, same_generation
from subtitle_publication import proof_of
from audio_tracks import SIDE_TRACK_WORDS, is_side_track, tag_code

SCHEMA = 1
DESCRIPTION_WORDS = ('descri', 'deskription', 'syntolk')
MANUAL = ('manual', 'manual_identity')


def role(track):
    title = str(track.get('title') or '').casefold()
    words = [word for word in SIDE_TRACK_WORDS if word in title]
    if track.get('visual_impaired') or any(d in word for word in words for d in DESCRIPTION_WORDS):
        return 'description'
    if track.get('commentary') or any(word.startswith(('comment', 'kommentar')) for word in words):
        return 'commentary'
    return 'side' if is_side_track(track) else 'dialogue'


def identity(track):
    return {'index': track['index'], 'language': tag_code(track.get('language')), 'role': role(track),
            'channels': track.get('channels'), 'channel_layout': track.get('channel_layout'),
            'title': track.get('title') or ''}


def identify(tracks, wanted):
    if not isinstance(wanted, dict) or not wanted.get('language') or not wanted.get('role'):
        return None
    found = [t for t in tracks if tag_code(t.get('language')) == wanted['language'] and role(t) == wanted['role']]
    for key in ('channels', 'channel_layout', 'title'):
        if len(found) < 2:
            break
        same = [t for t in found if (t.get(key) or '') == (wanted.get(key) or '')]
        found = same or found
    return found[0] if len(found) == 1 else None


def _table(db):
    db.execute("""CREATE TABLE IF NOT EXISTS audio_choices (
        job_id INTEGER PRIMARY KEY, schema INTEGER NOT NULL, video TEXT, data TEXT NOT NULL)""")


def _load(db, job_id, *, strict=False):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='audio_choices'").fetchone():
        return {}
    row = db.execute('SELECT schema,data FROM audio_choices WHERE job_id=?', (job_id,)).fetchone()
    try:
        data = json.loads(row[1]) if row and row[0] == SCHEMA else {}
    except (TypeError, ValueError):
        data = {}
    if strict and row and (not isinstance(data, dict) or not data or
                           ('wanted' in data and data['wanted'] is not None and
                            (not isinstance(data['wanted'], dict) or not data['wanted'].get('role')
                             or not data['wanted'].get('language')))):
        raise ValueError('Det sparade ljudspårsvalet kan inte läsas.')
    return data if isinstance(data, dict) else {}


def _save(db, job_id, video, data):
    _table(db)
    db.execute('INSERT OR REPLACE INTO audio_choices(job_id,schema,video,data) VALUES (?,?,?,?)',
               (job_id, SCHEMA, video, json.dumps(data, ensure_ascii=False)))


def inherited(db, media_path, video):
    earlier = db.execute("""SELECT j.id, j.audio_track, i.video FROM subtitle_jobs j
                            LEFT JOIN subtitle_intents i ON i.job_id=j.id
                            WHERE j.media_path=? AND COALESCE(i.origin,'')!='delete'
                            ORDER BY j.id DESC LIMIT 1""", (str(media_path),)).fetchone()
    if not earlier:
        return None, None
    job_id, index, old = earlier[0], earlier[1], earlier[2]
    wanted = _load(db, job_id).get('wanted')
    if index is not None and _same_film(db, job_id, media_path, old, video):
        return index, wanted
    return None, wanted


def _same_film(db, job_id, media_path, old, video):
    earlier = proof_of(db, job_id)
    current = content_proof(media_path) if earlier and video else None
    return bool(current) and current == earlier and same_generation(old, video, earlier, current) is True


def request(db, job_id, wanted, video=None):
    if wanted:
        _save(db, job_id, video, {'wanted': wanted})


def requested(database, job_id):
    with contextlib.closing(sqlite3.connect(f'file:{database}?mode=ro', uri=True, timeout=5)) as db:
        return _load(db, job_id, strict=True).get('wanted')


def record(database, job_id, choice, video):
    known = choice.get('identity')
    if not known:
        return False
    try:
        with contextlib.closing(sqlite3.connect(f'file:{database}?mode=rw', uri=True, timeout=5)) as db, db:
            wanted = known if choice['method'] in MANUAL else _load(db, job_id).get('wanted')
            _save(db, job_id, video, {'track': known, 'method': choice['method'],
                                      **({'wanted': wanted} if wanted else {})})
        return True
    except (sqlite3.Error, OSError, TypeError):
        return False
