import contextlib
import sqlite3
from html import escape

MODES = {'auto': 'Automatiskt', 'cpu': 'CPU', 'local-gpu': 'Lokal GPU', 'cloud-gpu': 'Moln-GPU'}
KEY = 'job_execution_mode'


def validate(mode):
    if mode not in MODES:
        raise ValueError('Välj CPU, lokal GPU, moln-GPU eller automatiskt.')
    return mode


def read_mode(db):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'").fetchone():
        return 'auto'
    values = dict(db.execute('SELECT key,value FROM metadata WHERE key IN (?, ?)', (KEY, 'hardware_preference')))
    if 'hardware_preference' in values:
        return preference_mode(values['hardware_preference'])
    return validate(values.get(KEY, 'auto'))


def load(database):
    with contextlib.closing(sqlite3.connect(database, timeout=5)) as connection, connection as db:
        return read_mode(db)


def preference_mode(preference):
    if preference in ('cpu', 'auto'):
        return preference
    if preference in ('nvidia-cuda', 'amd-rx-9070-xt'):
        return 'local-gpu'
    if preference in ('cloud-vast', 'cloud-runpod'):
        return 'cloud-gpu'
    raise ValueError('Enheten har inget körläge i SubSynq.')


def save_preference(db, preference):
    mode = preference_mode(preference)
    db.executemany('INSERT OR REPLACE INTO metadata VALUES (?, ?)',
                   [('hardware_preference', preference), (KEY, mode)])


def restore_local_default(db):
    keys = [KEY, 'hardware_preference']
    values = dict(db.execute('SELECT key,value FROM metadata WHERE key IN (?, ?)', keys))
    preference = values.get('hardware_preference')
    if (preference and preference.startswith('cloud-')) or (preference is None and values.get(KEY) == 'cloud-gpu'):
        save_preference(db, 'auto')


def save(database, mode):
    validate(mode)
    with contextlib.closing(sqlite3.connect(database, timeout=5)) as connection, connection as db:
        row = db.execute("SELECT value FROM metadata WHERE key='hardware_preference'").fetchone()
        previous = row[0] if row else ''
        preference = {'auto':'auto', 'cpu':'cpu',
                      'local-gpu':previous if previous in ('nvidia-cuda', 'amd-rx-9070-xt') else 'nvidia-cuda',
                      'cloud-gpu':previous if previous in ('cloud-vast', 'cloud-runpod') else 'cloud-vast'}[mode]
        save_preference(db, preference)


def render(mode, token, return_to):
    choices = ''.join(f'<option value="{key}"{" selected" if key == mode else ""}>{label}</option>'
                      for key, label in MODES.items())
    return ("<div class='card'><h2>Kör nya undertextjobb på</h2>"
            "<form action='/jobs/execution' method='post' class='settings-row'>"
            f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
            f"<input type='hidden' name='return' value='{escape(return_to, quote=True)}'>"
            f"<label>Hårdvara <select name='execution_mode' aria-label='Hårdvara för nya undertextjobb'>{choices}</select></label> "
            "<button type='submit' class='small-button'>Spara jobbval</button></form>"
            "<p class='muted'>Valet gäller nya jobb och sparas med varje jobb. CPU och lokal GPU använder datorn här. "
            "Moln-GPU kräver att du själv har startat molnsessionen och att den är redo. "
            "Automatiskt väntar på en molnsession som startar och använder annars en redo molnsession, lokal GPU eller CPU. "
            "Inget av dessa val hyr en molnserver.</p></div>")
