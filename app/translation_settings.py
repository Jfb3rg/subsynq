"""Small control plane shared by the web UI and the worker. Draft text stays private."""
from contextlib import closing
from html import escape
import secrets
import sqlite3

FAULTS = ('unknown', 'dns', 'refused', 'unreachable', 'runner', 'timeout', 'ambiguous',
          'tls', 'http', 'model', 'gpu', 'invalid_reply', 'memory_reported', 'killed', 'broken')
STAGES = ('unknown', 'generation', 'preload', 'placement', 'probe', 'verification', 'guard')
DECISIONS = ('unknown', 'resumed', 'stopped', 'cancelled')
FLAGS = ('translation_resume', 'translation_recovery')
EPOCH = 'translation_discard'
CLEARED = 'translation_cleared'


def state(db):
    values = dict(db.execute("SELECT key,value FROM metadata WHERE key IN (?,?,?,?,?)",
                             (*FLAGS, EPOCH, CLEARED, 'instance_id')))
    return (*[values.get(key) == '1' for key in FLAGS],
            values.get(EPOCH, ''), values.get(CLEARED, ''), values.get('instance_id'))


def read(database):
    with closing(sqlite3.connect(database, timeout=1)) as db:
        return state(db)


def change(database, form):
    if form.get('action') not in (['save'], ['discard']):
        return 'invalid'
    with closing(sqlite3.connect(database, timeout=2)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        if db.execute("""SELECT 1 FROM subtitle_jobs WHERE status IN
                       ('transcribing','translating','verifying','writing','restarting','cancel_requested')""").fetchone():
            return 'busy'
        if form['action'] == ['discard']:
            db.execute("INSERT OR REPLACE INTO metadata(key,value) VALUES (?,?)", (EPOCH, secrets.token_hex(16)))
            return 'discard'
        if any(form.get(k) not in (None, ['1']) for k in FLAGS):
            return 'invalid'
        db.executemany("INSERT OR REPLACE INTO metadata(key,value) VALUES (?,?)",
                       [(k, '1' if k in form else '0') for k in FLAGS])
        return 'saved'


def render(database, token, lang, result=''):
    from i18n import t
    try:
        resume, recovery, epoch, cleared, _ = read(database)
    except sqlite3.Error:
        return ''
    label = lambda key: escape(t('draft_' + key, lang))
    notice = 'pending' if epoch != cleared else result if result in ('busy','saved','invalid') else ''
    options = ''.join(f'<label><input type="checkbox" name="{key}" value="1"'
                      + (' checked' if on else '') + '> ' + label(key) + '</label><br>'
                      for key,on in zip(FLAGS,(resume,recovery)))
    base = ('<form action="/settings/translation" method="post">'
            f'<input type="hidden" name="token" value="{escape(token, quote=True)}">')
    return ('<section class="card" id="translation-resume"><h2>' + label('title') + '</h2>'
            + '<p>' + label('help') + '</p>'
            + ('<p role="status">' + label(notice) + '</p>' if notice else '')
            + base + options + '<button name="action" value="save">' + label('save') + '</button></form>'
            + base + '<button name="action" value="discard">' + label('discard') + '</button></form></section>')
