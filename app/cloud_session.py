import json
import os
import sqlite3
import time
from html import escape

STATE_KEY = 'cloud_session'
REQUEST_KEY = 'cloud_session_request'
JOB_ID = -1                     # the "job" id the rental code reports to while a session starts (ai/worker.py update_job, check_cancelled)
IDLE_SECONDS = 3600             # the user: "är den inaktiv i 1 timme så stängs moln gpun automatiskt av"
ACTIVE = ('starting', 'ready')


def read_state(db):
    row = db.execute('SELECT value FROM metadata WHERE key=?', (STATE_KEY,)).fetchone()
    try:
        state = json.loads(row[0]) if row and row[0] else {}
    except (ValueError, TypeError):
        state = {}
    return state if isinstance(state, dict) and state.get('state') else {'state': 'off'}


def load(database):
    try:
        with sqlite3.connect(database, timeout=10) as db:
            return read_state(db)
    except sqlite3.Error:
        return {'state': 'off'}


def active_gpu(state):
    provider = state.get('provider')
    if state.get('state') == 'ready' and not state.get('stop_requested') and provider in ('vast', 'runpod'):
        return f'cloud-{provider}'
    return None


def starting_gpu(state):
    return state.get('state') == 'starting' and not state.get('stop_requested')


def write_state(db, state):
    db.execute('INSERT OR REPLACE INTO metadata VALUES (?, ?)', (STATE_KEY, json.dumps(state, ensure_ascii=False)))


def save(database, state, *, reset_cloud_default=False):
    with sqlite3.connect(database, timeout=10) as db:
        db.execute('BEGIN IMMEDIATE')
        if state['state'] in ACTIVE:
            request_row = db.execute('SELECT value FROM metadata WHERE key=?', (REQUEST_KEY,)).fetchone()
            if request_row and request_row[0] == 'stop':
                state = {**state, 'stop_requested': True}
        elif reset_cloud_default:
            from job_execution import restore_local_default
            restore_local_default(db)
        write_state(db, state)
    return state


def update(database, **fields):
    with sqlite3.connect(database, timeout=10) as db:
        db.execute('BEGIN IMMEDIATE')
        state = read_state(db)
        state.update(fields)
        write_state(db, state)
    return state


def request(database, action, *, reset_cloud_default=False):
    if action not in ('start', 'stop'):
        raise ValueError('Okänd begäran för molnsessionen.')
    with sqlite3.connect(database, timeout=10) as db:
        db.execute('BEGIN IMMEDIATE')
        state = read_state(db)
        db.execute('INSERT OR REPLACE INTO metadata VALUES (?, ?)', (REQUEST_KEY, action))
        if action == 'start' and state.get('state') not in ACTIVE:
            write_state(db, {'state': 'starting', 'message': 'Väntar på att arbetaren tar emot startbegäran', 'since': time.time()})
        elif action == 'stop':
            if reset_cloud_default:
                from job_execution import restore_local_default
                restore_local_default(db)
            if state.get('state') in ACTIVE:
                write_state(db, {**state, 'stop_requested': True})


def pending(database):
    try:
        with sqlite3.connect(database, timeout=10) as db:
            row = db.execute('SELECT value FROM metadata WHERE key=?', (REQUEST_KEY,)).fetchone()
        return row[0] if row else None
    except sqlite3.Error:
        return None


def take(database):
    with sqlite3.connect(database, timeout=10) as db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute('SELECT value FROM metadata WHERE key=?', (REQUEST_KEY,)).fetchone()
        if row:
            db.execute('DELETE FROM metadata WHERE key=?', (REQUEST_KEY,))
    return row[0] if row else None


def idle_seconds(state, now=None):
    return max(0.0, (now or time.time()) - float(state.get('last_activity') or state.get('ready_at') or state.get('since') or 0))


def _clock(stamp):
    return time.strftime('%H:%M', time.localtime(stamp)) if stamp else ''


def render(state, preference, token, now=None, always_button=False):
    now = now or time.time()
    cloud = str(preference or '').startswith('cloud-')
    standard = os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard'
    status = state.get('state', 'off')
    lines = []
    if status in ACTIVE and state.get('stop_requested'):
        lines.append('Stopp begärt: servern stängs så snart arbetaren är ledig (ett pågående jobb körs klart först).')
    if status == 'ready':
        minutes = int((now - float(state.get('ready_at') or state.get('since') or now)) // 60)
        lines.append(f"Redo sedan {_clock(state.get('ready_at'))} · {state.get('gpu') or 'server'}"
                     + (f" · {state['location']}" if state.get('location') else '') + f' · {minutes} min')
        price = state.get('price')
        if isinstance(price, (int, float)) and price > 0:
            hours = (now - float(state.get('since') or now)) / 3600
            lines.append(f'Kostnad hittills ca {price * hours:.2f} USD ({price:.3f} USD/h, plus nedladdningen vid starten)')
        closes = float(state.get('last_activity') or state.get('ready_at') or now) + IDLE_SECONDS
        lines.append(f'Stängs automatiskt kl {_clock(closes)} om inget jobb körs innan dess (1 timme utan jobb)')
        if not state.get('stop_requested') and (not standard or cloud or preference == 'auto'):
            lines.append('Jobb du startar nu använder servern direkt, utan ny nedladdning.')
    elif status == 'starting':
        lines.append(f"Startar: {state.get('message') or 'hyr en server'}")
        lines.append('Modellerna laddas ner en gång (10–20 minuter). Du kan stoppa när som helst.')
        if standard and preference == 'auto' and starting_gpu(state):
            lines.append('Automatiska jobb väntar i kön tills moln-GPU:n är redo.')
    else:
        if state.get('message'):
            lines.append(str(state['message']))
        lines.append('Start hyr en molnserver och laddar ner modellerna en gång; den ligger kvar tills du trycker Stopp '
                     'eller i 1 timme utan jobb.' if cloud or always_button else 'Välj Moln-GPU under Hårdvara för att kunna starta en molnsession.')
        if always_button and not cloud and not standard:
            lines.append('Hårdvaran är inte satt till moln-GPU: Start sätter den till planens leverantör så att nya jobb körs på molnservern.')
        if standard:
            lines.append('Automatiskt väntar när en molnsession startar, använder den när den är redo och växlar tillbaka till lokal GPU eller CPU vid stopp.')
    body = ''.join(f"<p class='muted' style='margin:4px 0'>{escape(line)}</p>" for line in lines)
    active = status in ACTIVE
    action, label = ('stop', 'Stoppa molnsession') if active else ('start', 'Starta molnsession')
    confirm = ('Stoppa molnsessionen och stäng servern?' if active
               else 'Hyr en molnserver nu? Den kostar per timme tills du trycker Stopp (eller 1 timme utan jobb).')
    button = ''
    if active or cloud or always_button:
        button = (f"<form action='/cloud/session/{action}' method='post' onsubmit=\"return confirm('{escape(confirm, quote=True)}')\">"
                  f"<input type='hidden' name='token' value='{escape(token or '', quote=True)}'>"
                  f"<button type='submit' class='small-button{' danger' if active else ''}'>{escape(label)}</button></form>")
    pill = {'ready': ('ok', 'Igång'), 'starting': ('neutral', 'Startar'), 'failed': ('dg', 'Misslyckades')}.get(status, ('neutral', 'Av'))
    return (f"<div class='card'><h2>Molnsession <span class='pill {pill[0]}'>{escape(pill[1])}</span></h2>{body}"
            f"<div style='margin-top:10px'>{button}</div></div>")
