import json
import os
import contextlib
import cloud_lease
from pathlib import Path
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
    state = state if isinstance(state, dict) and state.get('state') else {'state': 'off'}
    return cloud_lease.status(db,state) if cloud_lease.enabled(db) else state


def load(database):
    try:
        with contextlib.closing(sqlite3.connect(database, timeout=10)) as connection, connection as db:
            db.execute('BEGIN')
            state = read_state(db)
            if cloud_lease.enabled(db):
                try:
                    candidate = cloud_lease.approved(db,Path(database).parent)
                    current = cloud_lease.current(db)
                    state['approval']=candidate
                    if current:
                        original=json.loads(current['plan'])
                        new_plan=cloud_lease.plan(db,Path(database).parent)
                        state['plan_changed']=any(original.get(k)!=v for k,v in new_plan.items()
                                                  if k not in ('epoch','token'))
                    if cloud_lease.get(db,'cloud_disabled') or cloud_lease.get(db,'cloud_key_change'):
                        state.pop('approval',None)
                except (ValueError,TypeError):
                    pass
            return state
    except (sqlite3.Error,ValueError,TypeError):
        return {'state': 'unknown'}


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
    with contextlib.closing(sqlite3.connect(database, timeout=10)) as connection, connection as db:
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
    with contextlib.closing(sqlite3.connect(database, timeout=10)) as connection, connection as db:
        db.execute('BEGIN IMMEDIATE')
        state = read_state(db)
        state.update(fields)
        write_state(db, state)
    return state


def request(database, action, *, reset_cloud_default=False, plan_version=None):
    if action not in ('start', 'stop', 'check'):
        raise ValueError('Okänd begäran för molnsessionen.')
    with contextlib.closing(sqlite3.connect(database, timeout=10)) as connection, connection as db:
        db.execute('BEGIN IMMEDIATE')
        if cloud_lease.enabled(db):
            cloud_lease.request(db,action,Path(database).parent,plan_version)
            if reset_cloud_default and action=='stop':
                from job_execution import restore_local_default
                restore_local_default(db)
            return
        if action=='check':
            return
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
        with contextlib.closing(sqlite3.connect(database, timeout=10)) as connection, connection as db:
            row = db.execute('SELECT value FROM metadata WHERE key=?', (REQUEST_KEY,)).fetchone()
        return row[0] if row else None
    except sqlite3.Error:
        return None


def take(database):
    with contextlib.closing(sqlite3.connect(database, timeout=10)) as connection, connection as db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute('SELECT value FROM metadata WHERE key=?', (REQUEST_KEY,)).fetchone()
        if row:
            db.execute('DELETE FROM metadata WHERE key=?', (REQUEST_KEY,))
    return row[0] if row else None


def idle_seconds(state, now=None):
    return max(0.0, (now or time.time()) - float(state.get('last_activity') or state.get('ready_at') or state.get('since') or 0))


def _clock(stamp):
    return time.strftime('%H:%M', time.localtime(stamp)) if stamp else ''


def render(state, preference, token, now=None, always_button=False, lang='sv'):
    import math
    import re

    from i18n import t

    def text(key, **values):
        return t(f'cs_{key}', lang).format(**values)

    def number(value):
        if value is None or isinstance(value, bool):
            return None
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) and value > 0 else None

    def clock(value):
        stamp = number(value)
        if not stamp:
            return ''
        same_day = time.strftime('%Y%m%d', time.localtime(stamp)) == time.strftime('%Y%m%d', time.localtime(now))
        return _clock(stamp) if same_day else time.strftime('%Y-%m-%d %H:%M', time.localtime(stamp))

    def provider_name(value):
        return {'vast': 'Vast.ai', 'runpod': 'Runpod'}.get(value, str(value or ''))

    def terms(*parts):
        return ' · '.join(str(part) for part in parts if part)

    def add(line, kind='muted'):
        role = " role='alert'" if kind == 'alert' else ''
        opening, closing = ('<strong>', '</strong>') if kind != 'muted' else ('', '')
        css = 'muted' if kind == 'muted' else 'cloud-session-note'
        lines.append(f"<p class='{css}' style='margin:4px 0'{role}>{opening}{escape(str(line))}{closing}</p>")

    def add_message():
        raw = (state.get('message_en') if lang == 'en' else None) or state.get('message')
        if not raw:
            return
        if raw == 'Väntar på att arbetaren tar emot startbegäran':
            raw = text('waiting_worker')
        # The state is shared with the page: never repeat addresses, keys or file paths a provider error may contain.
        safe = re.sub(r'(?i)\b(?:https?|wss?)://\S+|\bbearer\s+\S+|\b(?:api[_-]?key|token|password|secret)\s*[=:]\s*\S+'
                      r'|(?<![\w/])/(?:[^\s/]+/)+\S*|[A-Za-z0-9_\-]{32,}', text('hidden'), str(raw))
        swedish = lang == 'en' and not state.get('message_en') and raw == state.get('message')
        marked = " lang='sv'" if swedish else ''
        lines.append(f"<p class='muted' style='margin:4px 0'{marked}>{escape(safe[:300])}</p>")

    def form(action, label, *, danger=False, confirm='', fields='', disabled=False):
        # json.dumps first: the browser decodes the attribute before it runs the script.
        ask = f" onsubmit=\"return confirm({escape(json.dumps(confirm, ensure_ascii=False), quote=True)})\"" if confirm else ''
        return (f"<form action='{action}' method='post'{ask}>"
                f"<input type='hidden' name='token' value='{escape(token or '', quote=True)}'>{fields}"
                f"<button type='submit' class='small-button{' danger' if danger else ''}'{' disabled' if disabled else ''}>"
                f"{escape(label)}</button></form>")

    now = now or time.time()
    cloud = str(preference or '').startswith('cloud-')
    standard = os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard'
    lines, buttons = [], []
    status = state.get('state', 'off')
    if status not in ('off', 'ready', 'starting', 'failed', 'closing', 'unknown', 'blocked'):
        status = 'unknown'
    left = int(number(state.get('pending_count')) or 0)
    if status in ('off', 'failed') and left:
        status = 'closing'                  # a server that is not confirmed gone is never "off"
    stopping = bool(state.get('stop_requested')) and status in ACTIVE
    job_id = state.get('job_id')
    job_id = job_id if isinstance(job_id, int) and not isinstance(job_id, bool) and job_id > 0 else None
    provider = provider_name(state.get('provider'))
    price, quoted = number(state.get('price')), number(state.get('quoted_price'))
    since = number(state.get('since'))
    heartbeat = number(state.get('heartbeat'))
    silent = 'heartbeat' in state and (heartbeat is None or now - heartbeat > 30)     # 0: the supervisor has never reported
    held = status == 'blocked' and bool(left or number(state.get('ready_at')))        # blocked with a server that may still cost money

    # What is going on, most important first.
    if stopping:
        add(text('stop_requested'), 'strong')
        add(text('stop_job_first' if job_id else 'stop_when_free'))
    if status == 'ready':
        ready_at = number(state.get('ready_at')) or since or now
        add(terms(text('ready_since', time=clock(ready_at)), provider, state.get('gpu') or text('server'), state.get('location'),
                  f'{max(0, int((now - ready_at) // 60))} min'))
        if job_id:
            add(text('job_running', job=job_id))
    elif status == 'starting':
        add(text('starting'))
        add_message()
        add(terms(provider, state.get('gpu'), state.get('location')) or text('no_server_yet'))
        add(text('download_once'))
        if standard and preference == 'auto' and starting_gpu(state):
            add(text('auto_waits'))
    elif status == 'closing':
        add(text('closing'), 'alert')
        add(text('closing_note'))
        add_message()
    elif status == 'unknown':
        # A server that has been ready is known; without it the purchase itself is what nobody can vouch for.
        bought = number(state.get('ready_at')) or not since
        add(text('unknown_status' if bought else 'unknown_order'), 'alert')
        add(text('unknown_status_note' if bought else 'unknown_order_note'))
        add_message()
    elif status == 'blocked':
        add(text('blocked'), 'alert')
        if held:
            add(text('may_cost'))
        add_message()
    else:
        ended = number(state.get('closed_at'))
        if status == 'off' and ended:
            add(text('removed', time=clock(ended)), 'strong')
        add_message()
    if (status in ('closing', 'unknown') or held) and (provider or state.get('gpu')):
        add(text('last_known', terms=terms(provider, state.get('gpu'), state.get('location'))))
    if left and status != 'ready':
        add(text('left', count=left))
    if status in ('closing', 'unknown', 'blocked'):
        add(text('jobs_wait'))
    if state.get('escalated'):
        add(text('escalated', provider=provider or text('provider')), 'alert')
    if state.get('access_needed'):
        add(text('access_needed'), 'alert')
    if silent:
        add(text('silent', time=clock(heartbeat)) if heartbeat else text('silent_never'), 'alert')

    # Cost: a verified rate, an offer and an unknown rate are three different things, and none of them is ever shown as zero.
    ended = number(state.get('closed_at')) if status in ('off', 'failed') else None
    total, rate = number(state.get('estimated_cost')), price or quoted
    if not total and rate and since and (ended or held or status not in ('off', 'failed', 'blocked')):
        total = rate * max(0.0, (ended or now) - since) / 3600
    if status not in ('off', 'failed', 'blocked') or held or ended or number(state.get('estimated_cost')):
        if rate:
            rate_note = text('rate' if price and 'quoted_price' not in state else 'rate_verified' if price else 'rate_offer', rate=f'{rate:.3f}')
            add((text('cost_total' if ended else 'cost_so_far', cost=f'{total:.2f}') + ' · ' if total is not None else '') + rate_note)
            add(text('extra_costs'))
        elif total:
            add(text('cost_total' if ended else 'cost_so_far', cost=f'{total:.2f}'))
            add(text('extra_costs'))
        else:
            add(text('cost_unknown'))
    if status == 'ready' and not stopping:
        closes = (number(state.get('last_activity')) or number(state.get('ready_at')) or now) + IDLE_SECONDS
        add(text('idle_job') if job_id else text('idle_due') if closes <= now else text('idle_closes', time=clock(closes)))
        add(text('idle_rule'))
        if not silent and (not standard or cloud or preference == 'auto'):
            add(text('used_directly'))

    # Traceability: when it was last verified and what happens next.
    if status not in ('off', 'failed') or state.get('last_checked'):
        checked = clock(state.get('last_checked'))
        if checked:
            add(text('last_checked', time=checked))
        elif status in ('closing', 'unknown', 'blocked'):
            add(text('never_checked'))
        if clock(state.get('next_retry')):
            add(text('retry_due') if number(state.get('next_retry')) <= now else text('next_retry', time=clock(state['next_retry'])))
        if heartbeat and not silent:
            add(text('heartbeat', time=clock(heartbeat)))

    approval = state.get('approval') if isinstance(state.get('approval'), dict) else {}
    def display_limit(value):
        return f'{value:.2f}' if round(value,2)==value else str(value)
    raw_limit = approval.get('limit')
    limit = 2.0 if raw_limit in (None, '') else number(raw_limit)
    limit = min(limit, 2.0) if limit else None          # the fixed ceiling always wins; a broken limit approves nothing
    plan = terms(provider_name(approval.get('provider')), approval.get('gpu'), text('limit', limit=display_limit(limit)) if limit else '')
    if state.get('plan_changed') and status not in ('off', 'failed'):
        add(text('plan_changed'), 'strong')
        session_limit = number(state.get('limit'))
        add(text('plan_session', terms=terms(provider, state.get('gpu'), f'{rate:.3f} USD/h' if rate else '',
                                            text('limit', limit=display_limit(session_limit)) if session_limit else '') or text('not_known')))
        if plan:
            add(text('plan_saved', terms=plan))

    if status in ('off', 'failed'):
        if cloud or always_button:
            add(text('start_what'))
            if always_button and not cloud and not standard:
                add(text('start_sets_hardware'))
        else:
            add(text('choose_hardware'))
        if standard:
            add(text('auto_rule'))
        if cloud or always_button:
            approved = bool(approval.get('token') and approval.get('provider') in ('vast', 'runpod') and approval.get('gpu') and limit)
            if approved:
                rows = ((text('row_provider'), provider_name(approval['provider'])), (text('row_gpu'), approval['gpu']),
                        (text('row_limit'), text('limit', limit=display_limit(limit))),
                        (text('row_location'), approval.get('location') or text('any_location')),
                        (text('row_extra'), text('extra_costs')), (text('row_version'), str(approval['token'])[:12]))
                consent = (f"<div class='cloud-session-approval'><p style='margin:10px 0 4px'><strong>{escape(text('approve_title'))}</strong></p><ul>"
                           + ''.join(f'<li>{escape(name)}: {escape(str(value))}</li>' for name, value in rows)
                           + f"</ul><p class='muted'>{escape(text('approve_note'))}</p></div>")
                fields = consent + f"<input type='hidden' name='plan_version' value='{escape(str(approval['token']), quote=True)}'>"
            else:
                add(text('bad_image' if state.get('disabled_reason')=='image' else 'no_approval'), 'alert')
                fields = ''
            buttons.append(form('/cloud/session/start', text('start'), confirm=text('confirm_start'), fields=fields,
                                disabled=silent or not approved))
    else:
        if not stopping and not state.get('stop_requested') and (status in ACTIVE or status in ('unknown', 'blocked') and number(state.get('ready_at'))):
            buttons.append(form('/cloud/session/stop', text('stop'), danger=True, confirm=text('confirm_stop')))
        if job_id and state.get('stop_requested'):
            if state.get('job_media_path'):
                buttons.append(form('/jobs/cancel', t('action_cancel_job', lang), danger=True, confirm=t('confirm_cancel_job', lang),
                                    fields=f"<input type='hidden' name='job_id' value='{job_id}'><input type='hidden' name='return_kind' value='queue'>"
                                           f"<input type='hidden' name='media_path' value='{escape(str(state['job_media_path']), quote=True)}'>"))
            else:
                buttons.append(f"<a href='/queue'>{escape(text('cancel_in_queue'))}</a>")
        if status not in ACTIVE or silent or state.get('escalated'):
            buttons.append(form('/cloud/session/check', text('check')))
    pill, name = (('wn', 'pill_stopping') if stopping else
                  {'ready': ('ok', 'pill_ready'), 'starting': ('neutral', 'pill_starting'), 'failed': ('dg', 'pill_failed'),
                   'closing': ('wn', 'pill_closing'), 'unknown': ('wn', 'pill_unknown'),
                   'blocked': ('dg', 'pill_blocked')}.get(status, ('neutral', 'pill_off')))
    return (f"<div class='card' data-cloud-state='{status}'><h2>{escape(text('title'))} <span class='pill {pill}'>{escape(text(name))}</span></h2>"
            f"{''.join(lines)}<div style='margin-top:10px;display:flex;flex-wrap:wrap;gap:10px;align-items:flex-end'>{''.join(buttons)}</div></div>")
