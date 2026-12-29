import contextlib
import hashlib
import json
import re
import secrets
import sqlite3
import time
from decimal import Decimal, InvalidOperation

import cloud_cost
import cloud_market

IDLE = 3600
STALE = 30
CHECK_MAX_AGE = 90  # Three supervisor probe intervals, independent of its heartbeat.
CLOSED = ('closed', 'rejected', 'unsent')
WAITING = ('sent', 'unknown')
KEY = 'cloud_session'
REQUEST = 'cloud_session_request'


class Blocked(ValueError):
    pass


@contextlib.contextmanager
def write(database):
    with contextlib.closing(sqlite3.connect(database, timeout=5)) as db:
        db.row_factory = sqlite3.Row
        with db:
            db.execute('BEGIN IMMEDIATE')
            yield db


def enabled(db):
    return bool(
        db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='cloud_leases'").fetchone()
    )


def get(db, k, default=None):
    row = db.execute('SELECT value FROM metadata WHERE key=?', (k,)).fetchone()
    return row[0] if row else default


def put(db, k, value):
    db.execute('INSERT OR REPLACE INTO metadata(key,value) VALUES (?,?)', (k, value))


def current(db):
    cursor = db.execute("SELECT * FROM cloud_leases WHERE phase!='closed'")
    row = cursor.fetchone()
    return dict(zip([x[0] for x in cursor.description], row)) if row else None


def initialize(database):
    with write(database) as db:
        if enabled(db):
            return
        db.execute(
            """CREATE TABLE cloud_leases(
            generation INTEGER PRIMARY KEY AUTOINCREMENT, nonce TEXT UNIQUE NOT NULL,
            plan TEXT NOT NULL, phase TEXT NOT NULL, stop INTEGER NOT NULL DEFAULT 0,
            started REAL NOT NULL, ready REAL, activity REAL, job INTEGER, health_error REAL,
            last_checked REAL, note TEXT)"""
        )
        db.execute("""CREATE UNIQUE INDEX cloud_single_lease ON cloud_leases((1)) WHERE phase!='closed'""")
        db.execute(
            """CREATE TABLE cloud_orders(
            label TEXT PRIMARY KEY, generation INTEGER NOT NULL, provider TEXT NOT NULL,
            key_version TEXT NOT NULL, offer TEXT, quoted TEXT, phase TEXT NOT NULL,
            sent REAL NOT NULL, checked REAL, due REAL NOT NULL DEFAULT 0,
            tries INTEGER NOT NULL DEFAULT 0, error TEXT, proof TEXT, api TEXT NOT NULL)"""
        )
        db.execute(
            """CREATE TABLE cloud_instances(
            provider TEXT NOT NULL, key_version TEXT NOT NULL, remote_id TEXT NOT NULL,
            label TEXT NOT NULL, phase TEXT NOT NULL, price TEXT, created REAL NOT NULL,
            due REAL NOT NULL DEFAULT 0, tries INTEGER NOT NULL DEFAULT 0,
            checked REAL, error TEXT, closed REAL, origin TEXT,
            PRIMARY KEY(provider,key_version,remote_id))"""
        )
        put(db, 'cloud_schema', '579')
        put(db, 'cloud_install', secrets.token_hex(6))
        put(db, 'cloud_epoch', secrets.token_hex(12))
        db.execute("DELETE FROM metadata WHERE key=?", (REQUEST,))
        legacy = {}

        def add(value, origin):
            if value is None:
                return
            s = str(value)
            if not (re.fullmatch(r'[1-9][0-9]*', s) or re.fullmatch(r'runpod:[a-zA-Z0-9_-]+', s)):
                put(db, 'cloud_invalid_legacy', '1')
                return
            legacy.setdefault(s, set()).add(origin)

        add(get(db, 'cloud_kept_server'), 'kept')
        try:
            pending = json.loads(get(db, 'cloud_pending_destroy', '[]'))
            if not isinstance(pending, list):
                raise ValueError()
            for item in pending:
                if isinstance(item, dict) and item.get('id') is not None:
                    add(item['id'], 'pending')
                else:
                    put(db, 'cloud_invalid_legacy', '1')
        except (ValueError, TypeError):
            put(db, 'cloud_invalid_legacy', '1')
        columns = {row[1] for row in db.execute('PRAGMA table_info(subtitle_jobs)')}
        if 'cloud_instance_id' in columns:
            for row in db.execute(
                'SELECT id,cloud_instance_id FROM subtitle_jobs WHERE cloud_instance_id IS NOT NULL'
            ):
                add(row[1], 'job-' + str(row[0]))
        if legacy or get(db, 'cloud_invalid_legacy'):
            now = time.time()
            gen = db.execute(
                "INSERT INTO cloud_leases(nonce,plan,phase,stop,started) VALUES ('legacy','{}','blocked',1,?)",
                (now,),
            ).lastrowid
            for value, sources in legacy.items():
                p, remote = value.split(':', 1) if ':' in value else ('vast', value)
                label = 'legacy-' + secrets.token_hex(8)
                db.execute(
                    """INSERT INTO cloud_orders(label,generation,provider,key_version,phase,sent,api)
                              VALUES (?,?,?,'legacy','blocked',?,'578')""",
                    (label, gen, p, now),
                )
                db.execute(
                    """INSERT INTO cloud_instances(provider,key_version,remote_id,label,phase,created,origin)
                              VALUES (?,'legacy',?,?,'blocked',?,?)""",
                    (p, remote, label, now, ','.join(sorted(sources))),
                )
        if get(db, 'cloud_invalid_legacy'):
            marker = 'damaged-' + secrets.token_hex(8)
            db.execute(
                "INSERT INTO cloud_orders(label,generation,provider,key_version,phase,sent,api) VALUES (?,?,'legacy','legacy','blocked',?,'578')",
                (marker, gen, now),
            )
        put(db, KEY, '{"state":"off"}')


def amount(value):
    try:
        if type(value) not in (str, int, float, Decimal) or len(str(value)) > 48:
            raise ValueError()
        n = Decimal(str(value))
        if not n.is_finite() or not 0 < n <= 10000:
            raise ValueError()
        return n
    except (ValueError, InvalidOperation):
        raise Blocked('Timpriset kan inte verifieras.') from None


def fingerprint(key):
    return hashlib.sha256(key.encode()).hexdigest() if key else ''


def plan(db, config):
    try:
        raw = json.loads(get(db, 'cloud_cost_profile', 'null'))
        if not isinstance(raw, dict) or not {'provider', 'gpu', 'max_hourly'} <= raw.keys():
            raise ValueError()
        parsed = cloud_cost.parse_profile({k: [raw.get(k, v)] for k, v in cloud_cost.DEFAULT_PROFILE.items()})
        limit = raw['max_hourly']
        parsed['limit'] = (
            str(min(amount(limit), Decimal('2.00'))) if limit is not None and limit != '' else '2.00'
        )
    except (ValueError, TypeError, AttributeError, OverflowError):
        raise Blocked('Spara en giltig kostnadsplan före start.') from None
    provider = parsed['provider']
    pref = get(db, 'hardware_preference', 'auto')
    from job_execution import preference_mode

    preference_mode(pref)
    if pref.startswith('cloud-') and pref != 'cloud-' + provider:
        raise Blocked('Hårdvaruvalet och kostnadsplanen har olika leverantörer.')
    parsed.update(
        preference=pref,
        key_version=fingerprint(cloud_market.load_keys(config).get(provider)),
        epoch=get(db, 'cloud_epoch'),
        policy=get(db, 'cloud_policy', ''),
    )
    if not parsed['key_version']:
        raise Blocked('Spara en API-nyckel före start.')
    parsed['token'] = fingerprint(json.dumps(parsed, sort_keys=True))
    return parsed


def approved(db, config):
    p = plan(db, config)
    return dict(
        token=p['token'],
        provider=p['provider'],
        gpu=p['gpu'] if p['provider'] == 'vast' else 'NVIDIA ≥16 GB',
        location=p.get('country') or '',
        limit=float(p['limit']),
    )


def stale(db):
    try:
        return not 0 <= time.time() - float(get(db, 'cloud_heartbeat', '0')) <= STALE
    except (TypeError, ValueError):
        return True


def request(db, action, config, token=None):
    lease = current(db)
    if action == 'check':
        db.execute(
            "UPDATE cloud_orders SET due=0 WHERE phase='unknown' AND coalesce(error,'') NOT IN ('in_progress','rate_limit')"
        )
        db.execute(
            "UPDATE cloud_instances SET due=0 WHERE phase='closing' AND coalesce(error,'') NOT IN ('in_progress','rate_limit')"
        )
        return
    if action == 'stop':
        if lease:
            db.execute("UPDATE cloud_leases SET stop=1 WHERE generation=?", (lease['generation'],))
        db.execute('DELETE FROM metadata WHERE key=?', (REQUEST,))
        return
    if action != 'start':
        raise Blocked('Okänd begäran.')
    if lease and token and lease['nonce'] == token and not lease['stop']:
        return
    if lease or get(db, 'cloud_invalid_legacy') or get(db, 'cloud_key_change'):
        raise Blocked('Tidigare molnärende måste avslutas först.')
    if stale(db) or get(db, 'cloud_disabled'):
        raise Blocked('Molntillsyn eller startmiljö är inte redo.')
    p = plan(db, config)
    if not token or not secrets.compare_digest(p['token'], str(token)):
        raise Blocked('Kostnadsplanen har ändrats. Läs in sidan igen.')
    now = time.time()
    db.execute(
        "INSERT INTO cloud_leases(nonce,plan,phase,started) VALUES (?,?,'intent',?)",
        (p['token'], json.dumps(p), now),
    )
    put(db, 'cloud_epoch', secrets.token_hex(12))
    put(db, KEY, json.dumps(dict(state='starting', since=now, provider=p['provider'])))
    put(db, REQUEST, 'start')


def fresh_check(lease):
    """last_checked only certifies health and price together when health_error is clear."""
    checked = lease.get('last_checked')
    return (lease['health_error'] is None and type(checked) in (float, int)
            and 0 < checked and 0 <= time.time() - checked <= CHECK_MAX_AGE)


def price_allowed(db, lease):
    try:
        cap = amount(json.loads(lease['plan'])['limit'])
        quote = json.loads(get(db, KEY))
        return amount(quote['price']) <= cap and amount(quote['quoted_price']) <= cap
    except (ValueError, KeyError, TypeError):
        return False


def available(db, generation):
    lease = current(db)
    return bool(lease and lease['generation'] == generation and lease['phase'] == 'ready'
                and lease['job'] is None and not lease['stop'] and not stale(db)
                and fresh_check(lease) and price_allowed(db, lease)
                and not get(db, 'cloud_disabled') and not get(db, 'cloud_key_change'))


def status(db, state):
    lease = current(db)
    heartbeat = float(get(db, 'cloud_heartbeat', '0'))
    if get(db, 'cloud_disabled'):
        state = dict(state, disabled_reason=get(db, 'cloud_disabled'))
    if not lease:
        return dict(state, heartbeat=heartbeat)
    p = json.loads(lease['plan'])
    phase = lease['phase']
    expired = stale(db)
    if phase in ('intent', 'starting'):
        phase = 'starting'
    if phase == 'leased':
        phase = 'ready'
    if lease['stop'] and not lease['job'] and phase not in ('unknown', 'blocked'):
        phase = 'closing'
    if expired or not fresh_check(lease) or not price_allowed(db, lease):
        if phase == 'ready':
            phase = 'blocked'
    pending = db.execute(
        "SELECT count(*),min(due) FROM cloud_instances WHERE phase IN ('closing','blocked')"
    ).fetchone()
    unknown = db.execute("SELECT min(sent) FROM cloud_orders WHERE phase='unknown'").fetchone()[0]
    due = db.execute("SELECT min(due) FROM cloud_orders WHERE phase='unknown'").fetchone()[0]
    return dict(
        state,
        state=phase,
        provider=p.get('provider'),
        limit=p.get('limit'),
        since=state.get('since', lease['started']),
        ready_at=lease['ready'],
        last_activity=lease['activity'],
        job_id=lease['job'],
        last_checked=lease['last_checked'],
        stop_requested=bool(lease['stop']),
        heartbeat=heartbeat,
        pending_count=pending[0],
        next_retry=due if due is not None else pending[1],
        escalated=unknown is not None and time.time() - unknown >= 900,
        message=lease['note'] or state.get('message', ''),
    )


def take(db):
    lease = current(db)
    if not lease or lease['phase'] != 'intent' or lease['stop']:
        return None
    db.execute("UPDATE cloud_leases SET phase='starting' WHERE generation=?", (lease['generation'],))
    db.execute('DELETE FROM metadata WHERE key=?', (REQUEST,))
    return lease['generation'], json.loads(lease['plan'])


def allowed(db, gen):
    row = current(db)
    if (
        not row
        or row['generation'] != gen
        or row['phase'] != 'starting'
        or row['stop']
        or stale(db)
        or get(db, 'cloud_key_change')
        or get(db, 'cloud_disabled')
    ):
        raise Blocked('Start avbruten eller tillsyn saknas.')


def send(database, gen, p, key, offer):
    with write(database) as db:
        allowed(db, gen)
        price = amount(offer.get('price'))
        if price > amount(p['limit']) or fingerprint(key) != p['key_version']:
            raise Blocked('Priset eller åtkomsten för hyra har ändrats.')
        if db.execute(
            "SELECT 1 FROM cloud_orders WHERE phase NOT IN ('closed','rejected','unsent')"
        ).fetchone():
            raise Blocked('En tidigare beställning måste stämmas av.')
        label = 'ss-' + get(db, 'cloud_install') + '-' + secrets.token_hex(8)
        db.execute(
            """INSERT INTO cloud_orders(label,generation,provider,key_version,offer,quoted,phase,sent,api)
                      VALUES (?,?,?,?,?,?,'sent',?,?)""",
            (
                label,
                gen,
                p['provider'],
                p['key_version'],
                str(offer['id']),
                str(price),
                time.time(),
                'v0+list-v1' if p['provider'] == 'vast' else 'rest-v1',
            ),
        )
        put(
            db,
            KEY,
            json.dumps(
                dict(
                    state='starting',
                    provider=p['provider'],
                    since=get_order_time(db, label),
                    quoted_price=float(price),
                    gpu=offer.get('gpu'),
                    location=offer.get('location'),
                )
            ),
        )
        return label


def get_order_time(db, label):
    return db.execute('SELECT sent FROM cloud_orders WHERE label=?', (label,)).fetchone()[0]


def outcome(database, label, phase):
    with write(database) as db:
        if phase not in ('rejected', 'unsent', 'unknown'):
            raise ValueError(phase)
        db.execute("UPDATE cloud_orders SET phase=? WHERE label=? AND phase='sent'", (phase, label))
        if phase == 'unknown':
            db.execute(
                """UPDATE cloud_leases SET phase='unknown', stop=1
                          WHERE generation=(SELECT generation FROM cloud_orders WHERE label=?) AND phase!='closed'""",
                (label,),
            )


def register(db, label, remote, recovered=False):
    row = db.execute('SELECT * FROM cloud_orders WHERE label=?', (label,)).fetchone()
    lease = current(db)
    closing = (
        recovered
        or not lease
        or lease['generation'] != row['generation']
        or lease['stop']
        or row['phase'] != 'sent'
    )
    now = time.time()
    db.execute(
        """INSERT INTO cloud_instances(provider,key_version,remote_id,label,phase,created)
                  VALUES (?,?,?,?,?,?)""",
        (row['provider'], row['key_version'], str(remote), label, 'closing' if closing else 'accepted', now),
    )
    db.execute("UPDATE cloud_orders SET phase='accepted' WHERE label=?", (label,))
    return not closing


def verify(database, label, cost, cap):
    price = amount(cost)
    if price > amount(cap):
        raise Blocked('Serverns timpris överskrider gränsen.')
    with write(database) as db:
        if (
            db.execute(
                "UPDATE cloud_instances SET price=?,phase='verified' WHERE label=? AND phase IN ('verified','accepted')",
                (str(price), label),
            ).rowcount
            != 1
        ):
            raise Blocked('Servern håller på att stängas.')
        state = json.loads(get(db, KEY, '{}'))
        state['price'] = float(price)
        put(db, KEY, json.dumps(state))
    return float(price)


def ready(database, gen, label, offer):
    with write(database) as db:
        allowed(db, gen)
        row = db.execute(
            """SELECT i.price,o.quoted,o.sent FROM cloud_instances i JOIN cloud_orders o USING(label)
                          WHERE label=? AND generation=? AND i.phase='verified'""",
            (label, gen),
        ).fetchone()
        if not row:
            raise Blocked('Server eller taxa är inte verifierad.')
        now = time.time()
        db.execute(
            "UPDATE cloud_leases SET phase='ready',ready=?,activity=?,last_checked=? WHERE generation=?",
            (now, now, now, gen),
        )
        put(
            db,
            KEY,
            json.dumps(
                dict(
                    state='ready',
                    gpu=offer.get('gpu'),
                    location=offer.get('location'),
                    price=float(row[0]),
                    quoted_price=float(row[1]),
                    since=row[2],
                )
            ),
        )


def claim(db, job_id):
    l = current(db)
    if not l or not available(db, l['generation']):
        return False
    db.execute("UPDATE cloud_leases SET phase='leased',job=? WHERE generation=?", (job_id, l['generation']))
    return True


def release(database, job_id, reusable, *, used=True, generation=None, finished=None, recheck=False):
    """End the loan; the server becomes ready or closes. True when the decision is made.

    With `recheck` a failed supervisor check that has not been answered yet keeps the loan and returns False: the caller makes a new,
    time-limited check first. It never applies to a requested stop or a server that is not reusable."""
    with write(database) as db:
        l = current(db)
        if (l and l['job'] == job_id and l['phase'] == 'leased'
                and (generation is None or l['generation'] == generation)):
            if recheck and reusable and not l['stop'] and l['health_error']:
                return False
            db.execute(
                """UPDATE cloud_leases SET phase='ready',job=NULL,activity=? WHERE generation=?""",
                ((time.time() if finished is None else finished) if used else l['activity'], l['generation']),
            )
            if not reusable or l['stop'] or l['health_error']:
                close(db, l['generation'])
    return True


def close(db, gen, note=None):
    l = current(db)
    if not l or l['generation'] != gen:
        return
    db.execute(
        """UPDATE cloud_instances SET phase='closing' WHERE phase IN ('verified','accepted')
                  AND label IN (SELECT label FROM cloud_orders WHERE generation=?)""",
        (gen,),
    )
    unknown = db.execute(
        "SELECT 1 FROM cloud_orders WHERE generation=? AND phase IN ('sent','unknown')", (gen,)
    ).fetchone()
    blocked = db.execute(
        "SELECT 1 FROM cloud_orders WHERE generation=? AND phase='blocked'", (gen,)
    ).fetchone()
    open_instance = db.execute(
        """SELECT 1 FROM cloud_instances i JOIN cloud_orders o USING(label)
                                WHERE generation=? AND i.phase!='closed'""",
        (gen,),
    ).fetchone()
    phase = (
        'blocked'
        if blocked or get(db, 'cloud_invalid_legacy')
        else 'unknown' if unknown else 'closing' if open_instance else 'closed'
    )
    db.execute(
        "UPDATE cloud_leases SET phase=?,stop=1,job=NULL,note=coalesce(?,note) WHERE generation=?",
        (phase, note, gen),
    )
    db.execute("DELETE FROM metadata WHERE key=?", (REQUEST,))
    if phase == 'closed':
        from job_execution import restore_local_default

        restore_local_default(db)
        final = json.loads(get(db, KEY, '{}'))
        if not db.execute(
            "SELECT 1 FROM cloud_orders WHERE generation=? AND phase='closed'", (gen,)
        ).fetchone():
            for field in ('since', 'quoted_price', 'price'):
                final.pop(field, None)
        final['provider'] = json.loads(l['plan']).get('provider')
        put(
            db,
            KEY,
            json.dumps(
                dict(
                    final,
                    closed_at=time.time(),
                    stop_requested=False,
                    job_id=None,
                    state='failed' if note or l['note'] else 'off',
                    message=note or l['note'] or 'Molnsessionen är avslutad.',
                )
            ),
        )


def change_key(database, config, provider, new_key):
    if new_key is not None:
        cloud_market.validate_key(provider, new_key)
    if provider not in cloud_market.PROVIDERS:
        raise Blocked('Okänd leverantör.')
    with write(database) as db:
        if enabled(db):
            l = current(db)
            if (
                l
                and json.loads(l['plan']).get('provider') == provider
                or db.execute(
                    "SELECT 1 FROM cloud_orders WHERE provider=? AND phase NOT IN ('closed','rejected','unsent')",
                    (provider,),
                ).fetchone()
                or get(db, 'cloud_invalid_legacy')
            ):
                raise Blocked('Avsluta och kontrollera hyran innan nyckeln ändras.')
            # A committed marker prevents a purchase even if the file change beats a process crash.
            marker = get(db, 'cloud_key_change')
            if marker and marker != provider:
                raise Blocked('Slutför föregående nyckelbyte.')
            put(db, 'cloud_key_change', provider)
    with write(database) as db:
        if enabled(db) and get(db, 'cloud_key_change') != provider:
            raise Blocked('Nyckelbytet har ersatts.')
        if new_key is None:
            cloud_market.remove_key(config, provider)
        else:
            cloud_market.save_key(config, provider, new_key)
        if enabled(db):
            put(db, 'cloud_epoch', secrets.token_hex(12))
            db.execute("DELETE FROM metadata WHERE key='cloud_key_change'")


def recover_key(database, config, provider, key):
    import cloud_provider

    with write(database) as db:
        l = current(db)
        if not l or not l['stop'] or l['phase'] not in ('unknown', 'closing'):
            raise Blocked('Återställning kräver en väntande avstängning.')
        rows = db.execute(
            """SELECT i.* FROM cloud_instances i JOIN cloud_orders o USING(label)
                           WHERE generation=? AND i.provider=? AND i.phase='closing'""",
            (l['generation'], provider),
        ).fetchall()
        if l['phase'] == 'unknown':
            order = db.execute(
                "SELECT * FROM cloud_orders WHERE generation=? AND provider=? AND phase='unknown'",
                (l['generation'], provider),
            ).fetchone()
            if not order:
                raise Blocked('Okänd beställning saknas för leverantören.')
    cloud_market.validate_key(provider, key)
    if l['phase'] == 'unknown':
        try:
            matches = cloud_provider.discover(provider, key, order['label'])
            if len(matches) != 1 or not cloud_provider.verify(provider, key, matches[0], order['label']):
                raise Blocked('Ersättningsnyckeln kunde inte knytas till exakt en server.')
        except cloud_provider.ProviderError:
            raise Blocked('Kunde inte verifiera ersättningsnyckeln.') from None
        with write(database) as db:
            changed = db.execute(
                "UPDATE cloud_orders SET key_version=? WHERE label=? AND phase='unknown' AND key_version=?",
                (fingerprint(key), order['label'], order['key_version']),
            )
            if not changed.rowcount:
                raise Blocked('Kontrollera status igen.')
            register(db, order['label'], matches[0], recovered=True)
            close(db, l['generation'])
            cloud_market.save_key(config, provider, key)
        return
    try:
        valid = rows and all(cloud_provider.verify(provider, key, remote_id(r), r['label']) for r in rows)
    except cloud_provider.ProviderError:
        valid = False
    if not valid:
        raise Blocked('Kunde inte verifiera rätt instans.')
    with write(database) as db:
        active = current(db)
        if (
            not active
            or active['generation'] != l['generation']
            or active['phase'] != 'closing'
            or any(
                not db.execute(
                    "SELECT 1 FROM cloud_instances WHERE label=? AND remote_id=? AND phase='closing'",
                    (r['label'], r['remote_id']),
                ).fetchone()
                for r in rows
            )
        ):
            raise Blocked('Kontrollera status igen.')
        version = fingerprint(key)
        cloud_market.save_key(config, provider, key)
        for r in rows:
            db.execute(
                "UPDATE cloud_instances SET key_version=?,due=0 WHERE label=? AND remote_id=?",
                (version, r['label'], r['remote_id']),
            )
            db.execute("UPDATE cloud_orders SET key_version=? WHERE label=?", (version, r['label']))


def record_evidence(database, provider, label, reference, account):
    if not re.fullmatch(r'[A-Za-z0-9._-]{6,80}', reference):
        raise Blocked('Ogiltig ärendereferens.')
    with write(database) as db:
        l = current(db)
        r = db.execute(
            "SELECT * FROM cloud_orders WHERE label=? AND provider=?", (label, provider)
        ).fetchone()
        if (
            not l
            or not r
            or l['generation'] != r['generation']
            or r['phase'] not in ('unknown', 'blocked')
            or not account
            or r['key_version'] != account
            or r['error'] == 'in_progress'
            and r['due'] > time.time()
        ):
            raise Blocked('Utfallet kan inte avstämmas.')
        db.execute(
            "UPDATE cloud_orders SET phase='closed',proof=?,checked=? WHERE label=?",
            (reference, time.time(), label),
        )
        db.execute(
            "UPDATE cloud_instances SET phase='closed',closed=? WHERE label=? AND phase='blocked'",
            (time.time(), label),
        )
        if provider == 'legacy':
            db.execute("DELETE FROM metadata WHERE key='cloud_invalid_legacy'")

            for k in ('cloud_pending_destroy', 'cloud_kept_server'):
                raw = get(db, k)
                if raw:
                    put(db, 'cloud_archived_' + k, raw)
                    db.execute('DELETE FROM metadata WHERE key=?', (k,))
        if r['phase'] == 'blocked' and r['api'] == '578':
            for instance in db.execute("SELECT * FROM cloud_instances WHERE label=?", (label,)):
                old = instance['remote_id'] if provider == 'vast' else 'runpod:' + instance['remote_id']
                if str(get(db, 'cloud_kept_server')) == old:
                    db.execute("DELETE FROM metadata WHERE key='cloud_kept_server'")
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='subtitle_jobs'").fetchone():
                    db.execute(
                        'UPDATE subtitle_jobs SET cloud_instance_id=NULL WHERE CAST(cloud_instance_id AS TEXT)=?',
                        (old,),
                    )
                if not get(db, 'cloud_invalid_legacy'):
                    pending = json.loads(get(db, 'cloud_pending_destroy', '[]'))
                    put(
                        db,
                        'cloud_pending_destroy',
                        json.dumps([v for v in pending if str(v.get('id')) != old]),
                    )
        close(db, l['generation'])


def remote_id(row):
    return int(row['remote_id']) if row['provider'] == 'vast' else row['remote_id']


def recover(database, policy, disabled=''):
    initialize(database)
    with write(database) as db:
        put(db, 'cloud_policy', policy)
        put(db, 'cloud_epoch', secrets.token_hex(12))
        put(db, 'cloud_disabled', disabled)
        put(db, 'cloud_heartbeat', str(time.time()))
        db.execute("DELETE FROM metadata WHERE key=?", (REQUEST,))
        l = current(db)
        if l:
            # Sole worker owns the lock, so the old process has no in-flight I/O.
            for target in ('cloud_orders', 'cloud_instances'):
                db.execute(f"UPDATE {target} SET due=0,error=NULL WHERE error='in_progress'")
            db.execute("UPDATE cloud_orders SET phase='unknown' WHERE phase='sent'")
            close(db, l['generation'])


def expire(db, now, busy):
    l = current(db)
    if not l or l['job'] is not None:
        return

    if l['stop'] or (busy and l['phase'] == 'ready' and now - l['activity'] >= IDLE):
        close(db, l['generation'])


def due_work(db, now):
    tasks = []
    for table, phase in [('cloud_orders', 'unknown'), ('cloud_instances', 'closing')]:
        for row in db.execute(
            f"SELECT rowid,* FROM {table} WHERE phase=? AND due<=?", (phase, now)
        ).fetchall():
            db.execute(
                f"UPDATE {table} SET due=?,error='in_progress' WHERE rowid=?", (now + 120, row['rowid'])
            )
            tasks.append((table, dict(row)))
    return tasks


def reconcile(database, config, table, row):
    import cloud_provider

    key = cloud_market.load_keys(config).get(row['provider'])
    error = 'access'
    found = []
    retry_after = 0
    verified = False
    closed = False
    if key and fingerprint(key) == row['key_version']:
        try:
            if table == 'cloud_orders':
                found = cloud_provider.discover(row['provider'], key, row['label'])
                if len(set(found)) == 1:
                    verified = cloud_provider.verify(row['provider'], key, found[0], row['label'])
                error = 'not_confirmed'
            else:
                closed = (
                    cloud_provider.destroy(
                        row['provider'],
                        key,
                        remote_id(row),
                        account_verified=True,
                        expected_label=row['label'],
                    )
                    is True
                )
                error = None if closed else 'not_confirmed'
        except Exception as exc:
            found = []
            retry_after = getattr(exc, 'retry_after', None) or 0
            error = (
                'identity'
                if isinstance(exc, ValueError) and table == 'cloud_instances'
                else 'rate_limit' if retry_after else 'provider'
            )
    with write(database) as db:
        now = time.time()
        attempt = db.execute("SELECT * FROM cloud_orders WHERE label=?", (row['label'],)).fetchone()
        l = current(db)
        if not l or l['generation'] != attempt['generation']:
            return
        retry = now + max(retry_after, 5 if row['tries'] == 0 else 15 if row['tries'] == 1 else 60)
        changed = db.execute(
            f"""UPDATE {table} SET checked=?,tries=tries+1,due=?,error=?
                            WHERE rowid=? AND label=? AND phase=? AND key_version=?""",
            (now, retry, error, row['rowid'], row['label'], row['phase'], row['key_version']),
        )
        if not changed.rowcount:
            return
        # A cleanup attempt is not evidence that a running server is healthy.
        if l['phase'] not in ('ready', 'leased'):
            db.execute('UPDATE cloud_leases SET last_checked=? WHERE generation=?', (now, l['generation']))
        if table == 'cloud_orders':
            if found:
                for raw in set(found):
                    register(db, row['label'], raw, recovered=True)
                if not verified:
                    db.execute(
                        "UPDATE cloud_instances SET phase='blocked',error='identity' WHERE label=?",
                        (row['label'],),
                    )
                    db.execute(
                        "UPDATE cloud_orders SET phase='blocked',error='identity' WHERE label=?",
                        (row['label'],),
                    )
        elif error == 'identity':
            for target in ('cloud_instances', 'cloud_orders'):
                db.execute(
                    f"UPDATE {target} SET phase='blocked',error='identity' WHERE label=? AND phase!='closed'",
                    (row['label'],),
                )
        elif closed:
            db.execute(
                "UPDATE cloud_instances SET phase='closed',closed=? WHERE rowid=?", (now, row['rowid'])
            )
            if not db.execute(
                "SELECT 1 FROM cloud_instances WHERE label=? AND phase!='closed'", (row['label'],)
            ).fetchone():
                db.execute("UPDATE cloud_orders SET phase='closed' WHERE label=?", (row['label'],))
        if l['stop'] and not l['job']:
            close(db, l['generation'])
