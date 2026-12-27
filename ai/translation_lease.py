"""Is the rented GPU still ours, healthy and within the approved price? Local reads only; the supervisor alone talks to the provider."""
import contextlib
import json
import math
import sqlite3
import time

WAIT_SECONDS = 90       # the supervisor asks every 30 s, and one round can take half a minute
STEP_SECONDS = .5       # the longest sleep between two readings


class LeaseError(RuntimeError):
    """The lease may not be used. `reason`: 'identity', 'stopped', 'price', 'expired', 'supervision', 'health' or 'timeout'.

    Not a GPU fault: a caller that wraps GPU errors must let this and everything raised by check() through unchanged."""

    def __init__(self, reason):
        super().__init__('Molnsessionen är inte längre verifierad.')
        self.reason = reason


def verify(worker, job, device, check, *, deadline=None):
    """Return only while the job holds a verified lease; otherwise raise LeaseError. Does nothing for local devices.

    A health_error that the supervisor has timestamped may pass: wait until it has confirmed both health and price again, for at most WAIT_SECONDS
    and never past `deadline` (absolute time.monotonic() seconds). Everything else stops at once, and so does a deadline that has already passed.
    `check()` raises when the owner, cancellation, route or model pause has changed. The caller has just made those checks, so it is only asked during
    a wait and before the lease is used again; what it raises is passed on. It must not call verify(). No database connection is open meanwhile."""
    if not device.startswith('cloud-'):
        return
    control = worker._CONTROL
    if not control:
        if job.get('_cloud_generation'):
            raise LeaseError('identity')
        return
    server = control.server
    limit = seen = None
    while True:
        if worker._CONTROL is not control or control.server is not server:
            raise LeaseError('identity')
        fault, checked = _read(worker, control, server, job, device)
        now = time.monotonic()
        if deadline is not None and now >= deadline:
            raise LeaseError('timeout')
        if fault is None and (limit is None or _timestamp(checked) and checked != seen):
            return
        if fault is not None:
            seen = checked
        if limit is None:
            limit = now + WAIT_SECONDS if deadline is None else min(now + WAIT_SECONDS, deadline)
        if now >= limit:
            raise LeaseError('timeout')
        control.unsafe.wait(min(STEP_SECONDS, limit - now))
        check()


def _read(worker, control, server, job, device):
    """(health_error, last_checked) from one consistent reading, once everything that waiting cannot mend is in order."""
    journal = worker.cloud_lease
    with contextlib.closing(sqlite3.connect(worker.DATABASE, timeout=1)) as db:
        db.execute('BEGIN')         # the supervisor writes health and price together; read them together
        lease = journal.current(db)
        price = journal.get(db, journal.KEY)
        blocked = journal.get(db, 'cloud_disabled') or journal.get(db, 'cloud_key_change')
        stale = journal.stale(db)
    if control.unsafe.is_set() or lease and lease['stop'] or blocked:
        raise LeaseError('stopped')
    if not lease or not server:
        raise LeaseError('identity')
    try:
        plan = json.loads(lease['plan'])
        same = (lease['phase'] == 'leased' and lease['job'] == job['id']
                and server['generation'] == lease['generation'] == job.get('_cloud_generation')
                and server['provider'] == plan.get('provider') and device == 'cloud-' + server['provider']
                and server['base_url'] == worker.cloud_base_url())
        expired = not server['expires'] > time.time() + 60
    except (ValueError, KeyError, TypeError, AttributeError):
        raise LeaseError('identity') from None
    if not same:
        raise LeaseError('identity')
    try:
        quote = json.loads(price)
        cap = journal.amount(plan['limit'])
        affordable = journal.amount(quote['price']) <= cap and journal.amount(quote['quoted_price']) <= cap
    except (ValueError, KeyError, TypeError):
        affordable = False
    if not affordable:
        raise LeaseError('price')
    if expired:
        raise LeaseError('expired')
    if stale:
        raise LeaseError('supervision')
    fault = lease['health_error']
    if fault is not None and not _timestamp(fault):
        raise LeaseError('health')
    return fault, lease.get('last_checked')


def _timestamp(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 < value <= time.time()
