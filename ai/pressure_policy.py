"""One capability-based controller. No model selection, replay, or lease acquisition."""
from contextlib import closing
from dataclasses import dataclass
import json
import sqlite3
import time
import urllib.request

import pipeline_text_speed
import job_attempts
import local_engine_guard
from pressure_monitor import clock, count, MAX_AGE


@dataclass(frozen=True)
class Profile:
    # Incremental working set, safe cold peak and conservative reclaimable
    # bytes in each *distinct* pool. A shared pool occurs exactly once.
    step: dict
    cold: dict
    reclaim: dict
    reserve: dict
    psi_us: int
    exclusive: object       # live owner/placement proof, not a deployment flag
    beneficial: bool


# Only populate from approved endurance results and an adapter capable of
# proving exclusive ownership. A mode switch alone cannot enable a release.
PROFILES = {}


def key(identity, device, request):
    options = request.get('options') or {}
    return (device, json.dumps(identity, sort_keys=True, separators=(',', ':')),
            options.get('num_ctx'), options.get('num_batch'), options.get('num_thread'), options.get('num_gpu'))


def fresh(samples, now):
    if len(samples) != 3:
        return False
    times = [s['sampled'] for s in samples]
    return (0 <= now-times[2] <= MAX_AGE and now-times[0] <= 7500
            and all(0 < b-a <= MAX_AGE for a,b in zip(times,times[1:]))
            and times[2]-times[0] >= 2000
            and all(s.get('generation') == samples[0].get('generation') for s in samples))


def capacity(sample, now):
    """No adding free VRAM and free RAM or charging the same weights twice."""
    pools = {}
    if count(sample.get('available')) and 0 <= now-sample.get('host_at', sample['sampled']) <= MAX_AGE:
        pools['host'] = sample['available']
    if count(sample.get('current')) and count(sample.get('limit')) and sample['limit']:
        pools['engine'] = max(0, sample['limit']-sample['current'])
    if (count(sample.get('vram_free')) and sample.get('vram_total', 0) > 0
            and 0 <= now-sample.get('gpu_at', sample['sampled']) <= MAX_AGE):
        pools['gpu'] = sample['vram_free']
    return pools


def decide(profile, samples, now, cold=False):
    """Pure decision; a deadline or unavailable measurement never implies pressure."""
    if not profile or not fresh(samples, now):
        return 'unknown'
    need = profile.cold if cold else profile.step
    if not need or not all(need.keys() == m.keys() for m in
                           (profile.reserve, profile.reclaim, profile.cold, profile.step)):
        return 'unknown'
    if 'gpu' in need and any('gpu_seq' in s for s in samples):
        ids = [s.get('gpu_seq') for s in samples]
        if not all(map(count, ids)) or not ids[0] < ids[1] < ids[2]:
            return 'unknown'
    for pool, stamp in [('gpu','gpu_at'),('host','host_at')]:
        if pool in need:
            times = [s.get(stamp, s['sampled']) for s in samples]
            if not (all(count(t) and t <= now and abs(t-s['sampled']) <= MAX_AGE
                        for t,s in zip(times,samples))
                    and all(0 < b-a <= MAX_AGE for a,b in zip(times,times[1:]))
                    and now-times[-1] <= MAX_AGE and times[-1]-times[0] >= 2000 and now-times[0] <= 7500):
                return 'unknown'
    # Host and device are sampled independently of the engine producer.
    capacities = [capacity(s, max([s['sampled']] + [s.get(stamp,0) for pool, stamp in
                  (('gpu','gpu_at'), ('host','host_at')) if pool in need])) for s in samples]
    if not all(need.keys() <= c.keys() for c in capacities):
        return 'unknown'
    if any(not count(v) for m in (profile.reserve, profile.reclaim, profile.cold, profile.step)
           for v in m.values()) or not count(profile.psi_us) or not profile.psi_us:
        return 'unknown'
    def short(c, pool):
        return c[pool] < need[pool] + profile.reserve[pool]
    # File-backed weights may be reclaimable. Never treat those bytes as
    # assured room or as proof of a shortage.
    if 'engine' in need and any(short(c, 'engine') and
            c['engine'] + s.get('file', s['current']) >= need['engine'] + profile.reserve['engine']
            for s, c in zip(samples, capacities)):
        return 'unknown'
    if cold:
        if all(not short(capacities[-1], p) for p in need):
            return 'ready'
        return 'insufficient' if any(all(short(c,p) for c in capacities) for p in need) else 'unknown'
    low = [p for p in need if all(short(c, p) for c in capacities)]
    def increased(k, by):
        return all(k in a and k in b and b[k]-a[k] >= by for a,b in zip(samples, samples[1:]))
    if not low:
        return 'ready'
    if 'gpu' not in low and not (increased('max', 1) or increased('high', 1) or increased('psi', profile.psi_us)):
        return 'unknown'
    if not profile.beneficial:
        return 'unknown'
    if any(capacities[-1][p] + profile.reclaim[p] < profile.cold[p] + profile.reserve[p] for p in need):
        return 'decline'
    return 'release'


def reserve(database, job):
    """A consumed reservation survives a process restart and a later claim."""
    with closing(sqlite3.connect(database, timeout=.2)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        if not job_attempts.owns(db, job['id'], job['_owner']):
            return False
        return db.execute("""INSERT OR IGNORE INTO metadata(key,value)
                             SELECT ?, '1' FROM subtitle_jobs WHERE id=? AND status='translating'""",
                          ('pressure_spent_' + str(job['id']), job['id'])).rowcount == 1


def unload(session, model, actual, deadline):
    w = session.w
    if not session.cloud:
        local_engine_guard.release(w.DATABASE, w.TRANSLATE_URL, model, deadline)
        return
    # No broad end-of-lease cleanup here. Address only the verified model.
    url = w.TRANSLATE_URL
    req = urllib.request.Request(url, data=json.dumps(dict(model=actual, keep_alive=0)).encode(),
                                 headers={'Content-Type':'application/json'})
    reply = local_engine_guard.request(req, deadline)
    if (not isinstance(reply, dict) or reply.get('error') or reply.get('done') is not True
            or reply.get('done_reason') != 'unload' or reply.get('model') not in (actual, actual+':latest')):
        raise RuntimeError('Ingen bekräftelse från den hyrda modellmotorn.')
    while time.monotonic() < deadline:
        session.check(model, deadline)
        status = local_engine_guard.request(url[:-len('generate')]+'ps', deadline)
        if not isinstance(status, dict) or status.get('error') or not isinstance(status.get('models'), list):
            break
        if not status['models']:
            return
        time.sleep(min(.2, max(0,deadline-time.monotonic())))
    raise RuntimeError('Molnmotorn är inte bekräftat tom.')


def owns_decision(monitor, session, model):
    """The legacy guard yields only while this very request is covered."""
    managed = monitor.managed
    if not managed or session is None or monitor.mode != 'apply':
        return False
    owner, name, actual, resource, profile, generation = managed
    if (owner is not session or name != model or monitor.generation != generation
            or not session.stable or not session.pending or not session.active
            or session.block or PROFILES.get(resource) is not profile):
        return False
    try:
        return (session.pending[0] == actual and session.active[0].get('model') == name
                and key(session.pending[1], session.device, session.active[0]) == resource
                and bool(profile.exclusive(session, actual)))
    except Exception:
        return False


def observations(monitor, profile):
    return tuple(monitor.card_history if 'gpu' in profile.step else monitor.history)


def guard(session, monitor, request, actual):
    """Called after lookup and before a real base request, never inside a retry."""
    if monitor and monitor.blocked:
        raise RuntimeError('Motorn väntar på verifierad avlastning eller bekräftad minnesmarginal.')
    if not monitor:
        return
    monitor.managed = None
    m = monitor.metrics
    w = session.w
    model = request['model']
    previous = session.previous_model
    if not session.pending or session.block or not session.stable:
        m.setdefault('p_action', 6)
        return
    identity = session.pending[1]
    resource = key(identity, session.device, request)
    profile = PROFILES.get(resource)
    if not profile or w.LLM_PARALLEL != 1 or (not session.cloud and not getattr(w.MODEL_JOB, 'guard_local', False)):
        m.setdefault('p_action', 5)
        return
    cold = not getattr(w.MODEL_JOB, 'used', False) or previous != model
    if monitor.consumed and not cold:
        return
    with monitor.lock:
        if monitor.busy or session.cloud != monitor.remote:
            return
        samples = observations(monitor, profile)
        generation = monitor.generation
    try:
        if not profile.exclusive(session, actual):
            return
    except Exception:
        return
    decision = decide(profile, samples, clock(), cold)
    if decision in ('unknown', 'decline'):
        m.setdefault('p_action', 5)
        return
    if monitor.mode == 'apply':
        monitor.managed = (session, model, actual, resource, profile, generation)
    if decision == 'ready':
        return
    if not cold and (not session.first_query or session.unsaved or session.active[2] != 'single'):
        m.setdefault('p_action', 6)
        return
    if monitor.mode != 'apply':
        kind = 'p_proposals' if decision == 'release' else 'p_shortages'
        m[kind] = m.get(kind,0) + 1
        m.setdefault('p_decision_seq', monitor.seq+1)
        m['p_action'] = 1 if decision == 'release' else 3
        return
    if decision == 'insufficient':
        m['p_action'] = 3
        raise RuntimeError('Verifierad minnesmarginal saknas för nästa laddning.')
    deadline = time.monotonic() + 20
    if session.cloud:
        control = w._CONTROL
        if not control or control.server['expires'] - time.time() < 90:
            return
    session.check(model, deadline)
    if session.profile(actual, loaded=True) != identity:
        raise RuntimeError('Modellidentiteten ändrades före avlastning.')
    if time.monotonic() >= deadline or not profile.exclusive(session, actual):
        return
    with monitor.lock:
        if (monitor.busy or generation != monitor.generation or not monitor.history
                or samples[-1].get('generation') != monitor.history[-1].get('generation')
                or decide(profile, observations(monitor, profile), clock()) != 'release'):
            return
    try:
        if not reserve(w.DATABASE, session.job):
            return
    except sqlite3.Error:
        return
    monitor.consumed = True
    monitor.managed = None
    session.check(model, deadline)
    if time.monotonic() >= deadline or not profile.exclusive(session, actual):
        return
    with monitor.lock:
        if (monitor.busy or generation != monitor.generation or not monitor.history
                or samples[-1].get('generation') != monitor.history[-1].get('generation')
                or decide(profile, observations(monitor, profile), clock()) != 'release'):
            return
    monitor.blocked = True
    m['p_action'] = 4
    started = clock()
    with w.performance.auxiliary('unload'):
        unload(session, model, actual, deadline)
    released = clock()
    m.update(p_release_ms=released-started, p_action=7)
    w.performance.release('pressure', llm=True)
    w.performance.add('llm_releases')
    pipeline_text_speed.engine_released(w.MODEL_JOB, model, confirmed=True)
    tracker = getattr(w.MODEL_JOB,'speed_tracker',None)
    if tracker:
        tracker.engine_released(model, confirmed=True)
    w.MODEL_JOB.used = False
    w.MODEL_JOB.engine_slow = False
    w.MODEL_JOB.best_prompt_speed = 0.
    with monitor.lock:
        monitor.trend.reset()
    while time.monotonic() < deadline:
        session.check(model, deadline)
        with monitor.lock:
            after = observations(monitor, profile)
            if generation != monitor.generation or monitor.busy:
                break
        if (after and after[0]['sampled'] > released
                and after[0].get('generation') == samples[-1].get('generation')
                and decide(profile, after, clock(), cold=True) == 'ready'):
            if (session.profile(actual) != identity or not profile.exclusive(session, actual)
                    or time.monotonic() >= deadline):
                break
            session.check(model, deadline)
            with monitor.lock:
                if generation != monitor.generation or decide(profile, observations(monitor, profile), clock(), cold=True) != 'ready':
                    break
            m['p_action'] = 2
            monitor.blocked = False
            monitor.next_load = True
            return
        time.sleep(.2)
    raise RuntimeError('Minnesmarginalen efter avlastning kunde inte bekräftas.')
