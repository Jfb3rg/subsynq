import fcntl
import json
import os
import ssl
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cloud_lease as journal
import cloud_provider as api
import cloud_market


class Supervisor:
    def __init__(self, database, config):
        self.database, self.config = database, config
        self.wake, self.halt = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self.loop, name='cloud-supervisor', daemon=True)
        self.busy = False
        self.server = None
        self.last_probe = 0
        self.unsafe = threading.Event()
        self.active = set()
        self.lock = None
        self.abandoned = set()

    def start(self):
        self.lock = open(self.config / '.cloud-worker.lock', 'a')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        policy = journal.fingerprint(
            json.dumps(
                [
                    os.getenv(k, '')
                    for k in (
                        'SUBSYNQ_PIPELINE',
                        'SUBSYNQ_TRANSLATION_MODEL',
                        'SUBSYNQ_REVIEW_MODEL',
                        'SUBSYNQ_CLOUD_REVIEW_MODEL',
                        'SUBSYNQ_CLOUD_TRANSLATION_MODEL',
                        'SUBSYNQ_SPECIALIST_TRANSLATION_MODEL',
                        'SUBSYNQ_CLOUD_IMAGE',
                    )
                ]
            )
        )
        journal.recover(
            self.database, policy, 'image' if os.getenv('SUBSYNQ_CLOUD_IMAGE', '').strip() else ''
        )
        self.thread.start()

    def loop(self):
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix='cloud-check') as pool:
            while not self.halt.is_set():
                self.wake.clear()
                try:
                    self.tick(pool)
                except Exception as exc:
                    print('Molntillsynen kunde inte uppdatera journalen:', type(exc).__name__, flush=True)
                self.wake.wait(2)

    def tick(self, pool):
        now = time.time()
        with journal.write(self.database) as db:
            journal.put(db, 'cloud_heartbeat', str(now))
            abandoned = tuple(self.abandoned)
            for generation in abandoned:
                db.execute(
                    "UPDATE cloud_orders SET phase='unknown' WHERE phase='sent' AND generation=?",
                    (generation,),
                )
                journal.close(db, generation, 'Starten avbröts när journalen var otillgänglig.')
            journal.expire(db, now, self.busy)
            l = journal.current(db)
            work = journal.due_work(db, now) if l else []
        self.abandoned.difference_update(abandoned)
        for table, row in work:
            identity = (table, row['rowid'])
            if identity not in self.active:
                self.active.add(identity)
                pool.submit(
                    self.background, identity, journal.reconcile, self.database, self.config, table, row
                )
        if (
            l
            and l['phase'] in ('ready', 'leased')
            and self.server
            and l['generation'] == self.server['generation']
        ):
            if now + 900 >= self.server['expires'] and not l['job']:
                self.retire(l['generation'], 'Certifikatets giltighetstid håller på att gå ut.')
            elif now - self.last_probe >= 30 and 'health' not in self.active:
                self.last_probe = now
                self.active.add('health')
                pool.submit(self.background, 'health', self.probe, self.server)

    def background(self, identity, fn, *args):
        try:
            fn(*args)
        except Exception as exc:
            print('Molnkontroll uppskjuten:', type(exc).__name__, flush=True)
        finally:
            self.active.discard(identity)
            self.wake.set()

    def probe(self, server):
        p = server['plan']
        provider = p['provider']
        key = cloud_market.load_keys(self.config).get(provider)
        status_ok = healthy = fatal = False
        if key and journal.fingerprint(key) == p['key_version']:
            try:
                info = api.instance_status(provider, key, server['instance_id'], server['label'])
                if info is None:
                    fatal = True
                price = api.rate(provider, info)
                if price is not None:
                    fatal = price > journal.amount(p['limit'])
                    status_ok = not fatal
            except ValueError:
                fatal = True
            except api.ProviderError as error:
                if error.retry_after:
                    self.last_probe = max(self.last_probe, time.time() + error.retry_after - 30)
        try:
            client = urllib.request.build_opener(urllib.request.HTTPSHandler(context=server['tls_context']))
            with client.open(server['base_url'] + '/health', timeout=8) as response:
                health = json.load(response)
                healthy = health.get('status') == 'ready'
                if healthy and health.get('device') != 'cuda':
                    fatal = True
        except Exception as exc:
            if isinstance(getattr(exc, 'reason', exc), ssl.SSLCertVerificationError):
                fatal = True
        with journal.write(self.database) as db:
            l = journal.current(db)
            if not l or l['generation'] != server['generation'] or l['phase'] not in ('ready', 'leased'):
                return
            now = time.time()
            if status_ok:
                db.execute(
                    "UPDATE cloud_instances SET price=? WHERE label=? AND phase='verified'",
                    (str(price), server['label']),
                )
                state = json.loads(journal.get(db, journal.KEY, '{}'))
                if state.get('price') != float(price):
                    server['offer']['price'] = state['price'] = float(price)
                    journal.put(db, journal.KEY, json.dumps(state))
            if now >= server['expires']:
                fatal = True
            if healthy or status_ok:
                server.pop('unreachable', None)
            elif now - server.setdefault('unreachable', now) >= 300:
                fatal = True
            fault = None if status_ok and healthy else l['health_error'] or now
            db.execute(
                "UPDATE cloud_leases SET health_error=?,last_checked=? WHERE generation=?",
                (fault, now, l['generation']),
            )
            if fatal or (fault and not l['job'] and now - fault >= 300):
                self.unsafe.set()
                journal.close(db, l['generation'], 'Molnserverns pris eller åtkomst kunde inte verifieras.')

    def order(self, gen, p, key, offer, script):
        label = journal.send(self.database, gen, p, key, offer)
        try:
            with journal.write(self.database) as db:
                journal.allowed(db, gen)
        except BaseException:
            journal.outcome(self.database, label, 'unsent')
            raise
        try:
            raw, cost = api.create(p['provider'], key, offer, script, device='cuda', label=label)
        except api.Refused as exc:
            journal.outcome(self.database, label, 'unsent' if isinstance(exc, api.NotSent) else 'rejected')
            raise
        except BaseException:
            journal.outcome(self.database, label, 'unknown')
            self.wake.set()
            raise
        try:
            with journal.write(self.database) as db:
                usable = journal.register(db, label, raw)
        except BaseException:
            # There is no durable ID yet. Retain the pre-dispatch record even on a failed emergency close.
            try:
                api.destroy(p['provider'], key, raw, account_verified=True, expected_label=label)
            finally:
                journal.outcome(self.database, label, 'unknown')
            raise
        if not usable:
            self.wake.set()
            raise journal.Blocked('Stopp är begärt.')
        return label, raw, cost

    def check_price(self, gen, p, key, label, raw, initial):
        cap = journal.amount(p['limit'])
        if initial is not None and journal.amount(initial) > cap:
            raise journal.Blocked('Hyran överstiger godkänd gräns.')
        end = time.monotonic() + 30
        for _ in range(10):
            with journal.write(self.database) as db:
                journal.allowed(db, gen)
            remaining = end - time.monotonic()
            if remaining <= 0:
                break
            try:
                info = api.instance_status(
                    p['provider'], key, raw, label, timeout=min(api.READ_TIMEOUT, remaining)
                )
                price = api.rate(p['provider'], info)
            except api.ProviderError as e:
                if e.status in (401, 403, 429):
                    raise
                price = None
            if price is not None and time.monotonic() <= end:
                return journal.verify(self.database, label, price, cap)
            if time.monotonic() >= end:
                break
            time.sleep(min(2, max(0, end - time.monotonic())))
        raise journal.Blocked('Serverns timpris kunde inte verifieras.')

    def check_price_before_ready(self, server):
        p = server['plan']
        provider = p['provider']
        key = cloud_market.load_keys(self.config).get(provider)
        if journal.fingerprint(key) != p['key_version']:
            raise journal.Blocked('Åtkomsten för hyran har ändrats.')
        info = api.instance_status(provider, key, server['instance_id'], server['label'])
        price = api.rate(provider, info)
        server['offer']['price'] = journal.verify(self.database, server['label'], price, p['limit'])

    def discard(self, label):
        with journal.write(self.database) as db:
            db.execute(
                "UPDATE cloud_instances SET phase='closing' WHERE label=? AND phase!='closed'", (label,)
            )
        self.wake.set()
        for _ in range(60):
            with journal.write(self.database) as db:
                r = db.execute("SELECT phase FROM cloud_orders WHERE label=?", (label,)).fetchone()
                if r and r[0] == 'closed':
                    return True
            time.sleep(0.5)
        return False

    def retire(self, gen, note=None):
        with journal.write(self.database) as db:
            db.execute("UPDATE cloud_orders SET phase='unknown' WHERE phase='sent' AND generation=?", (gen,))
            journal.close(db, gen, note)
        self.wake.set()

    def shutdown(self):
        try:
            with journal.write(self.database) as db:
                l = journal.current(db)
            if l:
                self.retire(l['generation'])
                until = time.monotonic() + 35
                while time.monotonic() < until:
                    with journal.write(self.database) as db:
                        if not journal.current(db):
                            break
                    time.sleep(0.5)
        finally:
            self.halt.set()
            self.wake.set()
            self.thread.join(10)
            if not self.thread.is_alive():
                self.lock.close()
