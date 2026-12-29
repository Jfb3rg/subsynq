"""One base translation pass. No persisted decisions, no re-entry from repairs."""
import contextlib
import hashlib
import http.client
import json
import re
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path

import cpu_performance as performance
import file_generation
import job_attempts
import pressure_policy
import specialist_translation as specialist
import translation_identity
import translation_lease
import translation_recovery as transport
import translation_settings as settings

STORAGE_ERRORS = (sqlite3.Error, OSError, ValueError, IndexError, TypeError)
MAX_JOB_MS = 180000
BLOCK = 16


class RecomputeBlock(Exception):
    """Only raised before a new request. No text from this block may leave the pass."""


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def elapsed(start):
    return round(1000 * (time.monotonic() - start))


def media_key(instance, job):
    return digest([instance, str(job['media_path'])])


def scope(job, version, epoch):
    path = Path(job['media_path'])
    before = path.stat()
    proof = file_generation.content_proof(path)
    after = path.stat()
    audio = (job.get('language_reader_plan') or {}).get('audio_sha256')
    track = job.get('audio_stream')
    if not proof or file_generation.identity(before) != file_generation.identity(after) or (
            before.st_ctime_ns != after.st_ctime_ns or type(track) is not int or track < 0
            or not isinstance(audio,str) or not re.fullmatch('[a-f0-9]{64}', audio)):
        return None
    return digest(['base-v1', version, proof, after.st_size, after.st_mtime_ns, audio, track, epoch])


def maintain(worker):
    from translation_resume import Store
    _, _, epoch, cleared, instance = settings.read(worker.DATABASE)
    if not instance:
        return
    store = Store(worker.CONFIG, worker.DATABASE, instance)
    if epoch != cleared:
        store.discard_all()
        with contextlib.closing(sqlite3.connect(worker.DATABASE, timeout=1)) as db, db:
            if settings.state(db)[2] == epoch:
                db.execute('INSERT OR REPLACE INTO metadata(key,value) VALUES (?,?)', (settings.CLEARED, epoch))
    store.prune()
    with contextlib.closing(sqlite3.connect(worker.DATABASE,timeout=1)) as db, db:
        # A refusal marker outlives the attempt, even if a private database was locked.
        for target in ('sv', 'en'):
            prefix = f'translation_draft.{target}.'
            db.execute("""DELETE FROM metadata WHERE key GLOB ? AND NOT EXISTS (
                           SELECT 1 FROM subtitle_jobs WHERE ? || id=metadata.key)""",
                       (prefix + '[0-9]*', prefix))
        db.execute("""DELETE FROM metadata WHERE key GLOB 'pressure_spent_[0-9]*'
                      AND NOT EXISTS (SELECT 1 FROM subtitle_jobs j
                          WHERE 'pressure_spent_' || j.id=metadata.key
                          AND j.status NOT IN ('completed','cancelled','failed','deleted','quality_failed'))""")
        db.execute("DELETE FROM metadata WHERE key GLOB 'translation_partial_en.[0-9]*'")
        db.execute("""DELETE FROM metadata WHERE key GLOB 'translation_wait_ms.[0-9]*'
                      AND NOT EXISTS (SELECT 1 FROM subtitle_jobs j
                          WHERE 'translation_wait_ms.' || j.id=metadata.key
                          AND j.status NOT IN ('completed','cancelled','failed','deleted','quality_failed'))""")


def _handle(worker, job, target):
    handle = getattr(worker.MODEL_JOB, 'draft_handle', None)
    if (handle and handle.job_id == job['id'] and handle.owner == job.get('_owner')
            and handle.target == target):
        return handle


def discard(worker, job, target=None):
    if not worker.STANDARD_PIPELINE or not job.get('_owner'):
        return
    for language in ((target,) if target else ('sv','en')):
        handle = _handle(worker, job, language)
        if handle:
            try:
                handle.mark('blocked')
                handle.discard()
            except STORAGE_ERRORS:
                performance.add('draft_' + language + '_unavailable')


@contextlib.contextmanager
def reviewing(worker, job, target):
    """Persist the fence before a refusal can occur. A failed cleanup cannot restore a refusal."""
    handle = _handle(worker, job, target)
    if not handle:
        yield
        return
    import local_engine_guard as guard

    def fence(timeout):
        worker.check_cancelled(job['id'])
        handle.mark('blocked', timeout=timeout)

    try:
        guard.patiently(fence, time.monotonic() + guard.BUSY_SECONDS)
    except (sqlite3.Error, guard.StorageBusy) as error:
        raise RuntimeError('Granskningen kunde inte starta eftersom utkasten inte kunde spärras.') from error
    worker.check_cancelled(job['id'])
    try:
        yield
    except (worker.SourceQualityError, worker.TranslationReviewResponseError, worker.JobCancelled):
        discard(worker, job, target)
        raise
    except Exception:
        # A technical interruption provides no quality verdict.
        with contextlib.suppress(*STORAGE_ERRORS):
            handle.mark('open')
        raise
    # Approved answers survive a technical interruption until publication.
    with contextlib.suppress(*STORAGE_ERRORS):
        handle.mark('open')


@contextlib.contextmanager
def base(worker, job, target):
    if not worker.STANDARD_PIPELINE or not job.get('_owner') or worker.MODEL_JOB.job_id != job['id']:
        yield
        return
    worker.MODEL_JOB.draft_handle = None
    session = Session(worker, job, target)
    worker.MODEL_JOB.draft_handle = session.handle
    token = specialist._draft.set(session)
    try:
        yield
        session.check_block()
    except Exception as error:
        if isinstance(error, worker.JobCancelled):
            discard(worker, job, target)
        elif session.saved or session.hits:
            session.add('remaining', session.saved + session.hits)
        raise
    finally:
        specialist._draft.reset(token)
        session.add("base_ms", elapsed(session.started))


class Session:
    def __init__(self, worker, job, target):
        self.started = time.monotonic()
        self.stage = 'generation'
        self.attempt_number = 0
        self.w, self.job, self.target = worker, job, target
        self.prefix = 'draft_' + target + '_'
        self.row_hits = self.hits = self.saved = self.ready = 0
        self.hit = self.replayed = self.stable = self.recover = False
        self.handle = self.active = self.first = self.pending = self.block = None
        self.identities = {}
        self.previous_model = None
        self.safe_boundary = self.unsaved = self.first_query = False
        self.buffer = []
        self.restart = None
        self.skip_until = -1
        self.index = 0
        self.device = worker.MODEL_JOB.device
        self.cloud = self.device.startswith('cloud-')
        try:
            enabled, self.recover, self.epoch, cleared, self.instance = settings.read(worker.DATABASE)
            if not enabled:
                self.add('disabled')
                return
            fingerprint = scope(job, worker.VERSION, self.epoch)
            if not fingerprint or not self.instance or self.epoch != cleared:
                self.add('unavailable')
                return
            from translation_resume import Store
            store = Store(worker.CONFIG, worker.DATABASE, self.instance)
            from local_engine_guard import locked
            args = (job['id'], job['_owner'], media_key(self.instance, job), target, fingerprint)
            try:
                self.handle = store.begin(*args)
            except (sqlite3.OperationalError, TimeoutError) as error:
                if not isinstance(error, TimeoutError) and not locked(error):
                    raise
                self.handle = store.begin(*args)
            if self.handle:
                # The queue can settle a crashed English pass as a completed Swedish job.
                self.handle.mark('open', initial=True)
                self.stable = True
        except STORAGE_ERRORS:
            self.handle = None
            self.add('unavailable')

    def add(self, field, count=1):
        performance.add(self.prefix + field, count)

    def prepare(self, rows, languages, basis, given, primary_model):
        self.primary_model = primary_model
        self.total = len(rows)
        if self.stable:
            self.refs = {r['id']: specialist.stable_reference(r) for r in rows}
            self.facts = {i: (ref, languages.get(i), basis.get(i), given.get(i)) for i,ref in self.refs.items()}
            self.order = list(self.refs)
            self.positions = {key:i for i,key in enumerate(self.order)}

    def run_rows(self, rows, process, result, done, passage):
        """Only provisional hits can be rewound. A miss closes the block before generation."""
        self.index = 0
        while self.index < len(rows):
            try:
                self.checkpoint = (self.index, len(result), passage[:] if passage is not None else None)
                process(rows[self.index])
                self.safe_boundary = bool(self.saved and not self.block and not self.unsaved)
                if self.index + 1 == len(rows):
                    self.check_block()
                self.index += 1
            except RecomputeBlock:
                self.safe_boundary = False
                self.skip_until = self.last_provisional
                self.index, size, prior = self.restart
                for item in result[size:]:
                    done.pop(item['id'], None)
                del result[size:]
                if passage is not None:
                    passage[:] = prior
                self.buffer.clear()
                self.hit = False
                self.restart = None

    def finished(self, copy=False):
        if self.block:
            self.buffer.append((copy, self.hit))
            self.hit = False
        else:
            self.commit_row(copy, self.hit)
            self.hit = False

    def commit_row(self, copy, hit):
        self.ready += 1
        self.add('rows')
        if copy:
            self.add('copied')
        if hit:
            self.row_hits += 1
            self.add('hit_rows')
        if self.ready == 1 or self.ready == self.total or self.ready % 10 == 0:
            self.progress()

    def progress(self, suffix=''):
        message = f'Översätter ({self.target}) · {self.ready} av {self.total} · {self.row_hits} med sparade svar'
        if self.target == 'en':
            message = f'Svensk text klar · engelska {self.ready} av {self.total} · {self.row_hits} med sparade svar'
        progress = 61 + int(28 * self.ready / max(1,self.total)) if self.target == 'sv' else 98 + int(self.ready == self.total)
        self.w.update_job(self.job['id'], 'translating', progress, message + suffix)

    def check(self, model, deadline=None):
        self.check_access(model)
        if self.cloud:
            translation_lease.verify(self.w, self.job, self.device, lambda: self.check_access(model),
                                     deadline=deadline)

    def check_access(self, model):
        w = self.w
        w.check_cancelled(self.job['id'])
        w.require_text_model(model)
        if self.device != w.MODEL_JOB.device or bool(w.cloud_base_url()) != self.cloud:
            raise RuntimeError('Översättningens körväg har ändrats.')
        with contextlib.closing(sqlite3.connect(w.DATABASE, timeout=1)) as db:
            if not job_attempts.owns(db, self.job['id'], self.job['_owner']):
                raise RuntimeError('Jobbet har en ny ägare.')
            if self.stable:
                enabled, _, epoch, cleared, instance = settings.state(db)
                if not enabled or epoch != cleared or epoch != self.epoch or instance != self.instance:
                    raise RuntimeError('Utkasten har spärrats.')

    def query(self, ask, request, row, meta, source, kind):
        self.first_query, self.safe_boundary = self.safe_boundary, False
        if self.block and (kind == 'pair' or self.block[0] != request['model'] or self.block[2] >= BLOCK):
            self.check_block()
        self.check(request['model'])
        self.pending = None
        self.replayed = False
        self.active = (request, source, kind)
        self.binding = None
        if self.handle is not None:
            ids = (meta or {}).get('ids') or [row['id']]
            lo = max(0, min(self.positions[i] for i in ids)-1)
            hi = max(self.positions[i] for i in ids)+2
            window = [self.facts[i] for i in self.order[lo:hi]]
            self.binding = digest([kind, row['id'], self.target, source, meta, window])
        try:
            answer = ask(request)
            if answer is not None and not self.replayed:
                before = self.saved
                if self.pending:
                    self.save(answer)
                if self.saved == before:
                    self.unsaved = True
            return answer
        finally:
            self.active = self.pending = None

    def profile(self, name, loaded=False, timeout=5):
        start = time.monotonic()
        try:
            return translation_identity.profile(self.w.TRANSLATE_URL, name, self.device, loaded=loaded, timeout=min(timeout,5))
        finally:
            self.add('verify_count')
            self.add('verify_ms',elapsed(start))

    def check_block(self):
        if self.block:
            model, identity, count = self.block
            self.check(model)
            current = self.profile(self.w.shown_model_name(model))
            self.check(model)
            self.block = None
            if current is None:
                self.add('identity')
                raise RecomputeBlock()
            if current != identity:
                self.add('identity')
                raise RuntimeError('Modellidentiteten ändrades under återläsning. Utkasten kan inte användas.')
            self.hits += count
            self.add('hits', count)
            for copy, hit in self.buffer:
                self.commit_row(copy, hit)
            self.buffer.clear()
            self.restart = None

    def lookup(self, request, actual):
        start = time.monotonic()
        try:
            return self._lookup(request, actual)
        finally:
            self.add('lookup_ms', elapsed(start))

    def _lookup(self, request, actual):
        """Called only after all request rewrites, before preload and dispatch."""
        options = request.get('options', {})
        if (self.binding is None or options.get('temperature') != 0 or type(options.get('seed')) is not int
                or request.get('format') or request.get('keep_alive') == 0):
            self.check_block()
            return None
        model, source = request['model'], self.active[1]
        if self.block and (self.block[0] != model or self.block[2] >= BLOCK):
            self.check_block()
        identity = self.block[1] if self.block else self.profile(actual)
        if not identity:
            self.add('identity')
            return None
        # A failed profile read may be followed by a confirmed model change on recomputation.
        if self.identities.setdefault(actual, identity) != identity:
            self.add('identity')
            raise RuntimeError('Modellidentiteten ändrades under översättning.')
        key = digest([self.binding, identity, request, actual,
                      'cloud-gpu' if self.cloud else self.device,
                      getattr(self.w.MODEL_JOB, 'preflight_tokens', None),
                      getattr(self.w.MODEL_JOB, 'requested_ctx', None),
                      getattr(self.w.MODEL_JOB, 'context_profile_verified', False)])
        try:
            answer = None if self.index <= self.skip_until else self.handle.get(key)
        except STORAGE_ERRORS:
            self.add('unavailable')
            self.check_block()
            # This handle reopens SQLite and validates generation and ownership on every operation.
            return None
        if answer is not None:
            replay = dict(response=answer, done=True, done_reason='stop', model=actual)
            if specialist.complete_answer(replay, source):
                self.check(model)
                if self.active[2] == 'pair' or model != self.primary_model:
                    # Validate each alternative inside its own row's pause handler.
                    # A pair may follow a fresh single. Never rewind across it.
                    current = self.profile(actual)
                    self.check(model)
                    if current is None:
                        self.add('identity')
                        return None
                    if current != identity:
                        raise RuntimeError('Modellidentiteten ändrades under återläsning.')
                    self.hits += 1
                    self.add('hits')
                else:
                    if not self.block:
                        self.restart = self.checkpoint
                    self.last_provisional = self.index
                    self.block = (model, identity, self.block[2]+1 if self.block else 1)
                self.hit = self.replayed = True
                return replay
            self.add('invalid_record')
        self.check_block()
        self.pending = (actual, identity, key)
        self.add('missing')
        return None

    def save(self, answer):
        actual, expected, key = self.pending
        if not specialist.complete_answer(answer, self.active[1]):
            self.add('invalid_record')
            return
        current = self.profile(actual, loaded=True)
        if not current:
            self.add('identity')
            return
        if expected != current:
            self.add('identity')
            raise RuntimeError('Översättningsmodellen ändrades under anropet.')
        self.check(self.active[0]['model'])
        started = time.monotonic()
        try:
            if self.handle.put(key, answer['response']):
                self.saved += 1
                self.add('stored')
            else:
                self.add('unavailable')
        except STORAGE_ERRORS:
            self.add('unavailable')
        finally:
            self.add('write_ms', elapsed(started))


    def fault(self, reason, status=None):
        code = settings.FAULTS.index(reason)
        stage = settings.STAGES.index(self.stage)
        at = elapsed(self.started)
        status = status if type(status) is int and 300 <= status <= 599 else 0
        if self.first is None:
            self.first = reason
            performance.draft_value(self.prefix+'first', code)
            performance.draft_value(self.prefix+'first_stage', stage)
            performance.draft_value(self.prefix+'first_ms', at)
            performance.draft_value(self.prefix+'first_status', status)
            performance.draft_value(self.prefix+'first_try', self.attempt_number)
        performance.draft_value(self.prefix+'last', code)
        performance.draft_value(self.prefix+'last_stage', stage)
        performance.draft_value(self.prefix+'last_ms', at)
        performance.draft_value(self.prefix+'last_try', self.attempt_number)
        performance.draft_value(self.prefix+'status', status)
        self.decision('stopped')

    def decision(self, result):
        performance.draft_value(self.prefix+'decision', settings.DECISIONS.index(result))

    def probe(self, category, status):
        self.add('probes')
        if category:
            self.fault(category, status)

    def reserve(self, refund=0):
        """Reserve up front. A dead worker cannot spend the same window twice."""
        key = 'translation_wait_ms.' + str(self.job['id'])
        with contextlib.closing(sqlite3.connect(self.w.DATABASE, timeout=1)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            if not job_attempts.owns(db, self.job['id'], self.job['_owner']):
                return 0
            found = db.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
            used = int(found[0]) if found else 0
            if not 0 <= used <= MAX_JOB_MS:
                return 0
            amount = -min(used,refund) if refund else min(MAX_JOB_MS-used,90000)
            db.execute("INSERT OR REPLACE INTO metadata(key,value) VALUES (?,?)",(key,str(used+amount)))
            return amount

    def send(self, request, actual):
        """Only base translations reach this policy. No re-entry on an ambiguous send."""
        model = request['model']
        w = self.w
        self.check(model)
        pressure_policy.guard(self, performance.pressure(), request, actual)
        self.safe_boundary = False
        self.add('queries')
        reserved = 0
        start = time.monotonic()
        deadline = start + 900
        try:
            for index in range(3):
                self.check(model, deadline)
                if self.cloud and w._CONTROL:
                    deadline = min(deadline,time.monotonic()+w._CONTROL.server['expires']-time.time()-60)
                try:
                    self.stage = 'generation'
                    self.attempt_number = index + 1
                    result = self.attempt(request, actual, index, deadline)
                except (OSError, http.client.HTTPException) as exc:
                    detail = ''
                    if isinstance(exc, urllib.error.HTTPError):
                        with contextlib.closing(exc), contextlib.suppress(ValueError, AttributeError, OSError, http.client.HTTPException):
                            detail = w.strict_json.loads(exc.read(65536)).get('error', '')
                    reason = transport.classify(exc, detail)
                    if reason == 'timeout':
                        performance.add('timeouts')
                    self.fault(transport.diagnostic(reason, detail), getattr(exc,'code',None))
                    if not self.recover or index == 2 or reason not in transport.RETRYABLE:
                        raise self.failure(reason) from None
                    if not reserved:
                        retry_start = time.monotonic()
                        reserved = self.reserve()
                        deadline = min(deadline, retry_start + reserved/1000)
                    self.progress(f' · Väntar på motorn · försök {index+2} av 3')
                    self.stage = 'probe'
                    waiting = time.monotonic()
                    try:
                        with performance.auxiliary('probe'):
                            if not transport.wait_ready(w.TRANSLATE_URL, deadline, lambda: self.check(model, deadline),
                                                        on_probe=self.probe):
                                raise self.failure(reason) from None
                    finally:
                        self.add('wait_ms',elapsed(waiting))
                    self.stage = 'verification'
                    if self.pending and self.profile(actual, timeout=max(.001,deadline-time.monotonic())) != self.pending[1]:
                        self.fault('model')
                        raise self.failure('model') from None
                else:
                    if index:
                        self.add('recovered')
                        self.decision('resumed')
                    return result
        except w.JobCancelled:
            if self.first is not None:
                self.decision('cancelled')
            raise
        finally:
            self.add('fresh_ms',elapsed(start))
            if reserved:
                refund = reserved - elapsed(retry_start)
                if refund > 0:
                    with contextlib.suppress(sqlite3.Error):
                        self.reserve(refund)

    def failure(self, reason):
        from i18n import t
        return RuntimeError('Översättningen avbröts · ' + t('draft_' + reason,'sv'))

    def attempt(self, request, actual, index, deadline):
        w = self.w
        result = None
        status = 'model_error'
        model = request['model']
        if time.monotonic() >= deadline:
            raise TimeoutError()
        if self.cloud and not w.is_cloud_cpu(self.device):
            from gpu_policy import PlacementError, require_cloud_gpu
            if w.MODEL_JOB.cloud_loaded is None:
                w.MODEL_JOB.cloud_loaded = set()
            w.MODEL_JOB.cloud_loaded.add(actual)
            def open_gpu(message, **kwargs):
                if isinstance(message, str):
                    self.stage = 'placement'
                elif json.loads(message.data).get('keep_alive') == 0:
                    with performance.auxiliary('unload'):
                        return transport.open_request(message, **kwargs)  # cleanup after failed placement
                else:
                    self.stage = 'preload'
                self.add(self.stage + '_count')
                with performance.auxiliary(self.stage):
                    return transport.open_request(message, **kwargs)

            started = time.monotonic()
            try:
                request = require_cloud_gpu(w.TRANSLATE_URL, request, actual, lambda: self.check(model, deadline),
                                            deadline=deadline, opener=open_gpu)
            except PlacementError:
                self.stage = 'placement'
                self.fault('gpu')
                raise
            finally:
                self.add('gpu_ms', elapsed(started))
            self.stage = 'generation'
            self.check(model, deadline)
        if time.monotonic() >= deadline:
            raise TimeoutError()
        if not self.cloud and getattr(w.MODEL_JOB, 'guard_local', False) is True:
            import local_engine_guard
            local_engine_guard.mark(w.DATABASE, w.TRANSLATE_URL, model, check=lambda: self.check(model),
                                    deadline=min(deadline, time.monotonic()+local_engine_guard.BUSY_SECONDS))
        started = time.monotonic()
        self.add('attempts')
        performance.context(getattr(w.MODEL_JOB,'requested_ctx',None), request.get('options',{}).get('num_ctx'))
        performance.service_attempt()
        performance.add('http')
        if index:
            self.add('retries')
            performance.add('retries')
        w.MODEL_JOB.used = True
        w.log_model_timing('model_start',request,started)
        try:
            req = urllib.request.Request(w.TRANSLATE_URL, data=json.dumps(request,ensure_ascii=False).encode(),
                                         headers={'Content-Type':'application/json'})
            with transport.open_request(req, deadline=deadline) as res:
                result = w.strict_json.loads(res.read())
            self.check(model)
            if not isinstance(result,dict):
                result = None
                raise ValueError()
            if result.get('model') not in (actual,actual+':latest'):
                self.fault('model')
                raise self.failure('model')
            if (result.get('done') is not True or result.get('done_reason') != 'stop'
                    or result.get('error') or result.get('truncated') or result.get('prompt_truncated')
                    or (self.active[2] != 'pair' and not specialist.complete_answer(result,self.active[1]))):
                raise ValueError()
            status = 'model_complete'
            if specialist.complete_answer(result,self.active[1]):
                self.add('answers')
            return result
        except ValueError:
            self.fault('invalid_reply')
            raise self.failure('invalid_reply') from None
        finally:
            performance.ollama(result,actual)
            performance.add('llm_stops' if status == 'model_complete' else 'llm_errors')
            performance.request_time(started,time.monotonic())
            w.log_model_timing(status,request,started,result=result)
