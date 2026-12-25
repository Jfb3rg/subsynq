import os
from pathlib import Path
import re
import sys
from contextlib import contextmanager
from time import monotonic

import cpu_performance as performance
import handoff_memory
import load_policy

READER = 'nb-norwegian'
TRANSITIONS = ('retry', 'gap')
CHOICES = {'': (), '0': (), 'retry': ('retry',), 'gap': ('gap',), 'both': TRANSITIONS}


def parse(value):
    choice = CHOICES.get(str(value if value is not None else '').strip().lower())
    if choice is None:
        print('VARNING: SUBSYNQ_REUSE_MODELS har ett ogiltigt värde; återanvändning av modellvikter är avstängd.',
              file=sys.stderr, flush=True)
        return frozenset()
    return frozenset(choice)


MODE = parse(os.getenv('SUBSYNQ_REUSE_MODELS'))
_windows = {}
# Other bounded holders of the same models object (ai/unread_reuse.py). A
# window never opens inside one of them, and they never open inside a window.
_claims = set()
_unread_traces = {}


def mode_name(mode):
    return 'both' if set(mode) == set(TRANSITIONS) else next(iter(mode), '0')


def failure(error):
    names = {kind.__name__ for kind in type(error).__mro__}
    if 'JobCancelled' in names:
        return 'cancelled'
    if 'ModelPaused' in names:
        return 'paused'
    return 'error' if isinstance(error, Exception) else 'interrupted'


def model_path(reader):
    return reader.get('local_path', reader.get('name'))


def eligible(reader):
    from language_readers import reader_for
    if not isinstance(reader, dict) or reader.get('kind') != 'whisper' or reader.get('timing'):
        return False
    expected = reader_for(reader.get('language'), reader.get('id'))
    return (expected is not None and expected.get('kind') == 'whisper' and not expected.get('timing')
            and reader.get('id') == expected['id'] and bool(model_path(reader))
            and model_path(reader) == model_path(expected) and reader.get('name') == expected['name']
            and reader.get('revision') == expected.get('revision'))


def remote_proof(models):
    state = getattr(getattr(models, 'remote', None), 'runtime_state', None)
    proof = state.get('last_clip') if isinstance(state, dict) else None
    return proof if isinstance(proof, dict) else {}


def loaded_for(models, reader, backend='cpu'):
    if getattr(models, 'remote', None) is not None:
        proof = remote_proof(models)
        return (backend == 'cuda' and proof.get('name') == reader['id' if reader.get('cloud_reader') else 'name']
                and proof.get('precision') == 'float16' and type(proof.get('loaded')) is bool
                and type(proof.get('uses')) is int and proof['uses'] > 0
                and isinstance(proof.get('instance'), str) and len(proof['instance']) == 32)
    try:
        args, kwargs = getattr(models, 'active_settings', None)
    except (TypeError, ValueError):
        return False
    active = getattr(models, 'active', None)
    return (active is not None and isinstance(kwargs, dict)
            and tuple(args[:1]) == (model_path(reader),) and kwargs.get('device') == backend
            and (backend == 'cpu' or (kwargs.get('compute_type') == 'float16'
                 and getattr(getattr(active, 'model', None), 'device', None) == 'cuda')))


def revision(reader, settings):
    # Some built-in readers use unpinned HF names.
    # Resolve its local revision without loading anything or contacting the hub.
    fixed = reader.get('revision')
    if fixed is not None:
        return fixed if isinstance(fixed, str) and re.fullmatch('[a-f0-9]{40,64}', fixed) else None
    if not re.fullmatch(r'[\w-][\w.-]*/[\w-][\w.-]*', model_path(reader)):
        return None
    root = settings.get('download_root')
    if not root or settings.get('local_files_only') is not True:
        return None
    try:
        folder = Path(root) / ('models--' + model_path(reader).replace('/', '--'))
        with (folder / 'refs/main').open('rb') as ref:
            value = ref.read(66).strip()
        if re.fullmatch(b'[a-f0-9]{40}', value):
            commit = value.decode('ascii')
            if (folder / 'snapshots' / commit / 'model.bin').is_file():
                return commit
    except (OSError, TypeError, ValueError):
        pass
    return None


from memory_pressure import pressure, pressure_change

REJECTED = {'budget': 'nb_budget_rejected', 'pressure_unknown': 'nb_pressure_unknown',
            'pressure_changed': 'nb_pressure_changed'}


def budget_ok(extra=0):
    # Does not depend on performance reporting being enabled. `extra` is a
    # measured working-memory reservation for the next clip (0: unchanged rule).
    try:
        mem = performance.memory()
        # Never discount active or mapped working data. A stale or inconsistent
        # counter fails closed. Keep host and cgroup headroom independent.
        current, cold = mem.get('current'), mem.get('inactive_file', 0)
        required = ('anon', 'current', 'file', 'limit', 'available', 'inactive_file')
        if (any(type(mem.get(k)) is not int or mem[k] < 0 for k in required)
                or not cold <= mem['file'] <= current <= mem['limit']
                or mem['anon'] > current or mem.get('oom_kill') or mem.get('oom')
                or type(extra) is not int or extra < 0 or extra > mem['available']):
            return False
        return load_policy.margin(max(mem['anon'], current-cold) + extra,
                                  mem.get('limit'), mem.get('available') - extra)
    except (OSError, ValueError, TypeError):
        return False


def owner(models, job_id, reader):
    if getattr(models, 'remote', None) is not None:
        proof = remote_proof(models)
        # Native names have no pinned revision. A fresh opaque identity on every
        # load is stricter than a revision: even reloading identical files fails.
        return load_policy.Owner(job_id, getattr(models, 'attempt', 1), 'cuda', proof.get('instance'),
                                 reader.get('revision') or proof.get('instance'), proof.get('precision'),
                                 (proof.get('name'), reader['language']), reader['id'])
    args, kwargs = models.active_settings
    return load_policy.Owner(job_id, getattr(models, 'attempt', 1), kwargs.get('device'), id(models),
                             revision(reader, kwargs), kwargs.get('compute_type'),
                             (tuple(args), dict(kwargs)), reader['id'])


class _Window:
    def __init__(self, models, transition, job_id, record, backend):
        self.models, self.transition, self.job_id, self.record = models, transition, job_id, record
        self.held = None
        self.offered = False
        self.backend = backend
        self.remote = getattr(models, 'remote', None) is not None
        self.release_remote = None
        self.initial_pressure = None if self.remote else pressure()

        self.memory = handoff_memory.Trace(record, remote=self.remote)

    def margin_reason(self):
        reason = self._margin_reason()
        self.memory.pressure(reason)
        return reason

    def executor(self, reader, outcome, reason=None):
        handoff_memory.executor(self.record, reader, self.backend, reason, outcome)

    def _margin_reason(self):
        if getattr(self.models, 'qwen_pending', False):
            return 'budget'
        if self.remote:
            proof = remote_proof(self.models)
            if not 0 <= monotonic() - proof.get('measured', 0) <= 5:
                return 'stale'
            if not load_policy.gpu_budget(proof.get('memory')):
                return 'budget'
            return None
        if self.backend == 'cuda':
            from parakeet_process import whisper_cuda_memory
            if not load_policy.cuda_margin(whisper_cuda_memory()):
                return 'budget'
        if not budget_ok():
            return 'budget'
        return pressure_change(self.initial_pressure, pressure())

    def has_margin(self):
        return self.margin_reason() is None

    def metric(self, name):
        return f'model_reuse_{self.transition}_{name}'

    def count(self, key, value=1):
        performance.add(self.metric(key), value)
        if self.record['model'] == READER:  # Existing dashboards of the Norwegian specialist.
            performance.add(f'nb_reuse_{self.transition}_{key}', value)

    def rejected(self, margin):
        if margin:
            self.record['budget_check'] = margin
        if self.record['model'] == READER:
            performance.add(REJECTED.get(margin,'nb_owner_rejected'))
            performance.add('ml_nb_rejected')
        else:
            performance.add('ml_whisper_rejected')

    def elapsed(self, held):
        return int((monotonic() - held['since']) * 1000)

    def released(self, reason, held, outcome):
        releases = self.record.setdefault('releases', {})
        releases[reason] = releases.get(reason, 0) + 1
        self.record.update(outcome=outcome, reason=reason, held_ms=self.elapsed(held))
        self.count('release_' + reason)
        # E7/A19: time weights stayed resident without being used (also after cancel/error).
        # New key only; the Norwegian nb_reuse_* alias is not extended.
        performance.add(self.metric('released_held_ms'), self.record['held_ms'])

    def hold(self, reader):
        self.held = {'model': self.models.active, 'settings': self.models.active_settings,
                     'reader': reader['id'], 'language': reader['language'], 'path': model_path(reader), 'since': monotonic()}
        self.held['proof'] = remote_proof(self.models)
        self.held['owner'] = owner(self.models, self.job_id, reader)
        self.record['holds'] += 1
        if not self.memory.load_seen:
            self.memory.point('loaded')
        self.memory.load_seen = False
        self.executor(reader['id'], 'held')
        self.record.update(outcome='held', model=reader['id'])
        self.record.pop('reason', None)
        self.record.pop('budget_check', None)
        self.count('holds')

    def flush_remote(self):
        release, self.release_remote = self.release_remote, None
        if release:
            release()

    def drop(self, reason):
        held, offered = self.held, self.offered
        self.held, self.offered = None, False
        if held is None:
            return
        if self.remote:
            self.flush_remote()
        elif self.models.active is held['model']:
            self.models.release_whisper('model_reuse_' + reason)
        self.memory.point('released', models=self.models)
        self.executor(held['reader'], 'released', reason)
        self.released(reason, held, 'rejected' if offered else 'not_offered')
        if offered:
            self.count('rejected')

    def offer(self, reader):
        held = self.held
        if held is None:
            if self.record['outcome'] == 'none':
                self.record['reason'] = 'nothing_held'
            return
        if self.models.active is not held['model'] or self.models.active_settings != held['settings']:
            # SequentialASRModels already released or replaced the weights.
            self.held = None
            self.executor(held['reader'], 'released', 'released_elsewhere')
            self.released('released_elsewhere', held, 'not_offered')
            return
        if (not eligible(reader) or reader['id'] != held['reader'] or model_path(reader) != held['path']
                or reader['language'] != held['language']):
            self.drop('other_reader' if reader else 'no_receiver')
            return
        if self.remote and remote_proof(self.models) is not held['proof']:
            self.drop('owner_changed')
            return
        target = owner(self.models, self.job_id, reader)
        margin = self.margin_reason()
        budget = margin is None
        if load_policy.decide(held['owner'], target, supported=True, budget=budget) != 'reuse':
            self.rejected(margin)
            self.drop('budget' if not budget else 'owner_changed')
            return
        held['receiver'] = dict(reader)
        self.executor(reader['id'], 'offered')
        self.offered = True
        self.record['offered'] += 1
        self.count('offered')

    def received(self, used):
        if not self.offered or not used:
            return
        held = self.held
        self.held, self.offered = None, False
        milliseconds = self.elapsed(held)
        matched = self.models.active is held['model']
        if self.remote:
            proof = remote_proof(self.models)
            matched = (proof.get('instance') == held['proof']['instance'] and proof.get('loaded') is False
                       and proof.get('name') == held['proof']['name'] and proof.get('precision') == 'float16'
                       and proof.get('uses') == held['proof']['uses'] + 1)
        # Repeat the ownership check at receipt. A release/reload between the
        # offer and the first completed read cannot confirm a handoff.
        matched = matched and held['owner'] == owner(self.models, self.job_id, held['receiver'])
        self.executor(held['reader'], 'received' if matched else 'rejected',
                      None if matched else ('unconfirmed' if self.remote else 'reloaded'))
        if matched:
            performance.add(self.metric('verified'))
            self.record.update(outcome='done', held_ms=milliseconds)
            self.record.pop('reason', None)
            self.count('done')
            self.count('held_ms', milliseconds)
        else:
            self.record.update(outcome='rejected', reason='unconfirmed' if self.remote else 'reloaded',
                               held_ms=milliseconds)
            self.count('rejected')

    def close(self, reason):
        if self.held is not None:
            self.drop(reason or ('receiver_failed' if self.offered else 'no_receiver'))
        # A receiver may have succeeded but failed on the next clip in its
        # batch before reaching ordinary cleanup. Never strand cloud weights.
        self.flush_remote()
        if reason and getattr(self.models, 'active', None) is not None:
            self.models.release_whisper('model_reuse_' + reason)


def observe_loaded(models, reader):
    state = _state(models) or _unread_traces.get(id(models))
    if state is None or state.remote:
        return
    try:
        if eligible(reader) and loaded_for(models, reader, state.backend):
            state.memory.point('loaded')
            state.memory.start_compute()
    except Exception:
        performance.add('handoff_mem_missing')


def _state(models, transition=None):
    state = _windows.get(id(models))
    if state is None or state.models is not models or (transition and state.transition != transition):
        return None
    return state


@contextmanager
def window(models, transition, job, device, plan):
    if transition not in MODE:
        yield
        return
    trace = plan.setdefault('model_reuse', {'mode': mode_name(MODE), 'transitions': []})
    record = {'transition': transition, 'phase': 'gaps', 'model': None, 'outcome': 'none',
              'holds': 0, 'offered': 0}
    trace['transitions'].append(record)
    backend = load_policy.backend(device, getattr(models, 'remote', None) is not None)
    reason = ('unsupported' if not backend
              else 'nested' if id(models) in _windows or id(models) in _claims else None)
    if reason:
        record.update(outcome='ineligible', reason=reason)
        yield
        return
    state = _windows[id(models)] = _Window(models, transition, job.get('id'), record, backend)
    try:
        yield
    except BaseException as error:
        try:
            state.close(failure(error))
        except Exception as cleanup:
            print(f'VARNING: Modellen kunde inte avlastas efter avbrottet: {type(cleanup).__name__}', flush=True)
        raise
    else:
        state.close(None)
    finally:
        _windows.pop(id(models), None)


@contextmanager
def attempt(models, transition, job, reader):
    state = _state(models)
    if state is not None and state.held is not None:
        state.drop('next_attempt')
    if state is not None and state.remote:
        state.models.remote.runtime_state.pop('last_clip', None)
    if state is not None:
        state.memory.point('before_load')
    try:
        yield
    except BaseException as error:
        if state is None:
            models.release_whisper()
        else:
            state.memory.stop_compute()
            models.release_whisper('model_reuse_' + failure(error))
        raise
    if state is not None:
        state.memory.stop_compute()
        state.memory.point('after_compute')
    if (state is not None and state.transition == transition and state.job_id == job.get('id')
            and not state.offered and eligible(reader)
            and loaded_for(models, reader, state.backend)):
        state.record['model'] = reader['id']
        reason, margin = None, state.margin_reason()
        if margin is not None:
            reason = 'budget'
        elif not owner(models, state.job_id, reader).revision:
            reason = 'owner_changed'
        if reason is None:
            state.hold(reader)
        else:
            state.record.update(outcome='rejected', reason=reason)
            state.count('rejected')
            state.rejected(margin)
            models.release_whisper('model_reuse_' + reason)
            state.memory.point('released', models=models)
            state.executor(reader['id'], 'rejected', margin or reason)
    else:
        models.release_whisper()


def release_cloud(worker, models):
    state = _state(models)
    if state and state.remote and state.held:
        state.release_remote = worker.release_cloud_gpu_memory
        return
    worker.release_cloud_gpu_memory()


def finish_batch(worker, models):
    state = _state(models)
    if state is not None and state.release_remote is not None:
        state.flush_remote()
    else:
        worker.release_cloud_gpu_memory()


def finish_language_check(models, missing):
    # A cached check loaded no model. Keep only the exact pending model.
    state = _state(models, 'retry')
    held = state.held if state is not None else None
    if (not missing and held and models.active is held['model']
            and models.active_settings == held['settings']):
        return
    models.release_whisper()


def release_held(models, reason):
    state = _state(models)
    if state is not None and state.held is not None and not state.offered:
        state.drop(reason)


def offer(models, transition, reader):
    state = _state(models, transition)
    if state is not None:
        state.offer(reader)


def received(models, used=True):
    state = _state(models)
    if state is not None:
        state.received(used)
