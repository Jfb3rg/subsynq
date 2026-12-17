import os
import sys
from contextlib import contextmanager
from time import monotonic

import cpu_performance as performance

READER = 'nb-norwegian'
TRANSITIONS = ('retry', 'gap')
CHOICES = {'': (), '0': (), 'retry': ('retry',), 'gap': ('gap',), 'both': TRANSITIONS}


def parse(value):
    choice = CHOICES.get(str(value if value is not None else '').strip().lower())
    if choice is None:
        print('VARNING: SUBSYNQ_DEV_REUSE_NB har ett ogiltigt värde; återanvändning av NB-Whisper är avstängd.',
              file=sys.stderr, flush=True)
        return frozenset()
    return frozenset(choice)


MODE = parse(os.environ.get('SUBSYNQ_DEV_REUSE_NB'))
_windows = {}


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
    return (isinstance(reader, dict) and reader.get('id') == READER and reader.get('kind') == 'whisper'
            and not reader.get('timing') and bool(model_path(reader)))


def loaded_for(models, reader):
    try:
        args, kwargs = getattr(models, 'active_settings', None)
    except (TypeError, ValueError):
        return False
    return (getattr(models, 'active', None) is not None and isinstance(kwargs, dict)
            and tuple(args[:1]) == (model_path(reader),) and kwargs.get('device') == 'cpu')


class _Window:
    def __init__(self, models, transition, job_id, record):
        self.models, self.transition, self.job_id, self.record = models, transition, job_id, record
        self.held = None
        self.offered = False

    def count(self, key, value=1):
        performance.add(f'nb_reuse_{self.transition}_{key}', value)

    def elapsed(self, held):
        return int((monotonic() - held['since']) * 1000)

    def released(self, reason, held, outcome):
        releases = self.record.setdefault('releases', {})
        releases[reason] = releases.get(reason, 0) + 1
        self.record.update(outcome=outcome, reason=reason, held_ms=self.elapsed(held))
        self.count('release_' + reason)

    def hold(self, reader):
        self.held = {'model': self.models.active, 'settings': self.models.active_settings,
                     'reader': reader['id'], 'path': model_path(reader), 'since': monotonic()}
        self.record['holds'] += 1
        self.record.update(outcome='held', model=reader['id'])
        self.record.pop('reason', None)
        self.count('holds')

    def drop(self, reason):
        held, offered = self.held, self.offered
        self.held, self.offered = None, False
        if held is None:
            return
        if self.models.active is held['model']:
            self.models.release_whisper('nb_reuse_' + reason)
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
            self.released('released_elsewhere', held, 'not_offered')
            return
        if not eligible(reader) or reader['id'] != held['reader'] or model_path(reader) != held['path']:
            self.drop('other_reader' if reader else 'no_receiver')
            return
        self.offered = True
        self.record['offered'] += 1
        self.count('offered')

    def received(self, used):
        if not self.offered or not used:
            return
        held = self.held
        self.held, self.offered = None, False
        milliseconds = self.elapsed(held)
        if self.models.active is held['model']:
            self.record.update(outcome='done', held_ms=milliseconds)
            self.record.pop('reason', None)
            self.count('done')
            self.count('held_ms', milliseconds)
        else:
            self.record.update(outcome='rejected', reason='reloaded', held_ms=milliseconds)
            self.count('rejected')

    def close(self, reason):
        if self.held is not None:
            self.drop(reason or ('receiver_failed' if self.offered else 'no_receiver'))
        if reason and getattr(self.models, 'active', None) is not None:
            self.models.release_whisper('nb_reuse_' + reason)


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
    trace = plan.setdefault('nb_reuse', {'mode': mode_name(MODE), 'transitions': []})
    record = {'transition': transition, 'phase': 'gaps', 'model': READER, 'outcome': 'none',
              'holds': 0, 'offered': 0}
    trace['transitions'].append(record)
    reason = ('not_local_cpu' if device != 'cpu' or getattr(models, 'remote', None) is not None
              else 'nested' if id(models) in _windows else None)
    if reason:
        record.update(outcome='ineligible', reason=reason)
        yield
        return
    state = _windows[id(models)] = _Window(models, transition, job.get('id'), record)
    try:
        yield
    except BaseException as error:
        try:
            state.close(failure(error))
        except Exception as cleanup:
            print(f'VARNING: NB-Whisper kunde inte avlastas efter avbrottet: {type(cleanup).__name__}', flush=True)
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
    try:
        yield
    except BaseException as error:
        if state is None:
            models.release_whisper()
        else:
            models.release_whisper('nb_reuse_' + failure(error))
        raise
    if (state is not None and state.transition == transition and state.job_id == job.get('id')
            and not state.offered and eligible(reader) and loaded_for(models, reader)):
        state.hold(reader)
    else:
        models.release_whisper()


def finish_language_check(models, missing):
    # A cached check loaded no model. Keep only the exact pending CPU model.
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
