import statistics
import threading
from dataclasses import dataclass

import inference_speed

SLOW_SHARE = inference_speed.SLOW_SHARE
MINIMUM_TOKENS = inference_speed.MINIMUM_TOKENS
BLOCK_HISTORY = 64          # closed blocks kept in a monitor; older ones are counted as dropped
COLD_HISTORY = 16
OUTCOMES = ('invalid', 'unverified', 'short', 'cold', 'parallel', 'no_reference', 'normal', 'low_unprofiled', 'low_uncertain', 'slow',
            'slow_already_requested')
GUARD = ('not_slow', 'no_reference', 'unknown', 'kept', 'suppressed')
ABSTAIN = ('mode_report', 'no_profile', 'not_verified', 'no_identity', 'not_cpu', 'shared_engine', 'parallel', 'no_engine_shape', 'not_decisive')
BLOCK_FIELDS = ('calls', 'verified', 'unverified', 'legacy_slow', 'guarded_suppressed', 'guarded_kept', 'guard_no_reference', 'guard_unknown',
                'new_slow', 'new_warnings', 'cold')


def _is_prompt(request):
    return isinstance(request, dict) and request.get('keep_alive') not in (0, '0', '0s')


def _round(value):
    return None if value is None else round(value, 3)


@dataclass(frozen=True)
class Group:
    job_id: object
    attempt: object
    model: object
    identity: object
    device: object
    engine: int
    ctx: object
    batch: object
    ubatch: object


@dataclass(frozen=True)
class TextDecision:
    mode: str
    outcome: str
    basis: str                  # 'response', 'engine', 'cold' or the inference_speed.VERIFY_REASONS code that rejected the sample
    reported_tokens: object = None
    computed_tokens: object = None
    speed: float = None         # verified (or cold) tokens/s
    reported_speed: float = None
    reference: float = None
    reference_count: int = 0
    legacy_slow: object = None
    guard: str = 'not_slow'
    shape_source: str = 'requested'
    profiled: bool = False
    applies: bool = False
    abstain: str = None
    release_pending: bool = False
    warning: bool = False
    cold_ratio: float = None

    def as_record(self):
        return {'mode': self.mode, 'outcome': self.outcome, 'basis': self.basis,
                'reported_tokens': self.reported_tokens, 'computed_tokens': self.computed_tokens,
                'tokens_per_second': _round(self.speed), 'reported_tokens_per_second': _round(self.reported_speed),
                'reference_tokens_per_second': _round(self.reference), 'reference_count': self.reference_count,
                'ratio': _round(self.speed / self.reference) if self.speed is not None and self.reference else None,
                'legacy_slow': self.legacy_slow, 'guard': self.guard, 'shape_source': self.shape_source,
                'profiled': self.profiled, 'applies': self.applies, 'abstain': self.abstain,
                'release_pending': self.release_pending, 'warning': self.warning, 'cold_ratio': _round(self.cold_ratio)}


def _new_block():
    return dict.fromkeys(BLOCK_FIELDS, 0)


class TextSpeedMonitor:

    def __init__(self, *, mode='report', profiles=None, shared_engine=False, concurrent=False, owner=None):
        self.mode = mode
        # Operational profiles are bound to an engine revision and actual shape.
        # Explicit dictionaries are also used by the legacy offline simulator.
        self.profiles = profiles
        self.shared_engine = shared_engine
        self.concurrent = concurrent
        self.owner = threading.get_ident() if owner is None else owner
        self.engine = 0
        self.cold_model = self.in_flight_cold = None
        self.parallel_seen = False
        self.job = None
        self.release_pending = False
        self.previous_reference = None
        self.last_reset = 'new'
        self.resets = {}
        self.outcomes = {}
        self.guards = {}
        self.cold_ratios = []
        self.blocks = []
        self.blocks_dropped = 0
        self.block = _new_block()
        self.legacy_guard = None        # the guard verdict of the long answer that last set the old rule's engine_slow
        self._clear_reference()

    # -- state ------------------------------------------------------------------------------------------------------------------------------------
    def _clear_reference(self):
        self.group = None
        self.speeds = []
        self.uncertain_streak = 0

    def _count_reset(self, reason):
        self.last_reset = reason
        self.resets[reason] = self.resets.get(reason, 0) + 1

    def reset(self, reason):
        if self.speeds:
            self.previous_reference = statistics.median(self.speeds)
        self._clear_reference()
        self.cold_model = self.in_flight_cold = None
        self.release_pending = False
        self.legacy_guard = None
        self._count_reset(reason)

    def mark_parallel(self):
        self.parallel_seen = True

    def engine_released(self, model, *, confirmed):
        pending = self.release_pending and not confirmed
        self.reset('unloaded' if confirmed else 'unload_unconfirmed')
        self.release_pending = pending
        self.engine += 1
        if confirmed and not self.shared_engine and not self.concurrent:
            self.cold_model = model

    def started(self, request):
        if not _is_prompt(request):
            return
        self.in_flight_cold = request.get('model') if request.get('model') == self.cold_model else None
        self.cold_model = None

    # -- observation ------------------------------------------------------------------------------------------------------------------------------
    def observe(self, request, result, *, job_id, attempt=None, device=None, legacy_slow=None, verified=None, concurrent=False):
        if not _is_prompt(request):
            return None
        model = request.get('model')
        if (job_id, attempt) != self.job:
            if self.job is not None:
                self.reset('job')
            self.job = (job_id, attempt)
        if self.parallel_seen:
            self.parallel_seen = False
            self.reset('parallel')
        cold, self.in_flight_cold = self.in_flight_cold is not None and self.in_flight_cold == model, None
        if verified is None:
            verified, basis = inference_speed.verified_prompt(result)
        else:
            basis = verified.source
        ctx, batch, ubatch, shape_source = inference_speed.engine_shape(result, request)
        identity = inference_speed.engine_identity(result)
        # Automatic runner replacement does not send an unload response. Only
        # a change of verified process identity establishes a new generation.
        if (identity and self.group and self.group.identity
                and self.group.identity[1] != identity[1]):
            self.engine += 1
            self.reset('runner')
            cold = not (concurrent or self.concurrent or self.shared_engine)
        group = Group(job_id, attempt, model, identity, device, self.engine, ctx, batch, ubatch)
        if self.profiles is None:
            profile = (inference_speed.TEXT_PROFILES.get((model, device, identity[0], ctx, batch, ubatch))
                       if identity and shape_source == 'engine' else None)
        else:
            profile = self.profiles.get((model, device))
        if group != self.group:
            if self.profiles is None and profile is not None:
                # Never establish a calibrated reference from the first request
                # of a process, or from the first after a shape change.
                cold = True
            if self.group is not None:
                if self.speeds:
                    self.previous_reference = statistics.median(self.speeds)
                self._count_reset('group')
            self._clear_reference()
            self.group = group
        reference = statistics.median(self.speeds) if self.speeds else None
        reported = inference_speed._count(result.get('prompt_eval_count')) if isinstance(result, dict) else None
        current_reported_speed = inference_speed.reported_speed(result)
        guard = self._guard(legacy_slow, current_reported_speed, reference)
        speed = verified.tokens_per_second if verified else None
        if cold and verified is None and isinstance(result, dict):
            # The engine held none of the prompt after a confirmed unload of its own: every reported token was computed. Studied apart, never a reference.
            pair, _ = inference_speed.check_prompt_pair(reported, result.get('prompt_eval_duration'), reported, 'cold')
            speed = pair.tokens_per_second if pair and reported >= MINIMUM_TOKENS else None
            basis = 'cold' if pair else basis
        common = dict(mode=self.mode, basis=basis, reported_tokens=reported, computed_tokens=verified.tokens if verified else None,
                      speed=speed, reported_speed=current_reported_speed, reference=reference, reference_count=len(self.speeds),
                      legacy_slow=legacy_slow, guard=guard, shape_source=shape_source, profiled=profile is not None)
        pending = self.release_pending
        outcome, warning = self._judge(verified, cold, concurrent or self.concurrent, speed, reference, profile)
        cold_ratio = None
        if outcome == 'cold' and speed is not None and self.previous_reference:
            cold_ratio = speed / self.previous_reference
            self.cold_ratios = (self.cold_ratios + [round(cold_ratio, 3)])[-COLD_HISTORY:]
        applies, abstain = self._applies(outcome, verified, identity, device, profile, concurrent or self.concurrent, shape_source)
        if self.mode == 'apply' and not applies:
            self.release_pending = pending
        decision = TextDecision(outcome=outcome, warning=warning, applies=applies, abstain=abstain, release_pending=self.release_pending,
                                cold_ratio=cold_ratio, **common)
        self._count(decision)
        return decision

    def _guard(self, legacy_slow, current_reported_speed, reference):
        if not legacy_slow:
            verdict = 'not_slow'
        elif reference is None:
            verdict = 'no_reference'
        elif current_reported_speed is None:
            verdict = 'unknown'
        else:
            verdict = 'suppressed' if current_reported_speed >= SLOW_SHARE * reference else 'kept'
        if legacy_slow is not None:
            self.legacy_guard = verdict if legacy_slow else None     # the old rule overwrites engine_slow with every long answer
        return verdict

    def _judge(self, verified, cold, concurrent, speed, reference, profile):
        if verified is None:
            if cold:
                return 'cold', False
            return 'unverified', False
        if concurrent:
            return 'parallel', False
        if cold:
            return 'cold', False
        if verified.tokens < MINIMUM_TOKENS:
            return 'short', False
        if reference is None or speed >= SLOW_SHARE * reference:
            # Compared with the earlier reference first; only a healthy speed joins it, so a slow engine cannot pull the median down.
            self.speeds.append(speed)
            del self.speeds[:-64]
            self.uncertain_streak = 0
            return ('no_reference' if reference is None else 'normal'), False
        if profile is None:
            return 'low_unprofiled', False
        if reference - speed < profile.minimum_drop:
            self.uncertain_streak += 1
            return 'low_uncertain', self.uncertain_streak >= 2
        self.uncertain_streak = 0
        if self.release_pending:
            return 'slow_already_requested', False
        self.release_pending = True
        return 'slow', False

    def _applies(self, outcome, verified, identity, device, profile, concurrent, shape_source):
        if self.mode != 'apply':
            return False, 'mode_report'
        for failed, reason in ((profile is None, 'no_profile'), (verified is None, 'not_verified'), (identity is None, 'no_identity'),
                               (device != 'cpu', 'not_cpu'), (self.shared_engine, 'shared_engine'), (concurrent, 'parallel'),
                               (shape_source != 'engine', 'no_engine_shape'),
                               (outcome not in ('normal', 'slow', 'slow_already_requested'), 'not_decisive')):
            if failed:
                return False, reason
        return True, None

    def _count(self, decision):
        self.outcomes[decision.outcome] = self.outcomes.get(decision.outcome, 0) + 1
        self.guards[decision.guard] = self.guards.get(decision.guard, 0) + 1
        block = self.block
        block['calls'] += 1
        block['verified' if decision.basis in ('response', 'engine') else 'unverified'] += 1
        block['legacy_slow'] += bool(decision.legacy_slow)
        block['guarded_suppressed'] += decision.guard == 'suppressed'
        block['guarded_kept'] += decision.guard == 'kept'
        block['guard_no_reference'] += decision.guard == 'no_reference'
        block['guard_unknown'] += decision.guard == 'unknown'
        block['new_slow'] += decision.outcome == 'slow'
        block['new_warnings'] += decision.warning
        block['cold'] += decision.outcome == 'cold'

    # -- advice to the worker ---------------------------------------------------------------------------------------------------------------------
    def advice(self, decision):
        if decision is None or self.mode != 'apply' or not decision.profiled:
            return None
        if decision.applies:
            return self.release_pending
        return True if self.release_pending else None

    # -- blocks -----------------------------------------------------------------------------------------------------------------------------------
    def block_boundary(self, *, released):
        record = dict(self.block, index=len(self.blocks) + self.blocks_dropped + 1, released=bool(released),
                      release_guard=(self.legacy_guard or 'unknown') if released else None)
        if released:
            self.legacy_guard = None
        self.blocks.append(record)
        if len(self.blocks) > BLOCK_HISTORY:
            self.blocks.pop(0)
            self.blocks_dropped += 1
        self.block = _new_block()
        return record

    def summary(self):
        totals = _new_block()
        for block in self.blocks + [self.block]:
            for field in BLOCK_FIELDS:
                totals[field] += block[field]
        return {'mode': self.mode, 'outcomes': dict(self.outcomes), 'guards': dict(self.guards), 'resets': dict(self.resets),
                'engine_instances': self.engine + 1, 'blocks': len(self.blocks) + self.blocks_dropped, 'blocks_dropped': self.blocks_dropped,
                'releases_seen': sum(block['released'] for block in self.blocks),
                'releases_guard_suppressed': sum(block['release_guard'] == 'suppressed' for block in self.blocks),
                'totals': totals, 'cold_ratios': list(self.cold_ratios), 'release_pending': self.release_pending}


# =====================================================================================================================================================

# Every function swallows its own errors: a report failure never changes an answer or the old rule. None of them is active in mode '0'.

def _mode(environ=None):
    return inference_speed.mode(environ)


def monitor(state, *, create=True, environ=None, profiles=None):
    current_mode = _mode(environ)
    if current_mode == '0':
        return None
    current = getattr(state, 'text_speed', None)
    concurrent = False
    if current is not None and current.owner != threading.get_ident():
        current.mark_parallel()
        current, concurrent = None, True
    if current is None:
        if not create:
            return None
        tracker = getattr(state, 'speed_tracker', None)
        shared = bool(getattr(tracker, 'shared_engine', False)) or (getattr(state, 'device', None) or 'cpu') != 'cpu'
        current = TextSpeedMonitor(mode=current_mode, profiles=profiles, shared_engine=shared, concurrent=concurrent)
        state.text_speed = current
    current.mode = current_mode
    return current


def worker_hook(state, event, request, result, *, job_id, legacy_slow, record, environ=None, profiles=None):
    try:
        current = monitor(state, environ=environ, profiles=profiles)
        if current is None or not isinstance(request, dict):
            return None
        if event == 'model_start':
            current.started(request)
            return None
        if not _is_prompt(request):
            return None
        if event != 'model_complete':
            current.reset('error')
            return None
        generation = current.engine
        decision = current.observe(request, result, job_id=job_id, attempt=getattr(state, 'attempt', None),
                                   device=getattr(state, 'device', None), legacy_slow=legacy_slow)
        if generation != current.engine:
            record['engine_restarted'] = True
        advice = current.advice(decision)
    except Exception:
        return None
    try:
        record['text_speed'] = decision.as_record()
    except Exception:
        pass
    return advice


def engine_released(state, model, *, confirmed, environ=None):
    try:
        current = monitor(state, create=False, environ=environ)
        if current is not None:
            current.engine_released(model, confirmed=confirmed)
    except Exception:
        pass


def block_boundary(state, *, released, environ=None):
    try:
        current = monitor(state, create=False, environ=environ)
        if current is None:
            return None
        return {'event': 'text_speed_block', 'job_id': getattr(state, 'job_id', None), **current.block_boundary(released=released)}
    except Exception:
        return None


def reset(state, reason, environ=None):
    try:
        current = monitor(state, create=False, environ=environ)
        if current is not None:
            current.reset(reason)
    except Exception:
        pass


def finish(state, environ=None):
    try:
        current = getattr(state, 'text_speed', None)
        state.text_speed = None
        if current is None or _mode(environ) == '0':
            return None
        return {'event': 'text_speed_summary', 'job_id': (current.job or (None,))[0], **current.summary()}
    except Exception:
        return None
