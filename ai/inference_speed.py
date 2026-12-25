import os
import statistics
from dataclasses import dataclass

FLAG = 'SUBSYNQ_LLM_SPEED'
MODES = ('0', 'report', 'apply')
MINIMUM_TOKENS = 1500
SLOW_SHARE = .6             # under 60 % of the reference median: the engine has slowed down


def mode(environ=None):
    value = (os.environ if environ is None else environ).get(FLAG, '0').strip().lower()
    return value if value in MODES else '0'


@dataclass(frozen=True)
class Profile:
    minimum_drop: float


PROFILES = {}

# Only populated after independent calibration of the exact local engine.

TEXT_PROFILES = {}


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _is_prompt(request):
    return isinstance(request, dict) and request.get('keep_alive') != 0


@dataclass(frozen=True)
class Sample:
    basis: str                      # 'computed', 'cold', 'unknown_cache' or 'invalid'
    reported_tokens: int = None     # prompt_eval_count: the whole prompt, also the part the engine kept
    computed_tokens: int = None     # verified newly computed tokens, None when not known
    nanoseconds: int = None         # the time that belongs to computed_tokens

    @property
    def tokens_per_second(self):
        if self.basis in ('computed', 'cold') and self.computed_tokens and self.nanoseconds:
            return self.computed_tokens * 1e9 / self.nanoseconds
        return None

    @property
    def usable(self):
        return self.tokens_per_second is not None and self.computed_tokens >= MINIMUM_TOKENS


def sample_from_ollama(result, *, cold=False, computed=None):
    if not isinstance(result, dict):
        return Sample('invalid')
    reported, duration = _count(result.get('prompt_eval_count')), _count(result.get('prompt_eval_duration'))
    if computed is not None:
        tokens, nanoseconds = (_count(computed[0]), _count(computed[1])) if isinstance(computed, tuple) and len(computed) == 2 else (None, None)
        if tokens is None or not nanoseconds or (reported is not None and tokens > reported):
            return Sample('invalid', reported)
        return Sample('computed', reported, tokens, nanoseconds)
    if reported is None or not duration:
        return Sample('invalid', reported)
    if cold:
        return Sample('cold', reported, reported, duration)
    return Sample('unknown_cache', reported)


@dataclass(frozen=True)
class Group:
    job_id: object
    attempt: object
    model: object
    revision: object
    device: object
    engine: int
    num_ctx: object
    num_batch: object


@dataclass(frozen=True)
class Decision:
    mode: str
    sample: Sample
    outcome: str        # see OUTCOMES
    reference: float = None
    reference_count: int = 0
    applies: bool = False       # True: the worker follows release instead of the old rule
    release: bool = False       # unload before the next block (only when applies)
    warning: bool = False       # two planned observations in a row were low but within the profile's normal variation
    legacy_slow: bool = None

    @property
    def would_release(self):
        return self.outcome == 'slow'

    def as_record(self):
        speed = self.sample.tokens_per_second
        return {'mode': self.mode, 'basis': self.sample.basis, 'outcome': self.outcome,
                'reported_tokens': self.sample.reported_tokens, 'computed_tokens': self.sample.computed_tokens,
                'tokens_per_second': None if speed is None else round(speed, 3),
                'reference_tokens_per_second': None if self.reference is None else round(self.reference, 3),
                'reference_count': self.reference_count,
                'ratio': round(speed / self.reference, 3) if speed is not None and self.reference else None,
                'applies': self.applies, 'release': self.release, 'would_release': self.would_release, 'warning': self.warning,
                'legacy_slow': self.legacy_slow,
                'agrees_with_legacy': None if self.legacy_slow is None else self.legacy_slow == self.would_release}


OUTCOMES = ('invalid', 'unknown_cache', 'short', 'no_reference', 'normal', 'low_unprofiled', 'low_uncertain', 'slow', 'slow_already_requested')


class SpeedTracker:

    def __init__(self, *, profiles=None, shared_engine=False, environ=None, exclude_cold=False):
        self.profiles = PROFILES if profiles is None else profiles
        self.shared_engine = shared_engine      # another client or parallel slot may fill the engine between our requests: never claim cold
        self.environ = environ
        self.exclude_cold = exclude_cold
        self.engine = 0
        self.cold_model = None                  # confirmed unloaded; its next request starts an empty engine
        self.in_flight_cold = None
        self.last_reset = 'new'
        self._clear()

    def _clear(self):
        self.group = None
        self.speeds = []
        self.release_requested = False
        self.uncertain_streak = 0

    def reset(self, reason):
        self._clear()
        self.cold_model = self.in_flight_cold = None
        self.last_reset = reason

    def engine_released(self, model, *, confirmed):
        self.reset('unloaded' if confirmed else 'unload_unconfirmed')
        self.engine += 1
        if confirmed and not self.shared_engine:
            self.cold_model = model

    def started(self, request):
        if not _is_prompt(request):
            return
        self.in_flight_cold = request.get('model') if request.get('model') == self.cold_model else None
        self.cold_model = None

    def observe(self, request, result, *, job_id, attempt=None, device=None, revision=None, computed=None, legacy_slow=None):
        if not _is_prompt(request):
            return None
        current = mode(self.environ)
        options = request.get('options') or {}
        model = request.get('model')
        group = Group(job_id, attempt, model, revision, device, self.engine, options.get('num_ctx'), options.get('num_batch'))
        if group != self.group:
            self._clear()
            self.group = group
        cold, self.in_flight_cold = self.in_flight_cold is not None and self.in_flight_cold == model, None
        sample = sample_from_ollama(result, cold=cold, computed=computed)
        profile = self.profiles.get((model, device))
        applies = current == 'apply' and profile is not None
        reference = statistics.median(self.speeds) if self.speeds else None
        common = {'mode': current, 'sample': sample, 'reference': reference, 'reference_count': len(self.speeds),
                  'applies': applies, 'legacy_slow': legacy_slow}
        if sample.basis in ('invalid', 'unknown_cache'):
            return Decision(outcome=sample.basis, **common)
        if cold and self.exclude_cold and sample.usable:
            # Cold starts include setup work. They must never raise the warm baseline.
            return Decision(outcome='no_reference', **common)
        if not sample.usable:
            return Decision(outcome='short', **common)
        speed = sample.tokens_per_second
        if reference is None or speed >= SLOW_SHARE * reference:
            # Compared with the earlier reference first. Only a healthy speed joins it: low values would pull the median down until a slow engine looks normal.
            self.speeds.append(speed)
            self.uncertain_streak = 0
            return Decision(outcome='no_reference' if reference is None else 'normal', **common)
        if profile is None:
            return Decision(outcome='low_unprofiled', **common)
        if reference - speed < profile.minimum_drop:
            self.uncertain_streak += 1
            return Decision(outcome='low_uncertain', warning=self.uncertain_streak >= 2, **common)
        self.uncertain_streak = 0
        if self.release_requested:
            return Decision(outcome='slow_already_requested', **common)
        self.release_requested = True
        return Decision(outcome='slow', release=applies, **common)


def batch_trial(request, *, pipeline, job_id, device, cloud, value):
    options = request.get('options') or {}
    if (not pipeline or value not in ('512', '1024') or cloud or device != 'cpu'
            or request.get('model') != 'gemma4:12b' or type(job_id) is not int or job_id <= 0
            or request.get('keep_alive') in (0, '0', '0s')
            or options.get('num_ctx') not in (2048,4096,8192,12288)
            or options.get('num_batch') not in (None,512,1024)):
        return request
    return {**request, 'options':{**options, 'num_batch':int(value)}}


def measured_prompt(result):
    pair, _ = verified_prompt(result)
    return (pair.tokens, pair.nanoseconds) if pair else None


# ---------------------------------------------------------------------------------------------------------------------------------------------------

# class above keeps its behaviour. ai/pipeline_text_speed.py builds the report-only monitor, the guarded comparison and the per-block counts on these helpers.

@dataclass(frozen=True)
class VerifiedPrompt:
    tokens: int
    nanoseconds: int
    reported: int
    source: str

    @property
    def tokens_per_second(self):
        return self.tokens * 1e9 / self.nanoseconds


VERIFY_REASONS = ('response', 'engine', 'invalid', 'missing', 'not_integer', 'no_duration', 'nothing_computed', 'exceeds_reported')


def check_prompt_pair(tokens, nanoseconds, reported, source):
    tokens, nanoseconds, reported = _count(tokens), _count(nanoseconds), _count(reported)
    if tokens is None or nanoseconds is None or reported is None:
        return None, 'not_integer'
    if nanoseconds <= 0:
        return None, 'no_duration'
    if tokens == 0:
        return None, 'nothing_computed'
    if tokens > reported:
        return None, 'exceeds_reported'
    return VerifiedPrompt(tokens, nanoseconds, reported, source), source


def verified_prompt(result):
    if not isinstance(result, dict):
        return None, 'invalid'
    reported = _count(result.get('prompt_eval_count'))
    direct = 'prompt_eval_computed_count' in result
    computed = _count(result.get('prompt_eval_computed_count'))
    if 'prompt_eval_cached_count' in result:
        cached = _count(result['prompt_eval_cached_count'])
        if reported is None or cached is None or cached > reported:
            return None, 'invalid'
        if direct and computed != reported - cached:
            return None, 'invalid'
        computed = reported - cached
    elif not direct:
        return None, 'missing'
    return check_prompt_pair(computed, result.get('prompt_eval_duration'), reported, 'response')


def reported_speed(result):
    if not isinstance(result, dict):
        return None
    count, duration = _count(result.get('prompt_eval_count')), _count(result.get('prompt_eval_duration'))
    if count is None or not duration:
        return None
    return count * 1e9 / duration


ENGINE_SHAPE_FIELDS = ('engine_num_ctx', 'engine_num_batch', 'engine_num_ubatch')


def engine_shape(result, request):
    values = [_count(result.get(name)) if isinstance(result, dict) else None for name in ENGINE_SHAPE_FIELDS]
    if all(values):
        return values[0], values[1], values[2], 'engine'
    options = (request.get('options') or {}) if isinstance(request, dict) else {}
    return options.get('num_ctx'), options.get('num_batch'), None, 'requested'


def engine_identity(result):
    info = result if isinstance(result, dict) else {}
    identity = (info.get('model_digest'), info.get('engine_instance'))
    return identity if all(isinstance(v, str) and 0 < len(v) <= 128 for v in identity) else None
