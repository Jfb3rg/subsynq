import json
import time
from types import SimpleNamespace

import pipeline_text_speed

ENGINE_SLOW_SHARE = .6
LEGACY_MINIMUM = 1500


class OfflineEngine:

    def __init__(self, answers):
        self.answers = list(answers)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        if request.get('keep_alive') == 0:
            return {'done_reason': 'unload'}
        return {'done_reason': 'stop', **self.answers.pop(0)}


class OfflineWorker:

    def __init__(self, engine, *, device='cpu', job_id=1, attempt=1, environ=None, profiles=None):
        self.engine = engine
        self.environ = environ
        self.profiles = profiles
        self.state = SimpleNamespace(job_id=job_id, attempt=attempt, device=device, speed_tracker=None,
                                     best_prompt_speed=0.0, engine_slow=False, text_speed=None)
        self.printed = []
        self.releases = 0

    # mirror of worker.log_model_timing (+ the adapter line)
    def log_model_timing(self, event, request, result=None):
        state = self.state
        if state.job_id is None:
            return
        record = {'event': event, 'job_id': state.job_id}
        legacy_slow = None
        if isinstance(result, dict):
            count, duration = result.get('prompt_eval_count'), result.get('prompt_eval_duration')
            if isinstance(count, (int, float)) and isinstance(duration, (int, float)) and count >= LEGACY_MINIMUM and duration > 0:
                speed = count * 1e9 / duration
                best = max(state.best_prompt_speed, speed)
                state.best_prompt_speed = best
                legacy_slow = state.engine_slow = speed < ENGINE_SLOW_SHARE * best
        advice = pipeline_text_speed.worker_hook(state, event, request, result, job_id=state.job_id, legacy_slow=legacy_slow, record=record,
                                            environ=self.environ, profiles=self.profiles)
        if advice is not None:
            state.engine_slow = advice
        self.printed.append(json.loads(json.dumps(record)))

    # mirror of worker.send_ollama (one attempt)
    def call(self, request):
        self.log_model_timing('model_start', request)
        result = self.engine(request)
        if request.get('keep_alive') == 0:
            pipeline_text_speed.engine_released(self.state, request.get('model'), confirmed=result.get('done_reason') == 'unload',
                                           environ=self.environ)
        self.log_model_timing('model_complete', request, result)
        return result

    # mirror of worker.block_release_due + release_language_model_before_asr
    def block(self):
        state = self.state
        released = bool(state.engine_slow)
        record = pipeline_text_speed.block_boundary(state, released=released, environ=self.environ)
        if record is not None:
            self.printed.append(record)
        if released:
            state.engine_slow = False
            job_id, state.job_id = state.job_id, None
            try:
                self.call({'model': 'gemma4:12b', 'keep_alive': 0})
            finally:
                state.job_id = job_id
            state.best_prompt_speed = 0.0
            self.releases += 1
        return released

    def finish(self):
        record = pipeline_text_speed.finish(self.state, environ=self.environ)
        if record is not None:
            self.printed.append(record)
        return record


def prompt(num_ctx=8192, num_batch=None, model='gemma4:12b'):
    options = {'num_ctx': num_ctx, **({'num_batch': num_batch} if num_batch is not None else {})}
    return {'model': model, 'options': options, 'messages': [{'role': 'user', 'content': 'HEMLIG REPLIK'}], 'time': time.monotonic()}


def answer(reported, speed=None, *, computed=None, nanoseconds=None, **extra):
    computed_tokens = reported if computed is None else computed
    duration = nanoseconds if nanoseconds is not None else int(computed_tokens * 1e9 / speed)
    result = {'prompt_eval_count': reported, 'prompt_eval_duration': duration, 'eval_count': 10, 'eval_duration': 10**9, **extra}
    if computed is not None:
        result['prompt_eval_computed_count'] = computed
    return result
