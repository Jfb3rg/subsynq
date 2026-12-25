from dataclasses import dataclass
from pathlib import Path

FINAL = ('final_review', 'english_final_review')
TRANSLATION = ('translation', 'english_translation')
FLAGS = (('SUBSYNQ_FINAL_CONTEXT', '8192', 'final'),
         ('SUBSYNQ_TRANSLATION_CONTEXT', '8192', 'translation'),
         ('SUBSYNQ_CPU_GEMMA_CTX', '12288', 'full'))


@dataclass(frozen=True)
class Profile:
    model: str
    device: str
    revision: str
    maximum: int
    batches: tuple
    template_bytes: int
    reserve: int = 64
    remote: bool = False


# Isolated trials only. No inference of GPU support from a CPU profile.
CPU = Profile('gemma4:12b', 'cpu',
              '6114515d63c17436a7c0417d82820ac65ad643e2806c5a3c89cb62846436ed0b',
              12288, (512, 1024), 512)
SIZES = (2048, 4096, 8192, 12288)


def engine_capacity(available, root=Path('/run/subsynq-trial/engine'), *, check_peak=False):
    try:
        limit = int((root / 'memory.max').read_text())
        current = int((root / 'memory.current').read_text())
        events = dict(line.split() for line in (root / 'memory.events').read_text().splitlines())
        if check_peak:
            peak = int((root / 'memory.peak').read_text())
            if not 0 < peak <= limit - limit // 10 or int(events['max']) != 0:
                return False
        return (type(available) is int and available >= 2**30 and limit >= 16 * 2**30
                and 0 <= current <= limit - limit // 10
                and int(events['oom']) == int(events['oom_kill']) == 0)
    except (OSError, KeyError, ValueError):
        return False


def configuration(env, warn=print):
    enabled = []
    for key, value, mode in FLAGS:
        raw = env.get(key)
        if raw in (None, '', '0'):
            continue
        if raw != value:
            warn('Ogiltigt ' + key + '. Ordinarie kontext används.')
            return 'invalid'
        enabled.append(mode)
    if len(enabled) > 1:
        warn('Flera kontextförsök valda. Ordinarie kontext används.')
        return 'invalid'
    return enabled[0] if enabled else 'off'


def prompt_bound(request, profile):
    if any(key in request for key in ('messages', 'tools', 'template', 'context', 'suffix', 'images', 'raw')):
        return None
    parts = request.get('prompt'), request.get('system', '')
    if not all(isinstance(part, str) for part in parts) or not parts[0]:
        return None
    try:
        return profile.template_bytes + sum(len(part.encode('utf-8')) for part in parts)
    except UnicodeError:
        return None


def decide(mode, *, phase, model, device, ctx, batch, bound, predict,
           profile=CPU, remote=False, revision=None, capacity=False):
    if mode == 'off':
        return ctx, 'off'
    if (not isinstance(profile, Profile) or profile.model != model or profile.device != device
            or profile.remote != remote or capacity is not True or not profile.revision
            or revision != profile.revision):
        return ctx, 'unsupported'
    if type(ctx) is not int or ctx not in SIZES:
        return ctx, 'unsupported'
    if mode == 'final' and phase in FINAL and ctx == 4096:
        target = 8192
    elif mode == 'translation' and phase in TRANSLATION + FINAL and ctx <= 8192:
        target = 8192
    elif mode == 'full':
        target = 12288
    else:
        return ctx, 'ordinary'
    if (type(profile.maximum) is not int or type(profile.reserve) is not int or target > profile.maximum or (batch is not None and
            (type(batch) is not int or batch not in profile.batches))):
        return ctx, 'unsupported'
    if (type(bound) is not int or bound <= 0 or type(predict) is not int or predict <= 0
            or profile.reserve < 64 or bound + predict + profile.reserve > target):
        return ctx, 'budget'
    return target, 'raised' if ctx < target else 'fits'


def plan(request, mode, *, job_id, phase, device, cloud, profile=CPU, capacity=False, revision=None, exact_count=None):
    if (mode == 'off' or type(job_id) is not int or job_id <= 0 or
            request.get('keep_alive') in (0, '0', '0s')):
        return request, 'off'
    options = request.get('options') or {}
    bound = prompt_bound(request, profile) if profile else None
    if (mode == 'full' and profile == CPU and type(exact_count) is int and bound is not None
            and 0 < exact_count <= bound):
        bound = exact_count
    target, reason = decide(mode, phase=phase, model=request.get('model'), device=device,
                            ctx=options.get('num_ctx'), batch=options.get('num_batch'),
                            bound=bound, predict=options.get('num_predict'), profile=profile,
                            remote=cloud, revision=revision, capacity=capacity)
    if reason != 'raised':
        return request, reason
    return {**request, 'options': {**options, 'num_ctx': target}}, reason


def check_response(result, request, *, strict_engine=False, reference=False):
    options = request['options']
    ctx = options['num_ctx']
    count = result.get('prompt_eval_count')
    out = result.get('eval_count')
    if (result.get('done_reason') != 'stop' or result.get('done', True) is not True or result.get('error') or result.get('truncated') or result.get('prompt_truncated')
            or (request.get('model') == CPU.model and 'model_digest' in result
                and result['model_digest'] not in (CPU.revision, 'sha256:' + CPU.revision))
            or ('engine_num_ctx' in result and result['engine_num_ctx'] != ctx)):
        return 'invalid'
    if type(count) is not int or count < 1:
        return 'unknown'
    if type(out) is not int or out <= 0:
        return 'unknown'
    if count + out > ctx or out > options['num_predict']:
        return 'invalid'
    if ('input_token_count' in result and
            (type(result['input_token_count']) is not int or result['input_token_count'] != count)):
        return 'invalid'
    if count + options['num_predict'] + 64 > ctx:
        # A reference may fit its actual answer without the full trial reserve.
        return 'budget' if reference else 'invalid'
    if 'input_token_count' not in result:

        # Only the caller that checked version, digest and wire request can assert it.
        cached = result.get('prompt_eval_cached_count')
        if (strict_engine is True and request.get('truncate') is False
                and request.get('model') == CPU.model and result.get('model') == CPU.model
                and result.get('done') is True and type(cached) is int and 0 <= cached <= count):
            return 'confirmed'
        return 'unknown'
    return 'confirmed'
