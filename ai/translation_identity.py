"""Which weights, engine and hardware really answer a translation question.

Read only: no question is sent, nothing is loaded or downloaded, and nothing is remembered between calls.
"""
import functools
import http.client
import json
import re
import ssl
import time
from translation_recovery import open_request

SCHEMA = 'text-identity-v1'
LOCAL_GPU = 'nvidia-cuda'       # native_whisper.DEVICE_ID; tests/test_585_identity.py keeps them equal
CLOUD_GPU = ('cloud-vast', 'cloud-runpod')
GENERATE = '/api/generate'
CLOUD_GENERATE = '/ollama/api/generate'
MAX_ANSWER_BYTES = 4 * 1024 ** 2


class ProfileMismatch(RuntimeError):
    """The engine contradicts the plan: another model, other weights or another placement. Never use its answers."""


def digest_of(value):
    match = re.fullmatch(r'(?:sha256:)?([0-9a-f]{64})', value.strip().lower()) if isinstance(value, str) else None
    return match[1] if match else None


def engine_version(value):
    """An unstamped development build calls itself 0.0.0, which names no particular engine."""
    known = isinstance(value, str) and re.fullmatch(r'\d+\.\d+[0-9A-Za-z.+_-]{0,58}', value)
    return value if known and not value.startswith('0.0.0') else None


def processor(cpuinfo='/proc/cpuinfo'):
    try:
        with open(cpuinfo, encoding='utf-8') as handle:
            names = {line.split(':', 1)[1].strip() for line in handle
                     if line.lower().startswith('model name') and ':' in line}
    except (OSError, UnicodeError):
        return None
    return names.pop()[:120] or None if len(names) == 1 else None


def local_facts(url, actual, remaining, loaded):
    from cloud_full_track import text_entries

    def ask(path):
        if not remaining():
            return None
        try:
            with open_request(url[:-len('generate')] + path, deadline=time.monotonic()+remaining()) as response:
                body = response.read(MAX_ANSWER_BYTES + 1)
            return json.loads(body) if len(body) <= MAX_ANSWER_BYTES else None
        except (OSError, ValueError, http.client.HTTPException):
            return None

    version = ask('version')
    return {'engine_version': version.get('version') if isinstance(version, dict) else None,
            'installed': text_entries(ask('tags'), actual),
            'resident': text_entries(ask('ps'), actual) if loaded else None}


def local_hardware(device, deadline):
    if device == 'cpu':
        name = processor()
        return {'class': 'cpu', 'cpu': name} if name else None
    from cloud_full_track import gpu_profile_before
    card = gpu_profile_before(deadline)
    return {'class': LOCAL_GPU, **card} if card else None


@functools.lru_cache(maxsize=1)
def _expected_runtime(packager):
    # Only the immutable worker build is cached. Always verify the server's actual reply.
    return packager()['sha256']


def cloud_facts(url, actual, remaining):
    import cloud_runtime
    try:
        facts = cloud_runtime.text_identity(url[:-len(CLOUD_GENERATE)], actual, timeout=remaining())
    except cloud_runtime.CloudRequestError as error:
        reason = getattr(error.__cause__, 'reason', error.__cause__)
        if isinstance(reason, ssl.SSLCertVerificationError):
            raise ProfileMismatch('Molnserverns certifikat är inte det som hör till hyran.') from error
        if getattr(error, 'kind', None) == 'text_model_alias':
            raise ProfileMismatch('Molnmodellen efterfrågades med sitt alias, inte med det verkliga namnet.') from error
        return None, None       # no answer, or an optional model the gateway's plan does not name
    if facts.get('model') != actual or facts.get('device') != 'cuda':
        raise ProfileMismatch('Molnserverns identitetssvar gäller en annan modell eller enhet.')
    runtime = _expected_runtime(cloud_runtime.package)
    if facts.get('runtime_sha256') != runtime:
        raise ProfileMismatch('Molnserverns runtime är en annan version än workerns.')
    for key in ('installed', 'resident'):
        if not isinstance(facts.get(key), list) or not all(isinstance(entry, dict) for entry in facts[key]):
            facts[key] = None
    card, parallel = facts.get('gpu'), facts.get('parallel')
    if (not isinstance(card, dict) or set(card) != {'gpu', 'vram_mib', 'driver', 'cuda'}
            or type(card['vram_mib']) is not int or card['vram_mib'] <= 0
            or any(not isinstance(card[key], str) or not card[key] for key in ('gpu', 'driver', 'cuda'))
            or type(parallel) is not int or parallel < 1):
        return facts, None
    return facts, {'class': 'cloud-gpu', **card, 'parallel': parallel, 'runtime': runtime}


def check_loaded(entries, digest, device):
    """True when the loaded copy is the planned one in the right place, None when that cannot be told."""
    if entries is None:
        return None
    if len(entries) != 1:
        raise ProfileMismatch('Översättningsmodellen är inte entydigt laddad.')
    entry = entries[0]
    size, vram = entry.get('size'), entry.get('size_vram')
    measured = type(size) is int and type(vram) is int and size > 0 and vram >= 0
    if device in CLOUD_GPU and not (measured and vram >= size):
        raise ProfileMismatch('Modellen är inte bekräftad helt på moln-GPU; CPU-reserv är inte tillåten.')
    if measured and (device == 'cpu' and vram or device == LOCAL_GPU and not vram):
        raise ProfileMismatch('Modellen är laddad på en annan enhet än jobbets.')
    loaded = digest_of(entry.get('digest'))
    if digest and loaded and loaded != digest:
        raise ProfileMismatch('Den laddade modellen har andra vikter än den installerade.')
    # A local card may share the model with the CPU. That is allowed, but the split varies, so it is no stable profile.
    return True if digest and loaded and measured and (device == 'cpu' or vram >= size) else None


def profile(url, actual, device, *, loaded=False, timeout=20):
    """A stable JSON dict for the engine behind `url`, or None when something is unknown (then nothing may be reused).

    `actual` is the model's real name after aliases. `loaded` also proves the copy in memory: use it after the preload,
    since a model that is not loaded raises. `timeout` is one absolute limit for all steps, the graphics card included:
    a profile that is finished later is None. ProfileMismatch must stop the use of this engine's answers; it is never
    the same as None, and a proven contradiction is raised even when time is up. The provider is left out on purpose."""
    if (device not in ('cpu', LOCAL_GPU, *CLOUD_GPU) or not isinstance(url, str) or not url.endswith(GENERATE)
            or not isinstance(actual, str) or not actual.strip()):
        return None
    if (url.startswith('https://') and url.endswith(CLOUD_GENERATE)) != (device in CLOUD_GPU):
        raise ProfileMismatch('Jobbets enhet stämmer inte med översättningsmotorns anslutning.')
    deadline = time.monotonic() + timeout

    def remaining():
        return max(0, deadline - time.monotonic())

    cloud = device in CLOUD_GPU
    facts, hardware = (cloud_facts(url, actual, remaining) if cloud
                       else (local_facts(url, actual, remaining, loaded), None))
    if facts is None:
        return None
    installed = facts.get('installed')
    digest = digest_of(installed[0].get('digest')) if installed and len(installed) == 1 else None
    if loaded and not check_loaded(facts.get('resident'), digest, device):
        return None
    version = engine_version(facts.get('engine_version'))
    if not digest or not version:
        return None
    if not cloud:
        hardware = local_hardware(device, deadline)     # last: nvidia-smi is only started when its answer can be used
    if not hardware or not remaining():
        return None
    return {'schema': SCHEMA, 'model': actual, 'digest': digest, 'engine': 'ollama', 'engine_version': version,
            'device': hardware}
