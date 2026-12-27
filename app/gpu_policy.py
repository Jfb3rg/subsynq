"""Require full cloud GPU residency before asking an Ollama model to generate text."""
import json
import urllib.request

UNLOAD_SECONDS = 30         # the unload after a failed check, when the caller has set a deadline


class PlacementError(RuntimeError):
    """The preload could not prove full GPU residency of the requested model."""


def _resident(status, actual_name):
    models = status.get('models') if isinstance(status, dict) else None
    found = [m for m in models if isinstance(m, dict) and actual_name in (m.get('name'), m.get('model'))] if isinstance(models, list) else []
    if len(found) != 1:
        return False
    model = found[0]
    size, vram = model.get('size'), model.get('size_vram')
    return type(size) in (int, float) and type(vram) in (int, float) and size > 0 and vram >= size


def require_cloud_gpu(url, request, actual_name, still_allowed=lambda: None, *, deadline=None, opener=None):
    if request.get('keep_alive') == 0:
        return request
    options = {**request.get('options', {}), 'num_gpu': 999}

    def connect(message, timeout):
        if opener is None and deadline is None:
            return urllib.request.urlopen(message, timeout=timeout)
        if opener is None:
            from translation_recovery import open_request
            return open_request(message, deadline=deadline, timeout=timeout)
        return opener(message, deadline=deadline, timeout=timeout)

    def post(payload, timeout=900):
        message = urllib.request.Request(url, data=json.dumps(payload).encode(), method='POST',
                                         headers={'Content-Type': 'application/json'})
        with connect(message, timeout) as response:
            return json.load(response)

    still_allowed()
    # No prompt is sent until the loaded model is confirmed to reside entirely on GPU.
    try:
        loaded = post({'model': request['model'], 'stream': False, 'keep_alive': '5m', 'options': options})
        still_allowed()
        with connect(url.rsplit('/', 1)[0] + '/ps', 30) as response:
            status = json.load(response)
    except ValueError:                      # not JSON: nothing is confirmed
        loaded = status = None
    right_model = isinstance(loaded, dict) and loaded and loaded.get('model') in (None, actual_name)
    if not right_model or not _resident(status, actual_name):
        try:
            post({'model': request['model'], 'keep_alive': 0},
                 900 if deadline is None else UNLOAD_SECONDS)
        finally:
            raise PlacementError('Modellen ryms inte helt på moln-GPU; CPU-reserv är inte tillåten.')
    return {**request, 'options': options}
