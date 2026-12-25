"""Require full cloud GPU residency before asking an Ollama model to generate text."""
import json
import urllib.request


def _resident(status, actual_name):
    models = status.get('models') if isinstance(status, dict) else None
    model = next((m for m in models if isinstance(m, dict) and actual_name in (m.get('name'), m.get('model'))), {}) \
        if isinstance(models, list) else {}
    size, vram = model.get('size'), model.get('size_vram')
    return type(size) in (int, float) and type(vram) in (int, float) and size > 0 and vram >= size


def require_cloud_gpu(url, request, actual_name, still_allowed=lambda: None):
    if request.get('keep_alive') == 0:
        return request
    options = {**request.get('options', {}), 'num_gpu': 999}

    def post(payload):
        message = urllib.request.Request(url, data=json.dumps(payload).encode(), method='POST',
                                         headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(message, timeout=900) as response:
            return json.load(response)

    still_allowed()
    # No prompt is sent until the loaded model is confirmed to reside entirely on GPU.
    try:
        loaded = post({'model': request['model'], 'stream': False, 'keep_alive': '5m', 'options': options})
        still_allowed()
        with urllib.request.urlopen(url.rsplit('/', 1)[0] + '/ps', timeout=30) as response:
            status = json.load(response)
    except ValueError:                      # not JSON: nothing is confirmed
        loaded = status = None
    right_model = isinstance(loaded, dict) and loaded and loaded.get('model') in (None, actual_name)
    if not right_model or not _resident(status, actual_name):
        try:
            post({'model': request['model'], 'keep_alive': 0})
        finally:
            raise RuntimeError('Modellen ryms inte helt på moln-GPU; CPU-reserv är inte tillåten.')
    return {**request, 'options': options}
