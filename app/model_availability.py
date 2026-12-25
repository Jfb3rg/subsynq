import json
from pathlib import Path

READY, DISABLED, INSTALLING, PAUSED, UNKNOWN, UNSUPPORTED = 'ready', 'disabled', 'installing', 'paused', 'unknown', 'unsupported'
# Extra readers of a language pack: used when present, never required for the pack to count as ready.
ADDONS = frozenset({'ctc-spanish-mx'})


def is_addon(model):
    return bool(model.get('addon')) or model.get('id') in ADDONS


def is_uploaded(model):
    from model_files import manifest
    return model.get('id') in manifest()


def with_cloud_copies(status, readers):
    return {**status, 'cloud_readers': sorted(readers)}


def capability(model, status, device):
    state = decide(model, status, device)
    if not str(device or '').startswith('cloud-'):
        source = 'local'
    elif model is None or not is_uploaded(model):
        source = 'server_download'
    else:
        source = 'server_copy' if model.get('id') in (status or {}).get('cloud_readers', ()) else 'local_upload'
    if source == 'server_download' and model and state == READY:
        from model_revisions import REPOSITORIES, cloud_expected
        name = model.get('name')
        if name in REPOSITORIES and not cloud_expected(name)[0]:
            state = UNKNOWN
    return {'state': state, 'source': source, 'preparable': state == READY,
            'runnable': state == READY and source in ('local', 'server_copy'),
            'problems': dict((model or {}).get('upload_problems') or {})}


def decide(model, status, device):
    if not isinstance(status, dict) or status.get('status_error'):
        return UNKNOWN
    if model is None or model.get('unsupported'):
        return UNSUPPORTED
    if model.get('name') in (status.get('missing_optional') or []):
        return UNKNOWN
    if model.get('paused_error') or model.get('status_unknown') or type(model.get('paused', False)) is not bool:
        return UNKNOWN
    if model.get('paused'):
        return PAUSED
    if model.get('inactive') or not model.get('enabled', not model.get('optional')):
        return DISABLED
    if str(device or '').startswith('cloud-'):
        if not is_uploaded(model) or model.get('id') in status.get('cloud_readers', ()):
            return READY
        return READY if model.get('state') == 'present' and not model.get('upload_problems') else INSTALLING
    if model.get('state') == 'present':
        return READY
    return INSTALLING


def find(status, *, model_id=None, name=None):
    matches = [m for m in (status or {}).get('models') or [] if isinstance(m, dict)
               and (model_id is not None or name is not None)
               and (model_id is None or m.get('id') == model_id)
               and (name is None or m.get('name') == name)]
    return matches[0] if len(matches) == 1 else None


def model_state(status, device, *, model_id=None, name=None):
    if not isinstance(status, dict) or status.get('status_error'):
        return UNKNOWN
    if (model_id in status.get('missing_ids', ()) or name in status.get('missing_names', ())
            or name in (status.get('missing_optional') or [])):
        return UNKNOWN
    if name and model_id is None and sum(m.get('name') == name for m in status.get('models', ())) > 1:
        return UNKNOWN
    return decide(find(status, model_id=model_id, name=name), status, device)


def pack_state(models, status, device):
    if not isinstance(status, dict) or status.get('status_error'):
        return UNKNOWN
    main = [m for m in models if not is_addon(m)] or list(models)
    states = [decide(m, status, device) for m in main]
    for state in (UNKNOWN, PAUSED, DISABLED, INSTALLING):
        if state in states:
            return state
    return READY


def explain(state, label):
    return {
        READY: f'{label} är klar.',
        DISABLED: f'{label} är avstängd under Modeller.',
        INSTALLING: f'{label} väntar på installation.',
        PAUSED: f'{label} är pausad under Modeller.',
        UNKNOWN: f'Modellstatus för {label} kan inte läsas. Kontrollera Modeller.',
        UNSUPPORTED: f'{label} finns inte i modellkatalogen.',
    }.get(state, label)


def read_switches(config_dir):
    try:
        data = json.loads((Path(config_dir) / 'language-packs.json').read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    if not isinstance(data, dict) or 'enabled' not in data:
        raise ValueError('Språkpaketens val saknas.')
    for field in ('enabled', 'known'):
        values = data.get(field, [])
        if not isinstance(values, list) or not all(isinstance(s, str) and s for s in values):
            raise ValueError('Ogiltiga val för språkpaket.')
    return data


def valid_status(data):
    if not isinstance(data, dict) or not isinstance(data.get('models'), list):
        return False
    seen = set()
    for model in data['models']:
        if not isinstance(model, dict) or not all(isinstance(model.get(k), str) and model[k] for k in ('id', 'name')):
            return False
        if model['id'] in seen or any(type(model[k]) is not bool for k in ('enabled','optional','paused','inactive','extra','addon') if k in model):
            return False
        if any(k in model and not isinstance(model[k], str) for k in ('language', 'kind', 'role', 'state')):
            return False
        seen.add(model['id'])
    return True


def automatic_actions_allowed(config):
    from model_pause import choices
    try:
        read_switches(config)
        choices(config)
        try:
            status = json.loads((Path(config) / 'models-status.json').read_text(encoding='utf-8'))
        except FileNotFoundError:
            return True
        return valid_status(status)
    except (ValueError, OSError):
        return False


def is_core(model):
    # The second opinion is only requested for unresolved evidence.
    return (not model.get('optional') and not model.get('extra') and not is_addon(model)
            and model.get('id') != 'whisper-large-v2')


def required_local_ready(status):
    if not status or status.get('status_error') or not status.get('models'):
        return False
    return not status.get('missing_core') and all(
        decide(m, status, 'cpu') in (READY, PAUSED, DISABLED) for m in status['models'] if is_core(m))
