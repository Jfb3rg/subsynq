from contextvars import ContextVar
import json
from pathlib import Path

import model_availability as availability
import model_files
import model_pause

cloud_copies = ContextVar('cloud_copies', default=frozenset())
LEGACY_SOURCE = 'Shared SubSynq inventory snapshot plus SubSynq specialist files'
FILES = ('models-status.json', 'models.json', model_pause.FILE, 'language-packs.json')


def _stamp(directory):
    stamps = []
    for name in FILES:
        try:
            s = (directory / name).stat()
        except FileNotFoundError:
            stamps.append(None)
        else:
            stamps.append((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns))
    return stamps


def _failed(raw=None, **reason):
    data = raw if isinstance(raw, dict) else {}
    rows = data.get('models')
    return {**data, **reason, 'status_error': True, 'ready': False,
            'models': [dict(m, status_unknown=True, enabled=False)
                       for m in (rows if isinstance(rows, list) else []) if isinstance(m, dict)]}


def resolve(raw, catalogue, choices, switches, *, read_only):
    if not availability.valid_status(raw) or not raw['models'] or not availability.valid_status({'models': catalogue}):
        return _failed(raw)
    by_id = {m['id']: m for m in catalogue}
    legacy = read_only and raw.get('source') == LEGACY_SOURCE and 'inventory_version' not in raw
    enabled_ids = set(switches['enabled']) if switches is not None else None
    matched, rows = set(), []
    for row in raw['models']:
        key = row['id']
        spec = by_id.get(key)
        model = dict(row)
        if spec is None:
            model.update(unsupported=True, enabled=False)
        elif (any(k in row and k in spec and row[k] != spec[k] for k in ('name', 'kind', 'role', 'language'))
              or row.get('optional', False) != spec.get('optional', False)):
            model.update(status_unknown=True, enabled=False)
        else:
            matched.add(key)
            paused = choices.get(key, spec.get('paused', False))
            enabled = row.get('enabled', not spec.get('optional'))
            if spec.get('optional'):
                if enabled_ids is not None:
                    enabled = key in enabled_ids
                model['pack_enabled'] = enabled
            elif (legacy and row.get('paused') is True and row.get('enabled') is False
                  and choices.get(key) is False and not row.get('inactive')
                  and row.get('kind') == spec.get('kind') and row.get('role') == spec.get('role')):
                # prepare_catalogue used to conflate the catalogue pause with an off switch.
                enabled = True
            model.update(paused=paused, enabled=enabled and not paused and not row.get('inactive', False))
        rows.append(model)
    missing = [m for m in catalogue if m['id'] not in matched]
    optional = [m for m in missing if m.get('optional')]
    result = {**raw, 'models': rows, 'read_only': read_only,
              'missing_core': [m['id'] for m in missing if availability.is_core(m)],
              'missing_ids': [m['id'] for m in missing], 'missing_names': [m['name'] for m in missing],
              'missing_optional': [m['name'] for m in optional],
              'missing_languages': sorted({lang for m in optional if not availability.is_addon(m)
                                           for lang in m.get('language', '').split('/') if lang})}
    result['ready'] = not missing and not any(availability.decide(m, result, 'cpu') not in
                              (availability.READY, availability.PAUSED, availability.DISABLED)
                              for m in rows if not m.get('extra') and not availability.is_addon(m))
    if raw.get('state') in ('ready', 'pending'):
        result['state'] = 'ready' if result['ready'] else 'pending'
    return result


def _read(directory):
    from model_manager import read_only_models
    raw = json.loads((directory / 'models-status.json').read_text(encoding='utf-8'))
    if availability.valid_status(raw):
        raw = {**raw, 'models': model_files.reconcile(raw['models'])}
    try:
        catalogue = model_pause.catalogue(directory)
        choices = model_pause.choices(directory)
    except (OSError, ValueError, TypeError, KeyError):
        return _failed(raw, pause_error=True)
    try:
        switches = availability.read_switches(directory)
    except (OSError, ValueError):
        return _failed(raw, packs_error=True)
    return resolve(raw, catalogue, choices, switches, read_only=read_only_models())


def load(config_dir='/config'):
    directory = Path(config_dir)
    for _ in range(2):
        try:
            before = _stamp(directory)
            result = _read(directory)
            if before == _stamp(directory):
                copies = cloud_copies.get()
                return availability.with_cloud_copies(result, copies) if copies else result
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
    return _failed()


def require(config_dir, device, *, model_id=None, name=None):
    status = load(config_dir)
    state = availability.model_state(status, device, model_id=model_id, name=name)
    if state == availability.READY:
        return
    row = availability.find(status, model_id=model_id, name=name) or {}
    label = model_id or row.get('id') or name
    message = availability.explain(state, label)
    if state == availability.INSTALLING and status.get('read_only'):
        message = f'{label} saknas i det skrivskyddade modellagret.'
    error = model_pause.ModelPaused if state == availability.PAUSED else model_pause.ModelStatusUnknown
    problem = error(message, model_id or row.get('id'), name or row.get('name'))
    problem.reason = state
    problem.device = device
    raise problem
