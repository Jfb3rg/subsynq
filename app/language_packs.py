import json
from pathlib import Path

STATUS_FILE = 'models-status.json'


PACKS_FILE = 'language-packs.json'


def with_switches(status, config_dir):
    try:
        packs = json.loads((Path(config_dir) / PACKS_FILE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return status
    enabled = packs.get('enabled') if isinstance(packs, dict) else None
    if not isinstance(enabled, list) or not isinstance(status, dict) or not isinstance(status.get('models'), list):
        return status
    ids = {entry for entry in enabled if isinstance(entry, str)}
    return {**status, 'models': [{**model, 'enabled': model.get('id') in ids} if isinstance(model, dict) and model.get('optional') else model
                                 for model in status['models']]}


def load(config_dir='/config'):
    try:
        data = json.loads((Path(config_dir) / STATUS_FILE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    from model_pause import choices
    paused = choices(config_dir)
    status = with_switches(data, config_dir)
    return {**status, 'models': [{**model, 'paused': paused.get(model.get('id'), model.get('paused', False))}
                                 for model in status.get('models', []) if isinstance(model, dict)]}


def codes(language_field):
    return {code.strip() for code in str(language_field or '').split('/') if code.strip()}


def pack_models(language, status):
    return [model for model in (status or {}).get('models') or []
            if isinstance(model, dict) and model.get('optional') and str(language) in codes(model.get('language'))]


def ready(language, status, device):
    models = pack_models(language, status)
    if not models:
        return None
    if not all(model.get('enabled') for model in models):
        return False
    if str(device or '').startswith('cloud-'):
        return True
    return all(model.get('state') == 'present' for model in models)


NAMES = {'sv': 'svenska', 'no': 'norska', 'nn': 'nynorska', 'en': 'engelska', 'it': 'italienska', 'fr': 'franska', 'de': 'tyska', 'es': 'spanska', 'ja': 'japanska',
         'da': 'danska', 'ru': 'ryska', 'ta': 'tamil', 'hi': 'hindi', 'zh': 'kinesiska', 'yue': 'kantonesiska'}


class LanguagePackOff(ValueError):
    pass


def language_name(code):
    return NAMES.get(str(code or ''), str(code or ''))


def reader_ready(reader, status, device):
    name = (reader or {}).get('name')
    if not name or (reader or {}).get('kind') == 'generalist':
        return None
    own = [model for model in (status or {}).get('models') or [] if isinstance(model, dict) and model.get('optional') and model.get('name') == name]
    if not own:
        return None
    if own[0].get('paused'):
        return False
    pack = str(own[0].get('language') or '')
    languages = codes(pack)
    return ready(sorted(languages)[0], status, device) if languages else None
