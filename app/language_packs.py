import json
from language_registry import macro
from pathlib import Path

STATUS_FILE = 'models-status.json'


PACKS_FILE = 'language-packs.json'


def with_switches(status, config_dir):
    from model_availability import read_switches
    try:
        packs = read_switches(config_dir)
    except (ValueError, OSError):
        return {**status, 'packs_error': True}
    if packs is None or not isinstance(status, dict) or not isinstance(status.get('models'), list):
        return status
    ids = set(packs['enabled'])
    return {**status, 'models': [{**model, 'enabled': model.get('id') in ids} if isinstance(model, dict) and model.get('optional') else model
                                 for model in status['models']]}


def load(config_dir='/config'):
    from model_status import load as snapshot
    return snapshot(config_dir)


def codes(language_field):
    return {code.strip() for code in str(language_field or '').split('/') if code.strip()}


def pack_models(language, status):
    # A package can cover variants. This does not merge their ASR evidence.
    wanted = macro(language) or language
    return [model for model in (status or {}).get('models') or []
            if isinstance(model, dict) and model.get('optional')
            and any((macro(code) or code) == wanted for code in codes(model.get('language')))]


def ready(language, status, device):
    result = state(language, status, device)
    return None if result is None else result == 'ready'


def state(language, status, device):
    from model_availability import pack_state, UNKNOWN
    if not isinstance(status, dict) or status.get('status_error') or status.get('packs_error'):
        return UNKNOWN
    wanted = macro(language) or language
    if any((macro(code) or code) == wanted for code in status.get('missing_languages', ())):
        return UNKNOWN
    models = pack_models(language, status)
    if not models:
        return None
    return pack_state(models, status, device)


NAMES = {'sv': 'svenska', 'no': 'norska', 'nn': 'nynorska', 'en': 'engelska', 'it': 'italienska', 'fr': 'franska', 'de': 'tyska', 'es': 'spanska', 'ja': 'japanska',
         'da': 'danska', 'ru': 'ryska', 'ta': 'tamil', 'hi': 'hindi', 'zh': 'kinesiska', 'yue': 'kantonesiska'}


class LanguagePackOff(ValueError):
    pass


def language_name(code):
    return NAMES.get(str(code or ''), str(code or ''))


def reader_state(reader, status, device):
    from model_availability import decide, UNKNOWN, READY
    name = (reader or {}).get('name')
    if not name or (reader or {}).get('kind') == 'generalist':
        return None
    if not isinstance(status, dict) or status.get('status_error') or status.get('packs_error') or name in (status.get('missing_optional') or []):
        return UNKNOWN
    own = [model for model in status.get('models') or [] if isinstance(model, dict) and model.get('optional') and model.get('name') == name]
    if not own:
        return None
    if len(own) != 1:
        return UNKNOWN
    own_state = decide(own[0], status, device)
    if own_state != READY:
        return own_state
    languages = codes(own[0].get('language'))
    return state(sorted(languages)[0], status, device) if languages else None


def reader_ready(reader, status, device):
    result = reader_state(reader, status, device)
    return None if result is None else result == 'ready'
