import fcntl
import json
import os
from pathlib import Path
import tempfile

FILE = 'model-pauses.json'


class ModelPaused(RuntimeError):
    def __init__(self, message='', model_id=None, name=None):
        super().__init__(message)
        self.model_id, self.name = model_id, name


class ModelStatusUnknown(RuntimeError):
    def __init__(self, message='', model_id=None, name=None):
        super().__init__(message)
        self.model_id, self.name = model_id, name


def catalogue(config):
    path = Path(config) / 'models.json'
    if not path.exists():
        path = Path(__file__).with_name('models.json')
    models = json.loads(path.read_text())['models']
    if not isinstance(models, list) or any(not isinstance(m, dict) or not m.get('id') or not m.get('name')
                                           or type(m.get('paused', False)) is not bool for m in models):
        raise ValueError('Ogiltig modellkatalog.')
    # The manager supports explicitly configured names for the two Ollama roles.
    from model_manager import ROLE_ENVIRONMENT
    if any(os.getenv(key, '').strip() for key in ROLE_ENVIRONMENT.values()):
        from model_manager import configured_specs
        specs = configured_specs({'models': models}, os.environ)
        original = {model['id']: model for model in models}
        # Selecting an existing Ollama model for another role does not
        # rename the displaced model or transfer its pause to the shared one.
        installed_names = {m['name'] for m in models if m.get('kind') == 'ollama'}
        models = []
        for spec in specs:
            row = original.get(spec.id)
            if spec.kind == 'ollama' and spec.name in installed_names:
                if row is not None:
                    models.append(row)
            else:
                models.append(dict(row or dict(id=spec.id, kind=spec.kind, role=spec.role), name=spec.name))
    return models


def choices(config):
    try:data=json.loads((Path(config)/FILE).read_text())
    except FileNotFoundError:return {}
    if not isinstance(data,dict) or any(not isinstance(k,str) or type(v) is not bool for k,v in data.items()):
        raise ValueError('Ogiltiga modellpauser.')
    return data

def paused(model,config):
    return choices(config).get(model['id'],model.get('paused',False))

def set_paused(config,model_id,value):
    config=Path(config)
    if type(value) is not bool or model_id not in {m['id'] for m in catalogue(config)}:
        raise ValueError('Okänd modell eller ogiltigt pausval.')
    with (config/'.model-pauses.lock').open('a') as lock:
        os.chmod(config/'.model-pauses.lock',0o664)
        fcntl.flock(lock,fcntl.LOCK_EX)
        data=choices(config);data[model_id]=value
        descriptor,name=tempfile.mkstemp(prefix='.model-pauses-',dir=config)
        try:
            with os.fdopen(descriptor,'w') as stream:json.dump(data,stream,ensure_ascii=False)
            os.chmod(name,0o664);os.replace(name,config/FILE)
        finally:
            if os.path.exists(name):os.unlink(name)

def _choice(config, model_id, name):
    from model_availability import valid_status
    try:
        models = catalogue(config)
        selected = choices(config)
    except (OSError, ValueError, TypeError, KeyError):
        return 'unknown', {}
    if not valid_status({'models': models}):
        return 'unknown', {}
    matches = [m for m in models if (model_id is not None or name is not None)
               and (model_id is None or m['id'] == model_id) and (name is None or m['name'] == name)]
    if not matches:
        return 'unsupported', {}
    if len(matches) > 1:
        return 'unknown', {}
    model = matches[0]
    value = selected.get(model['id'], model.get('paused', False))
    return ('paused' if value else 'active'), model


def state(config, *, model_id=None, name=None):
    return _choice(config, model_id, name)[0]


def require(config, *, model_id=None, name=None, strict=False):
    current, model = _choice(config, model_id, name)
    if current == 'unknown' or (strict and current == 'unsupported'):
        raise ModelStatusUnknown(f"Pausstatus för {name or model_id} kan inte läsas. Kontrollera Modeller.", model_id, name)
    if current == 'paused':
        label = model.get('label', model['name'])
        raise ModelPaused(f"{label} är pausad. Återuppta modellen under Modeller för att köra jobbet.",
                          model['id'], model['name'])


def overlay(status,config):
    from model_manager import read_only_models
    from model_availability import read_switches
    from model_status import resolve
    return resolve(status, catalogue(config), choices(config), read_switches(config), read_only=read_only_models())
