import fcntl
import json
import os
from pathlib import Path
import tempfile

FILE = 'model-pauses.json'
class ModelPaused(RuntimeError):
    pass

def catalogue(config):
    path=Path(config)/'models.json'
    if not path.exists():path=Path(__file__).with_name('models.json')
    return json.loads(path.read_text())['models']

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

def require(config,*,model_id=None,name=None):
    for model in catalogue(config):
        if (model_id is not None and model['id']==model_id) or (name is not None and model['name']==name):
            if paused(model,config):
                raise ModelPaused(f"{model.get('label',model['name'])} är pausad. Återuppta modellen under Modeller för att köra jobbet.")

def overlay(status,config):
    selected=choices(config)
    defaults={m['id']:m.get('paused',False) for m in catalogue(config)}
    models=[]
    for model in status.get('models',[]):
        value=selected.get(model['id'],model.get('paused',defaults.get(model['id'],False)))
        enabled = model.get('enabled', True)
        if model.get('optional'):
            model = {**model, 'pack_enabled': enabled}
        elif model['id'] in selected and not model.get('inactive'):
            enabled = True
        models.append({**model, 'paused': value, 'enabled': enabled and not value})
    return {**status,'models':models}
