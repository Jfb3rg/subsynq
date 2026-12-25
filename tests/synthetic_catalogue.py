import json
from pathlib import Path
import sys

def prepare(directory):
    config = Path(directory)
    config.mkdir(exist_ok=False)
    catalogue = Path(__file__).resolve().parents[1] / 'app' / 'models.json'
    rows = json.loads(catalogue.read_text())['models']
    status = {'state': 'ready', 'models': [dict(m, state='present', enabled=True) for m in rows]}
    (config / 'models-status.json').write_text(json.dumps(status))
    (config / 'model-pauses.json').write_text(json.dumps({'whisper-large-v2': False, 'whisper-italian': False}))

if __name__ == '__main__':
    prepare(sys.argv[1])
