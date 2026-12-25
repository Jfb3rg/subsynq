import functools
import hashlib
import json
from pathlib import Path
import time

MANIFEST = Path(__file__).with_name('reader_files.json')
_hashed = {}


@functools.lru_cache(maxsize=1)
def manifest():
    return json.loads(MANIFEST.read_text(encoding='utf-8'))


def _sha256(path, stat):
    key = (str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if key in _hashed:
        return _hashed[key]
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    # A file still being written can change within one clock tick, so only a settled file is remembered.
    if time.time() - stat.st_mtime > 2:
        _hashed[key] = digest
    return digest


def problems(record, *, content=False):
    result = {}
    for name, spec in record['files'].items():
        path = Path(record['local_path']) / name
        try:
            stat = path.stat()
            if not path.is_file():
                result[name] = 'missing'
            elif stat.st_size != spec['bytes']:
                result[name] = 'size'
            elif content and _sha256(path, stat) != spec['sha256']:
                result[name] = 'content'
        except OSError:
            result[name] = 'missing'
    return result


def _essential(record, name):
    sizes = {file: spec['bytes'] for file, spec in record['files'].items()}
    return name.startswith('config.') or sizes[name] == max(sizes.values())


def reconcile(models):
    result = []
    for model in models:
        record = manifest().get(model.get('id')) if isinstance(model, dict) else None
        if record and model.get('state') == 'present' and _store_visible(record):
            found = problems(record)
            if found:
                model = {**model, 'upload_problems': found}
                if any(kind == 'missing' and _essential(record, name) for name, kind in found.items()):
                    model['state'] = 'pending'
        result.append(model)
    return result


def _store_visible(record):
    parts = Path(record['local_path']).parts
    return Path(*parts[:parts.index('hf-files') + 1]).is_dir() if 'hf-files' in parts else False
