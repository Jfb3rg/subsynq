"""Install a verified CTranslate2 export when the original repository only has Transformers weights."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

# Keep the original catalogue key, directory and source revision used by existing installations.
EXPORTS = {
    ('whisper-german', 'primeline/whisper-large-v3-german'):
        ('TiMoMuc/whisper-large-v3-german-ct2', '0a42e0b0ff31983a53129e7c8b16d68020cceb43'),
}


def export_for(spec):
    source = EXPORTS.get((spec.id, spec.name))
    if not source:
        return None
    record = json.loads(Path(__file__).with_name('reader_files.json').read_text(encoding='utf-8'))[spec.id]
    return source, record


def complete(folder, marker, record):
    target = folder / 'ctranslate2'
    try:
        if target.is_symlink() or marker.is_symlink() or marker.read_text().strip() != record['revision']:
            return False
        return all(not (target / name).is_symlink() and (target / name).is_file()
                   and (target / name).stat().st_size == info['bytes'] for name, info in record['files'].items())
    except (OSError, ValueError):
        return False


def install(folder, marker, source, record, report):
    from huggingface_hub import snapshot_download
    files = record['files']
    repo, revision = source
    target = folder / 'ctranslate2'
    folder.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or marker.is_symlink():
        raise ValueError('Modellkatalogen eller versionsfilen är en länk.')
    with tempfile.TemporaryDirectory(dir=folder, prefix='.install-') as tmp:
        stage = Path(tmp)
        snapshot_download(repo, revision=revision, local_dir=tmp, allow_patterns=list(files))
        report(99, 'Verifierar modellfiler')
        for name, info in files.items():
            path = stage / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size != info['bytes']:
                raise RuntimeError(f'Modellfilen {name} saknas eller har fel storlek.')
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != info['sha256']:
                    raise RuntimeError(f'Fel kontrollsumma för {name}.')
        # Never publish an incomplete model, or overwrite unrelated files in the user's directory.
        target.mkdir(exist_ok=True)
        marker.unlink(missing_ok=True)
        for name in files:
            os.replace(stage / name, target / name)
        ready = stage / 'revision'
        ready.write_text(record['revision'] + '\n', encoding='utf-8')
        os.replace(ready, marker)
