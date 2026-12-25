from pathlib import Path

MODELS = Path('/models')
REPOSITORIES = {'large-v3': 'Systran/faster-whisper-large-v3', 'large-v2': 'Systran/faster-whisper-large-v2',
                'KBLab/kb-whisper-large': 'KBLab/kb-whisper-large',
                'NbAiLab/nb-whisper-large': 'NbAiLab/nb-whisper-large'}

PINNED = {'large-v3': 'edaa852ec7e145841d8ffdb056a99866b5f0a478'}


CLOUD_BASELINE = {
    'large-v2': 'f0fe81560cb8b68660e564f55dd99207059c092e',
    'KBLab/kb-whisper-large': 'd5d5984b4d8f7c4847a8ea203f1976285fb28300',
    'NbAiLab/nb-whisper-large': '8c6249fdeeb4dcd05e5735a4c39640607eb6e4ac',
}


def cloud_expected(name):
    commit, source = expected(name)
    if commit:
        return commit, source
    fallback = CLOUD_BASELINE.get(name)
    return (fallback, 'catalogue') if is_commit(fallback) else (None, None)


def is_commit(value):
    return isinstance(value, str) and len(value) == 40 and all(c in '0123456789abcdef' for c in value)


def installed(name, root=None):
    folder = Path(MODELS if root is None else root) / ('models--' + REPOSITORIES[name].replace('/', '--'))
    try:
        commit = (folder / 'refs' / 'main').read_text(encoding='utf-8').strip()
        if not is_commit(commit) or any((folder / 'blobs').glob('*.incomplete')):
            return None
        complete = all((folder / 'snapshots' / commit / file).is_file()
                       for file in ('model.bin', 'config.json', 'tokenizer.json'))
        return commit if complete else None
    except (OSError, UnicodeError):
        return None


def expected(name, root=None):
    if PINNED.get(name):
        return PINNED[name], 'pinned'
    commit = installed(name, root) if name in REPOSITORIES else None
    return (commit, 'installed') if commit else (None, None)
