import json
import math
import os
from pathlib import Path
import tempfile

VERSION = 'language-units-v1|qwen3-asr-1.7b|whisper-large-v3|voxlingua107-0253049'
NAMES = ('qwen', 'whisper', 'third', 'evidence')


def key(item):
    return f"{item['context_start']:.4f}-{item['context_end']:.4f}"


def _valid(name, value):
    if not isinstance(value, dict):
        return False
    if name == 'evidence':
        return isinstance(value.get('readings'), dict)
    if name == 'qwen':
        return value.get('language') is None or isinstance(value.get('language'), str)
    probability = value.get('probability')
    ok = (value.get('language') is None or isinstance(value.get('language'), str))
    if name == 'whisper':
        ok = isinstance(value.get('language'), str) and isinstance(probability, (int, float)) and not isinstance(probability, bool) \
            and math.isfinite(probability) and 0 <= probability <= 1
    return ok


class LanguageUnitCache:
    def __init__(self, directory, audio_sha256, device):
        self.device = str(device)
        self.entries = {}
        self.path = None
        if not directory or not isinstance(audio_sha256, str) or not audio_sha256.isalnum():
            return
        try:
            folder = Path(directory)
            folder.mkdir(parents=True, exist_ok=True)
            self.path = folder/f'{audio_sha256}.json'
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding='utf-8'))
                if data.get('version') == VERSION and isinstance(data.get('devices'), dict):
                    saved = data['devices'].get(self.device)
                    if isinstance(saved, dict):
                        self.entries = saved
        except (OSError, ValueError, AttributeError, TypeError):
            self.entries = {}

    def get(self, item, name):
        value = (self.entries.get(key(item)) or {}).get(name)
        return value if _valid(name, value) else None

    def put(self, item, name, value):
        if self.path is None or name not in NAMES or not _valid(name, value):
            return
        self.entries.setdefault(key(item), {})[name] = value

    def save(self):
        if self.path is None:
            return
        try:
            data = {}
            if self.path.exists():
                try:
                    data = json.loads(self.path.read_text(encoding='utf-8'))
                except ValueError:
                    data = {}
            if data.get('version') != VERSION or not isinstance(data.get('devices'), dict):
                data = {'version': VERSION, 'devices': {}}
            data['devices'][self.device] = self.entries
            handle, partial = tempfile.mkstemp(dir=str(self.path.parent), suffix='.tmp')
            with os.fdopen(handle, 'w', encoding='utf-8') as saved:
                json.dump(data, saved, ensure_ascii=False)
            os.replace(partial, self.path)
        except OSError:
            self.path = None


def find_saved_inventory(directory, fingerprint, *, method, device, decoder_profile, timeline_profile):
    if not directory:
        return None
    try:
        files = sorted(Path(directory).glob('job-*.json'), key=lambda path: path.stat().st_mtime, reverse=True)
    except OSError:
        return None
    for path in files:
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if (isinstance(data, dict) and data.get('status') == 'complete' and data.get('source') == fingerprint
                and data.get('method') == method and data.get('execution_device') == device
                and data.get('decoder_profile') == decoder_profile
                and (data.get('audio_timeline') or {}).get('profile') == timeline_profile
                and isinstance(data.get('audio_sha256'), str) and data['audio_sha256']):
            return data
    return None
