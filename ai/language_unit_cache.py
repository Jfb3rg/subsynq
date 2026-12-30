import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import model_response

VERSION = 'language-units-v2'
LEGACY_VERSION = 'language-units-v1|qwen3-asr-1.7b|whisper-large-v3|voxlingua107-0253049'
NAMES = ('qwen', 'whisper', 'third', 'evidence')
VERDICTS = ('qwen', 'whisper', 'third')
SAMPLE_RATE = 16000
DEFAULT_CONDITIONS = {'models': {'qwen': 'Qwen/Qwen3-ASR-1.7B', 'whisper': 'large-v3', 'third': 'voxlingua107-0253049'}}


def samples(start, end, rate=SAMPLE_RATE):
    try:
        a, b = round(float(start)*rate), round(float(end)*rate)
    except (TypeError, ValueError, OverflowError):
        return None
    return (a, b) if 0 <= a < b else None


def key(item, name='qwen', rate=SAMPLE_RATE):
    if name == 'evidence':
        bounds = samples(item.get('start'), item.get('end'), rate)
        return None if bounds is None else f'read:{bounds[0]}-{bounds[1]}'
    bounds = samples(item.get('context_start'), item.get('context_end'), rate)
    return None if bounds is None else f'context:{bounds[0]}-{bounds[1]}'


def conditions_digest(conditions):
    body = json.dumps(conditions, sort_keys=True, ensure_ascii=False, default=str, separators=(',', ':'))
    return hashlib.sha256(body.encode()).hexdigest()[:32]


def _probability(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1


def _validated(value):
    verdict = model_response.verdict_of(value)
    # Legacy unbound imports may be inspected but cannot answer a hash-bound request.
    return 'validation' not in value or (verdict is not None and not verdict.get('reasons')
                                         and verdict['status'] in (model_response.VALID, model_response.EMPTY))


def _complete_reading(reading):
    return isinstance(reading, dict) and 'error' not in reading and all(
        isinstance(v, (str, int, float, bool, dict, list)) or v is None for v in reading.values())


def _valid(name, value):
    if not isinstance(value, dict) or not _validated(value):
        return False
    if name in VERDICTS and 'error' in value:     # a failed request is never a (valid empty) verdict
        return False
    if name == 'evidence':          # the word-evidence readings of a clip (ai/reader_language_evidence.py): {'readings': {language: {...}}, 'witness': {...}|None}
        readings = value.get('readings')
        witness = value.get('witness')
        return (isinstance(readings, dict) and all(isinstance(k, str) and isinstance(v, dict) and _validated(v) for k, v in readings.items())
                and (witness is None or isinstance(witness, dict) and _validated(witness)))
    if name == 'qwen':
        return value.get('language') is None or isinstance(value.get('language'), str)
    probability = value.get('probability')
    ok = (value.get('language') is None or isinstance(value.get('language'), str))
    if name == 'whisper':
        ok = isinstance(value.get('language'), str) and _probability(probability)
    return ok


WITNESS_V2 = ('v2_no_speech_prob', 'v2_language', 'v2_language_probability')


def _v2_key(name):
    return name == 'v2' or str(name).startswith('v2_')


def _optional_probability(value):
    return value is None or _probability(value)


def _steps(reading, chain, *, witness):
    failed = 'error' in reading
    kept = {k: v for k, v in reading.items() if k != 'error' and k not in chain and k != 'qwen_language' and not _v2_key(k)}
    for step in chain:          # the steps before large-v2
        if not isinstance(reading.get(step), str):
            return kept
        kept[step] = reading[step]
        if witness and step == 'qwen' and isinstance(reading.get('qwen_language'), str):
            kept['qwen_language'] = reading['qwen_language']
    if failed or not isinstance(reading.get('v2'), str):
        return kept
    group = {k: v for k, v in reading.items() if _v2_key(k)}
    if witness:
        estimates = [k for k in WITNESS_V2 if k in group]
        # Old readings saved before the estimate existed carry only 'v2' (the route asks them again); anything between
        # that and the full set is a partial write.
        if estimates and (len(estimates) != len(WITNESS_V2) or set(group) - {'v2', *WITNESS_V2}
                          or not _optional_probability(group['v2_no_speech_prob'])
                          or not (group['v2_language'] is None or isinstance(group['v2_language'], str))
                          or not _optional_probability(group['v2_language_probability'])):
            return kept
    elif set(group) != {'v2'}:
        return kept
    kept.update(group)
    return kept


def _complete(name, value):
    if name != 'evidence':
        return dict(value)
    readings = {language: _steps(reading, ('specialist', 'qwen'), witness=False)
                for language, reading in value['readings'].items()
                if isinstance(reading, dict) and _complete_reading({k: v for k, v in reading.items() if k != 'error'})}
    witness = value.get('witness')
    return {'readings': readings,
            'witness': _steps(witness, ('qwen',), witness=True) if isinstance(witness, dict) else None}


class LanguageUnitCache:
    def __init__(self, directory, audio_sha256, device, *, conditions=None, sample_rate=SAMPLE_RATE):
        self.device = str(device)
        self.sample_rate = int(sample_rate)
        self.conditions = {'device': self.device, 'sample_rate': self.sample_rate,
                           **(DEFAULT_CONDITIONS if conditions is None else conditions)}
        self.partition = f'{self.device}|{conditions_digest(self.conditions)}'
        self.entries = {}
        self._changed = set()
        self.path = None
        self.hits = self.misses = 0
        # A07/A06: an unknown model identity (e.g. no verifiable revision) can match nothing, so nothing is read or written.
        self.unknown_identity = [k for k, v in self.conditions.items() if v is None]
        if (not directory or not isinstance(audio_sha256, str) or not audio_sha256.isalnum()
                or self.unknown_identity):
            return
        try:
            folder = Path(directory)
            folder.mkdir(parents=True, exist_ok=True)
            self.path = folder/f'{audio_sha256}.v2.json'
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding='utf-8'))
                if data.get('version') == VERSION and isinstance(data.get('partitions'), dict):
                    saved = data['partitions'].get(self.partition)
                    if isinstance(saved, dict) and saved.get('conditions') == json.loads(json.dumps(self.conditions, default=str)) \
                            and isinstance(saved.get('entries'), dict):
                        self.entries = {k:v for k,v in saved['entries'].items() if isinstance(v, dict)}
        except (OSError, ValueError, AttributeError, TypeError, RecursionError):
            self.entries = {}

    def get(self, item, name, *, allowed=None, source_sha256=None):
        where = key(item, name, self.sample_rate) if name in NAMES else None
        entry = self.entries.get(where) if where else None
        value = entry.get(name) if isinstance(entry, dict) else None
        if source_sha256 is not None and isinstance(value, dict):
            verdict = model_response.verdict_of(value)
            if (value.get('source_sha256') != source_sha256 or not verdict
                    or verdict['status'] != model_response.VALID):
                value = None
        if not _valid(name, value):
            self.misses += 1
            return None
        value = _complete(name, value)
        if name == 'evidence' and allowed is not None:
            permitted = {str(language) for language in allowed}
            value['readings'] = {language: reading for language, reading in value['readings'].items() if language in permitted}
        self.hits += 1
        return value

    def put(self, item, name, value):
        if self.path is None or name not in NAMES or not _valid(name, value):
            return
        where = key(item, name, self.sample_rate)
        if where is None:
            return
        old = self.entries.get(where, {}).get(name) if isinstance(self.entries.get(where), dict) else None
        if name == 'evidence' and old is not value and _valid(name, old):

            # conditions for other languages stay (get() filters them by language), as does a saved witness.
            value = {**value, 'readings': {**old['readings'], **value['readings']},
                     'witness': old.get('witness') if value.get('witness') is None else value['witness']}
        if not isinstance(self.entries.get(where), dict):
            self.entries[where] = {}
        self.entries[where][name] = value
        self._changed.add((where, name))

    def save(self):
        if self.path is None:
            return
        # Lock the directory, not the inode replaced below. No sidecar lock
        # can get deleted while another process is waiting on it.
        try:
            fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                self._save_locked()
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            self.path = None

    def _save_locked(self):
        partial = None
        try:
            data = {}
            if self.path.exists():
                try:
                    data = json.loads(self.path.read_text(encoding='utf-8'))
                except (ValueError, RecursionError):
                    data = {}
            if not isinstance(data, dict) or data.get('version') != VERSION or not isinstance(data.get('partitions'), dict):
                data = {'version': VERSION, 'partitions': {}}
            previous = data['partitions'].get(self.partition)
            merged = {}
            if (isinstance(previous, dict) and previous.get('conditions') == json.loads(json.dumps(self.conditions, default=str))
                    and isinstance(previous.get('entries'), dict)):
                merged = {k:v for k,v in previous['entries'].items() if isinstance(v, dict)}
            for where, name in self._changed:
                merged.setdefault(where, {})[name] = self.entries[where][name]
            data['partitions'][self.partition] = {'conditions': self.conditions, 'entries': merged}
            handle, partial = tempfile.mkstemp(dir=str(self.path.parent), prefix='.language-units-', suffix='.tmp')
            with os.fdopen(handle, 'w', encoding='utf-8') as saved:
                json.dump(data, saved, ensure_ascii=False, default=str)
                saved.flush()
                os.fsync(saved.fileno())
            os.replace(partial, self.path)
            self.entries = merged
            self._changed.clear()
            partial = None
        except (OSError, TypeError, ValueError):
            self.path = None
        finally:
            if partial is not None:
                try:
                    os.unlink(partial)
                except OSError:
                    pass


def snapshot_revision(repo, required):
    try:
        revision = (repo / 'refs/main').read_text(encoding='ascii').strip()
        if (len(revision) == 40 and all(c in '0123456789abcdef' for c in revision)
                and (repo / 'snapshots' / revision / required).is_file()):
            return revision
    except (OSError, ValueError):
        pass
    return None


def primary_revision(root=Path('/models')):
    return snapshot_revision(root / 'models--Systran--faster-whisper-large-v3', 'model.bin')


def reader_revisions(device, evidence, root=Path('/models')):
    from qwen_languages import VOXLINGUA_REVISION
    if device not in ('cpu', 'nvidia-cuda', 'cuda'):
        return None
    hub = root / 'huggingface' / 'hub'
    result = {'voxlingua': VOXLINGUA_REVISION,
              'qwen': snapshot_revision(hub / 'models--Qwen--Qwen3-ASR-1.7B', 'config.json')}
    if evidence:
        result['whisper-v2'] = snapshot_revision(root / 'models--Systran--faster-whisper-large-v2', 'model.bin')
        for repo, base, required in [('NbAiLab--nb-whisper-large', root, 'model.bin'),
                                     ('KBLab--kb-whisper-large', root, 'model.bin'),
                                     ('lemuralabs--tamil-asr-qwen3', hub, 'config.json')]:
            path = base / ('models--' + repo)
            result[repo] = snapshot_revision(path, required) if path.exists() else 'absent'
    return result if all(result.values()) else None


def generation(media, stream):
    from file_generation import content_proof
    from selected_audio import decode_command
    def version():
        st = media.lstat()
        return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    before = version()
    proof = content_proof(media)
    if not proof or version() != before:
        raise ValueError('Videon ändrades eller kunde inte identifieras inför språkanalysen.')
    return dict(schema=2, file=before, proof=proof, decoder=decode_command('input', stream, 'pcm.wav'))


def inventory_digest(data):
    fields = ('source', 'execution_device', 'decoder_profile', 'primary_revision', 'audio_sha256',
              'audio_timeline', 'languages', 'language_observations', 'pause_map', 'generator_exhausted',
              'duration_seconds', 'transcribe_calls', 'input_scope')
    body = {k: data[k] for k in fields}
    return hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def matches_primary(data, revision, deferred):
    # Old maps remain usable on the ordinary path. The deferred trial requires

    if not deferred and 'primary_revision' not in data and 'inventory_digest' not in data:
        return True
    try:
        return bool(revision and data.get('primary_revision') == revision
                    and data.get('inventory_digest') == inventory_digest(data))
    except (KeyError, TypeError, ValueError, RecursionError):
        return False


def find_saved_inventory(directory, fingerprint, *, method, device, decoder_profile, timeline_profile,
                         revision=None, deferred=False, audio_sha256=None):
    if not directory:
        return None
    try:
        files = sorted(Path(directory).glob('job-*.json'), key=lambda path: path.stat().st_mtime, reverse=True)
    except OSError:
        return None
    for path in files:
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError, RecursionError):
            continue
        if verified_inventory(data, fingerprint, method=method, device=device, decoder_profile=decoder_profile,
                              timeline_profile=timeline_profile, revision=revision, deferred=deferred,
                              audio_sha256=audio_sha256):
            return data
    return None


def _hex64(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def verified_inventory(data, fingerprint, *, method, device, decoder_profile, timeline_profile,
                       revision=None, deferred=False, audio_sha256=None):
    try:
        if not (isinstance(data, dict) and data.get('status') == 'complete' and data.get('source') == fingerprint
                and data.get('method') == method and data.get('execution_device') == device
                and data.get('decoder_profile') == decoder_profile
                and isinstance(data.get('audio_timeline'), dict)
                and data['audio_timeline'].get('profile') == timeline_profile
                and isinstance(data.get('audio_sha256'), str) and data['audio_sha256']
                and matches_primary(data, revision, deferred)):
            return False
        if audio_sha256 is not None and data['audio_sha256'] != audio_sha256:
            return False
        if deferred:
            pauses = data.get('pause_map')
            return bool(_hex64(data['audio_sha256']) and data.get('generator_exhausted') is True
                        and data.get('input_scope') == 'entire_selected_audio_track'
                        and isinstance(pauses, dict) and pauses.get('audio_sha256') == data['audio_sha256']
                        and isinstance(pauses.get('strict_speech'), list)
                        and isinstance(pauses.get('no_speech_detected'), list))
        return True
    except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
        return False


def remote_reader_revision(health):
    reader = health.get('language_reader') if isinstance(health, dict) else None
    revision = reader.get('primary_revision') if isinstance(reader, dict) else None
    if (isinstance(revision, str) and len(revision) == 40 and all(c in '0123456789abcdef' for c in revision)
            and reader.get('model') == 'large-v3' and reader.get('loaded_from') == 'snapshot'):
        return revision
    return None


def remote_labels(directory, audio, device, track, runtime, revision):
    valid = (str(device).startswith('cloud-') and _hex64(audio) and _hex64(runtime)
             and isinstance(revision, str) and len(revision) == 40
             and all(c in '0123456789abcdef' for c in revision)
             and isinstance(track, str) and track.startswith('0:'))
    return LanguageUnitCache(directory if valid else None, audio, device, conditions=dict(
        protocol='full/languages-v1', model='large-v3', task='language-label',
        parameters='unhinted-no-vad', precision='float16', backend='cuda',
        revision=revision, runtime=runtime, track=track))
