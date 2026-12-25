"""E0 harness for SubSynq."""
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HARNESS_VERSION = 'e0-1'
ROUTES = {'cpu': 'cpu', 'local_nvidia': 'nvidia-cuda', 'cloud_gpu': 'cloud-e0synthetic'}
EXPECTED_DEVICE = {'cpu': 'cpu', 'local_nvidia': 'cuda', 'cloud_gpu': 'cuda'}
HEAVY_MODULES = ('faster_whisper', 'ctranslate2', 'av', 'torch', 'torchaudio', 'onnxruntime', 'tokenizers',
                 'huggingface_hub', 'ruamel', 'flask', 'fastapi', 'transformers', 'librosa', 'sentencepiece',
                 'psutil')
STATUS_OK, STATUS_ERROR, STATUS_NOT_FOUND = 'ok', 'error', 'not_found'


# A divergence listed here is reported as "known"; one that is not listed fails the regression
# test. When a fix removes one it is reported as "resolved" and may be deleted from the table.
KNOWN_DIVERGENCES = {
    'A02.restart_preserves_file': 'Del 3 §1: omkörning raderade före modellstart.',
    'A02.decoder_overlap': 'Del 1 §1: ord som överlappar föregående ord.',
    'A02.seam': 'Del 4 §1: ord vid en skarv.',
    'A02.vote': 'Del 1 §1: förlorad negation i omröstning.',
    'A02.tail': 'Del 4 §2: negation före tidsatt punkt.',
    'A01.music_gate.route_parity': 'Del 1 §4 / Sammanställning: MRX-musikprövningen passeras på lokal NVIDIA '
                                   '(ai/region_routing.py fallback-villkor).',
    'A01.verify.qwen_text_en.device_mismatch_rejected': 'Del 5 §5: Qwen-textsvar saknar obligatorisk enhet.',
    'A01.verify.qwen_text_en.audio_mismatch_rejected': 'Del 5 §5: Qwen-textsvar binds inte till ljudets SHA-256.',
    'A01.verify.qwen_text_en.model_mismatch_rejected': 'Del 5 §5: Qwen-textsvar kontrollerar inte modell.',
    'A01.verify.qwen_text_ta.device_mismatch_rejected': 'Del 5 §5: tamilsk avskrift accepterade CPU-svar i molnläge.',
    'A01.verify.qwen_text_ta.audio_mismatch_rejected': 'Del 5 §5: tamilsk avskrift binds inte till ljudet.',
    'A01.verify.qwen_text_ta.model_mismatch_rejected': 'Del 5 §5: tamilsk avskrift kontrollerar inte modell.',
    'A01.verify.cloud_whisper_client.model_mismatch_rejected': 'Del 5 §5: molnets Whisper-klient godtog avvikande '
                                                               'modellbeteckning med CUDA.',
}


# ---------------------------------------------------------------------------------------------
# A02 · metrics (pure functions, independent of the code under test)
# ---------------------------------------------------------------------------------------------

def merge_intervals(intervals):
    rows = sorted((float(a), float(b)) for a, b in intervals if float(b) > float(a))
    merged = []
    for start, end in rows:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(a, b) for a, b in merged]


def unique_seconds(intervals):
    return round(sum(b - a for a, b in merge_intervals(intervals)), 6)


def summed_seconds(intervals):
    return round(sum(max(0.0, float(b) - float(a)) for a, b in intervals), 6)


def intersect(a, b):
    out, i, j = [], 0, 0
    a, b = merge_intervals(a), merge_intervals(b)
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def subtract(a, b):
    out = []
    b = merge_intervals(b)
    for start, end in merge_intervals(a):
        cursor = start
        for bs, be in b:
            if be <= cursor or bs >= end:
                continue
            if bs > cursor:
                out.append((cursor, bs))
            cursor = max(cursor, be)
        if cursor < end:
            out.append((cursor, end))
    return out


def coverage_by_part(speech, cues, total, parts=3):
    names = ('start', 'middle', 'end') if parts == 3 else tuple(f'part{n + 1}' for n in range(parts))
    cue_spans = [(c[0], c[1]) for c in cues]
    result = {}
    for n, name in enumerate(names):
        window = [(total * n / parts, total * (n + 1) / parts)]
        part_speech = intersect(speech, window)
        spoken = unique_seconds(part_speech)
        covered = unique_seconds(intersect(part_speech, cue_spans))
        result[name] = {'speech_s': spoken, 'covered_s': covered,
                        'coverage': None if spoken == 0 else round(covered / spoken, 4)}
    return result


def unanswered_speech(speech, cues, explanations=(), min_seconds=0.0):
    answered = [(c[0], c[1]) for c in cues] + [(e['start'], e['end']) for e in explanations]
    return [(round(a, 3), round(b, 3)) for a, b in subtract(speech, answered) if b - a > min_seconds]


_TS = re.compile(r'(\d+):(\d\d):(\d\d)[,.](\d{3})')


def _seconds(stamp):
    h, m, s, ms = map(int, _TS.fullmatch(stamp.strip()).groups())
    return h * 3600 + m * 60 + s + ms / 1000


def parse_srt(text):
    cues = []
    for block in re.split(r'\n\s*\n', str(text).replace('\r\n', '\n').strip()):
        lines = block.split('\n')
        timing = next((i for i, line in enumerate(lines) if '-->' in line), None)
        if timing is None:
            continue
        left, right = lines[timing].split('-->')
        cues.append((_seconds(left), _seconds(right.split()[0]), '\n'.join(lines[timing + 1:]).strip()))
    return cues


def reading_metrics(cues, *, max_cps=17.0, max_duration=12.0, min_duration=0.0):
    rows, flags = [], []
    for n, (start, end, text) in enumerate(cues, 1):
        chars = len(re.sub(r'\s+', '', text))
        duration = round(end - start, 3)
        cps = None if duration <= 0 else round(chars / duration, 2)
        row = {'index': n, 'start': start, 'end': end, 'duration': duration, 'chars': chars, 'cps': cps,
               'lines': text.count('\n') + 1}
        reasons = []
        if duration <= min_duration:
            reasons.append('no_measurable_duration')
        if duration > max_duration:
            reasons.append('over_max_duration')
        if cps is not None and cps > max_cps:
            reasons.append('over_max_cps')
        if n > 1 and start < cues[n - 2][1]:
            reasons.append('overlaps_previous')
        if reasons:
            flags.append({'index': n, 'reasons': reasons})
        rows.append(row)
    cps_values = [r['cps'] for r in rows if r['cps'] is not None]
    return {'cues': len(rows), 'max_cps': max(cps_values) if cps_values else None,
            'mean_cps': round(sum(cps_values) / len(cps_values), 2) if cps_values else None,
            'max_duration': max((r['duration'] for r in rows), default=None), 'flags': flags}


NEGATIONS = {
    'en': {'not', "n't", 'no', 'never', 'nobody', 'nothing', 'none', 'neither', 'nor'},
    'sv': {'inte', 'ej', 'icke', 'aldrig', 'ingen', 'inget', 'inga', 'ingenting', 'nej'},
    'da': {'ikke', 'aldrig', 'ingen', 'intet', 'nej'}, 'no': {'ikke', 'ikkje', 'aldri', 'ingen', 'nei'},
    'de': {'nicht', 'kein', 'keine', 'keinen', 'nie', 'niemals', 'nein'},
    'nl': {'niet', 'geen', 'nooit', 'nee'}, 'fr': {'pas', 'jamais', 'rien', 'non'},
    'es': {'no', 'nunca', 'nada', 'jamás', 'tampoco'}, 'it': {'non', 'mai', 'niente'},
}
_NUMBER = re.compile(r'(?<![\w])([-−–+]?)(\d+(?:[.,]\d+)?)\s*(%|°C|°|‰)?')


def _words(text):
    return re.findall(r"[\w']+|n't", str(text).lower().replace('’', "'"))


def meaning_tokens(text, language):
    words = _words(text)
    negs = NEGATIONS.get(language, set())
    negation = [w for w in words if w in negs or w.endswith("n't")]
    numbers = []
    for sign, value, unit in _NUMBER.findall(str(text)):
        sign = '-' if sign in ('-', '−', '–') else sign
        numbers.append(f"{sign}{value.replace(',', '.')}{unit or ''}")
    return {'negation': negation, 'numbers': sorted(numbers)}


def meaning_check(source, output, source_language, output_language=None):
    src = meaning_tokens(source, source_language)
    out = meaning_tokens(output, output_language or source_language)
    problems = []
    if bool(src['negation']) != bool(out['negation']):
        problems.append('polarity_changed')
    if (output_language or source_language) == source_language and len(src['negation']) > len(out['negation']):
        problems.append('negation_lost')
    if src['numbers'] != out['numbers']:
        problems.append('numbers_changed')
    return {'ok': not problems, 'problems': problems, 'source': src, 'output': out}


def seam_duplicates(words, seam, window=0.5):
    near = [w[0].lower().strip('.,!?') for w in words if abs((w[1] + w[2]) / 2 - seam) <= window]
    return {w: near.count(w) for w in set(near) if near.count(w) > 1}


def accounting(records):
    possible = len(records)
    tried = sum(r['outcome'] in ('tried', 'recovered') for r in records)
    recovered = sum(r['outcome'] == 'recovered' for r in records)
    skipped = [r for r in records if r['outcome'] == 'skipped']
    unexplained = [r['id'] for r in skipped if not r.get('reason')]
    unknown = [r['id'] for r in records if r['outcome'] not in ('tried', 'recovered', 'skipped')]
    return {'possible': possible, 'tried': tried, 'recovered': recovered, 'skipped': len(skipped),
            'balanced': possible == tried + len(skipped) and not unknown,
            'unexplained_skips': unexplained, 'unknown_outcomes': unknown}


# ---------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------------------------

def synthetic_wav(seconds=0.5, rate=16000):
    import struct
    import wave
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as wav:
        wav.setnchannels(1), wav.setsampwidth(2), wav.setframerate(rate)
        wav.writeframes(b''.join(struct.pack('<h', int(1000 * math.sin(i / 8))) for i in range(int(seconds * rate))))
    return buffer.getvalue()


SYNTHETIC_ROWS = [
    (1.0, 2.6, 'Det gör jag inte.'),
    (3.0, 5.2, 'Temperaturen var −15 grader och 50 % av vägen återstod.'),
    (6.0, 7.0, 'Nej, nej.'),
    (40.0, 43.0, 'Jag vill inte resa i morgon, men jag följer med ändå om du vill.'),
    (88.0, 89.0, 'Ja!'),
]
SYNTHETIC_SPEECH = [(0.9, 2.7), (2.9, 5.3), (5.9, 7.1), (20.0, 20.45), (39.9, 43.2), (87.9, 89.1)]
SYNTHETIC_TOTAL = 90.0


def fixture_digest():
    payload = json.dumps({'rows': SYNTHETIC_ROWS, 'speech': SYNTHETIC_SPEECH, 'total': SYNTHETIC_TOTAL,
                          'wav': hashlib.sha256(synthetic_wav()).hexdigest()}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


# ---------------------------------------------------------------------------------------------
# Traceability
# ---------------------------------------------------------------------------------------------

def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_digest(root):
    root = Path(root)
    digest = hashlib.sha256()
    for sub in ('ai', 'app'):
        for path in sorted((root / sub).rglob('*')):
            if path.is_file() and path.suffix in ('.py', '.json') and '__pycache__' not in path.parts:
                digest.update(str(path.relative_to(root)).encode() + b'\0' + file_sha(path).encode() + b'\n')
    return digest.hexdigest()


def git_revision(root):
    marker = Path(root) / '.e0-revision'
    if marker.exists():
        return marker.read_text().strip()
    try:
        out = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=20)
        rev = out.stdout.strip() or None
        dirty = subprocess.run(['git', '-C', str(root), 'status', '--porcelain', '--', 'ai', 'app'],
                               capture_output=True, text=True, timeout=20).stdout.strip()
        return f'{rev}+dirty' if rev and dirty else rev
    except (OSError, subprocess.SubprocessError):
        return None


def trace(root, relative, needle=None, line=None):
    path = Path(root) / relative
    if needle is not None and line is None:
        for n, text in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            if needle in text:
                line = n
                break
    return {'file': relative, 'line': line, 'sha256': file_sha(path)}


# ---------------------------------------------------------------------------------------------
# Child process: isolated probe execution
# ---------------------------------------------------------------------------------------------

def _install_isolation(root, workdir):
    import importlib.abc
    import importlib.machinery
    import importlib.util
    import socket
    from unittest.mock import MagicMock

    stubbed = sorted(m for m in HEAVY_MODULES if importlib.util.find_spec(m) is None)

    class Stubs(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path, target=None):
            if name.split('.')[0] in stubbed:
                return importlib.machinery.ModuleSpec(name, self, is_package=True)

        def create_module(self, spec):
            module = MagicMock(name=spec.name)
            module.__path__, module.__spec__, module.__name__ = [], spec, spec.name
            return module

        def exec_module(self, module):
            pass

    # The worker prepends /app in a container. Keep the archived baseline's
    # app modules paired with its own ai modules even when /app is mounted.
    class SourceModules(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if path is None:
                for base in ('ai', 'app'):
                    source = Path(root) / base / (name + '.py')
                    if source.is_file():
                        return importlib.util.spec_from_file_location(name, source)
            return None

    sys.meta_path[:0] = [SourceModules(), Stubs()]

    def refuse(*args, **kwargs):
        raise ConnectionRefusedError('E0 harness: network disabled')
    socket.socket.connect = refuse
    socket.socket.connect_ex = refuse
    socket.create_connection = refuse
    sys.path[:0] = [str(Path(root) / 'ai'), str(Path(root) / 'app')]
    os.chdir(workdir)
    return stubbed


def _decide(call):
    try:
        value = call()
        return {'accepted': True, 'value': value}
    except Exception as error:  # the decision is the exception, recorded with its type
        return {'accepted': False, 'error': type(error).__name__, 'message': str(error)[:160]}


def probe_route_admission(root, worker):
    cases = dict(ROUTES, negative_cloud_cpu='cloud-cpu-e0synthetic', negative_amd='amd', negative_none=None)
    out = {}
    for name, device in cases.items():
        decision = _decide(lambda: worker.require_standard_device(device))
        out[name] = {'accepted': decision['accepted']}
    return {'trace': [trace(root, 'ai/worker.py', 'def require_standard_device')], 'routes': out}


def _ctc_response(spec, key, payload, device, **override):
    text = 'hola'
    body = {'text': text, 'device': device, 'model_key': key, 'model': spec['repo'], 'revision': spec['revision'],
            'language': 'es', 'source_sha256': hashlib.sha256(payload).hexdigest(),
            'text_sha256': hashlib.sha256(text.encode()).hexdigest()}
    body.update(override)
    return body


def _cases_for(route):
    right = EXPECTED_DEVICE[route]
    wrong = 'cuda' if right == 'cpu' else 'cpu'
    return right, wrong


def _brief(decision):
    out = {'accepted': decision['accepted']}
    if not decision['accepted']:
        out.update(error=decision['error'], message=decision['message'])
    return out


def _accepted(cell):
    return cell['accepted'] if isinstance(cell, dict) else bool(cell)


def probe_verify(root, worker):
    import inspect
    from unittest.mock import patch
    import cloud_runtime
    from ctc_specialists import specs
    clip = Path('clip.wav')
    payload = synthetic_wav()
    clip.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    other = hashlib.sha256(b'other audio').hexdigest()
    key = 'ctc-spanish-mx'
    spec = specs()[key]
    readers, traces = {}, [trace(root, 'ai/worker.py', 'def ctc_request'), trace(root, 'ai/worker.py', 'def qwen_transcribe'),
                           trace(root, 'app/cloud_runtime.py', 'def transcribe('), trace(root, 'ai/ctc_specialists.py')]
    takes_device = 'device' in inspect.signature(worker.qwen_transcribe).parameters
    meta = {'qwen_transcribe_takes_device': takes_device}
    common = [patch.object(worker, 'require_active_model', lambda **kw: None),
              patch.object(worker, 'QWEN_ASR_URL', 'http://e0.invalid'),
              patch.object(worker, 'cloud_base_url', lambda: 'https://e0.invalid'),
              patch.object(cloud_runtime, 'prepare_reader', lambda *a, **k: None)]
    for p in common:
        p.start()
    try:

        ctc = {}
        for route, device in ROUTES.items():
            right, wrong = _cases_for(route)
            matrix = {'correct': _ctc_response(spec, key, payload, right),
                      'device_mismatch': _ctc_response(spec, key, payload, wrong),
                      'model_mismatch': _ctc_response(spec, key, payload, right, model='e0/other-model'),
                      'audio_mismatch': _ctc_response(spec, key, payload, right, source_sha256=other)}
            row = {}
            for case, response in matrix.items():
                with patch.object(worker, 'qwen_request_json', lambda *a, _r=response, **k: dict(_r)):
                    row[case] = _brief(_decide(lambda: worker.ctc_request(clip, device, key)))
            ctc[route] = row
        readers['ctc_spanish'] = ctc
        # Qwen text reader (non-Tamil uses aligned items; Tamil is timed separately).
        items = [{'text': 'hello', 'start': 0.0, 'end': 0.2}, {'text': 'there', 'start': 0.2, 'end': 0.45}]
        for language, name in (('en', 'qwen_text_en'), ('ta', 'qwen_text_ta')):
            model = 'qwen3-tamil' if language == 'ta' else 'qwen3-asr'
            table = {}
            for route in ROUTES:
                right, wrong = _cases_for(route)
                # The correct answer names every identity field (a superset of the old and new service contracts).
                base = {'status': 'ok', 'language': language, 'text': 'hello there', 'items': items, 'model': model,
                        'device': right, 'source_sha256': digest, 'source_bytes': len(payload),
                        'role': 'qwen-reading', 'generator_exhausted': True, 'transcribe_calls': 1,
                        'time_source':'none' if language == 'ta' else 'qwen3-forced-aligner'}
                matrix = {'correct': base, 'device_mismatch': dict(base, device=wrong),
                          'model_mismatch': dict(base, model='e0/other-model'),
                          'audio_mismatch': dict(base, source_sha256=other)}
                extra = {'device': ROUTES[route]} if takes_device else {}
                row = {}
                for case, response in matrix.items():
                    with patch.object(worker, 'qwen_request_json', lambda *a, _r=response, **k: json.loads(json.dumps(_r))):
                        row[case] = _brief(_decide(lambda: worker.qwen_transcribe(clip, language, attempts=1,
                                                                                 retry_delay=0, **extra)))
                table[route] = row
            readers[name] = table
        # Cloud Whisper client: applies to the cloud route only.
        good = {'status': 'ok', 'device': 'cuda', 'source_bytes': len(payload), 'source_sha256': digest,
                'transcribe_calls': 1, 'generator_exhausted': True, 'segments': [], 'model': 'large-v3'}
        unnamed = {k: v for k, v in good.items() if k != 'model'}
        matrix = {'correct': good, 'device_mismatch': dict(good, device='cpu'),
                  'model_mismatch': dict(good, model='e0/other-model'), 'audio_mismatch': dict(good, source_sha256=other),
                  'info_model_unnamed': unnamed}
        row = {}
        for case, response in matrix.items():
            with patch.object(cloud_runtime, 'request', lambda *a, _r=response, **k: dict(_r)):
                row[case] = _brief(_decide(lambda: cloud_runtime.transcribe('https://e0.invalid', str(clip), {},
                                                                            native_model='large-v3')))
        readers['cloud_whisper_client'] = {'cloud_gpu': row}
    finally:
        for p in common:
            p.stop()
    return {'trace': traces, 'readers': readers, 'meta': meta}


def probe_music_gate(root):
    import ast
    relative = 'ai/region_routing.py'
    source = (Path(root) / relative).read_text(encoding='utf-8')
    found = None
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.If):
            names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
            body = ast.get_source_segment(source, node) or ''
            if {'fallback_enabled', 'device'} <= names and 'check_music' in body:
                found = node
                break
    if found is None:
        return {'status': STATUS_NOT_FOUND, 'trace': [trace(root, relative)]}
    expression = compile(ast.Expression(found.test), relative, 'eval')
    gate = {route: bool(eval(expression, {}, {'fallback_enabled': True, 'device': device}))
            for route, device in ROUTES.items()}
    disabled = {route: bool(eval(expression, {}, {'fallback_enabled': False, 'device': device}))
                for route, device in ROUTES.items()}
    return {'trace': [trace(root, relative, line=found.lineno)], 'condition': ast.get_source_segment(source, found.test),
            'gate_enabled': gate, 'gate_with_fallback_off': disabled}


def probe_srt_export(root):
    import subtitle_layout
    outputs = {}
    for route in ROUTES:
        laid = subtitle_layout.layout_cues(list(SYNTHETIC_ROWS))
        outputs[route] = subtitle_layout.format_srt(laid)
    first = outputs['cpu']
    cues = parse_srt(first)
    meaning = [meaning_check(src[2], ' '.join(c[2] for c in cues if c[0] < src[1] and c[1] > src[0]), 'sv')
               for src in SYNTHETIC_ROWS]
    return {'trace': [trace(root, 'app/subtitle_layout.py', 'def layout_cues'),
                      trace(root, 'app/subtitle_layout.py', 'def format_srt')],
            'sha256': {route: hashlib.sha256(text.encode()).hexdigest() for route, text in outputs.items()},
            'metrics': {'reading': reading_metrics(cues),
                        'coverage': coverage_by_part(SYNTHETIC_SPEECH, cues, SYNTHETIC_TOTAL),
                        'unanswered': unanswered_speech(SYNTHETIC_SPEECH, cues),
                        'unique_cue_s': unique_seconds([(c[0], c[1]) for c in cues]),
                        'summed_cue_s': summed_seconds([(c[0], c[1]) for c in cues]),
                        'meaning': [{'ok': m['ok'], 'problems': m['problems']} for m in meaning],
                        'words_in': sum(len(_words(r[2])) for r in SYNTHETIC_ROWS),
                        'words_out': sum(len(_words(c[2])) for c in cues)}}


def probe_isolation(root, workdir, stubbed):
    import socket
    refused = _decide(lambda: socket.create_connection(('127.0.0.1', 9), timeout=1))
    raw = _decide(lambda: socket.socket().connect(('127.0.0.1', 9)))
    loaded = sorted(m for m in ('worker', 'cloud_runtime', 'subtitle_layout') if m in sys.modules)
    origin = {m: str(Path(sys.modules[m].__file__).resolve()) for m in loaded}
    return {'network_refused': not refused['accepted'] and not raw['accepted'],
            'cwd_is_temp': Path.cwd().resolve() == Path(workdir).resolve(),
            'home_is_temp': os.environ.get('HOME') == workdir, 'stubbed': stubbed,
            'modules_from_source': all(path.startswith(str(Path(root).resolve())) for path in origin.values()),
            'module_origin': origin}


def probe_regressions(root, worker):
    import ast
    import contextlib
    import sqlite3
    from types import SimpleNamespace
    from unittest.mock import patch
    import generalist_reader
    import region_routing
    import cue_tails
    import source_vote
    import subtitle_paths
    from language_readers import GENERALIST, READERS, timed_rows

    # Execute just the actual restart branch. Never start the daemon or open real media.
    tree = ast.parse((Path(root) / 'ai/worker.py').read_text())
    branch, = [node for node in ast.walk(tree) if isinstance(node, ast.If)
               and ast.unparse(node.test) == "job['status'] == 'restart_queued'"]
    media = Path.cwd() / 'e0.mkv'
    media.write_bytes(synthetic_wav())
    db = Path.cwd() / 'e0.db'
    with patch.dict(os.environ, SUBSYNQ_OUTPUT_MODE='preview'), patch.object(subtitle_paths, 'MEDIA_ROOTS', (media.parent,)):
        target = subtitle_paths.subtitle_candidates(media)[0]
        old = '1\n00:00:00,000 --> 00:00:00,400\nHej.\n'
        target.write_text(old)
        job = dict(status='restart_queued', id=1, output_path=str(target), media_path=str(media))
        with contextlib.closing(sqlite3.connect(db)) as conn, conn:
            conn.execute('CREATE TABLE metadata(key TEXT, value TEXT)')
            if hasattr(worker, 'publication'):
                worker.publication.initialize(conn)
                worker.publication.remember(conn, 1, media, 'restart', target)
        with patch.object(worker, 'DATABASE', db):
            env = dict(vars(worker), job=job, DATABASE=db, update_job=lambda *a, **k: None, safe_media=Path)
            exec(compile(ast.Module(branch.body, type_ignores=[]), '<restart>', 'exec'), env)
        preserved = target.is_file() and target.read_text() == old

    region = dict(reader=GENERALIST, language='en', start=0., end=3.)
    def decode(overlap):
        words = [SimpleNamespace(word=' '+word, start=a, end=b, probability=.95)
                 for word,a,b in [('I',.1,.3),('do',.4,.6),('not',.6-overlap,.8),('agree.',.9,1.3)]]
        model = SimpleNamespace(transcribe=lambda *a, **k: (iter([SimpleNamespace(language='en', words=words)]), None))
        models = SimpleNamespace(active=model, create_whisper=lambda *a, **k: model)
        with patch.object(worker, 'require_active_model'), patch.object(generalist_reader, 'cut_window', return_value=0.), \
             patch.object(generalist_reader, 'capture_segment_languages', return_value=contextlib.nullcontext()):
            return generalist_reader.read(worker, job, media, models, 'cpu', region, Path('c.wav'))['text']
    def seam(offset):
        records, rows = [], []
        for side in (0, 1):
            start = 82. if side else 0.
            delta = -offset if side else offset
            area = dict(start=start, end=100. if side else 86., owner_start=84. if side else 0.,
                        owner_end=100. if side else 84., language='sv', reader=READERS['sv'])
            items = [dict(text=t, start=a-start, end=b-start) for t,a,b in
                     [('Det',82.4,82.7),('gör',82.75,83.),('jag',83.05,83.7),('inte.',83.88+delta,84.12+delta),
                      ('Sedan',84.7,85.),('går',85.1,85.4),('vi.',85.5,85.8)]]
            reading = dict(text=' '.join(i['text'] for i in items), items=items)
            lines = timed_rows(reading, area)
            records.append(dict(area, rows=lines, timed_reading=reading, status='timed'))
            rows.extend(lines)
        if hasattr(region_routing, 'join_seams'):
            region_routing.join_seams(records, rows)
        return sum(row['source'].count('inte') for row in rows)
    def vote(candidate):
        readings = [dict(name=name, text=candidate, confidence=.6) for name in ('v2','qwen')]
        return source_vote.vote_substitution('Jag vill inte resa.', readings, [], language='sv')[0]
    def tail(last):
        words = [dict(text=t, start=a, end=a+.25) for t,a in [('Det',10.),('gör',10.3),('jag',10.6),(last,11.3)]]
        words.append(dict(text='.', start=11.56, end=11.6))
        rows = [dict(id=i, start=a, end=b, source=t, source_language='sv', source_reader='kb-swedish')
                for i,(a,b,t) in enumerate([(8.,9.7,'Före.'),(10.,11.6,'Det gör jag '+last+'.'),(11.7,12.5,'Efter.')])]
        rows[1]['asr_words'] = words
        state = dict(language_routing=dict(status='complete', whole_track_exhausted=True,
                     strict_speech=[dict(start=8.,end=11.2),dict(start=11.7,end=12.5)]),
                     language_reader_plan=dict(windows=[dict(reader=READERS['sv'],start=0.,end=30.)]))
        return bool(list(cue_tails.plans(state, rows)))
    return {'checks': {'restart_preserves_file':preserved, 'decoder_overlap':decode(.02) == 'I do not agree.',
                       'decoder_control':decode(0.) == 'I do not agree.', 'seam':seam(.01) == 1,
                       'seam_control':seam(0.) == 1, 'vote':vote('Jag vill gärna resa.') is None,
                       'tail':not tail('inte'), 'tail_control':tail('nogo')}}


def child_main(root):
    workdir = tempfile.mkdtemp(prefix='e0-probe-')
    os.environ.update(HOME=workdir, SUBSYNQ_LANGUAGE_UNIT_CACHE=str(Path(workdir) / 'units'), TMPDIR=workdir)
    stubbed = _install_isolation(root, workdir)
    probes = {}
    started = time.monotonic()
    try:
        import worker
        worker_error = None
    except Exception as error:
        worker, worker_error = None, f'{type(error).__name__}: {error}'
    for name, run in (('isolation', lambda: probe_isolation(root, workdir, stubbed)),
                      ('route_admission', lambda: probe_route_admission(root, worker)),
                      ('verify', lambda: probe_verify(root, worker)),
                      ('regressions', lambda: probe_regressions(root, worker)),
                      ('music_gate', lambda: probe_music_gate(root)),
                      ('srt_export', lambda: probe_srt_export(root))):
        if worker is None and name in ('route_admission', 'verify'):
            probes[name] = {'status': STATUS_ERROR, 'error': worker_error}
            continue
        try:
            result = run()
            result.setdefault('status', STATUS_OK)
        except Exception as error:
            import traceback
            result = {'status': STATUS_ERROR, 'error': f'{type(error).__name__}: {error}',
                      'traceback': traceback.format_exc()[-1500:]}
        probes[name] = result
    print(json.dumps({'stubbed_modules': stubbed, 'probes': probes,
                      'probe_seconds': round(time.monotonic() - started, 3)}, ensure_ascii=False))
    import shutil
    os.chdir(tempfile.gettempdir())
    shutil.rmtree(workdir, ignore_errors=True)


# ---------------------------------------------------------------------------------------------
# Parent: run, evaluate invariants, compare
# ---------------------------------------------------------------------------------------------

def run_probes(root, timeout=300):
    root = Path(root).resolve()
    env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'PYTHONDONTWRITEBYTECODE': '1', 'LANG': 'C.UTF-8'}
    process = subprocess.run([sys.executable, '-I', str(Path(__file__).resolve()), '_child', str(root)],
                             capture_output=True, text=True, timeout=timeout, env=env, cwd=tempfile.gettempdir())
    try:
        payload = json.loads(process.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        raise RuntimeError(f'E0 probe process failed ({process.returncode}): {process.stderr[-2000:]}')
    payload['header'] = {'harness': HARNESS_VERSION, 'harness_sha256': file_sha(__file__),
                         'source_root': str(root), 'revision': git_revision(root), 'tree_sha256': tree_digest(root),
                         'fixture_sha256': fixture_digest(), 'python': platform.python_version(),
                         'routes': ROUTES, 'created': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    payload['evaluation'] = evaluate(payload)
    return payload


def evaluate(payload):
    probes = payload['probes']
    checks = {}

    def put(cid, ok, detail, inconclusive=False):
        checks[cid] = {'state': 'inconclusive' if inconclusive else 'pass' if ok else 'divergence', 'detail': detail}

    for name, probe in probes.items():
        if probe.get('status') != STATUS_OK:
            put(f'A01.{name}.probe', False, probe.get('error') or probe.get('status'), inconclusive=True)
    for key, passed in probes.get('regressions', {}).get('checks', {}).items():
        put('A02.' + key, passed, passed)
    iso = probes.get('isolation', {})
    if iso.get('status') == STATUS_OK:
        put('A00.isolation.network_refused', iso['network_refused'], iso['network_refused'])
        put('A00.isolation.temp_workdir', iso['cwd_is_temp'] and iso['home_is_temp'],
            {'cwd': iso['cwd_is_temp'], 'home': iso['home_is_temp']})
        put('A00.isolation.modules_from_source', iso['modules_from_source'], iso['module_origin'])
    admission = probes.get('route_admission', {})
    if admission.get('status') == STATUS_OK:
        routes = admission['routes']
        put('A01.route_admission.all_routes', all(routes[r]['accepted'] for r in ROUTES),
            {r: routes[r]['accepted'] for r in ROUTES})
        put('A01.route_admission.negative_controls_rejected',
            not any(v['accepted'] for k, v in routes.items() if k.startswith('negative_')),
            {k: v['accepted'] for k, v in routes.items() if k.startswith('negative_')})
    verify = probes.get('verify', {})
    if verify.get('status') == STATUS_OK:
        for reader, table in verify['readers'].items():
            positive = all(_accepted(row['correct']) for row in table.values())
            put(f'A01.verify.{reader}.correct_accepted', positive,
                {route: row['correct'] for route, row in table.items()})
            for case in ('device_mismatch', 'model_mismatch', 'audio_mismatch'):
                # A rejection only counts when the positive control on the same route was accepted.
                put(f'A01.verify.{reader}.{case}_rejected', not any(_accepted(row[case]) for row in table.values()),
                    {route: not _accepted(row[case]) for route, row in table.items()}, inconclusive=not positive)
    gate = probes.get('music_gate', {})
    if gate.get('status') == STATUS_OK:
        values = gate['gate_enabled']
        put('A01.music_gate.route_parity', len(set(values.values())) == 1, values)
        put('A01.music_gate.respects_switch_off', not any(gate['gate_with_fallback_off'].values()),
            gate['gate_with_fallback_off'])
    export = probes.get('srt_export', {})
    if export.get('status') == STATUS_OK:
        put('A01.srt_export.byte_parity', len(set(export['sha256'].values())) == 1, export['sha256'])
        metrics = export['metrics']
        put('A02.srt_export.meaning_preserved', all(m['ok'] for m in metrics['meaning']), metrics['meaning'])
        hard = [f for f in metrics['reading']['flags']
                if {'no_measurable_duration', 'over_max_duration', 'overlaps_previous'} & set(f['reasons'])]
        put('A02.srt_export.timing_valid', not hard, hard)
        put('A02.srt_export.words_preserved', metrics['words_in'] == metrics['words_out'],
            {'in': metrics['words_in'], 'out': metrics['words_out']})
    return checks


def classify(evaluation, known=None):
    known = KNOWN_DIVERGENCES if known is None else known
    divergences = {k for k, v in evaluation.items() if v['state'] == 'divergence'}
    return {'unknown_divergences': sorted(divergences - set(known)),
            'known_divergences': sorted(divergences & set(known)),
            'resolved_known': sorted(k for k in known if evaluation.get(k, {}).get('state') == 'pass'),
            'inconclusive': sorted(k for k, v in evaluation.items() if v['state'] == 'inconclusive'),
            'passing': sorted(k for k, v in evaluation.items() if v['state'] == 'pass')}


def compare(baseline, current):
    a, b = baseline['evaluation'], current['evaluation']
    rows = {}
    for cid in sorted(set(a) | set(b)):
        before, after = a.get(cid, {}).get('state', 'missing'), b.get(cid, {}).get('state', 'missing')
        rows[cid] = {'before': before, 'after': after,
                     'change': 'same' if before == after else
                     'fixed' if before == 'divergence' and after == 'pass' else
                     'regressed' if before == 'pass' and after == 'divergence' else
                     'lost' if after in ('missing', 'inconclusive') else 'changed'}
    return {'baseline': baseline['header'], 'current': current['header'],
            'same_tree': baseline['header']['tree_sha256'] == current['header']['tree_sha256'],
            'same_fixture': baseline['header']['fixture_sha256'] == current['header']['fixture_sha256'],
            'regressed': sorted(k for k, r in rows.items() if r['change'] == 'regressed'),
            'fixed': sorted(k for k, r in rows.items() if r['change'] == 'fixed'),
            'lost': sorted(k for k, r in rows.items() if r['change'] == 'lost'), 'checks': rows}


def pristine_tree(rev='HEAD', repo=None, dest=None):
    repo = Path(repo or Path(__file__).resolve().parents[1])
    dest = Path(dest or tempfile.mkdtemp(prefix='e0-pristine-'))
    archive = subprocess.run(['git', '-C', str(repo), 'archive', '--format=tar', rev, 'ai', 'app'],
                             capture_output=True, timeout=120, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(dest, filter='data')
    full = subprocess.run(['git', '-C', str(repo), 'rev-parse', rev], capture_output=True, text=True, check=True).stdout.strip()
    (dest / '.e0-revision').write_text(full + '\n')
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    child = sub.add_parser('_child')
    child.add_argument('root')
    run = sub.add_parser('run')
    run.add_argument('--source', default=str(Path(__file__).resolve().parents[1]))
    run.add_argument('--out')
    base = sub.add_parser('baseline')
    base.add_argument('--rev', default='HEAD')
    base.add_argument('--out')
    cmp_ = sub.add_parser('compare')
    cmp_.add_argument('baseline')
    cmp_.add_argument('current')
    cross = sub.add_parser('cross-route')
    cross.add_argument('--rev', default='HEAD')
    cross.add_argument('--out')
    args = parser.parse_args(argv)
    if args.command == '_child':
        return child_main(args.root)
    if args.command == 'compare':
        print(json.dumps(compare(json.loads(Path(args.baseline).read_text()), json.loads(Path(args.current).read_text())),
                         ensure_ascii=False, indent=1))
        return 0
    out = Path(args.out) if getattr(args, 'out', None) else None
    if args.command == 'run':
        result = run_probes(args.source)
        result['classification'] = classify(result['evaluation'])
        text = json.dumps(result, ensure_ascii=False, indent=1)
        (out.write_text(text) if out else print(text))
        return 1 if result['classification']['unknown_divergences'] else 0
    target = Path(out or tempfile.mkdtemp(prefix='e0-evidence-'))
    target.mkdir(parents=True, exist_ok=True)
    pristine = pristine_tree(args.rev)
    try:
        baseline = run_probes(pristine)
    finally:
        import shutil
        shutil.rmtree(pristine, ignore_errors=True)  # the revision and tree hash stay in the header
    baseline['classification'] = classify(baseline['evaluation'])
    (target / 'baseline.json').write_text(json.dumps(baseline, ensure_ascii=False, indent=1))
    summary = {'baseline': str(target / 'baseline.json'), 'classification': baseline['classification']}
    if args.command == 'cross-route':
        current = run_probes(Path(__file__).resolve().parents[1])
        current['classification'] = classify(current['evaluation'])
        (target / 'current.json').write_text(json.dumps(current, ensure_ascii=False, indent=1))
        diff = compare(baseline, current)
        (target / 'compare.json').write_text(json.dumps(diff, ensure_ascii=False, indent=1))
        summary.update(current=str(target / 'current.json'), compare={k: diff[k] for k in
                       ('same_tree', 'same_fixture', 'regressed', 'fixed', 'lost')},
                       current_classification=current['classification'])
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
