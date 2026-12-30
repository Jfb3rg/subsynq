import base64
import contextvars
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import uuid
import wave
from cloud_operations import transfer_seconds
from full_track_whisper import FULL_TRACK_OPTIONS
from resident_asr import ResidentASRProcess, serve_requests

ROOT = Path('/models/subsynq-readers')
MANIFEST = Path('/root/cloud_readers.json')
MAX_TRACK_BYTES = 4*1024**3
CLIP_TIMEOUT_SECONDS = 420  # Two attempts fit inside the client's 900-second deadline.
CLIP_MODELS = ('large-v3', 'large-v2', 'KBLab/kb-whisper-large', 'NbAiLab/nb-whisper-large')
LANGUAGE_BATCH_MAX = 16
LANGUAGE_CLIP_MAX_BYTES = 1024*1024
OPERATIONS_LOCK = threading.Lock()
UPLOAD_LOCK = threading.Lock()
UPLOADS = {}                    # model file -> the partial file of its latest transfer
UPLOAD_STALL_SECONDS = 120      # without a single byte the client is gone
TEXT_IDENTITY_SECONDS = 5       # the longest a translation session waits for the answer
GPU_DEADLINE = contextvars.ContextVar('gpu_deadline', default=None)     # time.monotonic() of the caller's limit


def language_batch(handler, gateway):
    from faster_whisper.audio import decode_audio
    if gateway['DEVICE'] != 'cuda':
        raise ValueError('Whispers språkbatch kräver CUDA.')
    max_body = LANGUAGE_BATCH_MAX*(4*((LANGUAGE_CLIP_MAX_BYTES+2)//3)+256)
    batch = json.loads(handler.read_body(max_body))
    clips = batch.get('clips') if isinstance(batch, dict) else None
    if not isinstance(clips, list) or not 0 < len(clips) <= LANGUAGE_BATCH_MAX:
        raise ValueError('Ogiltig Whisper-språkbatch.')
    prepared = []
    with tempfile.TemporaryDirectory(prefix='whisper-languages-') as folder:
        for index, clip in enumerate(clips):
            if not isinstance(clip, dict) or set(clip) != {'audio','sha256'} or not isinstance(clip['audio'], str):
                raise ValueError('Ogiltigt språkklipp.')
            audio = base64.b64decode(clip['audio'], validate=True)
            digest = hashlib.sha256(audio).hexdigest()
            if not 0 < len(audio) <= LANGUAGE_CLIP_MAX_BYTES or digest != clip['sha256']:
                raise ValueError('Språkklippets storlek eller SHA256 stämmer inte.')
            try:
                with wave.open(io.BytesIO(audio)) as wav:
                    duration = wav.getnframes()/wav.getframerate()
                    if ((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000)
                            or not 0 < duration <= 30 or len(wav.readframes(wav.getnframes())) != 2*wav.getnframes()):
                        raise ValueError('Ogiltigt språkfönster. Kräver komplett mono PCM16/16000 Hz.')
            except (wave.Error, EOFError) as error:
                raise ValueError('Whisper-språkklippet innehåller inget giltigt PCM-ljud.') from error
            path = Path(folder)/f'{index}.wav'
            path.write_bytes(audio)
            prepared.append((path, digest, len(audio), duration))
        answers = []
        with gateway['whisper_lock'], gateway['track']('whisper-language'):
            model = gateway['activate_whisper']('large-v3')
            device = actual_device(model, gateway)
            for path, digest, size, duration in prepared:
                language, probability, _ = model.detect_language(audio=decode_audio(str(path)), vad_filter=False)
                answers.append({'language': language, 'probability': float(probability),
                                'source_bytes': size, 'source_sha256': digest, 'duration': duration})
    return {'status': 'ok', 'device': device, 'model': 'large-v3', 'languages': answers}


def parse_options(header, gateway):
    import math
    options = json.loads(header or '{}')
    if not isinstance(options, dict):
        raise ValueError('Ogiltiga Whisper-alternativ.')
    thresholds = {}
    for name in ('no_speech_threshold', 'log_prob_threshold'):
        if name not in options:
            continue
        value = options.pop(name)
        if value is not None and (type(value) not in (float, int) or not math.isfinite(value)
                or (name == 'no_speech_threshold' and not 0 <= value <= 1)):
            raise ValueError('Ogiltigt Whisper-alternativ: '+name)
        thresholds[name] = value
    return {**gateway['parse_options'](json.dumps(options)), **thresholds}


def provisioned_whisper(name):
    return 'model.bin' in manifest().get(name, {}).get('files', {})


def weight_owner(service, name, loaded):
    from parakeet_process import owner_memory, whisper_cuda_memory
    import uuid
    if loaded or not getattr(service, '_clip_instance', None):
        service._clip_instance = uuid.uuid4().hex
        service._clip_uses = 0
    service._clip_uses += 1
    return dict(instance=service._clip_instance, uses=service._clip_uses, name=name,
                precision=service.whisper_arguments().get('compute_type'),
                memory=dict(cgroup_after=owner_memory(), cuda=whisper_cuda_memory()))


def infer_clip(audio, options, name, device, revision=None):
    # Imported only in the child: the parent gateway remains responsive while
    # CTranslate2 runs. This process owns its CUDA context and all its weights.
    if device != 'cuda' or (name not in CLIP_MODELS and not provisioned_whisper(name)):
        raise ValueError('Molnklippet kräver en tillåten CUDA-läsare.')
    import ctranslate2
    if ctranslate2.get_cuda_device_count() < 1:
        raise RuntimeError('Whispers klipprocess saknar CUDA; ingen CPU-reserv används.')
    os.environ['SUBSYNQ_CLOUD_DEVICE'] = device
    import cloud_cpu_service as service
    from contextlib import nullcontext
    from full_track_whisper import capture_segment_languages
    if options.get('vad_filter'):
        service.configure_vad()
    previous = getattr(service, 'whisper', None) if getattr(service, 'whisper_loaded', None) == name else None
    started = time.monotonic_ns()
    model = activate_native(name, vars(service), revision) if name in CLIP_MODELS else activate_reader(name, vars(service))
    loaded = vars(service).get('whisper_revision') if name in CLIP_MODELS else manifest()[name]['revision']
    perf = weight_perf(previous, model, started)
    actual_device(model, vars(service))
    with capture_segment_languages(model) if options.get('multilingual') else nullcontext():
        segments, info = model.transcribe(audio, **options)
        native = list(segments)
    rows = service.serialize_segments(native)
    if options.get('multilingual'):
        for row, segment in zip(rows, native):
            row.update(language=segment.language, language_probability=segment.language_probability)
    with wave.open(audio) as wav:
        duration = wav.getnframes()/wav.getframerate()
    if abs(float(info.duration)-duration) > .01:
        raise RuntimeError('Whisper fick inte hela ljudklippet.')
    return {'status':'ok', 'device':device, 'segments':rows, 'weight_perf':perf, 'language':info.language,
            'model':name, 'role':'clip', 'time_source':'whisper', 'sample_rate':16000, 'samples':round(duration * 16000),
            **({'revision':loaded} if loaded else {}),
            **({'weight_owner': dict(weight_owner(service, name, perf['loaded']), revision=loaded)}
               if os.getenv('SUBSYNQ_CLOUD_WEIGHT_PROOF') == '1' else {}),
            'language_probability':info.language_probability, 'duration':info.duration,
            'transcribe_calls':1, 'generator_exhausted':True}


class WhisperClipTimeout(RuntimeError):
    pass


class WhisperClipProcess(ResidentASRProcess):

    def __init__(self, name, device, revision=None):
        self.name, self.revision = name, revision
        super().__init__([sys.executable, '-u', __file__, name, device, *([revision] if revision else [])])

    def read(self, audio, options):
        try:
            return self.request(str(audio), options, timeout=CLIP_TIMEOUT_SECONDS)
        except TimeoutError as error:
            raise WhisperClipTimeout(f'Whisper {self.name} överskred {CLIP_TIMEOUT_SECONDS}s; modellprocessen avslutades. Ingen CPU-reserv.') from error

    @property
    def model(self):
        # The gateway's one active Whisper slot unloads through model.unload_model().
        return self

    def unload_model(self):
        self.close()


def attempt_clip(audio, options, name, gateway, revision=None):
    started = time.monotonic()
    process = gateway['whisper']
    if not isinstance(process, WhisperClipProcess) or (process.name, process.revision) != (name, revision):
        # Only one Whisper reader owns GPU weights at a time.
        if gateway['whisper'] is not None:
            gateway['whisper'].model.unload_model()
        gateway['whisper'] = gateway['whisper_loaded'] = None
        gc.collect()
        process = gateway['whisper'] = WhisperClipProcess(name, gateway['DEVICE'], revision)
        print(f'Whispers klipprocess laddar {name}', flush=True)
    try:
        return process.read(audio, options)
    except BaseException:
        # Kill and reap before the next request can acquire the gateway lock.
        process.unload_model()
        gateway['whisper'] = None
        raise
    finally:
        print(f'Whisper-klipp slut: {name}, {time.monotonic()-started:.1f}s', flush=True)


def run_clip(audio, options, name, gateway, revision=None):
    try:
        return attempt_clip(audio, options, name, gateway, revision)
    except WhisperClipTimeout:
        print(f'Whisper {name} började om samma klipp efter tidsgräns.', flush=True)
        return attempt_clip(audio, options, name, gateway, revision)


def manifest():
    return json.loads(MANIFEST.read_text(encoding='utf-8'))


def model_file(reader, name):
    records = manifest()
    if reader not in records or name not in records[reader]['files']:
        raise ValueError('Modellfilen finns inte i den versionsbundna läsarplanen.')
    return ROOT/reader/name, records[reader]['files'][name]


def verified_files(reader):
    """{name: SHA256} for the reader's files that arrived whole and match this runtime's manifest."""
    found = {}
    for name, spec in manifest().get(reader, {}).get('files', {}).items():
        target = ROOT/reader/name
        proof = target.with_name(target.name+'.sha256')
        if target.is_file() and target.stat().st_size == spec['bytes'] and proof.is_file() and proof.read_text() == spec['sha256']:
            found[name] = spec['sha256']
    return found


def ready(reader):
    record = manifest().get(reader)
    return bool(record) and len(verified_files(reader)) == len(record['files'])


def receive_model(handler, target, spec):
    """Store one model file. It gets its name only when it is whole and verified. A new transfer of the same file replaces an older
    one, whose client has given up, and removes what that one or a stopped process left behind."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f'{target.name}.{uuid.uuid4().hex}.partial')
    def latest():
        if UPLOADS.get(target) != partial:
            raise ValueError('Överföringen har ersatts av ett nytt försök.')
    with UPLOAD_LOCK:
        UPLOADS[target] = partial
        for left in target.parent.iterdir():
            if left.name.startswith(target.name+'.') and left.name.endswith('.partial'):
                left.unlink(missing_ok=True)
    connection = getattr(handler, 'connection', None)
    try:
        if connection is not None:
            connection.settimeout(UPLOAD_STALL_SECONDS)
        receive(handler, partial, MAX_TRACK_BYTES, spec['bytes'], spec['sha256'], proceed=latest)
        with UPLOAD_LOCK:
            latest()
            os.replace(partial, target)
            target.with_name(target.name+'.sha256').write_text(spec['sha256'])
    finally:
        partial.unlink(missing_ok=True)
        with UPLOAD_LOCK:
            if UPLOADS.get(target) == partial:
                del UPLOADS[target]


def receive(handler, destination, limit, expected_size=None, expected_sha=None, *, proceed=None):
    size = int(handler.headers.get('Content-Length', '0'))
    if not 0 < size <= limit or (expected_size is not None and size != expected_size):
        raise ValueError('Ogiltig storlek på överföringen.')
    digest = hashlib.sha256()
    remaining = size

    read = getattr(handler.rfile, 'read1', handler.rfile.read)
    end = time.monotonic()+transfer_seconds(size)
    with open(destination, 'wb') as saved:
        while remaining:
            if proceed is not None:
                proceed()
            if time.monotonic() >= end:
                raise ValueError('Överföringen överskred sin totala tidsgräns.')
            chunk = read(min(1024*1024, remaining))
            if not chunk:
                raise ValueError('Överföringen avbröts innan hela filen kom fram.')
            saved.write(chunk)
            digest.update(chunk)
            remaining -= len(chunk)
    sha = digest.hexdigest()
    if expected_sha is not None and sha != expected_sha:
        raise ValueError('Den överförda filens SHA256 stämmer inte.')
    return size, sha


def actual_device(model, gateway):
    actual = str(model.model.device)
    if actual != gateway['DEVICE']:
        raise RuntimeError('Whisper kör på fel enhet; ingen reserv tillåts.')
    return actual


def activate_native(name, gateway, revision=None):
    if not revision:
        gateway['whisper_revision'] = None
        return gateway['activate_whisper'](name)
    if (gateway['whisper_loaded'] == name and gateway['whisper'] is not None
            and gateway.get('whisper_revision') == revision):
        return gateway['whisper']
    from faster_whisper import WhisperModel
    from faster_whisper.utils import download_model
    folder = Path(download_model(name, revision=revision))
    if (folder.parent.name, folder.name) != ('snapshots', revision):
        raise RuntimeError('Whisper-modellens version stämmer inte.')
    gateway['clear_whisper']()
    gateway['whisper'] = WhisperModel(str(folder), **gateway['whisper_arguments']())
    gateway['whisper_loaded'], gateway['whisper_revision'] = name, revision
    return gateway['whisper']


def cached_revision(name):
    from faster_whisper.utils import download_model
    try:
        folder = Path(download_model(name, local_files_only=True))
    except Exception:
        return None
    return folder.name if folder.parent.name == 'snapshots' else None


def requested_revision(handler, name):
    revision = handler.headers.get('X-SubSynq-Model-Revision')
    if not revision:
        return None
    if name not in CLIP_MODELS:
        if revision != manifest()[name].get('revision'):
            raise ValueError('Språkspecialistens version stämmer inte med serverns filer.')
        return None
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('Ogiltig modellversion.')
    return revision


def activate_reader(reader, gateway):
    from faster_whisper import WhisperModel
    if not ready(reader):
        raise RuntimeError('Språkspecialistens versionsbundna modellfiler saknas.')
    if gateway['whisper_loaded'] != reader or gateway['whisper'] is None:
        if gateway['whisper'] is not None:
            gateway['whisper'].model.unload_model()
        gateway['whisper'] = None
        gateway['whisper_loaded'] = None
        gc.collect()
        gateway['whisper'] = WhisperModel(str(ROOT/reader), local_files_only=True, **gateway['whisper_arguments']())
        gateway['whisper_loaded'] = reader
    return gateway['whisper']


def weight_perf(previous, model, started):
    elapsed = (time.monotonic_ns()-started)//1_000_000
    return {'loaded': previous is not model, 'load_ms': elapsed if previous is not model else 0}


def read_full_track(audio, size, sha, options, inventory_only, gateway, operation):
    languages = []
    observations = []
    with wave.open(str(audio)) as wav:
        samples, sample_rate = wav.getnframes(), wav.getframerate()
        duration = samples/sample_rate
    with operation.model_lock(gateway['whisper_lock']), gateway['track']('whisper-large-v3'):
        previous = gateway.get('whisper') if gateway.get('whisper_loaded') == 'large-v3' else None
        started = time.monotonic_ns()
        model = gateway['activate_whisper']('large-v3')
        pinned = gateway.get('PRIMARY_SNAPSHOT')
        revision = Path(pinned).name if pinned else cached_revision('large-v3')
        perf = weight_perf(previous, model, started)
        del previous
        device = actual_device(model, gateway)
        from full_track_whisper import capture_segment_languages, aligned_prompt_history, language_interval
        with aligned_prompt_history(model) as history, capture_segment_languages(model), \
                operation.windows(model, samples):
            segments, info = model.transcribe(str(audio), **options)
            segments = operation.segments(segments)
            if inventory_only:
                for segment in segments:
                    if segment.language_probability >= .8 and segment.language not in languages:
                        languages.append(segment.language)
                    interval=language_interval(segment,duration)
                    if interval is not None:observations.append(interval)
                rows = []
            else:
                native = list(segments)
                rows = gateway['serialize_segments'](native)
                for row, segment in zip(rows, native):
                    row.update(language=segment.language, language_probability=segment.language_probability,
                               all_language_probs=segment.all_language_probs)
        if abs(float(info.duration)-duration) > .01:
            raise RuntimeError('Whisper fick inte hela det överförda ljudet.')
        native_options = getattr(info, 'transcription_options', None)
        decoder = ({key:getattr(native_options,key) for key in ('beam_size','temperatures',
                    'compression_ratio_threshold','log_prob_threshold','no_speech_threshold',
                    'prompt_reset_on_temperature')} if native_options else None)
    return {'status':'ok', 'device':device, 'segments':rows, 'weight_perf':perf,
            'model':'large-v3', 'response_schema':'model-response-v1',
            'role':'inventory' if inventory_only else 'full', 'time_source':'whisper',
            'language':info.language, 'language_probability':info.language_probability,
            'duration':info.duration, 'source_bytes':size, 'source_sha256':sha,
            'samples':samples, 'sample_rate':sample_rate, **({'revision':revision} if revision else {}),
            'transcribe_calls':1,'generator_exhausted':True,'native_decoder_options':decoder,
            'prompt_history_resets':history.events if not inventory_only else [],
            **({'languages':sorted(languages),'language_observations':observations} if inventory_only else {})}


def operations(gateway):
    with OPERATIONS_LOCK:
        if 'full_operations' not in gateway:
            from cloud_operations import Operations
            gateway['full_operations'] = Operations(gateway, read_full_track, max_bytes=MAX_TRACK_BYTES,
                                                    options=FULL_TRACK_OPTIONS)
        return gateway['full_operations']


def text_entries(status, model):
    """Entries for exactly this model in an Ollama /api/tags or /api/ps answer. None when the answer proves nothing."""
    rows = status.get('models') if isinstance(status, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        return None
    full = lambda name: name if ':' in name.rsplit('/', 1)[-1] else name+':latest'
    found = []
    for row in rows:
        names = {full(row[key]) for key in ('name', 'model') if isinstance(row.get(key), str) and row[key]}
        if not names or full(model) in names and len(names) > 1:
            return None
        if full(model) in names:
            found.append({key: row.get(key) for key in ('digest', 'size', 'size_vram')})
    return found


def gpu_profile_before(deadline):
    """gpu_profile() where both commands share the caller's absolute limit. A late answer is None."""
    if time.monotonic() >= deadline:
        return None
    previous = GPU_DEADLINE.set(deadline)
    try:
        card = gpu_profile()
    finally:
        GPU_DEADLINE.reset(previous)
    return card if time.monotonic() < deadline else None


def gpu_profile():
    """The one NVIDIA card and its driver. None when a value is missing or several cards make the placement ambiguous."""
    import re
    import subprocess
    deadline = GPU_DEADLINE.get()
    def ask(*arguments):
        left = 10 if deadline is None else min(10, deadline-time.monotonic())
        if left <= 0:
            raise subprocess.TimeoutExpired('nvidia-smi', 0)
        return subprocess.run(['nvidia-smi', *arguments], capture_output=True, text=True, timeout=left, check=True).stdout
    try:
        rows = ask('--query-gpu=name,memory.total,driver_version', '--format=csv,noheader,nounits').strip().splitlines()
        name, memory, driver = [part.strip() for part in rows[0].rsplit(',', 2)]
        cuda = re.search(r'CUDA (?:UMD )?Version:\s*(\d+(?:\.\d+)*)', ask())
        if len(rows) != 1 or not name or not cuda or not re.fullmatch(r'\d+(?:\.\d+)+', driver) or int(memory) <= 0:
            return None
        return {'gpu': name, 'vram_mib': int(memory), 'driver': driver, 'cuda': cuda[1]}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def text_parallel(proc='/proc'):
    """OLLAMA_NUM_PARALLEL of the one running engine, read from the process itself. No other variable is looked at."""
    values = []
    for folder in Path(proc).glob('[0-9]*'):
        try:
            command = (folder/'cmdline').read_bytes().split(b'\0')
            if os.path.basename(command[0]) == b'ollama' and command[1:2] == [b'serve']:
                values.append([item.partition(b'=')[2] for item in (folder/'environ').read_bytes().split(b'\0')
                               if item.startswith(b'OLLAMA_NUM_PARALLEL=')])
        except OSError:
            continue
    return int(values[0][0]) if len(values) == 1 and len(values[0]) == 1 and values[0][0].isdigit() else None


def text_identity(handler, gateway):
    """Facts about one approved text model. The client judges them; other models are never mentioned."""
    asked = json.loads(handler.read_body(1024))
    model = asked.get('model') if isinstance(asked, dict) and set(asked) == {'model'} else None
    if gateway['DEVICE'] != 'cuda' or not isinstance(model, str) or not model:
        raise ValueError('Ogiltig fråga om textmodellens identitet.')
    aliases = gateway['MODEL_ALIASES']
    if model not in {*gateway['REQUIRED_MODELS'], *aliases.values()} or aliases.get(model, model) != model:
        handler.respond(409, {'status':'error', 'kind':'text_model_alias' if model in aliases else 'text_model_unplanned',
                              'error':'Modellen ingår inte under detta namn i den aktiva planen.'})
        return
    # One absolute limit for every step. A fact that is late is unknown, and unknown facts are never reused.
    deadline = time.monotonic()+TEXT_IDENTITY_SECONDS
    def ask(path):
        left = deadline-time.monotonic()
        answer = gateway['local_json'](gateway['OLLAMA_PORT'], path, timeout=left) if left > 0 else None
        return answer if time.monotonic() < deadline else None
    version = ask('/api/version')
    installed = text_entries(ask('/api/tags'), model)
    handler.respond(200, {'status':'ok', 'model':model, 'device':'cuda',
                          'runtime_sha256':os.environ.get('SUBSYNQ_CLOUD_RUNTIME_SHA256'),
                          'engine_version':version.get('version') if isinstance(version, dict) else None,
                          'installed':installed, 'resident':text_entries(ask('/api/ps'), model),
                          'gpu':gpu_profile_before(deadline), 'parallel':text_parallel()})


def handle(handler, path, gateway):
    try:
        if path.startswith('/full/operations/'):
            import cloud_operations
            cloud_operations.handle(handler, path, operations(gateway), receive)
            return
        if getattr(handler, 'connection', None) is not None:
            handler.connection.settimeout(UPLOAD_STALL_SECONDS)
        if operations(gateway).unusable:
            raise RuntimeError('Molnservern är obrukbar efter ett avbrott som inte kunde slutföras.')
        if path == '/full/memory':
            handler.read_body(1)
            if gateway['DEVICE'] != 'cuda':
                raise ValueError('CUDA krävs för minneskontrollen.')
            from parakeet_process import owner_memory, whisper_cuda_memory, idle_cuda_memory
            handler.respond(200, dict(status='ok', memory=dict(
                cgroup_after=owner_memory(), cuda=whisper_cuda_memory() or idle_cuda_memory())))
            return
        if path == '/full/text-identity':
            text_identity(handler, gateway)
            return
        if path == '/full/models':
            handler.read_body(1)
            handler.respond(200, {'status':'ok', 'readers':{reader:ready(reader) for reader in manifest()},
                                  'files':{reader:verified_files(reader) for reader in manifest()}})
            return
        if path.startswith('/full/model/'):
            parts = path.split('/')
            if len(parts) != 5:
                raise ValueError('Ogiltig modellfil.')
            target, spec = model_file(parts[3], parts[4])
            receive_model(handler, target, spec)
            handler.respond(200, {'status':'ok', 'sha256':spec['sha256']})
            return
        if path == '/full/music':
            from cloud_mrx import MAX_BODY, run
            from mrx_audio import MODEL_FILE, MODEL_ID
            if gateway['DEVICE'] != 'cuda':
                raise ValueError('Molnets musikkontroll kräver CUDA.')
            if not ready(MODEL_ID):
                raise ValueError('Musikkontrollens verifierade MRX-fil saknas.')
            body = handler.read_body(MAX_BODY)
            with gateway['whisper_lock'], gateway['track']('mrx-music'):
                if gateway['whisper'] is not None:
                    gateway['whisper'].model.unload_model()
                    gateway['whisper'] = gateway['whisper_loaded'] = None
                handler.respond(200, run(ROOT / MODEL_ID / MODEL_FILE, body))
            return
        if path == '/full/languages':
            handler.respond(200, language_batch(handler, gateway))
            return
        if path == '/full/language':
            from faster_whisper.audio import decode_audio
            with tempfile.NamedTemporaryFile(suffix='.wav') as audio:
                size,sha=receive(handler,audio.name,gateway['MAX_AUDIO_BYTES'],
                                 expected_sha=handler.headers.get('X-SubSynq-Audio-SHA256'))
                with wave.open(audio.name) as wav:
                    if (wav.getnchannels(),wav.getsampwidth(),wav.getframerate())!=(1,2,16000):
                        raise ValueError('Språkkontroll kräver mono PCM16/16000 Hz.')
                    duration=wav.getnframes()/16000
                    if not 0<duration<=30:raise ValueError('Ogiltigt språkfönster.')
                with gateway['whisper_lock'],gateway['track']('whisper-language'):
                    model=gateway['activate_whisper']('large-v3')
                    device=actual_device(model,gateway)
                    language,probability,_=model.detect_language(audio=decode_audio(audio.name),vad_filter=False)
            handler.respond(200,{'status':'ok','model':'large-v3','device':device,
                                 'language':language,'probability':float(probability),
                                 'duration':duration,'source_bytes':size,'source_sha256':sha})
            return
        if path.startswith(('/full/clip/', '/full/reader/')):
            name = path.split('/', 3)[-1]
            allowed = name in CLIP_MODELS if path.startswith('/full/clip/') else provisioned_whisper(name)
            if not allowed or gateway['DEVICE'] != 'cuda':
                raise ValueError('Okänd molnklippläsare eller fel enhet.')
            options = parse_options(handler.headers.get('X-SubSynq-Options'), gateway)
            revision = requested_revision(handler, name)
            with tempfile.NamedTemporaryFile(suffix='.wav') as audio:
                size, sha = receive(handler, audio.name, gateway['MAX_AUDIO_BYTES'],
                                   expected_sha=handler.headers.get('X-SubSynq-Audio-SHA256'))
                with wave.open(audio.name) as wav:
                    if (wav.getnchannels(),wav.getsampwidth(),wav.getframerate()) != (1,2,16000):
                        raise ValueError('Molnklippet kräver mono PCM16/16000 Hz.')
                with gateway['whisper_lock'], gateway['track']('whisper-'+name):
                    data = run_clip(audio.name, options, name, gateway, *([revision] if revision else []))
            if data.get('model') != name:
                raise ValueError('Molnets klipprocess svarade med fel modell.')
            handler.respond(200, {**data, 'response_schema':'model-response-v1',
                                  'source_bytes':size, 'source_sha256':sha})
            return
        raise ValueError('Okänd helfils-/läsaroperation.')
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        handler.respond(500, {'status':'error','error':str(error)[:500]})


if __name__ == '__main__':
    name, device, *pinned, signal = sys.argv[1:]
    serve_requests(int(signal), lambda audio, options: infer_clip(audio, options, name, device, *pinned))
