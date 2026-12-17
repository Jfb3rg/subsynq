import base64
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import wave
from full_track_whisper import FULL_TRACK_OPTIONS
from resident_asr import ResidentASRProcess, serve_requests

ROOT = Path('/models/subsynq-readers')
MANIFEST = Path('/root/cloud_readers.json')
MAX_TRACK_BYTES = 4*1024**3
CLIP_TIMEOUT_SECONDS = 420  # Two attempts fit inside the client's 900-second deadline.
CLIP_MODELS = ('large-v3', 'large-v2', 'KBLab/kb-whisper-large', 'NbAiLab/nb-whisper-large')
LANGUAGE_BATCH_MAX = 16
LANGUAGE_CLIP_MAX_BYTES = 1024*1024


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


def infer_clip(audio, options, name, device):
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
    model = service.activate_whisper(name) if name in CLIP_MODELS else activate_reader(name, vars(service))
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
    return {'status':'ok', 'device':device, 'segments':rows, 'language':info.language,
            'language_probability':info.language_probability, 'duration':info.duration,
            'transcribe_calls':1, 'generator_exhausted':True}


class WhisperClipTimeout(RuntimeError):
    pass


class WhisperClipProcess(ResidentASRProcess):

    def __init__(self, name, device):
        self.name = name
        super().__init__([sys.executable, '-u', __file__, name, device])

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


def attempt_clip(audio, options, name, gateway):
    started = time.monotonic()
    process = gateway['whisper']
    if not isinstance(process, WhisperClipProcess) or process.name != name:
        # Only one Whisper reader owns GPU weights at a time.
        if gateway['whisper'] is not None:
            gateway['whisper'].model.unload_model()
        gateway['whisper'] = gateway['whisper_loaded'] = None
        gc.collect()
        process = gateway['whisper'] = WhisperClipProcess(name, gateway['DEVICE'])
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


def run_clip(audio, options, name, gateway):
    try:
        return attempt_clip(audio, options, name, gateway)
    except WhisperClipTimeout:
        print(f'Whisper {name} började om samma klipp efter tidsgräns.', flush=True)
        return attempt_clip(audio, options, name, gateway)


def manifest():
    return json.loads(MANIFEST.read_text(encoding='utf-8'))


def model_file(reader, name):
    records = manifest()
    if reader not in records or name not in records[reader]['files']:
        raise ValueError('Modellfilen finns inte i den versionsbundna läsarplanen.')
    return ROOT/reader/name, records[reader]['files'][name]


def ready(reader):
    record = manifest().get(reader)
    if not record:
        return False
    for name, spec in record['files'].items():
        target = ROOT/reader/name
        proof = target.with_name(target.name+'.sha256')
        if not target.is_file() or target.stat().st_size != spec['bytes'] or not proof.is_file() or proof.read_text() != spec['sha256']:
            return False
    return True


def receive(handler, destination, limit, expected_size=None, expected_sha=None):
    size = int(handler.headers.get('Content-Length', '0'))
    if not 0 < size <= limit or (expected_size is not None and size != expected_size):
        raise ValueError('Ogiltig storlek på överföringen.')
    digest = hashlib.sha256()
    remaining = size
    with open(destination, 'wb') as saved:
        while remaining:
            chunk = handler.rfile.read(min(1024*1024, remaining))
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


def handle(handler, path, gateway):
    try:
        if path == '/full/models':
            handler.read_body(1)
            handler.respond(200, {'status':'ok', 'readers':{reader:ready(reader) for reader in manifest()}})
            return
        if path.startswith('/full/model/'):
            parts = path.split('/')
            if len(parts) != 5:
                raise ValueError('Ogiltig modellfil.')
            target, spec = model_file(parts[3], parts[4])
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name+'.partial')
            try:
                receive(handler, partial, MAX_TRACK_BYTES, spec['bytes'], spec['sha256'])
                os.replace(partial, target)
                target.with_name(target.name+'.sha256').write_text(spec['sha256'])
            finally:
                partial.unlink(missing_ok=True)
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
            with tempfile.NamedTemporaryFile(suffix='.wav') as audio:
                size, sha = receive(handler, audio.name, gateway['MAX_AUDIO_BYTES'],
                                   expected_sha=handler.headers.get('X-SubSynq-Audio-SHA256'))
                with wave.open(audio.name) as wav:
                    if (wav.getnchannels(),wav.getsampwidth(),wav.getframerate()) != (1,2,16000):
                        raise ValueError('Molnklippet kräver mono PCM16/16000 Hz.')
                with gateway['whisper_lock'], gateway['track']('whisper-'+name):
                    data = run_clip(audio.name, options, name, gateway)
            handler.respond(200, {**data, 'source_bytes':size, 'source_sha256':sha})
            return
        if path != '/full/transcribe':
            raise ValueError('Okänd helfils-/läsaroperation.')
        inventory_only = handler.headers.get('X-SubSynq-Language-Inventory') == '1'
        languages = []
        observations = []
        options = parse_options(handler.headers.get('X-SubSynq-Options'), gateway)
        if options != FULL_TRACK_OPTIONS:
            raise ValueError('Helfilsavläsningen kräver hela originalljudet och native språkbesked.')
        with tempfile.NamedTemporaryFile(suffix='.wav') as audio:
            size, sha = receive(handler, audio.name, MAX_TRACK_BYTES,
                                expected_sha=handler.headers.get('X-SubSynq-Audio-SHA256'))
            with wave.open(audio.name) as wav:
                duration = wav.getnframes()/wav.getframerate()
            with gateway['whisper_lock'], gateway['track']('whisper-large-v3'):
                model = gateway['activate_whisper']('large-v3')
                device = actual_device(model, gateway)
                from full_track_whisper import capture_segment_languages, aligned_prompt_history, language_interval
                with aligned_prompt_history(model) as history, capture_segment_languages(model):
                    segments, info = model.transcribe(audio.name, **options)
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
        handler.respond(200, {'status':'ok', 'device':device, 'segments':rows,
                             'language':info.language, 'language_probability':info.language_probability,
                             'duration':info.duration, 'source_bytes':size, 'source_sha256':sha,
                             'transcribe_calls':1,'generator_exhausted':True,'native_decoder_options':decoder,
                             'prompt_history_resets':history.events if not inventory_only else [],
                             **({'languages':sorted(languages),'language_observations':observations} if inventory_only else {})})
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        handler.respond(500, {'status':'error','error':str(error)[:500]})


if __name__ == '__main__':
    name, device, signal = sys.argv[1:]
    serve_requests(int(signal), lambda audio, options: infer_clip(audio, options, name, device))
