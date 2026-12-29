"""Small local HTTP service for Qwen3-ASR with forced word alignment.

The model is loaded only when a transcription is requested and released after an
idle period.  This keeps the service visible to SubSynq without permanently
occupying the computer's RAM while no subtitle job is running.
"""
import gc
import hashlib
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner


HOST = "0.0.0.0"
PORT = int(os.environ.get("SUBSYNQ_QWEN_PORT", "8091"))
ASR_MODEL = os.environ.get("SUBSYNQ_QWEN_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")
ALIGNER_MODEL = os.environ.get(
    "SUBSYNQ_QWEN_ALIGNER_MODEL", "Qwen/Qwen3-ForcedAligner-0.6B"
)
# Languages the official Qwen3-ASR does not cover can be answered by a community fine-tune of the same architecture. Tamil:
# lemuralabs/tamil-asr-qwen3 (Apache-2.0, 1,475 h of Tamil of which 803 h conversational; FLEURS-Tamil WER 25 % against Whisper
# large-v3 49 % by its card). It detects the language itself and has no forced aligner (the aligner does not know Tamil), so it
# only answers text readings. Set SUBSYNQ_QWEN_TAMIL_MODEL to "" to switch it off.
LANGUAGE_MODELS = {"tamil": os.environ.get("SUBSYNQ_QWEN_TAMIL_MODEL", "lemuralabs/tamil-asr-qwen3")}
LANGUAGE_ALIASES = {"ta": "tamil", "tam": "tamil", "tamil": "tamil"}
DEVICE = os.environ.get("SUBSYNQ_QWEN_DEVICE", "cpu")
DTYPE_NAME = os.environ.get(
    "SUBSYNQ_QWEN_DTYPE", "float32" if DEVICE == "cpu" else "float16"
)
DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
IDLE_SECONDS = max(60, int(os.environ.get("SUBSYNQ_QWEN_IDLE_SECONDS", "60")))
MAX_AUDIO_BYTES = 20 * 1024 * 1024
# 1 (default): every /transcribe and /identify runs in its own short-lived process that never
# holds the ASR model and the forced aligner together (see LazyAligner), so memory is always
# returned to the machine. 0 restores the old in-process behaviour (models stay loaded between
# requests, faster, but ~11.5 GiB peak and freed memory is not reliably returned).
SEQUENTIAL = os.environ.get("SUBSYNQ_QWEN_SEQUENTIAL", "1") == "1"
# Shorter than the worker's own 900 s request timeout, so a stuck child is reported properly.
CHILD_TIMEOUT_SECONDS = max(60, int(os.environ.get("SUBSYNQ_QWEN_CHILD_TIMEOUT", "840")))

if DTYPE_NAME not in DTYPES:
    raise ValueError(f"Unsupported dtype: {DTYPE_NAME}")

model = None
vad_model = None
VAD_PATH = Path('/opt/silero-v6.jit')
VAD_SHA256 = 'b178b4bc39467ecd5e9eb0bc6f2fcc291c1cc1cc55a68fea8c0c2c0d5fbbe66c'
model_id = None
last_used = 0.0
loaded_since_start = False      # a model has been loaded by this process (then a hard unload restarts it)
model_lock = threading.Lock()
pairs = None
pair_init = threading.Lock()


def pair_ready():
    # The cloud bootstrap installs the versioned extension after the first health check.
    global pairs
    if not pairs and os.getenv('SUBSYNQ_REUSE_SERVICE') in ('align', 'identify', 'both'):
        with pair_init:
            if not pairs:
                try:
                    from service_pair import Pairs
                except ImportError:
                    return False
                pairs = Pairs()
    return pairs is not None


def language_model(language):
    """(checkpoint, language to pass on) for a language clue from the worker: the fine-tune for a language the official model
    does not cover, otherwise the official model and the clue unchanged."""
    key = LANGUAGE_ALIASES.get(str(language or "").strip().lower())
    if key and LANGUAGE_MODELS.get(key):
        return LANGUAGE_MODELS[key], None
    return ASR_MODEL, language or None


def release_parakeet():
    process = sys.modules.get('parakeet_process')
    if process is not None:
        process.release()


def release_model():
    global model, model_id, vad_model
    release_parakeet()
    model = None
    vad_model = None
    model_id = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except (OSError, AttributeError):
        pass


def silero_scores(active, audio):
    state = torch.zeros((2, 1, 128), device=audio.device, dtype=torch.float32)
    padded = torch.nn.functional.pad(audio.reshape(1, -1), (64, 0))
    scores = []
    with torch.inference_mode():
        for start in range(0, audio.numel(), 512):
            score, state = active(padded[:, start:start + 576], state)
            scores.append(score)
    return torch.cat(scores, 1).reshape(-1)


def gpu_vad(payload):
    global vad_model, loaded_since_start, last_used
    if DEVICE != 'cuda':
        raise RuntimeError('Silero VAD kräver CUDA; CPU-reserv är inte tillåten.')
    # is_available() hides the driver error; init() reports it and is a no-op once initialized.
    torch.cuda.init()
    if not payload or len(payload) % 2048:
        raise ValueError('Ogiltigt VAD-underlag.')
    if vad_model is None:
        if hashlib.sha256(VAD_PATH.read_bytes()).hexdigest() != VAD_SHA256:
            raise RuntimeError('Fel kontrollsumma för Silero VAD.')
        vad_model = torch.jit.load(str(VAD_PATH), map_location='cuda').eval()._model
    if any(not value.is_cuda for value in (*vad_model.parameters(), *vad_model.buffers())):
        raise RuntimeError('Silero VAD är inte helt laddad på CUDA.')
    loaded_since_start = True
    audio = torch.frombuffer(bytearray(payload), dtype=torch.float32).to('cuda')
    if not torch.isfinite(audio).all():
        raise ValueError('Ogiltigt VAD-underlag.')
    scores = silero_scores(vad_model, audio)
    if not scores.is_cuda:
        raise RuntimeError('Silero VAD gav inget CUDA-resultat.')
    last_used = time.monotonic()
    return {'device': 'cuda', 'scores': scores.cpu().tolist()}


def restart_process():
    """Start this same service over again in the same process slot, as soon as no request is running. It is the only way to hand ALL of a CUDA
    process's memory back to the card (weights that stay referenced, the allocator's cache, the CUDA context): on a rented RTX 3090 this
    process kept 3.6 GiB after `release_model`, so the translation model got 16.7 GiB instead of the 18-20 it needs and generated 4 tokens/s
    instead of 33. The models load again on the next request."""
    def restart():
        with model_lock:
            time.sleep(0.3)                       # the answer to /unload has left
            os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
    threading.Thread(target=restart, daemon=True).start()


def free_memory():
    gc.collect()
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except (OSError, AttributeError):
        pass


class LazyAligner:
    """Stands in for Qwen3ForcedAligner so ASR and aligner are never resident together.

    qwen_asr's transcribe(return_time_stamps=True) runs ASR over ALL chunks first and
    only then calls forced_aligner.align(). When align() is first called the ASR weights
    are therefore finished with: free them, load the real aligner, then delegate. Peak
    memory becomes max(ASR, aligner) instead of ASR + aligner (float32: ~9 GiB -> ~7 GiB
    of weights), with identical results. The price is that the ASR model is reloaded for
    the next request (see transcribe handling below)."""
    def __init__(self, owner):
        self.owner = owner
        self.real = None

    def align(self, *args, **kwargs):
        if self.real is None:
            print(f"Freeing {ASR_MODEL} before loading the aligner", flush=True)
            self.owner.model = None
            free_memory()
            print(f"Loading {ALIGNER_MODEL} on {DEVICE}", flush=True)
            self.real = Qwen3ForcedAligner.from_pretrained(
                ALIGNER_MODEL, dtype=DTYPES[DTYPE_NAME], device_map=DEVICE)
        return self.real.align(*args, **kwargs)


def load_model(*, with_alignment=True, language=None):
    global model, model_id, last_used, loaded_since_start
    loaded_since_start = True
    wanted, _ = language_model(language)
    if model is not None and model_id != wanted:
        release_model()
    if wanted != ASR_MODEL:
        with_alignment = False                      # the aligner does not know the fine-tune's language
    if model is None:
        print(f"Loading {wanted} on {DEVICE}", flush=True)
        common = {"dtype": DTYPES[DTYPE_NAME], "device_map": DEVICE}
        model_id = wanted
        model = Qwen3ASRModel.from_pretrained(
            wanted,
            max_inference_batch_size=1,
            max_new_tokens=256,
            **common,
        )
        last_used = time.monotonic()
    if with_alignment and model.forced_aligner is None:
        if SEQUENTIAL:
            model.forced_aligner = LazyAligner(model)
        else:
            print(f"Loading {ALIGNER_MODEL} on {DEVICE}", flush=True)
            model.forced_aligner = Qwen3ForcedAligner.from_pretrained(
                ALIGNER_MODEL, dtype=DTYPES[DTYPE_NAME], device_map=DEVICE)
    return model


def item_value(item, name):
    if isinstance(item, dict):
        return item.get(name)
    return getattr(item, name, None)


def unload_when_idle():
    global last_used
    while True:
        time.sleep(30)
        with model_lock:
            if last_used and time.monotonic() - last_used >= IDLE_SECONDS:
                print("Unloading idle Qwen models", flush=True)
                release_model()
                last_used = 0.0


def align_text(handler):
    return __import__('forced_alignment').handle(handler, globals())


def result_payload(result):
    from word_times import seconds
    aligned = getattr(result, "time_stamps", None)
    items = getattr(aligned, "items", aligned or [])
    return {
        "status": "ok",
        "language": result.language,
        "text": result.text.strip(),
        "items": [{
            "text": str(item_value(item, "text") or ""),
            "start": seconds(item_value(item, "start_time")),
            "end": seconds(item_value(item, "end_time")),
        } for item in items if item_value(item, "start_time") is not None
          and item_value(item, "end_time") is not None],
    }


def answer_identity(response, language, payload, path):
    if response.get('status') == 'ok':
        checkpoint = language_model(language)[0]
        response = dict(response, model=checkpoint, model_key='qwen3-asr' if checkpoint == ASR_MODEL else 'qwen3-tamil',
                        role='qwen-reading' if path == '/transcribe' else 'qwen-identify',
                        time_source='qwen3-forced-aligner' if path == '/transcribe' and checkpoint == ASR_MODEL else 'none',
                        generator_exhausted=True, transcribe_calls=1,
                        device=DEVICE, source_sha256=hashlib.sha256(payload).hexdigest(), source_bytes=len(payload))
    return response


def run_child(path, wav_path, language):
    meter = None
    if os.environ.get("SUBSYNQ_QWEN_PERF") == "1":
        try:
            from parakeet_process import ServiceMeter
            meter = ServiceMeter(path, wav_path, DEVICE)
        except Exception:                   # an image without the measurement answers without it
            meter = None
    if path == '/specialist/parakeet-en-v2':
        from parakeet_process import read
        return read(wav_path, DEVICE, CHILD_TIMEOUT_SECONDS, release_model, **({"perf": meter} if meter else {}))
    release_parakeet()
    handle, out_path = tempfile.mkstemp(suffix=".json")
    os.close(handle)
    command = [sys.executable, "-u", os.path.abspath(__file__), "--child", path, wav_path,
               language or "", out_path]
    try:
        completed = subprocess.run(command, timeout=CHILD_TIMEOUT_SECONDS,
                                   **(meter.child_options(out_path) if meter else {}))
        if meter:
            meter.child_exit()
        try:
            with open(out_path, encoding="utf-8") as saved:
                data = json.load(saved)
        except (OSError, ValueError):
            data = None
        if completed.returncode == 0 and isinstance(data, dict) and data.get("status") == "ok":
            return meter.finish(data) if meter else data
        reason = data.get("error") if isinstance(data, dict) else None
        if not reason:
            reason = f"Qwen-processen avslutades utan svar (kod {completed.returncode}"
            reason += ", troligen minnesbrist)" if completed.returncode in (-9, 137) else ")"
        raise RuntimeError(reason)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Qwen-processen tog för lång tid och avbröts.") from error
    finally:
        try:
            os.unlink(out_path)
        except OSError:
            pass
        if meter:
            meter.close()


def child_main(arguments):
    path, wav_path, language, out_path = arguments
    meter = None
    if os.environ.get("SUBSYNQ_QWEN_PERF_FILE"):
        try:
            from parakeet_process import ChildMeter
            meter = ChildMeter(os.environ["SUBSYNQ_QWEN_PERF_FILE"])
            # Times each from_pretrained of this process separately (ASR, fine-tune, aligner).
            meter.instrument(load_model, ASR_MODEL)
        except Exception:
            meter = None
    try:
        if path == '/languages':
            from qwen_languages import run
            return run(wav_path,out_path,language,load_model,DEVICE,ASR_MODEL)
        checkpoint, passed_language = language_model(language)
        stamped = path == "/transcribe" and checkpoint == ASR_MODEL
        active_model = load_model(with_alignment=stamped, **({'language': language} if checkpoint != ASR_MODEL else {}))
        if meter:
            meter.loaded(active_model, checkpoint == ASR_MODEL, stamped)
        result = active_model.transcribe(
            audio=wav_path, language=passed_language,
            return_time_stamps=stamped)[0]
        if meter:
            meter.mark("transcribe")
        data = result_payload(result)
        code = 0
    except Exception as error:
        print(f"Qwen transcription error: {error!r}", flush=True)
        data, code = {"status": "error", "error": str(error)[:1000]}, 1
    finally:
        if meter:
            meter.write()
    with open(out_path, "w", encoding="utf-8") as saved:
        json.dump(data, saved, ensure_ascii=False)
    return code


class Handler(BaseHTTPRequestHandler):
    server_version = "SubSynq-Qwen/0.8.135"

    def send_json(self, status, payload):
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        if self.path != "/health":
            self.send_json(404, {"status": "not_found"})
            return
        pair_ready()
        self.send_json(200, {
            "status": "ready", "device": DEVICE, "model_loaded": model is not None or bool(pairs and pairs.health()['pair_active']),
            **(pairs.health() if pairs else {}),
            "aligner_loaded": model is not None and model.forced_aligner is not None,
            "asr_model": ASR_MODEL, "aligner_model": ALIGNER_MODEL, "language_models": LANGUAGE_MODELS,
        })

    def do_POST(self):
        # Every body is received whole and within bounds before any model lock is taken (service_pair.Upload). On a rental the
        # gateway has already done that; the start script has no room for it and may run before service_pair is installed.
        try:
            from service_pair import upload
        except ImportError:
            return self.ordinary_post()
        with upload(self, CHILD_TIMEOUT_SECONDS):
            if pair_ready():
                return pairs.post(self, globals())
            return self.ordinary_post()

    def ordinary_post(self):
        global last_used
        route, _, query = self.path.partition("?")
        if route == '/vad':
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 64 * 1024 * 1024:
                    raise ValueError('Ogiltigt VAD-underlag.')
                payload = self.rfile.read(length)
                with model_lock:
                    answer = gpu_vad(payload)
                self.send_json(200, answer)
            except Exception as error:
                self.send_json(500, {'error': str(error)[:500]})
            return
        if route == "/unload":
            with model_lock:
                release_model()
            hard = "hard=1" in query.split("&") and DEVICE == "cuda" and loaded_since_start
            self.send_json(200, {"status": "ready", "model_loaded": False, "restarting": hard,
                                 **(pairs.health() if pairs else {})})
            if hard:
                restart_process()
            return
        if self.path == '/align':
            return align_text(self)
        if self.path not in ("/transcribe", "/identify", "/languages", "/specialist/parakeet-en-v2"):
            self.send_json(404, {"status": "not_found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_AUDIO_BYTES:
                raise ValueError("Ogiltig storlek på ljudfönstret.")
            language = self.headers.get("X-SubSynq-Language")
            if language and (len(language) > 40 or not language.replace('-', '').isalpha()):
                raise ValueError("Ogiltig språkledtråd för kontrollavläsningen.")
            payload = self.rfile.read(length)
            with tempfile.NamedTemporaryFile(suffix=".wav") as audio:
                audio.write(payload)
                audio.flush()
                with model_lock:
                    if SEQUENTIAL or self.path not in ('/transcribe','/identify'):
                        response = run_child(self.path, audio.name, language)
                    else:
                        checkpoint, passed_language = language_model(language)
                        stamped = self.path == '/transcribe' and checkpoint == ASR_MODEL
                        active_model = load_model(with_alignment=stamped, **({'language': language} if checkpoint != ASR_MODEL else {}))
                        result = active_model.transcribe(
                            audio=audio.name, language=passed_language,
                            return_time_stamps=stamped
                        )[0]
                        response = result_payload(result)
                    last_used = time.monotonic()
            if self.path in ('/transcribe', '/identify'):
                response = answer_identity(response, language, payload, self.path)
            self.send_json(200, response)
        except Exception as error:
            print(f"Qwen transcription error: {error!r}", flush=True)
            self.send_json(500, {"status": "error", "error": str(error)[:1000]})

    def log_message(self, fmt, *args):
        print("Qwen service: " + fmt % args, flush=True)


if __name__ == '__main__' and DEVICE == 'cpu':
    from memory_pressure import configure_cpu
    print('Qwen CPU threads:', configure_cpu(torch), flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 6 and sys.argv[1] == "--child":
        sys.exit(child_main(sys.argv[2:]))
    threading.Thread(target=unload_when_idle, daemon=True).start()
    print(f"Qwen ASR service listening on {HOST}:{PORT}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
