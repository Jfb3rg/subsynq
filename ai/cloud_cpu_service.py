"""Samlad fjärrtjänst för en hyrd molnserver (Vast.ai), CPU eller GPU.

En enda port exponeras. Alla sökvägar måste börja med `/<token>/`; allt annat
ger 404. Bakom grinden körs hela AI-kedjan på serverns CPU eller GPU
(SUBSYNQ_CLOUD_DEVICE=cpu|cuda):

- `/<token>/transcribe`  Whisper large-v3 (faster-whisper; int8 på CPU, float16 på CUDA), körs här.
- `/<token>/qwen/...`    vidarebefordras till qwen_asr_service.py (CPU).
- `/<token>/ollama/...`  vidarebefordras till Ollama (Gemma-modellerna).
- `/<token>/pressure`    minne just nu för servern, hela lånets cgroup och grafikkortet (version 1).
- `/<token>/health`      `ready` först när ALLA tre backender svarar, minnet räcker och
                         (CUDA) en GPU med tillräckligt VRAM faktiskt finns.

Tjänsten har ingen tyst reserv: saknas en backend, eller är minnet för litet,
svarar /health med ett tydligt tekniskt tillstånd i stället för `ready`.
Token skickas i sökvägen så att workerns befintliga anrop (Qwen, Ollama) kan
peka mot samma bas-URL utan ändrade rubriker. Trafiken är krypterad (HTTPS) med ett
engångscertifikat som workern skapar per hyra och pinnar; token skyddar dessutom mot
tillfälliga besökare. Ljudfönster och dialogtext lämnar ändå datorn.
"""
import contextlib
import gc
import hmac
import http.client
import json
import os
import re
import ssl
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("SUBSYNQ_CLOUD_PORT", "8766"))
TOKEN = os.environ.get("SUBSYNQ_CLOUD_TOKEN", "")
QWEN_PORT = int(os.environ.get("SUBSYNQ_QWEN_PORT", "8091"))
OLLAMA_PORT = int(os.environ.get("SUBSYNQ_OLLAMA_PORT", "11434"))
WHISPER_NAME = os.environ.get("SUBSYNQ_CLOUD_WHISPER_MODEL", "large-v3")
REQUIRED_MODELS = [name for name in os.environ.get("SUBSYNQ_CLOUD_OLLAMA_MODELS", "").split(",") if name]
def parse_model_aliases(text):
    """`local=remote,local2=remote2`: the worker asks for its usual model names, this server runs the remote ones."""
    aliases = {}
    for pair in (text or "").split(","):
        local, separator, remote = pair.partition("=")
        if separator and local.strip() and remote.strip():
            aliases[local.strip()] = remote.strip()
    return aliases


MODEL_ALIASES = parse_model_aliases(os.environ.get("SUBSYNQ_CLOUD_MODEL_ALIASES", ""))
DEVICE = os.environ.get("SUBSYNQ_CLOUD_DEVICE", "cpu")
if DEVICE not in ("cpu", "cuda"):
    raise SystemExit(f"Ogiltig SUBSYNQ_CLOUD_DEVICE: {DEVICE!r}")
# Models live in system RAM on CPU, in VRAM on CUDA (RAM is only a loading buffer there).
MIN_RAM_BYTES = int(float(os.environ.get("SUBSYNQ_CLOUD_MIN_RAM_GIB", "16" if DEVICE == "cpu" else "12")) * 1024 ** 3)
MIN_VRAM_BYTES = int(float(os.environ.get("SUBSYNQ_CLOUD_MIN_VRAM_GIB", "15")) * 1024 ** 3)
MAX_AUDIO_BYTES = 32 * 1024 * 1024
FORWARD_HEADERS = ("Content-Type", "X-SubSynq-Language", "X-SubSynq-Pair")
# Exactly the keyword arguments worker.py passes to faster-whisper today.
# Anything else is refused rather than silently ignored.
# `hotwords` carries the short sentence-form text of a second reading (app/sentence_form.py), nothing else.
ALLOWED_OPTIONS = {
    "language": (str, type(None)), "multilingual": (bool,), "vad_filter": (bool,),
    "beam_size": (int,), "condition_on_previous_text": (bool,),
    "word_timestamps": (bool,), "hallucination_silence_threshold": (int, float),
    "temperature": (int, float), "hotwords": (str,),
}
MAX_HOTWORDS_CHARACTERS = 400

# KB-Whisper reads Swedish (app/swedish_reader.py) and NB-Whisper is the extra Norwegian reader (app/norwegian_reader.py), same repository names;
# each is downloaded by faster-whisper on its first request. Without NB-Whisper here the rented server refused it (regression case).
ALLOWED_WHISPER_MODELS = ("large-v3", "large-v2", "KBLab/kb-whisper-large", "NbAiLab/nb-whisper-large")

# At most ONE Whisper model is resident, as in the local worker: asking for
# the other one drops the current model before loading it. `whisper_lock`
# also serialises transcription, so a model is never freed while in use.
whisper = None
whisper_loaded = None
whisper_state = {"status": "loading", "error": None}
whisper_lock = threading.Lock()
vad_lock = threading.Lock()


class TorchVad:
    def __call__(self, audio):
        import numpy as np
        connection = http.client.HTTPConnection('127.0.0.1', QWEN_PORT, timeout=900)
        try:
            connection.request('POST', '/vad', body=audio.astype('<f4').tobytes())
            response = connection.getresponse()
            data = json.loads(response.read())
            if response.status != 200 or data.get('device') != 'cuda':
                raise RuntimeError(data.get('error') or 'Silero VAD kräver CUDA.')
            scores = np.asarray(data.get('scores'), dtype=np.float32)
            if scores.shape != (len(audio) // 512,) or not np.isfinite(scores).all():
                raise RuntimeError('Ogiltigt VAD-resultat.')
            return scores
        finally:
            connection.close()


def configure_vad():
    import numpy as np
    import faster_whisper.vad as vad
    if DEVICE == 'cuda':
        vad.get_vad_model = TorchVad
    for attempt in range(90):
        try:
            vad.get_speech_timestamps(np.zeros(1024, dtype=np.float32))
            return
        except ConnectionRefusedError:
            if attempt == 89:
                raise
            time.sleep(1)



def read_numbers(path):
    """Whole numbers by name from a /proc or cgroup file, `kB` as bytes. A bare number is named "",
    a pressure line gives its `total`. Anything else (`max`, a missing file) is left out."""
    try:
        with open(path, encoding="ascii") as source:
            return {name: int(value) * (1024 if unit else 1) for name, value, unit in
                    re.findall(r"^(\S*?)(?::| .*=)? *(\d+)( kB)?$", source.read(), re.M)}
    except (OSError, ValueError):
        return {}


def available_memory_bytes():
    """Smallest of the machine's RAM and the container's memory limit."""
    limits = [read_numbers("/proc/meminfo").get("MemTotal")]
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        limits.append(read_numbers(path).get(""))
    return min((value for value in limits if value is not None and value < 1 << 60), default=None)


def pressure_report():
    """What this server measures right now, only whole numbers; a value it cannot vouch for is left out.
    Reads files and the VRAM monitor's own latest sample: starts nothing and counts as no work.
    `age_ms` is the age of the oldest value in the answer."""
    started, sample = time.monotonic(), card
    host = read_numbers("/proc/meminfo")
    report = {"available": host.get("MemAvailable"), "total": host.get("MemTotal")}
    group = "/sys/fs/cgroup/memory."
    current = read_numbers(group + "current").get("")
    # The machine's root group has memory.stat but no memory.current: its numbers are not this rental's.
    if current is not None:
        events, stat = read_numbers(group + "events"), read_numbers(group + "stat")
        report.update(current=current, limit=read_numbers(group + "max").get(""),
                      psi=read_numbers(group + "pressure").get("some"))
        for name in ("anon", "file"):
            report[name] = stat.get(name)
        for name in ("high", "max", "oom", "oom_kill"):
            report[name] = events.get(name)
    # With several cards nothing says which one the models use, and an old sample says nothing about now.
    match = sample and started - sample[0] <= 3 and re.fullmatch(r"\d+, *(\d+), *(\d+)\s*", sample[1])
    if match:
        report.update(group_age_ms=int((time.monotonic()-started)*1000), gpu_seq=int(sample[0]*1000))
        started = min(started, sample[0])
        report["vram_total"], report["vram_free"] = [int(value) * 1024 ** 2 for value in match.groups()]
    return {"version": 1, "age_ms": int((time.monotonic() - started) * 1000),
            **{name: value for name, value in report.items() if value is not None}}


def whisper_arguments():
    if DEVICE == "cuda":
        return {"device": "cuda", "compute_type": "float16"}
    return {"device": "cpu", "compute_type": "int8",
            "cpu_threads": max(1, min(16, os.cpu_count() or 1))}


def gpu_info():
    """(name, total VRAM in bytes) of the first NVIDIA GPU, None if absent, () if the query timed out."""
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=True).stdout
        name, memory = [part.strip() for part in output.splitlines()[0].rsplit(",", 1)]
        return name, int(float(memory)) * 1024 ** 2
    except subprocess.TimeoutExpired:
        return ()
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


# (time before the reading, nvidia-smi's own answer) from the latest good sample, for pressure_report().
card = None


def vram_sample():
    """(used MiB, total MiB, [{pid, name, mib}]) of the first NVIDIA GPU, or None."""
    global card
    started = time.monotonic()
    try:
        overall = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout
        used, total = [int(float(part)) for part in overall.splitlines()[0].split(",")[:2]]
        card = started, overall
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    processes = []
    try:
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout
        for line in apps.splitlines():
            pid, name, mib = [part.strip() for part in line.rsplit(",", 2)[-3:]] if line.count(",") >= 2 else (None, None, None)
            if pid and pid.isdigit() and mib.replace(".", "", 1).isdigit():
                processes.append({"pid": int(pid), "name": os.path.basename(name), "mib": int(float(mib))})
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return used, total, processes


class VramMonitor:
    """Peak GPU memory per phase (Whisper / Qwen / each Ollama model), measured as the
    whole card's `memory.used` -- exactly what a purchased card of that size would have
    to hold. A background thread samples nvidia-smi; each request is a named phase.
    Samples taken while nothing runs are `idle` (what stays resident between steps).
    Sampling is periodic, so a spike shorter than the interval can be missed: treat the
    numbers as a lower bound and keep a safety margin when sizing a card."""

    def __init__(self, sampler=vram_sample, interval=0.5):
        self.sampler, self.interval = sampler, interval
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.active = []
        self.phases = {}
        self.samples = self.errors = 0
        self.total_mib = None

    def start(self):
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while not self.stop.wait(self.interval):
            self.observe()

    def observe(self):
        sample = self.sampler()
        if sample is None:
            with self.lock:
                self.errors += 1
            return
        used, total, processes = sample
        with self.lock:
            self.samples += 1
            self.total_mib = total
            label = "+".join(sorted(set(self.active))) or "idle"
            entry = self.phases.setdefault(label, {"peak_mib": 0, "requests": 0, "processes": []})
            if used >= entry["peak_mib"]:
                entry.update(peak_mib=used, processes=processes, at=time.strftime("%H:%M:%S", time.gmtime()))

    @contextlib.contextmanager
    def phase(self, name):
        with self.lock:
            self.active.append(name)
            self.phases.setdefault(name, {"peak_mib": 0, "requests": 0, "processes": []})["requests"] += 1
        try:
            yield
        finally:
            self.observe()  # one more reading right at the end of the step
            with self.lock:
                self.active.remove(name)

    def report(self):
        with self.lock:
            peaks = {name: dict(entry) for name, entry in self.phases.items()}
            top = max(peaks.items(), key=lambda item: item[1]["peak_mib"], default=(None, {"peak_mib": 0}))
            return {"enabled": True, "total_mib": self.total_mib, "interval_s": self.interval,
                    "samples": self.samples, "sample_errors": self.errors,
                    "overall_peak_mib": top[1]["peak_mib"], "overall_peak_phase": top[0],
                    "phases": peaks}


VRAM = VramMonitor(interval=float(os.environ.get("SUBSYNQ_CLOUD_VRAM_INTERVAL", "0.5"))) if DEVICE == "cuda" else None


def track(name):
    """Context manager naming the current phase; a no-op without a GPU monitor or a name."""
    return VRAM.phase(name) if VRAM is not None and name else contextlib.nullcontext()


def qwen_phase(path):
    return {"/transcribe": "qwen-alignment", "/identify": "qwen-identify"}.get(path)


def apply_model_alias(body, aliases=None):
    """Swap the model name of an Ollama request for the one this server runs; other bytes stay untouched."""
    aliases = MODEL_ALIASES if aliases is None else aliases
    if not aliases:
        return body
    try:
        request = json.loads(body)
    except ValueError:
        return body
    if isinstance(request, dict) and request.get("model") in aliases:
        request["model"] = aliases[request["model"]]
        return json.dumps(request).encode("utf-8")
    return body


def ollama_phase(body):
    """`ollama-<model>` for a real generation; None for an unload (keep_alive 0) or bad body."""
    try:
        request = json.loads(body)
    except ValueError:
        return None
    if not isinstance(request, dict) or request.get("keep_alive") == 0 or not request.get("model"):
        return None
    return "ollama-" + str(request["model"])[:60]


def pinned_primary():
    # Resolve the offline snapshot without allocating a CTranslate2 reader.
    if os.getenv('SUBSYNQ_DEFER_PRIMARY') != '1':
        return None
    try:
        from pathlib import Path
        from faster_whisper.utils import download_model
        folder = Path(download_model('large-v3', local_files_only=True))
        if (folder.parent.name == 'snapshots' and len(folder.name) == 40
                and all(c in '0123456789abcdef' for c in folder.name)
                and all((folder/name).is_file() for name in ('model.bin','config.json','tokenizer.json'))):
            return str(folder)
    except Exception:
        pass
    return None


PRIMARY_SNAPSHOT = pinned_primary()


def activate_whisper(name):
    """Return the requested model, swapping out the resident one. Caller holds whisper_lock."""
    global whisper, whisper_loaded
    if whisper_loaded == name and whisper is not None:
        return whisper
    from faster_whisper import WhisperModel
    clear_whisper()
    selected = PRIMARY_SNAPSHOT if name == 'large-v3' and PRIMARY_SNAPSHOT else name
    whisper = WhisperModel(selected, **whisper_arguments())
    whisper_loaded = name
    return whisper


def clear_whisper():
    global whisper, whisper_loaded
    had = whisper is not None
    if had:
        try:
            whisper.model.unload_model()
        except Exception:
            whisper_state["unload_failed"] = True
    whisper = whisper_loaded = None
    gc.collect()
    return had


def release_gpu_memory():
    """Hand the memory Whisper and Qwen3-ASR hold back to the card before the translation model loads. On a rented RTX 3090 they kept
    7 GiB (3.4 + 3.6) through the whole translation, so gemma3:27b got 16.7 GiB, ran partly on the CPU and generated 4 tokens/s instead of
    33. Both models load again on the next request. Returns {"whisper": was it loaded, "qwen": is it restarting (None: it
    did not answer)}."""
    with whisper_lock:
        had = clear_whisper()
    answer = local_json(QWEN_PORT, "/unload?hard=1", 20, "POST")
    ok = isinstance(answer, dict) and answer.get("status") == "ready" and answer.get("model_loaded") is False
    result = {"whisper": had, "qwen": answer.get("restarting") if ok else None}
    if whisper_state.get("unload_failed"):
        result["whisper_error"] = True
    if isinstance(answer, dict) and answer.get('pair_protocol') == 1:
        result.update(pair_server=answer.get('pair_server'), pair_active=answer.get('pair_active'))
    return result


def load_whisper():
    try:
        configure_vad()
    except Exception as error:
        whisper_state.update(status="error", error=f"Silero VAD: {str(error)[:280]}")
        print(whisper_state["error"], flush=True)
        return
    try:
        if DEVICE == 'cuda' and os.getenv('SUBSYNQ_DEFER_PRIMARY') == '1':
            import ctranslate2
            if 'float16' not in ctranslate2.get_supported_compute_types(DEVICE, 0):
                raise RuntimeError('CUDA float16')
        else:
            with whisper_lock:
                activate_whisper(WHISPER_NAME)
        whisper_state.update(status="ready", error=None)
    except Exception as error:  # reported through /health, never hidden
        whisper_state.update(status="error", error=str(error)[:300])
        print(whisper_state["error"], flush=True)


def local_json(port, path, timeout=5, method="GET"):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request(method, path)
        response = connection.getresponse()
        body = response.read()
        if response.status != 200:
            return None
        return json.loads(body)
    except (OSError, http.client.HTTPException, ValueError):
        return None
    finally:
        connection.close()



STATE_DIR = os.environ.get("SUBSYNQ_CLOUD_STATE_DIR", "/root")
# While the boot script is still installing packages, this same file runs under
# the system python with no Whisper (it cannot import faster-whisper yet) and
# only reports progress; the finished gateway replaces it on the same port.
DIAG_ONLY = os.environ.get("SUBSYNQ_CLOUD_DIAG_ONLY") == "1"
LOG_FILES = ("bootstrap.log", "ollama.log", "qwen.log", "gateway.log")


def read_state(name):
    try:
        with open(os.path.join(STATE_DIR, name), encoding="utf-8", errors="replace") as handle:
            return handle.read().strip()[:300] or None
    except OSError:
        return None


def read_states(prefix):
    """The boot script runs parallel tracks, each with its own `<prefix>.<track>` file
    (`step.ollama`, `failed.models`, ...) next to the main `<prefix>` file. Joined for /health."""
    try:
        names = sorted(name for name in os.listdir(STATE_DIR)
                       if name == prefix or name.startswith(prefix + "."))
    except OSError:
        return None
    parts = []
    for name in names:
        value = read_state(name)
        if value:
            parts.append(value if name == prefix else f"{name[len(prefix) + 1:]}: {value}")
    return " | ".join(parts)[:600] or None


def log_tails(limit=3000):
    """Last characters of each boot/service log, to show WHY a server never got ready."""
    tails = {}
    for name in LOG_FILES:
        try:
            with open(os.path.join(STATE_DIR, name), "rb") as handle:
                handle.seek(0, os.SEEK_END)
                handle.seek(max(0, handle.tell() - limit))
                tails[name] = handle.read().decode("utf-8", errors="replace")
        except OSError:
            tails[name] = None
    return tails


def health_report():
    ram = available_memory_bytes()
    qwen = local_json(QWEN_PORT, "/health", 2)
    qwen_ready = isinstance(qwen, dict) and qwen.get("status") == "ready"
    tags = local_json(OLLAMA_PORT, "/api/tags", 2)
    present = {item.get("name") for item in (tags or {}).get("models", []) if isinstance(item, dict)}
    missing = [name for name in REQUIRED_MODELS if name not in present]
    ollama_ready = tags is not None and not missing
    report = {
        "whisper": whisper_state["status"], "whisper_model": WHISPER_NAME, "weights_loaded": whisper is not None,
        "qwen": qwen_ready, "ollama": ollama_ready, "missing_models": missing,
        "asr_idle": (qwen_ready and qwen.get("model_loaded") is False and not qwen.get("pair_active")
                     and whisper is None and not whisper_state.get("unload_failed") and not whisper_lock.locked()),
        "ram_bytes": ram, "min_ram_bytes": MIN_RAM_BYTES, "device": DEVICE,
    }
    if PRIMARY_SNAPSHOT:
        report['language_reader'] = dict(model='large-v3',loaded_from='snapshot',
            primary_revision=os.path.basename(PRIMARY_SNAPSHOT),
            runtime=os.getenv('SUBSYNQ_CLOUD_RUNTIME_SHA256'))
    if whisper_state["error"]:
        report["error"] = whisper_state["error"]
    report["bootstrap_step"] = read_states("step")
    failed = read_states("failed")
    if failed:
        report["bootstrap_error"] = failed
    gpu = gpu_info() if DEVICE == "cuda" else None
    if DEVICE == "cuda":
        report.update(gpu_name=gpu[0] if gpu else None, vram_bytes=gpu[1] if gpu else None,
                      min_vram_bytes=MIN_VRAM_BYTES)
    if failed:
        report["status"] = "bootstrap_failed"
    elif gpu == ():
        report["status"] = "loading"
    elif DEVICE == "cuda" and gpu is None:
        # Never let Ollama or Qwen quietly fall back to CPU on a "GPU" rental.
        report["status"] = "no_gpu"
    elif DEVICE == "cuda" and gpu[1] < MIN_VRAM_BYTES:
        report["status"] = "insufficient_vram"
    elif ram is not None and ram < MIN_RAM_BYTES:
        report["status"] = "insufficient_memory"
    elif whisper_state["status"] == "error":
        report["status"] = "error"
    elif whisper_state["status"] == "ready" and qwen_ready and ollama_ready:
        report["status"] = "ready"
    else:
        report["status"] = "loading"
    return report


def parse_options(header):
    if not header:
        return {}
    options = json.loads(header)
    if not isinstance(options, dict):
        raise ValueError("Ogiltiga Whisper-alternativ.")
    for name, value in options.items():
        allowed = ALLOWED_OPTIONS.get(name)
        if allowed is None or not isinstance(value, allowed) or (
                isinstance(value, bool) and bool not in allowed):
            raise ValueError(f"Ogiltigt Whisper-val {name!r}.")
    if len(options.get("hotwords", "")) > MAX_HOTWORDS_CHARACTERS:
        raise ValueError("För långt 'hotwords'.")
    return options


def serialize_segments(segments):
    from word_times import seconds
    result = []
    for segment in segments:
        result.append({
            "start": seconds(segment.start), "end": seconds(segment.end), "text": str(segment.text),
            "no_speech_prob": float(segment.no_speech_prob), "avg_logprob": float(segment.avg_logprob),
            "words": [{
                "start": None if word.start is None else seconds(word.start),
                "end": None if word.end is None else seconds(word.end),
                "word": str(word.word), "probability": float(word.probability),
            } for word in (segment.words or [])],
        })
    return result


class Handler(BaseHTTPRequestHandler):
    def respond(self, code, payload, raw=None, content_type="application/json; charset=utf-8"):
        body = raw if raw is not None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def route(self):
        """Return the path after `/<token>`, or None (answered 404) if the token is wrong."""
        prefix = f"/{TOKEN}"
        path = self.path
        if (not TOKEN or not (path == prefix or path.startswith(prefix + "/")) or
                not hmac.compare_digest(path[:len(prefix)].encode(), prefix.encode())):
            self.respond(404, {"status": "error", "error": "Not found"})
            return None
        return path[len(prefix):] or "/"

    def forward(self, method, port, path, body=None):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1000)
        try:
            headers = {name: self.headers[name] for name in FORWARD_HEADERS if self.headers.get(name)}
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            data = response.read()
            self.respond(response.status, None, raw=data,
                         content_type=response.getheader("Content-Type", "application/json"))
        except (OSError, http.client.HTTPException) as error:
            self.respond(502, {"status": "error", "error": f"Backend svarade inte: {str(error)[:200]}"})
        finally:
            connection.close()

    def read_body(self, limit):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 <= length <= limit:
            raise ValueError("Ogiltig storlek.")
        return self.rfile.read(length)

    def do_GET(self):
        path = self.route()
        if path is None:
            return
        if path == "/health":
            self.respond(200, health_report())
        elif path == "/ollama/api/ps":
            self.forward("GET", OLLAMA_PORT, "/api/ps")
        elif path == "/qwen/health":
            self.forward("GET", QWEN_PORT, "/health")
        elif path == "/log":
            self.respond(200, {"status": "ok", "logs": log_tails()})
        elif path == "/pressure":
            self.respond(200, pressure_report())
        elif path == "/vram":
            self.respond(200, VRAM.report() if VRAM is not None else {"enabled": False})
        else:
            self.respond(404, {"status": "error", "error": "Not found"})

    def do_POST(self):
        path = self.route()
        if path is None:
            return
        try:
            if path == "/transcribe":
                self.transcribe()
            elif path == "/vad":
                if whisper_state["status"] != "ready":
                    self.respond(503, {"status": "error", "error": "VAD är inte redo."})
                    return
                try:
                    import numpy as np
                    from faster_whisper.vad import VadOptions, get_speech_timestamps
                    audio = np.frombuffer(self.read_body(64 * 1024 * 1024), dtype="<f4")
                    if not np.isfinite(audio).all():
                        raise ValueError("Ogiltigt VAD-underlag.")
                    options = json.loads(self.headers.get("X-SubSynq-Vad-Options", "{}"))
                    with vad_lock, track("silero-vad"):
                        spans = get_speech_timestamps(audio, VadOptions(**options))
                    self.respond(200, {"status": "ok", "device": DEVICE, "segments": spans})
                except Exception as error:
                    self.respond(500, {"status": "error", "error": f"VAD misslyckades: {str(error)[:300]}"})
            elif path == "/release":
                self.respond(200, release_gpu_memory())
            elif path.startswith("/qwen/"):
                with track(qwen_phase(path[len("/qwen"):])):
                    self.forward("POST", QWEN_PORT, path[len("/qwen"):], self.read_body(MAX_AUDIO_BYTES))
            elif path.startswith("/ollama/"):
                body = apply_model_alias(self.read_body(16 * 1024 * 1024))
                with track(ollama_phase(body)):
                    self.forward("POST", OLLAMA_PORT, path[len("/ollama"):], body)
            else:
                self.respond(404, {"status": "error", "error": "Not found"})
        except ValueError as error:
            self.respond(400, {"status": "error", "error": str(error)[:300]})

    def transcribe(self):
        payload = self.read_body(MAX_AUDIO_BYTES)
        if not payload:
            raise ValueError("Ogiltig ljudstorlek.")
        options = parse_options(self.headers.get("X-SubSynq-Options"))
        name = self.headers.get("X-SubSynq-Whisper-Model") or WHISPER_NAME
        if name not in ALLOWED_WHISPER_MODELS:
            raise ValueError(f"Ogiltig Whisper-modell {name!r}.")
        if whisper_state["status"] != "ready":
            self.respond(503, {"status": "error", "error": f"Whisper är inte redo ({whisper_state['status']})."})
            return
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav") as audio:
                audio.write(payload)
                audio.flush()
                with whisper_lock, track(f"whisper-{name}"):
                    model = activate_whisper(name)
                    segments, info = model.transcribe(audio.name, **options)
                    rows = serialize_segments(segments)
        except Exception as error:
            self.respond(500, {"status": "error", "error": str(error)[:500]})
            return
        self.respond(200, {"status": "ok", "device": DEVICE, "language": info.language,
                           "language_probability": getattr(info, "language_probability", None), "segments": rows})

    def log_message(self, _format, *_args):
        return


def build_server(address, cert_file, key_file):
    """HTTPS-only server. There is deliberately no plain-HTTP mode: the
    worker pins the exact certificate it generated for this rental."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(cert_file, key_file)
    server = ThreadingHTTPServer(address, Handler)
    # The handshake then runs in the request's own thread on first read, so a
    # stalled client can never block the accept loop.
    server.socket = context.wrap_socket(server.socket, server_side=True,
                                        do_handshake_on_connect=False)
    return server


if __name__ == "__main__":
    if not TOKEN or len(TOKEN) < 16:
        raise SystemExit("Ogiltig SUBSYNQ_CLOUD_TOKEN.")
    cert_file, key_file = os.environ.get("SUBSYNQ_CLOUD_TLS_CERT"), os.environ.get("SUBSYNQ_CLOUD_TLS_KEY")
    if not cert_file or not key_file:
        raise SystemExit("Start utan kryptering nekas.")
    server = build_server(("0.0.0.0", PORT), cert_file, key_file)
    if not DIAG_ONLY:
        threading.Thread(target=load_whisper, daemon=True).start()
        if VRAM is not None:
            VRAM.start()
    print(f"HTTPS {PORT} ({DEVICE})", flush=True)
    server.serve_forever()
