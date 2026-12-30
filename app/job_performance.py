from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path
import re
import stat

from i18n import STRINGS, t

LIMIT = 256 * 1024
STALE_SECONDS = 60
MAX_ATTEMPTS = 2
MAX_EVENTS = 64
MAX_METRICS = 512
BIG = 2 ** 63
META = frozenset(("schema", "job_id", "instance", "version", "attempts"))
ATTEMPT = frozenset(("number", "device", "started_at", "updated_at", "outcome", "phase", "elapsed_ms",
                     "queue_ms", "cleanup", "metrics", "phases", "memory", "peaks", "dropped", "events"))
EVENT = frozenset(("at_ms", "phase", "kind", "model", "ms"))
OUTCOMES = ("running", "completed", "cancelled", "failed", "quality_failed", "interrupted", "unknown")
PHASES = ("setup", "audio", "language_map", "silero", "asr", "load", "decode", "gaps", "pauses", "timing",
          "source", "reread", "translate", "review", "repair", "export", "cleanup", "other")
CLEANUPS = ("unknown", "unused", "confirmed", "failed")
MEMORY = ("current", "limit", "anon", "file", "peak", "observed", "available", "oom", "oom_kill",
          "before_release", "after_release")
COUNTERS = ("oom", "oom_kill")  # memory keys that are event counts, not bytes
AUDIT_METRICS = tuple(f"{phase}_{field}" for phase in ("source_audit", "source_recheck", "short_audit", "short_recheck")
                      for field in ("groups", "rows", "edges"))
METRICS = AUDIT_METRICS + ("evidence_requested", "evidence_completed", "evidence_failed", "evidence_skipped_checks",
           "evidence_cached", "evidence_affected_clips", "media_container_ms", "media_track_ms", "model_reuse_gap_verified", "model_reuse_retry_verified",
           "model_reuse_retry_released_held_ms", "model_reuse_gap_released_held_ms",
           "deferred_primary", "http_active_ms", "unique_audio_ms", "comparisons", "missing_spans", "missing_duration", "loads", "reuses", "unloads", "windows", "audio_ms", "repeated", "cache_hits", "map_hits", "calls",
           "http", "retries", "timeouts", "load_ms", "prompt_ms", "eval_ms", "eval_tokens", "review_rows",
           "unique_rows", "repairs", "qwen", "qwen_ms", "raw_ms", "srt_ms", "review_blocks", "review_extra_requests", "http_ms", "reloads", "dispatch_ms",

           "llm_load_ms", "prompt_tokens", "ctx_changes", "ctx_raised", "ctx_requested", "ctx_effective",
           "ctx_budget", "ctx_fits", "ctx_unsupported", "ctx_confirmed", "ctx_unknown", "ctx_invalid", "engine_restarts",
           "nb_budget_rejected", "nb_owner_rejected", "nb_pressure_unknown", "nb_pressure_changed",
           "input_confirmed", "input_unknown", "input_invalid", "input_budget", "input_unsupported",
           "count_exact", "count_mismatch", "count_unknown",
           "engine_measured", "engine_unverified", "engine_computed_tokens", "engine_computed_ms",
           "llm_stops", "llm_truncated", "llm_errors", "whisper_switches", "llm_releases", "slow_releases", "untracked",
           "piano_loads",
           "piano_load_ms",
           "piano_timeouts",
           "written_cues", "written_missing_ms", "written_worst_ms",
           "written_under_one_second",
           "written_short",
           "written_fast",
           "written_very_fast",
           "written_overlap",
           "written_invalid",
           "layout_short",
           "layout_under_one_second",
           "layout_fast",
           "layout_very_fast",
           "layout_long_line",
           "layout_overlap",
           "layout_media_end",
           "nb_reuse_gap_holds",
           "nb_reuse_gap_offered",
           "nb_reuse_gap_done",
           "nb_reuse_gap_held_ms",
           "nb_reuse_gap_rejected",
           "nb_reuse_retry_holds",
           "nb_reuse_retry_offered",
           "nb_reuse_retry_done",
           "nb_reuse_retry_held_ms",
           "nb_reuse_retry_rejected")
METRICS += tuple(key.replace("nb_reuse_", "model_reuse_") for key in METRICS if key.startswith("nb_reuse_"))
# Values that are the latest observation, not a sum (shown as plain numbers).
LATEST = frozenset(("ctx_requested", "ctx_effective"))
# Dynamic keys written by ai/cpu_performance.stage(): <model>_<kind> and <model>_<phase>_ms.
MODELS = ("qwen", "nb_whisper", "large_v3", "large_v2", "swedish", "parakeet",
          "whisper_french", "whisper_italian", "whisper_german", "whisper_spanish", "kotoba_japanese", "whisper_danish", "whisper_russian", "whisper_hindi", "sensevoice_chinese", "qwen_tamil", "ctc_spanish_mx", "other")
KINDS = ("loads", "reloads")
DYNAMIC = re.compile(r"(%s)_(?:(%s)|(%s)_ms)" % ("|".join(MODELS), "|".join(KINDS), "|".join(PHASES)))
BREAKDOWN = re.compile(r"(%s)_(%s)_(load|decode)_ms" % ("|".join(MODELS), "|".join(PHASES)))

# worker before the 64-event limit. Only keys that exist in the report are shown.
ML_MODELS = ("whisper", "nb", "parakeet", "qwen", "align", "gemma", "other")
RELEASES = ("switch", "context", "memory", "speed", "pause", "error", "end", "other")
LOAD_FIELDS = ("starts", "load_ms", "reused", "rejected", "read_bytes", "cpu_ms", "majflt",
               "anon_bytes", "file_bytes", "allocated_bytes", "reserved_bytes", "refaults",
               "scanned", "io_stall_us", "pressure_high", "oom_kill")
ML_FIELDS = LOAD_FIELDS + tuple("release_" + r for r in RELEASES)
ML = re.compile(r"ml_(%s)_(%s)" % ("|".join(ML_MODELS), "|".join(ML_FIELDS)))
# Existing perf_model_* names are reused; only the new groups get their own label.
ML_NAMES = {"nb": "perf_model_nb_whisper", "parakeet": "perf_model_parakeet", "qwen": "perf_model_qwen"}
# Shown in their own sections, never again in the generic lists.
SPECIAL = frozenset(("events_dropped", "load_serial", "comparison_ms"))

# Gemma's per-phase llm_<phase>_load_ms and ml_*_load_ms are already inside these and are never added.
SERIAL_PARTS = (("svc_parakeet_load_ms", "parakeet"), ("svc_qwen_load_ms", "qwen"), ("load_ms", None))
# The wait around 97 %: review, repair, comparison and export with elapsed time and known counts.
# Comparisons run inside the repair phase and have no phase time of their own.
FINAL = (("review", ("review_blocks", "unique_rows", "review_rows", "review_extra_requests")), ("repair", ("repairs",)),
         ("compare", ("comparisons",)), ("export", ("written_cues",)))

# ai/cpu_performance per physical request. op_split marks the attempt; older
# reports lack it and their service totals stay combined (never split afterwards).
OPERATIONS = ("asr", "lid", "align", "review", "unknown", "combined")
OP_FIELDS = ("calls", "completed", "failed", "cancelled", "ms", "audio_ms", "requests", "unsent",
             "unique_audio_ms", "repeat_audio_ms", "untracked_audio_ms", "cache", "worker", "service", "cloud",
             "service_ms", "loads", "load_ms", "reuses", "load_unknown")
OP_KEY = re.compile(r"op_(%s)_(?:(%s)|in_(%s)(_ms)?|by_([a-z0-9_]{1,24}))" % (
    "|".join(OPERATIONS), "|".join(OP_FIELDS), "|".join(PHASES)))
CODE = re.compile(r"[a-z0-9_]{1,48}")
VERSION = re.compile(r"[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,6}(-[a-z0-9]{1,16})?")
ISO = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]{1,6})?\+00:00")


# ---------------------------------------------------------------- loading

def check(ok, why):
    if not ok:
        raise ValueError(why)


def enabled():
    return (os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard'
            and os.getenv("SUBSYNQ_JOB_PERFORMANCE", "1") == "1")


def path(config, job_id):
    check(type(job_id) is int and 0 < job_id < BIG, "invalid job")
    return Path(config) / "job-performance" / f"job-{job_id}.json"


def available(config, job):
    if not enabled():
        return False
    try:
        p = path(config, job.get("id"))
        return not p.parent.is_symlink() and not p.is_symlink() and p.is_file()
    except (OSError, ValueError, AttributeError):
        return False


def selected(query, jobs, hidden):
    if not enabled() or not isinstance(query, str) or not re.fullmatch(r"job=[1-9][0-9]{0,17}", query):
        return None
    number = int(query[4:])
    if number in hidden:
        return None
    return next((job for job in jobs.values() if job.get("id") == number), None)


def bounded(file, limit=LIMIT):
    check(not file.parent.is_symlink(), "linked directory")
    fd = os.open(file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(fd)
        check(stat.S_ISREG(info.st_mode) and info.st_size <= limit, "invalid file")
        raw = f.read(limit + 1)
        check(len(raw) <= limit, "too large")
        return raw


def _count(value):
    return type(value) is int and 0 <= value < BIG


def _moment(value):
    check(isinstance(value, str) and ISO.fullmatch(value), "timestamp")
    moment = datetime.fromisoformat(value)
    check(moment.utcoffset() is not None and moment.utcoffset().total_seconds() == 0, "timestamp zone")
    return moment


def _counts(value, allowed, what, limit):
    check(isinstance(value, dict) and len(value) <= limit, what)
    for key, number in value.items():
        check(isinstance(key, str) and (key in allowed if allowed else CODE.fullmatch(key)) and _count(number), what)


def _attempt(a, index, schema):
    devices = ("cpu",) if schema == 1 else ("cpu", "cuda", "amd", "cloud_cpu", "cloud_gpu")
    check(isinstance(a, dict) and set(a) == ATTEMPT, "attempt fields")
    check(type(a["number"]) is int and a["number"] == index + 1 and a["device"] in devices, "attempt")
    check(_moment(a["started_at"]) <= _moment(a["updated_at"]), "attempt time")
    check(a["outcome"] in OUTCOMES and a["phase"] in PHASES and a["cleanup"] in CLEANUPS, "attempt code")
    check(_count(a["elapsed_ms"]) and (a["queue_ms"] is None or _count(a["queue_ms"]))
          and _count(a["dropped"]), "attempt numbers")
    _counts(a["metrics"], None, "metrics", MAX_METRICS)
    _counts(a["phases"], PHASES, "phases", len(PHASES))
    _counts(a["peaks"], PHASES, "peaks", len(PHASES))
    memory = a["memory"]
    check(isinstance(memory, dict) and set(memory) <= set(MEMORY)
          and all(v is None or _count(v) for v in memory.values()), "memory")
    events = a["events"]
    check(isinstance(events, list) and len(events) <= MAX_EVENTS, "events")
    for e in events:
        check(isinstance(e, dict) and set(e) == EVENT and _count(e["at_ms"]) and _count(e["ms"])
              and e["phase"] in PHASES and isinstance(e["kind"], str) and CODE.fullmatch(e["kind"])
              and isinstance(e["model"], str) and (e["model"] == "" or CODE.fullmatch(e["model"])), "event")


def validate(r):
    check(type(r) is dict and set(r) == META and type(r["schema"]) is int and r["schema"] in (1, 2), "unknown schema")
    check(type(r["job_id"]) is int and 0 < r["job_id"] < BIG, "job id")
    check(isinstance(r["instance"], str) and 0 < len(r["instance"]) <= 64 and r["instance"].isprintable()
          and "/" not in r["instance"] and "\\" not in r["instance"], "instance")
    check(isinstance(r["version"], str) and VERSION.fullmatch(r["version"]), "version")
    attempts = r["attempts"]
    check(isinstance(attempts, list) and 1 <= len(attempts) <= MAX_ATTEMPTS, "attempts")
    for index, attempt in enumerate(attempts):
        _attempt(attempt, 1 if len(attempts) == 1 and isinstance(attempt, dict) and attempt.get("number") == 2 else index, r["schema"])
    for earlier, later in zip(attempts, attempts[1:]):
        check(earlier["outcome"] != "running", "earlier attempt still running")
        check(_moment(earlier["started_at"]) <= _moment(later["started_at"]), "attempt order")


def _reject(name):
    raise ValueError(f"non-finite number {name}")


def load(config, job, instance):
    if not enabled():
        return None
    try:
        raw = bounded(path(config, job["id"]))
    except FileNotFoundError:
        return None
    report = json.loads(raw.decode("utf-8"), parse_constant=_reject)
    validate(report)
    check(report["job_id"] == job["id"] and report["instance"] == instance, "wrong job")
    return report


# ---------------------------------------------------------------- rendering

def _known(key):
    return key in STRINGS


def _label(prefix, value, lang):
    key = f"{prefix}{value}"
    return t(key, lang) if _known(key) else str(value)


def _duration(ms):
    if not _count(ms):
        return None
    seconds = round(ms / 1000)
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


def _bytes(value):
    if not _count(value):
        return None
    if value >= 1024 ** 3:
        return f"{value / 1024 ** 3:.2f} GiB"
    if value >= 1024 ** 2:
        return f"{value / 1024 ** 2:.0f} MiB"
    if value >= 1024:
        return f"{value / 1024:.0f} KiB"
    return f"{value} B"


def _moment_text(value):
    try:
        return datetime.fromisoformat(value).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    except (TypeError, ValueError):
        return str(value)


def _or_unknown(text, lang):
    return text if text is not None else t("perf_unknown", lang)


def _lines(items):
    return "<br>".join(escape(item) for item in items)


def _card(body, lang):
    return (f"<div class='card perf-report' style='overflow-wrap:anywhere'><h2>{escape(t('perf_heading', lang))}</h2>"
            f"{body}<p><a href='/queue'>{escape(t('perf_back', lang))}</a></p></div>")


def unavailable(lang="sv"):
    return _card(f"<p class='muted'>{escape(t('perf_unavailable', lang))}</p>", lang)


def _missing(lang):
    return _card(f"<p class='muted'>{escape(t('perf_missing', lang))}</p>", lang)


def _db_status(job, lang):
    status = str((job or {}).get("status") or "")
    if not status:
        return ""
    label = _label("perf_db_", status, lang)
    return f"<p>{escape(t('perf_db_status', lang).format(status=label))}</p>"


def _freshness(attempt, job, now, lang):
    notes = []
    outcome = attempt["outcome"]
    if outcome in ("running", "interrupted", "unknown"):
        notes.append(t("perf_incomplete", lang))
    try:
        age = (now - datetime.fromisoformat(attempt["updated_at"])).total_seconds()
    except (TypeError, ValueError):
        age = None
    status = str((job or {}).get("status") or "")
    terminal = status in ("completed", "failed", "cancelled", "quality_failed")
    if outcome == "running" and ((age is not None and age > STALE_SECONDS) or terminal):
        notes.append(t("perf_stale", lang).format(seconds=int(age) if age is not None else "?"))
    if attempt["dropped"]:
        notes.append(t("perf_dropped", lang).format(count=attempt["dropped"]))
    return "".join(f"<p class='muted'><strong>{escape(note)}</strong></p>" for note in notes)


def _timing(attempts, lang):
    first, last = attempts[0], attempts[-1]
    rows = [t("perf_queue", lang).format(time=_or_unknown(_duration(first["queue_ms"] if first["number"] == 1 else None), lang))]
    if last["number"] == 2:
        rows.append(t("perf_retry_wait", lang).format(time=_or_unknown(_duration(last["queue_ms"]), lang)))
    for attempt in attempts:
        rows.append(t("perf_elapsed", lang).format(number=attempt["number"], time=_duration(attempt["elapsed_ms"])))
    if len(attempts) == 2:
        total_time = _duration(sum(a["elapsed_ms"] for a in attempts))
        if total_time is not None:
            rows.append(t("perf_total_attempts", lang).format(time=total_time))
    phases = last["phases"]
    total = last["elapsed_ms"]
    shares = []
    for phase in PHASES:
        if phase in phases:
            share = f" ({round(100 * phases[phase] / total)} %)" if total else ""
            shares.append(f"{_label('perf_phase_', phase, lang)}: {_duration(phases[phase])}{share}")
    unmeasured = total - sum(phases.values())
    if phases and unmeasured > 0:
        shares.append(t("perf_unmeasured", lang).format(time=_duration(unmeasured)))
    body = (f"<h2>{escape(t('perf_timing_heading', lang))}</h2><p>{_lines(rows)}</p>"
            f"<p class='muted'>{escape(t('perf_timing_intro', lang))}</p>")
    body += (f"<p>{_lines(shares)}</p>" if shares else
             f"<p class='muted'>{escape(t('perf_no_phases', lang))}</p>")
    return body


def _memory(attempt, lang):
    memory, peaks = attempt["memory"], attempt["peaks"]
    body = f"<h2>{escape(t('perf_memory_heading', lang))}</h2>"
    if peaks:
        top = max(peaks, key=lambda p: (peaks[p], -PHASES.index(p)))
        top_text = t("perf_peak_top", lang).format(size=_bytes(peaks[top]), phase=_label("perf_phase_", top, lang))
        per_phase = [f"{_label('perf_phase_', p, lang)}: {_bytes(peaks[p])}" for p in PHASES if p in peaks]
        body += f"<p><strong>{escape(top_text)}</strong></p><p>{_lines(per_phase)}</p>"
    else:
        body += f"<p class='muted'>{escape(t('perf_no_peaks', lang))}</p>"
    rows = []
    for key in MEMORY:
        if key not in memory:
            continue
        value = memory[key]
        shown = (str(value) if value is not None else None) if key in COUNTERS else _bytes(value)
        rows.append(f"{t('perf_mem_' + key, lang)}: {_or_unknown(shown, lang)}")
    if rows:
        body += f"<p>{_lines(rows)}</p>"
    body += f"<p class='muted'>{escape(t('perf_memory_note', lang))}</p>"
    return body


def _attempts(attempts, lang):
    rows = []
    for a in attempts:
        rows.append(
            "<div class='doubtful-row perf-attempt' style='overflow-wrap:anywhere'><p>"
            f"<strong>{escape(t('perf_attempt', lang).format(number=a['number']))}</strong> · "
            f"{escape(_label('perf_outcome_', a['outcome'], lang))}<br>"
            f"<small class='muted'>{escape(t('perf_attempt_meta', lang).format(device=a['device'].upper(), started=_moment_text(a['started_at']), updated=_moment_text(a['updated_at'])))}</small><br>"
            f"{escape(t('perf_last_phase', lang).format(phase=_label('perf_phase_', a['phase'], lang)))}</p></div>")
    return f"<h2>{escape(t('perf_attempts_heading', lang))}</h2>" + "".join(rows)


def _metric_value(key, value):
    if key.endswith("_bytes"):
        return _bytes(value)
    return _duration(value) if key.endswith("_ms") and key not in LATEST else str(value)


def _dynamic_label(key, lang):
    phase = re.fullmatch(r'text_(translate|source|review|repair|comparison|language|other)_(load_ms|eval_ms|computed|input_tokens|output_tokens)',key)
    if phase:
        labels = {'translate': ('Översättning','Translation'), 'source': ('Källkontroll','Source'),
                  'review': ('Granskning','Review'), 'repair': ('Rättning','Repair'),
                  'comparison': ('Jämförelse','Comparison'), 'language': ('Språk','Language'),
                  'other': ('Övrigt','Other'), 'load_ms':('laddning','load'),
                  'eval_ms':('generering','generation'), 'computed':('beräknade token','computed tokens'),
                  'input_tokens':('inlästa token','input tokens'), 'output_tokens':('genererade token','output tokens')}
        return ' · '.join(labels[k][lang=='en'] for k in phase.groups())
    metric = re.fullmatch(r'(en_)?export_(minimum_ms|characters_ms|extreme|blocked|rejected)',key)
    if metric:
        labels = {'minimum_ms':('Brist på minsta lästid','Minimum time deficit'),
                  'characters_ms':('Ytterligare teckenbrist','Additional reading deficit'),
                  'extreme':('Extremt korta visningar','Very short cues'),
                  'blocked':('Stoppad export','Blocked export'), 'rejected':('Avvisade visningar','Rejected cues')}
        return ('EN · ' if metric[1] else '') + labels[metric[2]][lang=='en']
    if _known('perf_metric_' + key):
        return t('perf_metric_'+key,lang)
    for prefix in ('gap_gap_words_', 'gap_unread_'):
        if key.startswith(prefix) and _known('perf_gap_' + key[len(prefix):]):
            return t('perf_' + prefix[:-1],lang) + ' · ' + t('perf_gap_' + key[len(prefix):],lang)
    for model in ('qwen', 'parakeet'):
        prefix = 'svc_' + model + '_'
        if key.startswith(prefix):
            return t('perf_model_' + model, lang) + ' · ' + _label('perf_svc_', key[len(prefix):], lang)
    if key.startswith('speed_'):
        return _label('perf_', key, lang)
    for model in MODELS:
        for unit in ('window_ms', 'audio_ms', 'decode_calls'):
            if key == model + '_' + unit:
                return t('perf_model_' + model, lang) + ' · ' + t('perf_metric_' + unit, lang)
    for phase in PHASES:
        for unit in ('tokens', 'prompt_ms', 'eval_ms', 'load_ms'):
            if key == f'llm_{phase}_{unit}':
                title = 'prompt_tokens' if unit == 'tokens' else unit
                return 'LLM · ' + t('perf_phase_' + phase, lang) + ' · ' + t('perf_metric_' + title, lang)
    detail = BREAKDOWN.fullmatch(key)
    if detail:
        model, parent, operation = detail.groups()
        return t("perf_dynamic_phase_ms", lang).format(
            model=t(f"perf_model_{model}", lang),
            phase=f"{_label('perf_phase_', parent, lang)} ({_label('perf_phase_', operation, lang)})")
    match = DYNAMIC.fullmatch(key)
    if not match:
        return key
    model, kind, phase = match.groups()
    name = t(f"perf_model_{model}", lang)
    if kind:
        return t(f"perf_dynamic_{kind}", lang).format(model=name)
    if phase == "load":
        return t("perf_dynamic_load_ms", lang).format(model=name)
    return t("perf_dynamic_phase_ms", lang).format(model=name, phase=_label("perf_phase_", phase, lang))


def _dynamic_order(key):
    match = DYNAMIC.fullmatch(key) or BREAKDOWN.fullmatch(key)
    return (MODELS.index(match.group(1)), key) if match else (len(MODELS), key)


def live(config, job, instance, lang, now=None):
    if job.get('status') not in ('transcribing', 'translating', 'verifying', 'writing'):
        return ''
    try:
        report = load(config, job, instance)
        if not report:
            return ''
        a = report['attempts'][-1]
        age = ((now or datetime.now(timezone.utc)) - _moment(a['updated_at'])).total_seconds()
        if a['outcome'] != 'running' or not 0 <= age <= STALE_SECONDS:
            return ''
        items = [_label('perf_phase_', a['phase'], lang), _duration(a['elapsed_ms'])]
        final = _final_parts(a, lang)
        if 'windows' in a['metrics']:
            items.append(f"{t('perf_metric_windows', lang)} {a['metrics']['windows']}")
        items += [', '.join(part) for part in final]
        return ' · '.join(items)
    except (ValueError, KeyError, TypeError, OSError, RecursionError, OverflowError):
        return ''


def ratios(metrics, lang):
    lines = []
    for model in MODELS:
        audio = metrics.get(model + '_audio_ms')
        wall = metrics.get(model + '_window_ms')
        if not audio or wall is None:
            continue
        # The Qwen endpoint may already include loading and alignment.
        load = metrics.get(model + '_load_ms')
        total = t('perf_unknown', lang) if load is None else f'{(wall+load)/audio:.2f}'
        lines.append(t('perf_service_ratio' if model in ('parakeet', 'qwen', 'sensevoice_chinese', 'ctc_spanish_mx', 'qwen_tamil') else 'perf_ratio', lang).format(
            model=t('perf_model_' + model, lang), ratio=f'{wall/audio:.2f}', total=total))
    return _lines(lines)


def _summary(metrics, lang):
    rows = []
    llm = "llm_load_ms" if "llm_load_ms" in metrics else "load_ms" if "load_ms" in metrics else None
    if llm:
        rows.append(t("perf_sum_llm_load", lang).format(time=_duration(metrics[llm])))
    whisper = [k for k in metrics if DYNAMIC.fullmatch(k) and DYNAMIC.fullmatch(k).group(3) == "load"]
    if whisper:
        rows.append(t("perf_sum_whisper_load", lang).format(time=_duration(sum(metrics[k] for k in whisper)),
                                                            count=len(whisper)))
    if "ctx_changes" in metrics:
        rows.append(t("perf_sum_ctx_changes", lang).format(count=metrics["ctx_changes"]))
    return f"<p><strong>{_lines(rows)}</strong></p>" if rows else ""


def _handled(key):
    if key.startswith(('draft_', 'p_')):
        return True
    return (key in SPECIAL or bool(ML.fullmatch(key)) or key == "op_split" or bool(OP_KEY.fullmatch(key))
            or key.startswith(("trial_", "risk_")))


# Each entry: (key, allowed codes, counters per code). Counters are the worker's own
# registered uses; a missing counter means no recorded use, never an estimated effect.
TRIALS = (
    ("trial_defer", (1, 2), {1: (("deferred_primary", "primary_transferred"),),
                             2: (("deferred_primary", "primary_transferred"),)}),
    ("trial_unread", (1, 2, 3), {1: (("unread_reuse_verified",),),
                                  2: (("unread_reuse_verified",), ("unread_performed",)),
                                  3: (("unread_performed",),)}),
    ("trial_service", (1, 2, 3), {1: (("pair_align_reused",), ("pair_identify_reused",)),
                                  2: (("pair_align_reused",),), 3: (("pair_identify_reused",),)}),
    ("trial_prefix", (1, 2, 3), {1: (("trial_instructions",),), 2: (("text_prefix_reused",),),
                                  3: (("text_fixed_passages",),)}),
    ("trial_review", (1, 2), {1: (("trial_brief",),), 2: (("trial_source",),)}),
    ("trial_short", (1,), {1: (("trial_short_requested",), ("trial_short_changed",))}),
    ("trial_gap", (1,), {1: (("gap_index_hits",),)}),
)
TRIAL_EXTRA = ("trial_samples", "trial_anon_bytes", "trial_file_bytes", "trial_headroom_bytes",
               "trial_low_memory", "trial_gap_ms", "trial_brief_saved_chars")


def _trial_ms(value):
    return f"{value} ms" if value < 10_000 else _duration(value)


def _trial_row(key, codes, counters, metrics, partial, lang):
    name = t("perf_" + key, lang)
    code = metrics.get(key)
    if code is None:
        return f"{name}: {t('perf_trial_unknown_missing', lang)}"
    if code == 0:
        return f"{name}: {t('perf_trial_off', lang)}"
    if code not in codes:
        return f"{name}: {t('perf_trial_unknown_code', lang).format(code=code)}"
    mode = t(f"perf_{key}_{code}", lang)
    if partial:
        return f"{name}: {mode} · {t('perf_trial_unknown_partial', lang)}"
    found = []
    for alternatives in counters[code]:
        source = next((k for k in alternatives if metrics.get(k)), None)
        if source is not None and metrics[source]:
            found.append(t("perf_trial_count_" + source, lang).format(count=metrics[source]))
    if not found:
        return f"{name}: {mode} · {t('perf_trial_on_unused', lang)}"
    return f"{name}: {mode} · {', '.join(found)}"


def _trial_memory(metrics, partial, lang):
    rows = []
    samples = metrics.get("trial_samples")
    if not samples:
        return [t("perf_trial_mem_unknown", lang)]
    rows.append(t("perf_trial_samples", lang).format(count=samples))
    for key in ("trial_anon_bytes", "trial_file_bytes", "trial_headroom_bytes"):
        rows.append(f"{t('perf_' + key, lang)}: {_or_unknown(_bytes(metrics[key]) if key in metrics else None, lang)}")
    low = metrics.get("trial_low_memory")
    rows.append(t("perf_trial_low_memory_" + ("1" if low == 1 else "0" if low == 0 else "x"), lang))
    if "trial_gap_ms" in metrics:
        rows.append(f"{t('perf_trial_gap_ms', lang)}: {_trial_ms(metrics['trial_gap_ms'])}")
    if partial:
        rows.append(t("perf_trial_unknown_partial", lang))
    return rows


def _trial_attempt(attempt, lang):
    metrics = attempt["metrics"]
    keys = sorted(k for k in metrics if k.startswith("trial_"))
    if not keys:
        return ""
    head = escape(t("perf_attempt", lang).format(number=attempt["number"]))
    if metrics.get("trial_schema") != 1:
        raw = [f"{k}: {metrics[k]}" for k in keys]
        return ("<div class='doubtful-row perf-trial' style='overflow-wrap:anywhere'><p>"
                f"<strong>{head}</strong><br>{escape(t('perf_trial_schema_unknown', lang))}<br>"
                f"<small>{_lines(raw)}</small></p></div>")
    partial = bool(metrics.get("metrics_dropped"))
    rows = [_trial_row(key, codes, counters, metrics, partial, lang) for key, codes, counters in TRIALS]
    for key, count in (("reader_groups", "reader_hits"), ("label_groups", "labels_reordered"),
                       ("repair_batch", "batch_attempts")):
        if "trial_" + key in metrics:
            rows.append(_trial_row("trial_" + key, (1,), {1: (("trial_" + count,),)}, metrics, partial, lang))
    if metrics.get("trial_review") == 1 and "trial_brief_saved_chars" in metrics:
        rows.append(t("perf_trial_brief_saved_chars", lang).format(count=metrics["trial_brief_saved_chars"]))
    memory = _trial_memory(metrics, partial, lang)
    note = f"<br><small class='muted'>{escape(t('perf_trial_running', lang))}</small>" if attempt["outcome"] == "running" else ""
    return ("<div class='doubtful-row perf-trial' style='overflow-wrap:anywhere'><p>"
            f"<strong>{head}</strong>{note}<br>{_lines(rows)}<br>"
            f"<small class='muted'>{escape(t('perf_trial_memory', lang))}</small><br><small>{_lines(memory)}</small></p></div>")


def _risks(attempts, lang):
    blocks = []
    for attempt in attempts:
        metrics = attempt['metrics']
        if not any(k.startswith('risk_') for k in metrics):
            continue
        def count(name):
            return metrics.get('risk_'+name,'–')
        head = t('perf_attempt', lang).format(number=attempt['number'])
        lines = []
        if count('schema') == 1:
            for name, keys in (('windows', ('found','hints','selected','windows')),
                               ('evidence', ('open','inserted','open_fragments','conflicts')),
                               ('checks', ('reads','confirmed','unverified','rejected','misses')),
                               ('held', ('occupied','unknown','exhausted')),
                               ('split', ('split','uncertain','omitted'))):
                lines.append(t('perf_risk_'+name,lang).format(*(count(k) for k in keys)))
            for key in ('sv','en'):
                if not any(k.startswith('risk_'+key+'_') for k in metrics):
                    continue
                lines.append(t('perf_risk_export',lang).format(key.upper(), *(
                    count(key+'_'+k) for k in ('exported','missing','grammar','unresolved','display','balanced','short'))))
        if count('schema') != 1 or metrics.get('metrics_dropped'):
            lines.append(t('perf_risk_partial',lang))
        blocks.append(f"<div class='doubtful-row'><p><strong>{escape(head)}</strong><br>{_lines(lines)}</p></div>")
    if not blocks:
        return ''
    return f"<h2>{escape(t('perf_risk_heading',lang))}</h2>" + ''.join(blocks)


def _trials(attempts, lang):
    blocks = "".join(_trial_attempt(a, lang) for a in attempts)
    if not blocks:
        return ""
    return (f"<h2>{escape(t('perf_trial_heading', lang))}</h2>"
            f"<p class='muted'>{escape(t('perf_trial_intro', lang))}</p>" + blocks)


def _operation_rows(metrics):
    found = {}
    for key, value in metrics.items():
        match = OP_KEY.fullmatch(key)
        if not match:
            continue
        op, field, phase, phase_ms, model = match.groups()
        entry = found.setdefault(op, {"fields": {}, "phases": {}, "models": {}})
        if field:
            entry["fields"][field] = value
        elif phase:
            entry["phases"].setdefault(phase, {})["ms" if phase_ms else "calls"] = value
        else:
            entry["models"][model] = value
    return found


def _operation_card(op, entry, lang):
    f = entry["fields"]
    get = lambda name: f.get(name, 0)
    lines = [t("perf_ops_calls", lang).format(calls=get("calls"), completed=get("completed"),
                                              failed=get("failed"), cancelled=get("cancelled"))]
    if get("unsent"):
        lines.append(t("perf_ops_unsent", lang).format(count=f["unsent"]))
    if "requests" in f:
        lines.append(t("perf_ops_requests", lang).format(count=f["requests"]))
    if "ms" in f:
        lines.append(t("perf_ops_ms", lang).format(time=_duration(f["ms"])))
    if "service_ms" in f:
        lines.append(t("perf_ops_service_ms", lang).format(time=_duration(f["service_ms"])))
    if "audio_ms" in f:
        lines.append(t("perf_ops_audio", lang).format(
            audio=_duration(f["audio_ms"]), unique=_or_unknown(_duration(f.get("unique_audio_ms")), lang),
            repeated=_duration(get("repeat_audio_ms"))))
    if get("untracked_audio_ms"):
        lines.append(t("perf_ops_untracked", lang).format(time=_duration(f["untracked_audio_ms"])))
    if "cache" in f:
        lines.append(t("perf_ops_cache", lang).format(count=f["cache"]))
    if op == "review" and ("cache" in f or "calls" in f):
        lines.append(t("perf_ops_logical", lang).format(count=get("calls") + get("cache"), calls=get("calls"),
                                                        cache=get("cache")))
    places = [t("perf_ops_" + place, lang).format(count=f[place]) for place in ("worker", "service", "cloud")
              if f.get(place)]
    if places:
        lines.append(t("perf_ops_where", lang).format(places=", ".join(places)))
    if any(name in f for name in ("loads", "reuses", "load_ms")):
        lines.append(t("perf_ops_loads", lang).format(loads=get("loads"), time=_duration(get("load_ms")),
                                                      reused=get("reuses")))
    if get("load_unknown"):
        lines.append(t("perf_ops_load_unknown", lang).format(count=f["load_unknown"]))
    phases = [t("perf_ops_phase", lang).format(phase=_label("perf_phase_", phase, lang),
                                               calls=entry["phases"][phase].get("calls", 0),
                                               time=_or_unknown(_duration(entry["phases"][phase].get("ms")), lang))
              for phase in PHASES if phase in entry["phases"]]
    if phases:
        lines.append(t("perf_ops_phases", lang).format(phases="; ".join(phases)))
    models = [f"{_label('perf_model_', code, lang)} {count}" for code, count in sorted(entry["models"].items())]
    if models:
        lines.append(t("perf_ops_models", lang).format(models=", ".join(models)))
    return ("<div class='doubtful-row perf-operation' style='overflow-wrap:anywhere'><p>"
            f"<strong>{escape(t('perf_op_' + op, lang))}</strong><br>{_lines(lines)}</p></div>")


def _operations(attempt, lang):
    metrics = attempt["metrics"]
    split = metrics.get("op_split")
    found = _operation_rows(metrics)
    legacy = any(k in metrics for k in ("qwen", "qwen_ms")) or any(k.startswith("svc_") for k in metrics)
    if not split and not found:
        if not legacy:
            return ""
        return (f"<h2>{escape(t('perf_ops_heading', lang))}</h2>"
                f"<p class='muted'>{escape(t('perf_ops_legacy', lang))}</p>")
    body = (f"<h2>{escape(t('perf_ops_heading', lang))}</h2>"
            f"<p class='muted'>{escape(t('perf_ops_intro', lang))}</p>")
    if not split:
        body += f"<p class='muted'>{escape(t('perf_ops_unmarked', lang))}</p>"
    if metrics.get("metrics_dropped"):
        body += f"<p><strong>{escape(t('perf_ops_partial', lang))}</strong></p>"
    if not found:
        return body + f"<p class='muted'>{escape(t('perf_ops_none', lang))}</p>"
    body += "".join(_operation_card(op, found[op], lang) for op in OPERATIONS if op in found)
    notes = [t("perf_ops_no_sum", lang)]
    if "combined" in found or "unknown" in found:
        notes.append(t("perf_ops_combined_note", lang))
    return body + "".join(f"<p class='muted'>{escape(note)}</p>" for note in notes)


def _load_parts(attempt, lang):
    parts = []
    if "load" in attempt["phases"]:
        parts.append((t("perf_phase_load", lang), attempt["phases"]["load"]))
    metrics = attempt["metrics"]
    for key, model in SERIAL_PARTS:
        if key in metrics:
            name = (t("perf_model_" + model, lang) + " · " + t("perf_svc_load_ms", lang) if model
                    else t("perf_metric_llm_load_ms", lang))
            parts.append((name, metrics[key]))
    return parts


def _load_total(attempt, lang):
    parts = _load_parts(attempt, lang)
    if not parts:
        return ""
    listed = _lines(f"{name}: {_duration(ms)}" for name, ms in parts)
    if (attempt["metrics"].get("load_serial") == 1 and not attempt["metrics"].get("metrics_dropped")
            and (not attempt["elapsed_ms"] or sum(ms for _, ms in parts) <= attempt["elapsed_ms"])):
        total, elapsed = sum(ms for _, ms in parts), attempt["elapsed_ms"]
        share = f"{round(100 * total / elapsed)} %" if elapsed else t("perf_unknown", lang)
        head = t("perf_load_serial_total", lang).format(time=_duration(total), share=share)
        return (f"<p><strong>{escape(head)}</strong></p>"
                f"<p class='muted'>{escape(t('perf_load_serial_parts', lang))}</p><p>{listed}</p>")
    if len(parts) < 2:
        return ""
    return (f"<p class='muted'>{escape(t('perf_load_not_serial', lang))}</p><p>{listed}</p>")


def _ml_rows(metrics, lang):
    found = {}
    for key, value in metrics.items():
        match = ML.fullmatch(key)
        if match:
            found.setdefault(match.group(1), {})[match.group(2)] = value
    rows = []
    for model in ML_MODELS:
        fields = found.get(model)
        if not fields:
            continue
        name = t(ML_NAMES.get(model, "perf_ml_model_" + model), lang)
        items = []
        if model == 'gemma' and 'load_ms' in fields and 'starts' not in fields:
            items.append(t('perf_gemma_unverified', lang))
        for field in LOAD_FIELDS:
            if field in fields:
                value = _metric_value(field, fields[field])
                items.append(f"{t('perf_ml_' + field, lang)}: {value}")
        released = [f"{t('perf_ml_release_' + r, lang)} {fields['release_' + r]}"
                    for r in RELEASES if "release_" + r in fields]
        if released:
            items.append(t("perf_ml_released", lang).format(reasons=", ".join(released)))
        rows.append(
            "<div class='doubtful-row perf-model' style='overflow-wrap:anywhere'><p>"
            f"<strong>{escape(name)}</strong><br>{_lines(items)}</p></div>")
    return rows


def _model_loads(attempt, lang):
    rows = _ml_rows(attempt["metrics"], lang)
    total = _load_total(attempt, lang)
    lost = attempt["metrics"].get("events_dropped")
    missing = attempt["metrics"].get("metrics_dropped", 0)
    if not rows and not total and not lost and not missing:
        return ""
    body = f"<h2>{escape(t('perf_ml_heading', lang))}</h2>"
    if missing:
        body += f"<p>{escape(t('perf_missing_metrics', lang).format(count=missing))}</p>"
    if lost:
        body += f"<p class='muted'><strong>{escape(t('perf_events_dropped', lang).format(count=lost))}</strong></p>"
    if rows:
        body += f"<p class='muted'>{escape(t('perf_ml_intro', lang))}</p>" + "".join(rows)
    return body + total


def _final_parts(attempt, lang):
    phases, metrics = attempt["phases"], attempt["metrics"]
    parts = []
    for part, counts in FINAL:
        items = []
        if part in phases:
            items.append(f"{_label('perf_phase_', part, lang)} {_duration(phases[part])}")
        elif part == "compare" and "comparison_ms" in metrics:
            items.append(t('perf_comparison_measured', lang).format(time=_duration(metrics["comparison_ms"])))
        elif part == "compare" and "comparisons" in metrics:
            items.append(f"{t('perf_final_compare', lang)} ({t('perf_final_compare_time', lang)})")
        items += [f"{t('perf_metric_' + key, lang)} {metrics[key]}" for key in counts if key in metrics]
        if items:
            parts.append(items)
    return parts


def _final_wait(attempt, lang):
    parts = _final_parts(attempt, lang)
    if not parts:
        return ""
    body = (f"<h2>{escape(t('perf_final_heading', lang))}</h2>"
            f"<p class='muted'>{escape(t('perf_final_intro', lang))}</p>")
    if attempt["outcome"] == "running":
        body += f"<p><strong>{escape(t('perf_final_now', lang).format(phase=_label('perf_phase_', attempt['phase'], lang)))}</strong></p>"
    return body + f"<p>{_lines(' · '.join(items) for items in parts)}</p>"


def _drafts(metrics, lang):
    from translation_settings import FAULTS, STAGES, DECISIONS
    labels = {'first': FAULTS, 'last': FAULTS, 'first_stage': STAGES, 'last_stage': STAGES, 'decision': DECISIONS}
    sections = []
    for target in ('sv', 'en'):
        prefix = 'draft_' + target + '_'
        parts = []
        for key, value in sorted(metrics.items()):
            if not key.startswith(prefix):
                continue
            field = key[len(prefix):]
            if 'draft_' + field not in STRINGS:
                continue
            if field in ('first_status', 'status') and not value:
                continue
            if field in labels:
                codes = labels[field]
                value = t('draft_' + codes[value if 0 <= value < len(codes) else 0], lang)
            parts.append(escape(f"{t('draft_' + field,lang)} {value}"))
        if parts:
            sections.append(f"<p><strong>{target.upper()}</strong> " + ' · '.join(parts) + '</p>')
    if not sections:
        return ''
    return f"<h2>{escape(t('draft_title', lang))}</h2>" + ''.join(sections) + escape(t('draft_memory', lang) + ' ' + t('draft_baseline', lang))


def _models(attempt, lang):
    metrics = attempt["metrics"]
    body = f"<h2>{escape(t('perf_models_heading', lang))}</h2>"
    fixed = [f"{_label('perf_metric_', k, lang)}: {_metric_value(k, metrics[k])}" for k in METRICS if k in metrics]
    dynamic = [f"{_dynamic_label(k, lang)}: {_metric_value(k, metrics[k])}"
               for k in sorted((k for k in metrics if k not in METRICS and not _handled(k)), key=_dynamic_order)]
    if not metrics:
        body += f"<p class='muted'>{escape(t('perf_no_metrics', lang))}</p>"
    body += _summary(metrics, lang) + _drafts(metrics, lang)
    details = ratios(metrics, lang)
    if details:
        body += f'<p>{details}</p>'
    if fixed:
        body += f"<p>{_lines(fixed)}</p>"
    if dynamic:
        body += f"<p class='muted'>{escape(t('perf_per_model', lang))}</p><p>{_lines(dynamic)}</p>"
    events = attempt["events"]
    if events:
        lines = [f"{_duration(e['at_ms'])} · {_label('perf_phase_', e['phase'], lang)} · {_label('perf_event_', e['kind'], lang)}"
                 + (f" · {e['model']}" if e["model"] else "") + f" · {_duration(e['ms'])}" for e in events]
        body += (f"<p class='muted'>{escape(t('perf_events', lang).format(count=len(events)))}</p>"
                 f"<p><small>{_lines(lines)}</small></p>")
    return body


def _event_totals(attempt, lang):
    metrics = attempt.get('metrics', {})
    rows = []
    for phase in PHASES:
        count = metrics.get(f'events_{phase}_count')
        if not count:
            continue
        label = escape(_label('perf_phase_', phase, lang))
        ms = metrics.get(f'events_{phase}_ms')
        rows.append(f"<li>{label} · {count} · {_duration(ms) or '—'}</li>")
    if not rows:
        return ''
    title = 'Phase events and summed durations' if lang == 'en' else 'Händelser och summerad tid per fas'
    return f"<details><summary>{title}</summary><ul>{''.join(rows)}</ul></details>"


def _pressure(attempt, lang):
    """Integer codes only. No raw fields or external requests in this view."""
    m = attempt["metrics"]
    if not m.get('p_mode'):
        return ''
    sv = lang == 'sv'

    def label(a, b):
        return a if sv else b

    def phase(value):
        # The producer places the unknown enum at zero.
        codes = ('other',) + tuple(p for p in PHASES if p != 'other')
        return _label('perf_phase_', codes[value] if value < len(codes) else 'other', lang)

    unknown = t('perf_unknown', lang)
    remote = attempt['device'].startswith('cloud')
    title = label('Minnestryck och svarstid', 'Memory pressure and response time')
    rows = []
    for key, name in (
            ('host', label('Minst ledigt på hemmavärden', 'Least available on local host')),
            ('worker', label('Worker som mest', 'Worker peak')),
            ('remote', label('Minst ledigt på fjärrvärden', 'Least available on remote host')),
            ('engine', label('Delad molngrupp', 'Shared cloud group') if remote else label('Modellmotor', 'Model engine')),
            ('gpu', label('Minst ledigt VRAM', 'Least free VRAM'))):
        if (key == 'remote' and not remote) or (key == 'gpu' and attempt['device'] in ('cpu', 'cloud_cpu')):
            continue
        prefix = 'p_' + key
        value = m.get(prefix + '_bytes')
        row = name + ' · ' + (_bytes(value) if value is not None else unknown)
        if prefix + '_at_ms' in m:
            row += ' · +' + _trial_ms(m[prefix + '_at_ms']) + ' · ' + phase(m.get(prefix + '_phase', 0))
            if m.get(prefix + '_seq'):
                row += ' · #' + str(m[prefix + '_seq'])
        op = m.get(prefix + '_op', 0)
        operations = (('Okänt', 'Text', 'Taligenkänning', 'Språk', 'Tidsättning', 'Granskning',
                       'Blandat', 'Avlastning', 'Förladdning', 'GPU-kontroll', 'Hälsokontroll') if sv else
                      ('Unknown', 'Text', 'Speech recognition', 'Language', 'Alignment', 'Review',
                       'Mixed', 'Unload', 'Preload', 'Placement', 'Health check'))
        if 0 < op < len(operations):
            row += ' · ' + operations[op]
        rows.append(row)
    for key, name in (
            ('p_engine_limit_bytes', label('Gruppens minnestak', 'Group memory limit')),
            ('p_engine_anon_bytes', label('Anonymt vid toppen', 'Anonymous at peak')),
            ('p_engine_file_bytes', label('Filcache vid toppen', 'File cache at peak')),
            ('p_before_error_bytes', label('Gruppens senaste prov före första felet', 'Last group sample before first error')),
            ('p_after_error_bytes', label('Gruppens första prov efter felet', 'First group sample after error')),
            ('p_release_ms', label('Förebyggande avlastning', 'Preventive release')),
            ('p_reload_ms', label('Nästa laddning', 'Next load')),
            ('p_proposals', label('Föreslagna avlastningar', 'Proposed releases')),
            ('p_delta_max', label('Träffar i taket', 'Limit hits')),
            ('p_delta_oom', label('Minnesbrist i gruppen', 'Group OOM events')),
            ('p_delta_oom_kill', label('Processer dödade vid minnesbrist i gruppen', 'Group OOM kills')),
            ('p_unavailable', label('Missade mätningar', 'Samples unavailable')),
            ('p_gpu_missing', label('GPU-prov utan minnesuppgift', 'GPU samples without memory data')),
            ('p_maintenance', label('Underhållsanrop', 'Maintenance calls')),
            ('p_maintenance_failed', label('Misslyckade underhållsanrop', 'Failed maintenance calls')),
            ('p_stale', label('För gamla mätningar', 'Stale samples')),
            ('p_unmatched', label('Svar utan säker jämförelse', 'Unmatched responses'))):
        if key in m:
            rows.append(name + ' · ' + (_trial_ms(m[key]) if key.endswith('_ms') else _metric_value(key, m[key])))
    if 'p_gap_ms' in m:
        rows.append(label('Längsta mätlucka', 'Longest sampling gap') + ' · ' + _trial_ms(m['p_gap_ms'])
                    + ' · +' + _trial_ms(m.get('p_gap_start_ms', 0)) + ' · ' + phase(m.get('p_gap_from', 0))
                    + ' → ' + phase(m.get('p_gap_to', 0)))
    if 'p_long_ms' in m:
        rows.append(label('Längsta anrop', 'Longest call') + ' · #' + str(m.get('p_long_seq', 0))
                    + ' · ' + _trial_ms(m['p_long_ms']))
    if 'p_first_err_seq' in m:
        rows.append(label('Första och sista fel', 'First and last errors') + ' · #'
                    + str(m['p_first_err_seq']) + ' → #' + str(m.get('p_last_err_seq', m['p_first_err_seq'])))
        if 'p_first_err_ms' in m:
            rows.append(label('Första fel', 'First error') + ' · +' + _trial_ms(m['p_first_err_ms']))
            age = _trial_ms(m['p_error_age_ms']) if 'p_error_age_ms' in m else unknown
            rows.append(label('Föreprovets ålder', 'Pre-error sample age') + ' · ' + age)
    if 'p_baseline_ms' in m and 'p_window_ms' in m:
        kind = label('Taligenkänning', 'Speech recognition') if m.get('p_window_kind') else label('Text', 'Text')
        rows.append(kind + ' · ' + label('Median per grupp', 'Median per group') + ' · '
                    + _trial_ms(m['p_baseline_ms']) + ' → ' + _trial_ms(m['p_window_ms']))
        if m.get('p_provisional'):
            rows.append(label('Preliminär tid utan säker identitet eller arbetsmängd.', 'Provisional timing without verified identity or workload.'))
        if m.get('p_warning'):
            rows.append(label('Upprepad försämring av hastighet eller svarstid.', 'Repeated speed or latency degradation.'))
    verdicts = [
        label('Inget nytt ingrepp', 'No new intervention'),
        label('Mätläge, avlastning föreslagen', 'Report mode, release suggested'),
        label('Avlastning bekräftad', 'Release acknowledged'),
        label('Kapaciteten räcker inte för nästa laddning', 'Insufficient capacity for next load'),
        label('Avlastning ej bekräftad', 'Release unconfirmed'),
        label('Otillräckligt underlag för styrning', 'Insufficient evidence for action'),
        label('Säker gräns eller sparat svar saknas', 'Missing safe boundary or stored answer'),
        label('Omladdning saknar bekräftad marginal', 'Reload margin unconfirmed')]
    decision = m.get('p_action', 0)
    rows.append(verdicts[decision] if decision < len(verdicts) else unknown)
    rows.append(label('En minnesdipp visar inte vilken process som orsakade ett motorfel.',
                      'A memory dip does not identify the process responsible for an engine failure.'))
    return f'<h2>{escape(title)}</h2><p>{_lines(rows)}</p>'


def _cleanup(attempt, lang):
    metrics = attempt['metrics']
    note = t('draft_held', lang) if metrics.get('draft_local_held') else ''
    heading = 'draft_remote_cleanup' if metrics.get('draft_cloud_cleanup') else 'perf_cleanup_heading'
    return (_event_totals(attempt, lang) + f"<h2>{escape(t(heading, lang))}</h2>"
            f"<p>{escape(_label('perf_cleanup_', attempt['cleanup'], lang))} {escape(note)}</p>")


def render(report, job=None, lang="sv", now=None):
    if not isinstance(report, dict):
        return _missing(lang)
    now = now or datetime.now(timezone.utc)
    attempts = report["attempts"]
    last = attempts[-1]
    head = (f"<p class='muted'>{escape(t('perf_meta', lang).format(job=report['job_id'], version=report['version']))}</p>"
            + _db_status(job, lang)
            + f"<p>{escape(t('perf_snapshot', lang).format(outcome=_label('perf_outcome_', last['outcome'], lang), phase=_label('perf_phase_', last['phase'], lang), updated=_moment_text(last['updated_at'])))}</p>"
            + _freshness(last, job, now, lang))
    body = (_timing(attempts, lang) + _final_wait(last, lang) + _pressure(last, lang) + _memory(last, lang) + _attempts(attempts, lang)
            + _risks(attempts, lang) + _trials(attempts, lang) + _model_loads(last, lang) + _operations(last, lang) + _models(last, lang) + _cleanup(last, lang))
    if len(attempts) == 2:
        body += (f"<details><summary>{escape(t('perf_previous', lang))}</summary>"
                 + _timing(attempts[:1], lang) + _final_wait(attempts[0], lang) + _pressure(attempts[0], lang) + _memory(attempts[0], lang)
                 + _model_loads(attempts[0], lang) + _operations(attempts[0], lang) + _models(attempts[0], lang)
                 + _cleanup(attempts[0], lang) + "</details>")
    return _card(head + body + f"<p class='muted'>{escape(t('perf_offload_note', lang))}</p>", lang)
