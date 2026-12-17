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
METRICS = ("deferred_primary", "http_active_ms", "unique_audio_ms", "comparisons", "missing_spans", "missing_duration", "loads", "reuses", "unloads", "windows", "audio_ms", "repeated", "cache_hits", "map_hits", "calls",
           "http", "retries", "timeouts", "load_ms", "prompt_ms", "eval_ms", "eval_tokens", "review_rows",
           "unique_rows", "repairs", "qwen", "qwen_ms", "raw_ms", "srt_ms", "review_blocks", "http_ms", "reloads", "dispatch_ms",
           "llm_load_ms", "prompt_tokens", "ctx_changes", "ctx_raised", "ctx_requested", "ctx_effective",
           "llm_stops", "llm_truncated", "llm_errors", "whisper_switches", "llm_releases", "slow_releases", "untracked",
           "piano_loads",
           "piano_load_ms",
           "piano_timeouts",
           "written_cues",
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
# Values that are the latest observation, not a sum (shown as plain numbers).
LATEST = frozenset(("ctx_requested", "ctx_effective"))
# Dynamic keys written by ai/cpu_performance.stage(): <model>_<kind> and <model>_<phase>_ms.
MODELS = ("qwen", "nb_whisper", "large_v3", "large_v2", "swedish", "parakeet",
          "whisper_french", "whisper_italian", "whisper_german", "whisper_spanish", "kotoba_japanese", "whisper_danish", "whisper_russian", "whisper_hindi", "sensevoice_chinese", "qwen_tamil", "ctc_spanish_mx", "other")
KINDS = ("loads", "reloads")
DYNAMIC = re.compile(r"(%s)_(?:(%s)|(%s)_ms)" % ("|".join(MODELS), "|".join(KINDS), "|".join(PHASES)))
BREAKDOWN = re.compile(r"(%s)_(%s)_(load|decode)_ms" % ("|".join(MODELS), "|".join(PHASES)))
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
    if key.startswith("svc_") and key.endswith("_bytes"):
        return _bytes(value)
    return _duration(value) if key.endswith("_ms") and key not in LATEST else str(value)


def _dynamic_label(key, lang):
    for model in ('qwen', 'parakeet'):
        prefix = 'svc_' + model + '_'
        if key.startswith(prefix):
            return t('perf_model_' + model, lang) + ' · ' + _label('perf_svc_', key[len(prefix):], lang)
    if key.startswith('speed_'):
        return _label('perf_', key, lang)
    for model in MODELS:
        for unit in ('window_ms', 'audio_ms'):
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
        for k in ('windows', 'review_blocks', 'unique_rows', 'comparisons', 'repairs'):
            if k in a['metrics']:
                items.append(f"{t('perf_metric_' + k, lang)} {a['metrics'][k]}")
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


def _models(attempt, lang):
    metrics = attempt["metrics"]
    body = f"<h2>{escape(t('perf_models_heading', lang))}</h2>"
    fixed = [f"{_label('perf_metric_', k, lang)}: {_metric_value(k, metrics[k])}" for k in METRICS if k in metrics]
    dynamic = [f"{_dynamic_label(k, lang)}: {_metric_value(k, metrics[k])}"
               for k in sorted((k for k in metrics if k not in METRICS), key=_dynamic_order)]
    if not fixed and not dynamic:
        body += f"<p class='muted'>{escape(t('perf_no_metrics', lang))}</p>"
    body += _summary(metrics, lang)
    details = ratios(metrics, lang)
    if details:
        body += f'<p>{details}</p>'
    if fixed:
        body += f"<p>{_lines(fixed)}</p>"
    if dynamic:
        body += f"<p class='muted'>{escape(t('perf_per_model', lang))}</p><p>{_lines(dynamic)}</p>"
    events = attempt["events"]
    if events:
        lines = [f"{_duration(e['at_ms'])} · {_label('perf_phase_', e['phase'], lang)} · {e['kind']}"
                 + (f" · {e['model']}" if e["model"] else "") + f" · {_duration(e['ms'])}" for e in events]
        body += (f"<p class='muted'>{escape(t('perf_events', lang).format(count=len(events)))}</p>"
                 f"<p><small>{_lines(lines)}</small></p>")
    return body


def _cleanup(attempt, lang):
    return (f"<h2>{escape(t('perf_cleanup_heading', lang))}</h2>"
            f"<p>{escape(_label('perf_cleanup_', attempt['cleanup'], lang))}</p>")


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
    body = _timing(attempts, lang) + _memory(last, lang) + _attempts(attempts, lang) + _models(last, lang) + _cleanup(last, lang)
    if len(attempts) == 2:
        body += (f"<details><summary>{escape(t('perf_previous', lang))}</summary>"
                 + _timing(attempts[:1], lang) + _memory(attempts[0], lang) + _models(attempts[0], lang)
                 + _cleanup(attempts[0], lang) + "</details>")
    return _card(head + body + f"<p class='muted'>{escape(t('perf_offload_note', lang))}</p>", lang)
