import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat

LIMIT = 512 * 1024
SOURCE_LIMIT = 32 * 1024 * 1024
STATUSES = frozenset("""possible clear limited short overlap untestable baseline uncertain repeat
    neighbour review variant_no_extra variant_disagreement variant_candidate variant_uncertain
    variant_baseline variant_veto""".split())
META = set("""schema job_id instance created_at track wav_verified hashes models counts findings
    media_size_bytes media_mtime_ns""".split())
FIELDS = set("id srt side start end status reason alternatives signal context risk".split())
HASHES = set("source trace audio prepared exact matched matcher".split())


def check(ok, why):
    if not ok:
        raise ValueError(why)


def enabled():
    return (os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard'
            and os.getenv("SUBSYNQ_ACOUSTIC_REPORTS", "1") == "1")


def path(config, job_id):
    check(type(job_id) is int and job_id > 0, "invalid job")
    return Path(config)/"acoustic-reports"/f"job-{job_id}.json"


def available(config, job):
    if not enabled() or job.get("status") != "completed":
        return False
    try:
        p = path(config, job.get("id"))
        return not p.parent.is_symlink() and not p.is_symlink() and p.is_file()
    except (OSError, ValueError):
        return False


def selected(query, jobs, hidden):
    if not enabled() or not re.fullmatch(r"job=[1-9][0-9]{0,18}", query):
        return None
    number = int(query[4:])
    return next((job for job in jobs.values() if job["id"] == number
                 and number not in hidden and job["status"] == "completed"), None)


def bounded(file, limit):
    check(not file.parent.is_symlink(), "linked directory")
    fd = os.open(file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(fd)
        check(stat.S_ISREG(info.st_mode) and info.st_size <= limit, "invalid file")
        raw = f.read(limit+1)
        check(len(raw) <= limit, "too large")
        return raw


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sources(config, job):
    check(job["status"] == "completed", "not completed")
    media = Path(job["media_path"])
    check(any(media.resolve().is_relative_to(root) for root in ("/movies", "/tv", "/extra")),
          "unknown media root")
    info = media.stat()
    check(stat.S_ISREG(info.st_mode) and info.st_size == job["media_size_bytes"]
          and info.st_mtime_ns == job["media_mtime_ns"], "changed media")
    folder = Path(config)/"source-transcripts"
    name = f"job-{job['id']}"
    return (bounded(folder/(name+".json"), SOURCE_LIMIT),
            bounded(folder/(name+".asr-trace.json"), SOURCE_LIMIT))


def valid_text(value, size):
    return (isinstance(value, str) and 0 < len(value) <= size
            and all(c.isprintable() for c in value) and "/" not in value and "\\" not in value)


def validate(r):
    check(type(r) is dict and set(r) == META and type(r["schema"]) is int
          and r["schema"] == 1, "unknown schema")
    for field in ("job_id", "track", "media_size_bytes", "media_mtime_ns"):
        check(type(r[field]) is int and 0 <= r[field] < 2**63, "invalid identifier")
    check(r["job_id"] > 0 and type(r["wav_verified"]) is bool
          and valid_text(r["created_at"], 40) and valid_text(r["instance"], 64), "metadata")
    hashes = r["hashes"]
    check(isinstance(hashes, dict) and set(hashes) == HASHES
          and all(re.fullmatch("[a-f0-9]{64}", v) for v in hashes.values()), "hashes")
    check(isinstance(r["models"], list) and 2 <= len(r["models"]) <= 3
          and all(valid_text(v, 120) for v in r["models"]), "models")
    counts = r["counts"]
    check(isinstance(counts, dict) and counts.keys() <= STATUSES
          and all(type(n) is int and n > 0 for n in counts.values()), "counts")
    total = sum(counts.values())
    check(0 < total <= 200000 and not total % 2 and isinstance(r["findings"], list)
          and len(r["findings"]) <= total, "coverage")
    seen, remaining = set(), counts.copy()
    for x in r["findings"]:
        check(isinstance(x, dict) and set(x) == FIELDS | {"phrase"}
              and (valid_text(x["phrase"], 96) if x["context"] else x["phrase"] == "")
              and type(x["risk"]) is bool, "finding")
        check(type(x["id"]) is int and x["id"] >= 0 and type(x["srt"]) is int
              and 1 <= x["srt"] <= total//2 and x["side"] in ("left", "right"), "row")
        check(all(type(x[k]) in (int, float) and math.isfinite(x[k]) for k in ("start", "end"))
              and 0 <= x["start"] < x["end"], "time")
        key = (x["id"], x["side"])
        check(key not in seen and remaining.get(x["status"], 0) > 0, "duplicated finding")
        remaining[x["status"]] -= 1
        seen.add(key)
        check(x["signal"] in ("", "middle_variant_stable", "extension_spelling", "veto")
              and x["context"] in ("", "words", "length")
              and valid_text(x["reason"], 120) and isinstance(x["alternatives"], list)
              and len(x["alternatives"]) <= 12
              and all(valid_text(v, 96) for v in x["alternatives"]), "unbounded finding")
    check(all(k in ("limited", "overlap", "short", "untestable", "clear") or n == 0
              for k, n in remaining.items()), "missing findings")


def load(config, job, instance):
    if not enabled():
        return None
    try:
        raw = bounded(path(config, job["id"]), LIMIT)
    except FileNotFoundError:
        return None
    report = json.loads(raw.decode("utf-8"))
    validate(report)
    check(report["instance"] == instance and all(report[k] == job[key] for k, key in
          (("job_id", "id"), ("media_size_bytes", "media_size_bytes"),
           ("media_mtime_ns", "media_mtime_ns"))), "wrong job")
    check(job.get("audio_track") in (None, report["track"]), "wrong track")
    source, trace = sources(config, job)
    check(report["hashes"]["source"] == digest(source)
          and report["hashes"]["trace"] == digest(trace), "changed source")
    return report
