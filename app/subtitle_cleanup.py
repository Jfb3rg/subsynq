import contextlib
import hashlib
import json
import os
import re
import secrets
import shutil
import subtitle_publication as publication
import subtitle_trash
from subtitle_publication import locked
import tempfile
import threading
import time
from datetime import datetime
from html import escape
from pathlib import Path
from urllib.parse import urlencode

from i18n import STRINGS, t
from subtitle_layout import needs_relayout, parse_srt, relayout_srt
from library import SIDECAR_FLAGS, VIDEO_EXTENSIONS, _language_class
from subtitle_paths import isolated, preview_media_for_subtitle

PAGE_SIZE = 200
BATCH_ID = re.compile(r"\d{8}-\d{6}(?:-\d+)?")
KINDS = ("other", "ai", "all")
MAX_RETENTION_DAYS = 3650


def classify(name):
    """'ai' for SubSynq's own files (Film.ai.sv.srt, Film.sv.ai.srt), else 'other'."""
    tokens = name.lower()[:-len(".srt")].split(".")
    return "ai" if "ai" in tokens[1:] else "other"


# Tokens that may sit between a video's name and ".srt" besides the language: variants, SubSynq's ".ai" and SubSynq's ".preview" marker.
TARGET_FLAGS = SIDECAR_FLAGS | {"preview"}
# Scans whose duplicate keys use the full video identity carry this marker. Older cached scans compared names without the video's
# extension (MKV and MP4 with the same name looked like duplicates), so their duplicate counts are not trusted by the filter.
IDENTITY_VERSION = 2


def guess_language(name):
    tokens = name.lower()[:-len(".srt")].split(".")[1:]
    while tokens and tokens[-1] in TARGET_FLAGS:
        tokens.pop()
    return (_language_class(tokens[-1]) or "") if tokens else ""


def _matching_videos(srt_name, filenames):
    lowered = srt_name.lower()[:-len(".srt")]
    candidates = []
    for name in filenames:
        video = name.lower()
        if Path(video).suffix not in VIDEO_EXTENSIONS:
            continue
        for identity in (video, Path(video).stem):
            if lowered == identity or lowered.startswith(identity + "."):
                candidates.append((identity, name))
    if not candidates:
        return set(), []
    longest = max(len(identity) for identity, _ in candidates)
    owners = {name for identity, name in candidates if len(identity) == longest}
    tokens = lowered[longest:].strip(".").split(".") if len(lowered) > longest else []
    return owners, tokens


def ambiguous_subtitle(name, filenames):
    owners, tokens = _matching_videos(name, filenames)
    return len(owners) > 1 or len({_language_class(token) for token in tokens} - {None}) > 1


def video_identity(srt_name, filenames):
    owners, tokens = _matching_videos(srt_name, filenames)
    if len(owners) != 1:
        return None
    languages = {_language_class(token) for token in tokens} - {None}
    if len(languages) != 1 or not all(_language_class(token) or token in TARGET_FLAGS for token in tokens):
        return None
    return owners.pop(), tokens


def duplicate_key(srt_name, directory, filenames):
    found = video_identity(srt_name, filenames)
    if not found:
        return ""
    video, tokens = found
    language = ({_language_class(token) for token in tokens} - {None}).pop()
    flags = sorted(token for token in tokens if token in TARGET_FLAGS - {"ai"})
    return "|".join([str(directory), video.lower(), language, ",".join(flags)])


def has_video_sibling(srt_name, filenames):
    """True when a video in the same folder is named like this subtitle's start."""
    lowered = srt_name.lower()[:-len(".srt")]
    for name in filenames:
        path = Path(name)
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        stem = path.stem.lower()
        if lowered == stem or lowered.startswith(stem + "."):
            return True
    return False


CUE_TIMING = re.compile(r"\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}\s*-->\s*\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}")
MOJIBAKE = re.compile("Ã[¥¤¶…„–©¼]")
MAX_INSPECT_BYTES = 400_000


def inspect_srt(path):
    """Reason codes (see cleanup_problem_* in i18n.py) for why a subtitle file looks broken (empty list = looks fine)."""
    try:
        with open(path, "rb") as handle:
            raw = handle.read(MAX_INSPECT_BYTES)
    except OSError:
        return ["unreadable"]
    if not raw.strip():
        return ["empty"]
    problems = []
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("utf-8-sig", errors="replace")
        problems.append("bad_encoding")
    else:
        if len(MOJIBAKE.findall(text)) >= 2:
            problems.append("mojibake")
    if not CUE_TIMING.search(text):
        problems.append("no_cues")
    elif not any(re.search(r"[^\W\d_]", line) and not CUE_TIMING.search(line) for line in text.splitlines()):
        problems.append("empty_cues")
    return problems


def scan_srt(roots):
    """Walk the media roots (without following symlinks) and describe every .srt."""
    items = []
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for directory, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if not Path(directory, d).is_symlink())
            for filename in sorted(files):
                if not filename.lower().endswith(".srt"):
                    continue
                path = Path(directory, filename)
                if path.is_symlink():
                    continue
                if isolated() and preview_media_for_subtitle(path) is None:
                    continue
                try:
                    info = path.stat()
                except OSError:
                    continue
                items.append({
                    "path": str(path), "root": str(root), "rel": str(path.relative_to(root)),
                    "name": filename, "size": info.st_size, "mtime": info.st_mtime,
                    "kind": classify(filename), "lang": guess_language(filename),
                    "orphan": False if isolated() else not has_video_sibling(filename, files),
                    "problems": inspect_srt(path),
                    "rewrap": needs_rewrap(path) if is_subsynq_subtitle(filename) else False,
                    "dup_key": duplicate_key(filename, directory, files),
                    "identity": IDENTITY_VERSION, "ambiguous": ambiguous_subtitle(filename, files),
                })
    group_sizes = {}
    for item in items:
        if item["dup_key"]:
            group_sizes[item["dup_key"]] = group_sizes.get(item["dup_key"], 0) + 1
    for item in items:
        item["dups"] = max(0, group_sizes.get(item["dup_key"], 0) - 1) if item["dup_key"] else 0
    return items


def write_atomically(target, text, *, durable=False):
    target = Path(target)
    descriptor, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            if durable:
                handle.flush()
                os.fsync(handle.fileno())
        os.chmod(name, 0o644)       # mkstemp creates 0600; the saved file stays readable like a normally created one
        os.replace(name, target)
        if durable:
            publication._sync_parent(target)
    except BaseException:
        try:
            os.unlink(name)
        except OSError:
            pass
        raise


def save_scan(config, items, now=None):
    write_atomically(Path(config) / "cleanup-scan.json", json.dumps({"scanned_at": now or time.time(), "items": items}))


SCAN_LOCK = threading.Lock()


def scan_running():
    return SCAN_LOCK.locked()


def scan_if_needed(config, roots, jobs, requested):
    """Scan the subtitle folders and save the result, but only ONE scan at a time. A scan of a big library takes tens of seconds
    (the Unraid log: 40-50 s with eight at once, 8 s alone), so a click that arrives meanwhile waits for the running scan and shares
    its result instead of starting another one that slows both down. `requested` is when the click came in; a saved scan that
    finished after that already answers it. Returns True when this call did the scanning."""
    with SCAN_LOCK:
        finished = load_scan(config)["scanned_at"]
        if finished is not None and finished >= requested:
            return False
        save_scan(config, mark_stale(scan_srt(roots), jobs))
        return True


def load_scan(config):
    try:
        data = json.loads((Path(config) / "cleanup-scan.json").read_text(encoding="utf-8"))
        return {"scanned_at": data.get("scanned_at"), "items": list(data.get("items", []))}
    except (OSError, ValueError):
        return {"scanned_at": None, "items": []}


def parse_filters(query):
    """Normalise raw query/form values (each a list, like parse_qs) into filters."""
    kind = query.get("kind", ["other"])[0]
    try:
        older = max(0, int(query.get("older", ["0"])[0] or 0))
    except ValueError:
        older = 0
    return {
        "kind": kind if kind in KINDS else "other",
        "orphan": query.get("orphan", [""])[0] == "1",
        "stale": query.get("stale", [""])[0] == "1",
        "broken": query.get("broken", [""])[0] == "1",
        "dupes": query.get("dupes", [""])[0] == "1",
        "older": older,
        "q": query.get("q", [""])[0].strip()[:100],
    }


def filter_query(filters):
    """The filters as plain URL/form parameters (unchecked boxes are left out)."""
    params = {"kind": filters["kind"], "older": filters["older"], "q": filters["q"]}
    if filters["orphan"]:
        params["orphan"] = "1"
    if filters["stale"]:
        params["stale"] = "1"
    if filters["broken"]:
        params["broken"] = "1"
    if filters["dupes"]:
        params["dupes"] = "1"
    return params


def save_filters(config, filters):
    """Remember the last-used filters so a reload or the menu link keeps them."""
    write_atomically(Path(config) / "cleanup-filters.json", json.dumps(filter_query(filters)))


def load_filters(config):
    try:
        saved = json.loads((Path(config) / "cleanup-filters.json").read_text(encoding="utf-8"))
        return parse_filters({str(key): [str(value)] for key, value in saved.items()})
    except (OSError, ValueError, AttributeError):
        return parse_filters({})


AI_NAME_SUFFIX =re.compile(r"\.(?:ai\.[a-z]{2,3}|[a-z]{2,3}\.ai)$", re.IGNORECASE)


def mark_stale(items, jobs):
    by_stem = {}
    for media_path, job in jobs.items():
        by_stem.setdefault(str(Path(media_path).with_suffix("")), []).append(job)
    for item in items:
        item["stale"] = False
        if item["kind"] != "ai" or item.get("ambiguous"):
            continue
        stem = AI_NAME_SUFFIX.sub("", item["name"][:-len(".srt")])
        if isolated():
            media = preview_media_for_subtitle(item['path'])
            job = jobs.get(str(media)) if media else None
        else:

            owners = by_stem.get(str(Path(item["path"]).parent / stem), [])
            job = owners[0] if len(owners) == 1 else None
        if (not job or job.get("status") != "completed"
                or job.get("media_size_bytes") is None or job.get("media_mtime_ns") is None):
            continue
        try:
            info = Path(job["media_path"]).stat()
        except OSError:
            continue
        item["stale"] = (info.st_size != job["media_size_bytes"]
                         or info.st_mtime_ns != job["media_mtime_ns"])
    return items


def apply_filters(items, filters, now=None):
    now = now or time.time()
    needle = filters["q"].lower()
    result = []
    for item in items:
        if item.get("ambiguous"):
            continue
        # "Videon bytt", "trasig" and "dubblett" are problem filters: when any is
        # ticked the item must match every ticked one and the type filter is ignored
        # (the stale check only matches SubSynq's own files, which the default
        # "other" type would otherwise hide; duplicates are often one of each).
        if filters["stale"] or filters["broken"] or filters["dupes"]:
            if filters["stale"] and not item.get("stale"):
                continue
            if filters["broken"] and not item.get("problems"):
                continue
            if filters["dupes"] and (not item.get("dups") or item.get("identity") != IDENTITY_VERSION):
                continue
        elif filters["kind"] != "all" and item["kind"] != filters["kind"]:
            continue
        if filters["orphan"] and not item["orphan"]:
            continue
        if filters["older"] and now - item["mtime"] < filters["older"] * 86400:
            continue
        if needle and needle not in item["rel"].lower():
            continue
        result.append(item)
    if filters["dupes"]:
        # Keep each group of duplicates together so the extra copies sit side by side.
        result.sort(key=lambda item: (item.get("dup_key", ""), item["name"].lower()))
    return result


def checked_path(path, roots):
    """Return (Path, root) for a real .srt below a media root, else raise ValueError."""
    candidate = Path(path)
    if candidate.suffix.lower() != ".srt" or candidate.is_symlink() or not candidate.is_file():
        raise ValueError("Inte en vanlig .srt-fil")
    if isolated() and preview_media_for_subtitle(candidate) is None:
        raise ValueError('SubSynq får endast hantera sina egna separat undertexter.')
    resolved = candidate.resolve()
    for root in roots:
        resolved_root = Path(root).resolve()
        if resolved.is_relative_to(resolved_root) and resolved != resolved_root:
            return resolved, resolved_root
    raise ValueError("Filen ligger utanför mediamapparna")


def _new_batch(trash_dir, now):
    stamp = datetime.fromtimestamp(now or time.time()).strftime("%Y%m%d-%H%M%S")
    batch_id, counter = stamp, 0
    while (trash_dir / batch_id).exists():
        counter += 1
        batch_id = f"{stamp}-{counter}"
    return batch_id, trash_dir / batch_id


def _checked_target(path, roots):
    source, root = checked_path(path, roots)
    if ambiguous_subtitle(source.name, os.listdir(source.parent)):
        raise ValueError("Undertextens video eller målspråk är tvetydigt.")
    return source, root


def _plan_entry(batch, source, root, **extra):
    return {"original": str(source), "trashed": str(batch / root.name / source.relative_to(root)),
            "size": source.stat().st_size, "sha256": publication.digest(source), "identity": subtitle_trash.identity(source),
            "held": str(source.with_name(f".subsynq-{secrets.token_hex(16)}.held")), **extra}


def trash_files(paths, roots, trash_dir, now=None):
    with subtitle_trash.guard(trash_dir) as trash_dir:
        subtitle_trash.settle(trash_dir)
        batch_id, batch = _new_batch(trash_dir, now)
        plan, moved, failed = [], [], []
        for path in dict.fromkeys(paths):
            try:
                source, root = _checked_target(path, roots)
                with locked(source.parent):
                    plan.append((path, _plan_entry(batch, source, root)))
            except (ValueError, OSError) as error:
                failed.append((str(path), str(error)))
        if not plan:
            return batch_id, 0, failed
        batch.mkdir()
        subtitle_trash.write_manifest(batch, [entry for _, entry in plan], state="moving")
        unclear = False
        for path, entry in plan:
            source, destination = Path(entry["original"]), Path(entry["trashed"])
            try:
                with locked(source.parent):
                    _checked_target(path, roots)
                    if subtitle_trash.identity(source) != entry["identity"]:
                        raise ValueError("Undertexten har ändrats. Den är kvar på sin plats.")
                    subtitle_trash.store(source, destination, entry["sha256"], batch)
                    subtitle_trash.remove_original(source, Path(entry["held"]), entry["sha256"])
                moved.append(entry)
            except (ValueError, OSError) as error:
                failed.append((str(path), str(error)))
                try:
                    if subtitle_trash.settle_entry(entry):
                        moved.append(entry)
                except (ValueError, OSError):
                    unclear = True
        if unclear:
            return batch_id, len(moved), failed
        if moved:
            subtitle_trash.write_manifest(batch, moved)
        else:
            subtitle_trash.discard(batch)
        return batch_id, len(moved), failed


# SubSynq names its own subtitles Film.ai.sv.srt (Film.sv.ai.srt in older versions). classify() calls every name with an "ai" token "ai", which
# also takes other tools' files (Film.subgen.large-v3.ai.eng.srt, Film.sv.ai.gpt-5.4-mini.srt): 244 of 260 files the first rewrap changed on a
# real library were such files. Only SubSynq's own names are laid out.
_OWN_AI_NAME = re.compile(r"\.(?:ai\.(?:sv|en)|(?:sv|en)\.ai)\.srt$", re.IGNORECASE)


def is_subsynq_subtitle(name):
    """The name has SubSynq's own ending (Film.ai.sv.srt, Film.ai.en.srt, older Film.sv.ai.srt)."""
    return bool(_OWN_AI_NAME.search(str(name)))


def written_by_subsynq(path):
    """SubSynq's ending AND the video it was written for right beside it: SubSynq writes <video name>.ai.sv.srt, so the name without the
    ending is the video's own name (Film.subgen.large-v3.ai.sv.srt has no video called Film.subgen.large-v3 beside it)."""
    path = Path(path)
    if isolated():
        return preview_media_for_subtitle(path) is not None
    if not is_subsynq_subtitle(path.name):
        return False
    stem = _OWN_AI_NAME.sub("", path.name)
    return any((path.parent / f"{stem}{extension}").is_file() for extension in VIDEO_EXTENSIONS)


def needs_rewrap(path):
    """A SubSynq subtitle beside its video that "Bryt om långa rader" would change; False for any other file or one that cannot be read."""
    try:
        return written_by_subsynq(path) and needs_relayout(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError):
        return False


def rewrap_count(items):
    """How many listed subtitles the button would change (the scan's "rewrap"; an older scan without it is checked now)."""
    return sum(1 for item in items if (item["rewrap"] if "rewrap" in item else needs_rewrap(item.get("path", ""))))


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rewrap_files(paths, roots, trash_dir, now=None):
    with subtitle_trash.guard(trash_dir) as trash_dir:
        subtitle_trash.settle(trash_dir)
        batch_id, batch = _new_batch(trash_dir, now)
        changed, unchanged, failed, entries = 0, 0, [], []
        for path in dict.fromkeys(paths):
            try:
                source, root = checked_path(path, roots)
                with locked(source.parent):
                    source, root = _checked_target(path, roots)
                    if not written_by_subsynq(source):
                        raise ValueError("Bara SubSynqs egna undertexter (bredvid sin video) formas om")
                    before = publication.read_file(source)
                    text = before.decode("utf-8-sig")
                    if parse_srt(text) is None:
                        raise ValueError("Filen kunde inte läsas som SRT; den lämnades orörd")
                    laid_out = relayout_srt(text)
                    if laid_out is None:
                        unchanged += 1
                        continue
                    # The original is safe and listed before the visible file changes.
                    entry = _plan_entry(batch, source, root, rewrapped=True, written_sha=_sha(laid_out))
                    entry.pop("held")
                    if entry["sha256"] != hashlib.sha256(before).hexdigest():
                        raise ValueError("Undertexten ändrades. Den lämnades orörd.")
                    batch.mkdir(exist_ok=True)
                    subtitle_trash.write_manifest(batch, entries + [entry], state="copying")
                    subtitle_trash.store(source, Path(entry["trashed"]), entry["sha256"], batch)
                    state = {}

                    def journal(exchange=None):
                        state.clear()
                        state.update(entry, **({"exchange": exchange} if exchange else {}))
                        subtitle_trash.write_manifest(batch, entries + [dict(state)])
                    try:
                        _journaled_exchange(source, laid_out.encode("utf-8"), entry["sha256"], entry, journal)
                    except (ValueError, OSError):
                        if state.get("exchange"):
                            entries.append(dict(state))      # still open: settled later, and never emptied before that
                        elif publication._present(source) and publication.digest(source) == entry["sha256"]:
                            Path(entry["trashed"]).unlink(missing_ok=True)
                            subtitle_trash.write_manifest(batch, entries)
                        else:
                            entries.append(entry)
                        raise
                    entries.append(entry)
                    changed += 1
            except (ValueError, OSError, UnicodeDecodeError) as error:
                failed.append((str(path), str(error)))
        if not entries and batch.exists():
            subtitle_trash.discard(batch)
        return batch_id, changed, unchanged, failed


def _journaled_exchange(target, content, expected_sha, entry, journal):
    temporary = subtitle_trash.restore_name(entry)
    if publication._present(temporary) or publication._present(subtitle_trash.exchange_folder(entry)):
        journal()
        raise ValueError(f"En okänd arbetsfil finns kvar och bevaras: {temporary.name}")
    exchange = {"old": expected_sha, "new": hashlib.sha256(content).hexdigest(),
                "prior_inode": target.lstat().st_ino}
    journal(exchange)

    def created(inode):
        exchange["working_inode"] = inode
        journal(exchange)

    try:
        _exchange(target, content, expected_sha, temporary, created, entry)
    except (ValueError, OSError) as exc:
        if isinstance(exc, FileExistsError) and "working_inode" not in exchange:
            # Lost the O_EXCL race. Never examine or unlink the winner as ours.
            journal()
            raise
        with contextlib.suppress(ValueError, OSError):
            subtitle_trash.settle_exchange(dict(entry, exchange=exchange))
            journal()
        raise
    journal()


def _exchange(target, content, expected_sha, temporary, created=None, entry=None):
    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        inode = os.fstat(fd).st_ino
        if created:
            created(inode)
        handle.write(content)
        os.fchmod(fd, target.stat().st_mode & 0o777)
        handle.flush()
        os.fsync(fd)
    if temporary.lstat().st_ino != inode or temporary.is_symlink():
        raise ValueError("Arbetsfilen byttes under skrivningen.")
    try:
        publication._swap(temporary, target, True)
    except OSError:
        if (not publication._present(temporary.with_suffix(".swap"))
                and publication._present(temporary) and temporary.lstat().st_ino == inode
                and publication.digest(temporary) == hashlib.sha256(content).hexdigest()):
            temporary.unlink()
        raise
    if entry and not subtitle_trash.identified(entry):
        raise ValueError("Säkerhetskopian ändrades under filbytet. Båda versionerna bevaras.")
    if publication.digest(temporary) != expected_sha:
        publication._swap(temporary, target, True)
        if (not temporary.is_symlink() and temporary.lstat().st_ino == inode
                and publication.digest(temporary) == hashlib.sha256(content).hexdigest()):
            temporary.unlink()
        raise ValueError("Undertexten ändrades samtidigt. Den senaste versionen är kvar.")
    temporary.unlink()
    publication._sync_parent(target)


def _manifest_files(batch):
    data = subtitle_trash.read_manifest(batch)
    return data["files"] if data else []


def list_trash(trash_dir):
    batches = []
    trash_dir = Path(trash_dir)
    if not trash_dir.is_dir():
        return batches
    for batch in sorted(trash_dir.iterdir(), reverse=True):
        if not BATCH_ID.fullmatch(batch.name) or batch.is_symlink():
            continue
        files = _manifest_files(batch)
        if files:
            batches.append({"id": batch.name, "count": len(files),
                            "size": sum(entry.get("size", 0) for entry in files)})
        elif batch.is_dir() and subtitle_trash.protected(batch):
            # Files without a valid manifest cannot be identified. They are shown but never emptied.
            batches.append({"id": batch.name, "count": 0, "size": 0, "protected": True})
    return batches


def restore_batch(batch_id, roots, trash_dir):
    """Put a batch back where it came from; never overwrites an existing file."""
    if not BATCH_ID.fullmatch(batch_id):
        raise ValueError("Okänd papperskorgsomgång")
    with subtitle_trash.guard(trash_dir) as trash_dir:
        subtitle_trash.settle(trash_dir)
        batch = trash_dir / batch_id
        data = subtitle_trash.read_manifest(batch)
        if data is None:
            return 0, [(batch_id, "Omgången saknar giltigt manifest och är skyddad.")] if batch.is_dir() else []
        restored, skipped, remaining = 0, [], []
        files = list(subtitle_trash.upgrade(batch, data)["files"])
        state = {"state": data["state"]} if data.get("state") else {}
        for position, entry in enumerate(files):
            def journal(exchange=None):
                files[position] = dict(entry, **({"exchange": exchange} if exchange else {}))
                subtitle_trash.write_manifest(batch, files, **state)
            try:
                if entry.get("exchange"):
                    raise ValueError("Ett avbrutet filbyte väntar på avstämning. Alla versioner bevaras.")
                _restore_entry(entry, batch, roots, journal)
                restored += 1
            except (ValueError, OSError) as error:
                skipped.append((str(entry["original"]), str(error)))
                remaining.append(files[position])
        if remaining:
            subtitle_trash.write_manifest(batch, remaining, **state)
        else:
            subtitle_trash.discard(batch)
        return restored, skipped


def _restore_entry(entry, batch, roots, journal):
    original, trashed = Path(entry["original"]), Path(entry["trashed"])
    if not trashed.resolve().is_relative_to(batch.resolve()):
        raise ValueError("Ogiltig sökväg i papperskorgen")
    if not any(original.resolve().is_relative_to(Path(root).resolve()) for root in roots):
        raise ValueError("Ursprungsmappen ligger utanför mediamapparna")
    if isolated() and preview_media_for_subtitle(original) is None:
        raise ValueError('SubSynq får endast återställa sina egna separat undertexter.')
    if not subtitle_trash.identified(entry):

        # durable exchange but not yet rewritten the manifest.
        if (entry.get("sha256") and not publication._present(trashed)
                and original.parent.is_dir()):
            with locked(original.parent):
                if publication._present(original) and publication.digest(original) == entry["sha256"]:
                    return
        raise ValueError("Filen i papperskorgen saknas eller avviker. Den bevaras.")
    original.parent.mkdir(parents=True, exist_ok=True)
    temporary = subtitle_trash.restore_name(entry)
    sha = publication.digest(trashed)
    with locked(original.parent):
        if publication._present(temporary) and ((entry.get("rewrapped") and publication._present(original))
                                                or not _own_leftover(temporary, entry, sha)):
            raise ValueError(f"En okänd arbetsfil finns kvar och bevaras: {temporary.name}")
        temporary.unlink(missing_ok=True)
        if publication._present(original):
            if publication.digest(original) == sha:
                pass      # an interrupted restore had already put the same text back
            elif entry.get("rewrapped"):
                # The file there is the one rewrap_files wrote: put the original back only if nobody has changed it since.
                current = publication.read_file(original)
                if _sha(current.decode("utf-8-sig")) != entry.get("written_sha"):
                    raise ValueError("Filen har ändrats efter omformningen; originalet ligger kvar i papperskorgen")
                _journaled_exchange(original, publication.read_file(trashed), hashlib.sha256(current).hexdigest(), entry, journal)
                shutil.copystat(trashed, original, follow_symlinks=False)
            else:
                raise ValueError("Det finns redan en fil på den platsen")
        else:

            subtitle_trash.store(trashed, temporary, sha)
            publication._swap(temporary, original, False)
            publication._sync_parent(original)
        trashed.unlink()


def _own_leftover(temporary, entry, sha):
    try:
        content = publication.read_file(temporary)
        return hashlib.sha256(content).hexdigest() == sha or _sha(content.decode("utf-8-sig")) == entry.get("written_sha")
    except (OSError, ValueError):
        return False


def settle_trash(trash_dir):
    if not Path(trash_dir).is_dir():
        return []
    with subtitle_trash.guard(trash_dir) as folder:
        return subtitle_trash.settle(folder)


def _empty(trash_dir, chosen):
    removed = 0
    if not Path(trash_dir).is_dir():
        return removed
    with subtitle_trash.guard(trash_dir) as folder:
        subtitle_trash.settle(folder)
        for batch in sorted(folder.iterdir()):
            if BATCH_ID.fullmatch(batch.name) and batch.is_dir() and not batch.is_symlink() and chosen(batch):
                removed += subtitle_trash.empty_batch(batch)
    return removed


def empty_trash(trash_dir):
    return _empty(trash_dir, lambda batch: True)


def batch_time(batch_id):
    """When a trash batch was made, from its id (YYYYmmdd-HHMMSS[-n]) in local time."""
    return datetime.strptime(batch_id[:15], "%Y%m%d-%H%M%S").timestamp()


def load_retention(config):
    """Days a trash batch is kept before it is emptied automatically; 0 means never."""
    try:
        days = int(json.loads((Path(config) / "cleanup-settings.json").read_text(encoding="utf-8"))["trash_days"])
        return min(max(days, 0), MAX_RETENTION_DAYS)
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def save_retention(config, days):
    days = min(max(int(days), 0), MAX_RETENTION_DAYS)
    write_atomically(Path(config) / "cleanup-settings.json", json.dumps({"trash_days": days}))
    return days


def purge_old(trash_dir, days, now=None):
    if days <= 0:
        return 0
    cutoff = (now or time.time()) - days * 86400

    def old(batch):
        try:
            return batch_time(batch.name) < cutoff
        except ValueError:
            return False
    return _empty(trash_dir, old)


def preview_text(path, roots, limit=6000):
    source, _root = checked_path(path, roots)
    with source.open(encoding="utf-8-sig", errors="replace") as handle:
        return handle.read(limit)


def format_size(size):
    return f"{size / 1024:.1f} kB" if size < 1024 ** 2 else f"{size / 1024 ** 2:.1f} MB"


def render_cleanup_content(scan, filters, trash_batches, token, notice="", page=1, now=None,
                           retention_days=0, lang="sv", scanning=False):
    def T(key, **values):
        return t(key, lang).format(**values)

    now = now or time.time()
    matches = apply_filters(scan["items"], filters, now)
    total_pages = max(1, -(-len(matches) // PAGE_SIZE))
    page = min(max(1, page), total_pages)
    shown = matches[(page - 1) * PAGE_SIZE:page * PAGE_SIZE]
    counts = {kind: sum(1 for item in scan["items"] if item["kind"] == kind) for kind in ("other", "ai")}
    scanned = (datetime.fromtimestamp(scan["scanned_at"]).strftime("%Y-%m-%d %H:%M:%S")
               if scan["scanned_at"] else T("cleanup_no_scan_yet"))
    filter_params = filter_query(filters)
    stale_count = sum(1 for item in scan["items"] if item.get("stale"))
    broken_count = sum(1 for item in scan["items"] if item.get("problems"))
    dupes_count = sum(1 for item in scan["items"] if item.get("dups"))

    def option(value, label):
        selected = " selected" if filters["kind"] == value else ""
        return f"<option value='{value}'{selected}>{escape(label)}</option>"

    def problem_label(code):
        # Older cached scans stored the Swedish text itself; show those as they are.
        key = f"cleanup_problem_{code}"
        return t(key, lang) if key in STRINGS else code

    hidden_filters = "".join(
        f"<input type='hidden' name='{name}' value='{escape(str(value), quote=True)}'>"
        for name, value in filter_params.items())
    notice_html = f"<p class='success' role='status'>{escape(notice)}</p>" if notice else ""
    # Shown at once when "Rescan" is clicked (index.html) and from the server while a scan is running, e.g. after a reload.
    scan_note_html = (f"<p class='scan-note' role='status' data-scan-note{'' if scanning else ' hidden'}>"
                      f"<span class='scan-pulse' aria-hidden='true'>●</span> {escape(T('cleanup_scanning'))}</p>")
    filter_form = (
        "<form action='/cleanup' method='get' class='cleanup-filters'>"
        f"<label>{escape(T('cleanup_filter_type'))} <select name='kind'>"
        f"{option('other', T('cleanup_type_other'))}{option('ai', T('cleanup_type_ai'))}"
        f"{option('all', T('cleanup_type_all'))}</select></label> "
        f"<label><input type='checkbox' name='orphan' value='1'{' checked' if filters['orphan'] else ''}> "
        f"{escape(T('cleanup_orphan'))}</label> "
        f"<label><input type='checkbox' name='stale' value='1'{' checked' if filters['stale'] else ''}> "
        f"{escape(T('cleanup_stale', n=stale_count))}</label> "
        f"<label><input type='checkbox' name='broken' value='1'{' checked' if filters['broken'] else ''}> "
        f"{escape(T('cleanup_broken', n=broken_count))}</label> "
        f"<label><input type='checkbox' name='dupes' value='1'{' checked' if filters['dupes'] else ''}> "
        f"{escape(T('cleanup_dupes', n=dupes_count))}</label> "
        f"<label>{escape(T('cleanup_older_than'))} <input type='number' name='older' min='0' "
        f"value='{filters['older']}' style='width:80px'> {escape(T('cleanup_days'))}</label> "
        f"<label>{escape(T('cleanup_search'))} <input type='text' name='q' "
        f"value='{escape(filters['q'], quote=True)}' style='width:180px'></label> "
        f"<button type='submit' class='small-button'>{escape(T('cleanup_filter_btn'))}</button> "
        f"<button type='submit' name='scan' value='1' class='small-button'>"
        f"{escape(T('cleanup_rescan_btn'))}</button></form>")

    rows = []
    for item in shown:
        badges = ("<span class='subtitle-status available'>SubSynq</span> " if item["kind"] == "ai" else "")
        badges += (f"<span class='subtitle-status missing'>{escape(T('cleanup_badge_orphan'))}</span> "
                   if item["orphan"] else "")
        badges += (f"<span class='subtitle-status failed'>{escape(T('cleanup_badge_stale'))}</span> "
                   if item.get("stale") else "")
        badges += (f"<span class='subtitle-status failed'>{escape(T('cleanup_badge_dupe', n=item['dups'] + 1))}</span> "
                   if item.get("dups") else "")
        badges += "".join(f"<span class='subtitle-status failed'>{escape(problem_label(problem))}</span> "
                          for problem in item.get("problems", []))
        age_days = int((now - item["mtime"]) // 86400)
        view = "/cleanup/view?" + urlencode({"path": item["path"]})
        rows.append(
            "<tr>"
            f"<td><input type='checkbox' name='path' value='{escape(item['path'], quote=True)}' "
            f"aria-label='{escape(T('cleanup_select_aria', name=item['name']), quote=True)}'></td>"
            f"<td class='grow'><code>{escape(item['rel'])}</code><br>{badges}</td>"
            f"<td>{escape(item['lang'] or '–')}</td>"
            f"<td>{escape(format_size(item['size']))}</td>"
            f"<td>{escape(T('cleanup_age_days', n=age_days))}</td>"
            f"<td><a href='{escape(view, quote=True)}' target='_blank' rel='noopener'>"
            f"{escape(T('cleanup_view'))}</a></td></tr>")
    table = (
        f"<table class='stack'><thead><tr><th><input type='checkbox' aria-label='{escape(T('cleanup_select_all_aria'), quote=True)}' "
        "onclick=\"document.querySelectorAll('.cleanup-list input[name=path]').forEach(c=>c.checked=this.checked)\">"
        f"</th><th>{escape(T('cleanup_col_file'))}</th><th>{escape(T('cleanup_col_lang'))}</th>"
        f"<th>{escape(T('cleanup_col_size'))}</th><th>{escape(T('cleanup_col_changed'))}</th><th></th></tr></thead>"
        f"<tbody class='cleanup-list'>{''.join(rows)}</tbody></table>") if rows else (
        f"<p class='muted'>{escape(T('cleanup_none_match'))}"
        + (T('cleanup_none_match_scanned', n=len(scan['items'])) if scan["items"]
           else escape(T('cleanup_none_match_unscanned'))) + "</p>")

    def page_link(number, label):
        query = urlencode({**filter_params, "page": number})
        return f"<a href='/cleanup?{escape(query, quote=True)}'>{escape(label)}</a>"

    pager = ""
    if total_pages > 1:
        pager = ("<p class='muted'>" + (page_link(page - 1, T("cleanup_prev")) + " · " if page > 1 else "")
                 + escape(T("cleanup_page_of", page=page, total=total_pages))
                 + (" · " + page_link(page + 1, T("cleanup_next")) if page < total_pages else "") + "</p>")
    total_size = sum(item["size"] for item in matches)
    form_start = (
        "<form action='/cleanup/trash' method='post'>"
        f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>" + hidden_filters)
    confirm_selected = escape(T("cleanup_confirm_selected"), quote=True)
    confirm_all = escape(T("cleanup_confirm_all", n=len(matches), size=format_size(total_size)), quote=True)
    actions = (
        "<p><button type='submit' name='mode' value='selected' class='danger small-button' "
        f"onclick=\"return confirm('{confirm_selected}')\">{escape(T('cleanup_move_selected'))}</button> "
        "<button type='submit' name='mode' value='filtered' class='danger small-button' "
        f"onclick=\"return confirm('{confirm_all}')\""
        f"{' disabled' if not matches else ''}>{escape(T('cleanup_move_all', n=len(matches)))}</button></p></form>")

    def expires(batch):
        if retention_days <= 0:
            return "–"
        try:
            return datetime.fromtimestamp(batch_time(batch["id"]) + retention_days * 86400).strftime("%Y-%m-%d")
        except ValueError:
            return "–"

    trash_rows = "".join(
        f"<tr><td>{escape(batch['id'])}</td><td colspan='4'>{escape(T('cleanup_trash_protected'))}</td></tr>"
        if batch.get("protected") else
        f"<tr><td>{escape(batch['id'])}</td><td>{escape(T('cleanup_files_count', n=batch['count']))}</td>"
        f"<td>{escape(format_size(batch['size']))}</td><td>{escape(expires(batch))}</td>"
        "<td><form action='/cleanup/restore' method='post'>"
        f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
        f"<input type='hidden' name='batch' value='{escape(batch['id'], quote=True)}'>"
        f"<button type='submit' class='small-button'>{escape(T('cleanup_restore'))}</button></form></td></tr>"
        for batch in trash_batches)
    confirm_empty = escape(T("cleanup_confirm_empty"), quote=True)
    trash_html = (
        f"<div class='card'><h2>{escape(T('cleanup_trash_heading'))}</h2>"
        + (f"<table><thead><tr><th>{escape(T('cleanup_col_batch'))}</th><th>{escape(T('cleanup_col_count'))}</th>"
           f"<th>{escape(T('cleanup_col_size'))}</th><th>{escape(T('cleanup_col_expires'))}</th><th></th></tr></thead>"
           f"<tbody>{trash_rows}</tbody></table>"
           "<form action='/cleanup/empty' method='post' style='margin-top:12px'>"
           f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
           "<button type='submit' class='danger small-button' "
           f"onclick=\"return confirm('{confirm_empty}')\">{escape(T('cleanup_empty_btn'))}</button></form>"
           if trash_batches else f"<p class='muted'>{escape(T('cleanup_trash_empty'))}</p>")
        + "<form action='/cleanup/retention' method='post' style='margin-top:16px'>"
        f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
        f"<label>{escape(T('cleanup_retention_label'))} <input type='number' name='days' min='0' "
        f"max='{MAX_RETENTION_DAYS}' value='{retention_days}' style='width:80px'> {escape(T('cleanup_days'))}</label> "
        f"<button type='submit' class='small-button'>{escape(T('cleanup_save'))}</button> "
        f"<span class='muted'>{escape(T('cleanup_retention_hint'))}</span></form>"
        + "</div>")

    to_rewrap = rewrap_count(scan.get("items", [])) if scan else 0
    rewrap_html = (
        f"<div class='card'><h2>{escape(T('cleanup_rewrap_heading'))}</h2>"
        f"<p class='muted'>{escape(T('cleanup_rewrap_intro'))}</p>"
        "<form action='/cleanup/rewrap' method='post'>"
        f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
        f"<button type='submit' class='small-button'{'' if to_rewrap else ' disabled'}>{escape(T('cleanup_rewrap_btn', n=to_rewrap))}</button>"
        "</form></div>")

    return (
        f"<div class='card'><h2>{escape(T('cleanup_heading'))}</h2>"
        f"<p class='muted'>{escape(T('cleanup_intro'))}</p>"
        f"{notice_html}{scan_note_html}{filter_form}"
        f"<p class='muted'>{escape(T('cleanup_last_scan', when=scanned, other=counts['other'], ai=counts['ai']))}</p></div>"
        f"<div class='card'><h2>{escape(T('cleanup_matches_heading', n=len(matches), size=format_size(total_size)))}</h2>"
        f"{pager}{form_start}{table}{actions}{pager}</div>"
        f"{rewrap_html}{trash_html}")
