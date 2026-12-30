"""Read-only discovery with optional track inspection."""
import os
import stat
import json
import re
import time
from pathlib import Path
from file_generation import content_proof, remounted, same_generation
from subtitle_publication import digest, same_metadata
from subtitle_paths import NameIndex, isolated, name_key, refresh_output_status

VIDEO_EXTENSIONS = {".mkv", ".mp4", ".avi", ".m4v", ".mov", ".ts", ".webm"}
EPISODE_CODE = re.compile(r"S(?P<season>\d{1,2})E(?P<episode>\d{1,3})", re.IGNORECASE)
SEASON_FOLDER = re.compile(r"(?:season|säsong|sesson)\s*(?P<season>\d+)", re.IGNORECASE)
SWEDISH_LANGUAGE_CODES = {"sv", "swe", "sv-se", "swe-se", "swedish", "svenska"}
ENGLISH_LANGUAGE_CODES = {"en", "eng", "en-us", "en-gb", "english", "engelska"}
# Picture-based subtitle formats: they cannot be read as text, so a PGS track
# is real coverage for a viewer but not for SubSynq's own text pipeline.
IMAGE_SUBTITLE_CODECS = {"hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub"}
SIDECAR_EXTENSIONS = {".srt", ".ass", ".ssa", ".vtt", ".sub"}
SIDECAR_FLAGS = {"ai", "opensub", "forced", "sdh", "cc", "hi", "default", "full", "signs"}


def is_image_subtitle(track):
    return str(track.get("codec", "")).lower() in IMAGE_SUBTITLE_CODECS


def _language_class(language, title=""):
    language = str(language or "").strip().lower().replace("_", "-")
    title_words = set(re.findall(r"[\w-]+", str(title or "").lower(), flags=re.UNICODE))
    for code, aliases in (("sv", SWEDISH_LANGUAGE_CODES), ("en", ENGLISH_LANGUAGE_CODES)):
        if language in aliases or language.partition("-")[0] in aliases:
            return code
    if language in ("", "und", "unknown", "unk", "mul"):
        if title_words & {"swedish", "svenska"}:
            return "sv"
        if title_words & {"english", "engelska"}:
            return "en"
    return None


def full_track_language(track):
    if track.get("forced") or re.search(r"\b(forced|signs only)\b", str(track.get("title", "")), re.I):
        return None
    return _language_class(track.get("language"), track.get("title"))


def _index(names):
    return names if isinstance(names, NameIndex) else NameIndex(names, SIDECAR_EXTENSIONS)


def _sidecars(media, filenames):
    prefix = name_key(media.stem) + "."
    for name in _index(filenames).beside(media):
        lowered = name_key(name)
        suffix = Path(lowered).suffix
        if not lowered.startswith(prefix) or suffix not in SIDECAR_EXTENSIONS:
            continue
        tokens = lowered[len(prefix):-len(suffix)].split(".")
        langs = {_language_class(t) for t in tokens} - {None}
        if len(langs) != 1 or any(not _language_class(t) and t not in SIDECAR_FLAGS for t in tokens):
            continue
        source = "ai" if "ai" in tokens else "opensub" if "opensub" in tokens else "external"
        yield name, langs.pop(), source, not {"forced", "signs"}.intersection(tokens)


def sidecar_languages(media, filenames):
    return sorted({lang for _, lang, _, _ in _sidecars(media, filenames)})


def subtitle_sources(item, lang="sv"):
    result = []
    if (item.get(f"ai_{lang}_exists") and item.get(f"ai_{lang}_state") != "stale" and not item.get(f"ai_{lang}_empty")
            and not (item.get("ambiguous_stem") and not isolated())):
        result.append("ai")
    probe = item.get("probe") or {}
    embedded = (any(full_track_language(t) == lang for t in probe.get("subtitle", []))
                if probe.get("status") == "ok" and "subtitle" in probe else item.get(f"embedded_{lang}_exists"))
    if embedded:
        result.append("embedded")
    if item.get(f"opensub_{lang}_exists"):
        result.append("opensub")
    if lang in (item.get("external_langs", item.get("sidecar_langs")) or ()):
        result.append("external")
    return result


def needs_swedish_subtitle(item, ignore_existing=False):
    sources = subtitle_sources(item)
    return "ai" not in sources if ignore_existing else not sources


def subtitle_coverage(item):
    """Which subtitle languages/kinds a library item already has, from any source."""
    probe = item.get("probe") or {}
    probed = probe.get("status") == "ok"
    return {"sv": bool(subtitle_sources(item)), "en": bool(subtitle_sources(item, "en")),
            "image": probed and any(is_image_subtitle(track) for track in probe.get("subtitle", [])), "probed": probed}


def has_embedded_swedish_subtitle(probe_result):
    return probe_result.get("status") == "ok" and any(
        full_track_language(track) == "sv" for track in probe_result.get("subtitle", []))


def _version(info):
    return json.dumps([info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns])


def _unchanged(item, probe):
    # Directory mtime cannot detect a file rewritten in place. Only stat, never open, cached media.
    if not item or not item.get("video_id") or "external_langs" not in item or "opensub_sv_exists" not in item:
        return False
    if not item.get("content_proof") or item.get("unavailable"):
        return False
    if probe and (item.get("probe") or {}).get("status") != "ok":
        return False
    try:
        path = Path(item["path"])
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or _version(info) != item["video_id"]:
            return False
        if info.st_ctime_ns != item.get("video_ctime_ns"):
            return False
        for name, data in item.get("sidecar_versions", {}).items():
            if data.get("ai") and not data.get("sha256"):
                return False
            track = path.with_name(name).lstat()
            if _version(track) != data["file"] or track.st_ctime_ns != data.get("ctime_ns"):
                return False
        return True
    except (OSError, ValueError):
        return False


def _inherits(previous, version, proof):
    old = (previous or {}).get("video_id")
    same = same_generation(old, version, (previous or {}).get("content_proof"), proof)
    return remounted(old, version) if same is None else same


def _external(media, names, previous, version, ambiguous, proof=None):
    # Remember which sidecars predate a known replacement. Do not treat an unchanged old file as new.
    earlier = (previous or {}).get("sidecar_versions", {})
    external, versions, inventory = set(), {}, set()
    result = {"opensub_sv_exists": False}
    names = _index(names)
    if proof is None and (previous or {}).get("content_proof") and previous.get("video_id") != version:
        proof = content_proof(media)
    inherits = _inherits(previous, version, proof)
    replaced = same_generation((previous or {}).get("video_id"), version, (previous or {}).get("content_proof"), proof) is False
    owned = {"sv": 0, "en": 0}
    candidates = list(_sidecars(media, names))
    if isolated():
        for lang in ("sv", "en"):
            candidates.extend((name, lang, "ai", True) for name in names.targets(media, lang))
    own = {lang: set(names.targets(media, lang)) for lang in ("sv", "en")} if any(c[2] == "ai" for c in candidates) else {}
    for name, lang, source, full in candidates:
        path = media.with_name(name)
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(info.st_mode):
            if source == "ai":
                result[f"ai_{lang}_empty"] = True
            continue
        inventory.add(lang)
        current = _version(info)
        old = earlier.get(name, {})
        owner = old.get("video") if same_metadata(current, old.get("file")) else version
        if inherits and same_metadata(owner, version):
            owner = version
        elif replaced and same_metadata(owner, version):
            owner = None      # another film took over size and time: this track must never look like its own again
        versions[name] = {"file": current, "video": owner, "ctime_ns": info.st_ctime_ns}
        if source == "ai":
            if name in own[lang]:
                owned[lang] += 1
                versions[name].update(ai=True, lang=lang)
                try:
                    versions[name]['sha256'] = digest(path)
                except (OSError, ValueError):
                    versions[name]['sha256'] = None  # never approve an unreadable target
                if not info.st_size:
                    result[f"ai_{lang}_empty"] = True
                if owner != version:
                    result[f"ai_{lang}_state"] = "stale"
            continue
        if ambiguous or not full or not info.st_size or owner != version:
            continue
        if source == "opensub":
            result[f"opensub_{lang}_exists"] = True
        else:
            external.add(lang)
    result["ai_multiple"] = sorted(lang for lang, count in owned.items() if count > 1)
    return dict(result, sidecar_langs=sorted(inventory), external_langs=sorted(external),
                sidecar_versions=versions, ambiguous_stem=ambiguous)


def known_external_tracks(item):
    media = Path(item['path'])
    names = [name for name in item.get('sidecar_versions', {}) if Path(name).name == name]
    tracks = _external(media, names, item, _version(media.lstat()), item.get('ambiguous_stem', False))
    return not needs_swedish_subtitle(tracks)


def refresh_external_tracks(item):
    media = Path(item['path'])
    prefix = name_key(media.stem) + '.'
    with os.scandir(media.parent) as listing:
        names = [entry.name for entry in listing if name_key(entry.name).startswith(prefix)
                 and not entry.is_dir(follow_symlinks=False)]
    ambiguous = any(Path(name).suffix.lower() in VIDEO_EXTENSIONS and name != media.name
                    and name_key(Path(name).stem) == name_key(media.stem) for name in names)
    return {**item, **_external(media, names, item, _version(media.lstat()), ambiguous)}


def episode_identity(media, root):
    """Return stable grouping labels from common TV layouts and episode names."""
    relative = media.relative_to(root)
    match = EPISODE_CODE.search(media.stem)
    season_number = int(match.group("season")) if match else None
    episode_number = int(match.group("episode")) if match else None
    parent_match = SEASON_FOLDER.search(media.parent.name)
    if parent_match:
        season_number = int(parent_match.group("season"))
    if len(relative.parts) >= 3 and not SEASON_FOLDER.search(relative.parts[0]):
        series = relative.parts[0]
    elif match and media.stem[:match.start()].strip(" .-_"):
        series = media.stem[:match.start()].strip(" .-_")
    else:
        series = root.name if root.name not in ("tv", "movies", "extra") else "Okänd serie"
    return {
        "series": series,
        "season": f"Säsong {season_number}" if season_number is not None else "Utan säsong",
        "season_number": season_number,
        "episode_number": episode_number,
        "episode_code": (f"S{season_number:02d}E{episode_number:02d}"
                         if season_number is not None and episode_number is not None else None),
    }


def _default_kind(root):
    return "episode" if root.name == "tv" else "movie" if root.name == "movies" else "media"


def _reusable_probe(previous, size, mtime_ns):
    """The earlier probe of an unchanged file (same size and modification time), or None. A failed or pending probe is never reused."""
    if not previous or previous.get("size_bytes") != size or previous.get("mtime_ns") != mtime_ns:
        return None
    # Size and time without an identity or a fingerprint can belong to another film.
    if not previous.get("video_id") and not previous.get("content_proof"):
        return None
    probe = previous.get("probe")
    if (isinstance(probe, dict) and len(probe.get('audio') or []) > 1
            and probe.get('audio_roles_version') != 1):
        return None
    return probe if isinstance(probe, dict) and probe.get("status") not in (None, "pending", "error") else None


def _gone(path):
    path = Path(path)
    try:
        with os.scandir(path.parent) as listing:
            return all(entry.name != path.name for entry in listing)
    except OSError:
        return False


def _keep_unread(previous_items, directory, recursive=True):
    prefix = str(directory).rstrip("/") + "/"
    return [dict(item, unavailable=True) for path, item in previous_items.items()
            if path.startswith(prefix) and (recursive or "/" not in path[len(prefix):])]


def scan_library(roots, probe=None, kind_overrides=None, progress=None, previous=None, directories=None, state=None, recursive=True, reread=(), *, only=None):
    """Every video file under `roots`, in folder order.

    `previous` (the items of the last scan) lets an unchanged file keep its earlier track inspection: the file itself is not opened again.
    `directories` (the folder record of the last scan, see `state`) makes the scan quick: a folder whose modification time is unchanged was
    not given, removed or renamed a file, so it is not even listed; its files keep their earlier items. Only folders where something
    changed are read, and only new or changed files are inspected.

    `state` (a dict) receives 'directories' (the folder record to keep for the next quick scan) and counts: 'listed', 'skipped', 'probed',
    'reused'. 'unread' lists the folders that could not be read: what was known there is kept and marked `unavailable`, while every
    other folder is updated. A video is only dropped when the folder that held it was read completely.

    `reread` names videos whose stored fingerprint is in doubt. They are opened again even when nothing visible changed.
    `only` limits a one-folder refresh to selected videos while still detecting ambiguous names."""
    if only is not None and (recursive or directories is not None or state is not None):
        raise ValueError("A partial folder cannot populate the scan cache.")
    previous_items = {str(item.get("path")): item for item in (previous or ())}
    old_directories = directories or {}
    new_directories = {}
    counts = {"listed": 0, "skipped": 0, "probed": 0, "reused": 0}
    items = []
    unread = []
    overrides = kind_overrides or {}
    roots = [Path(root) for root in roots]
    missing = [root for root in roots if not root.is_dir()]
    if missing and len(missing) == len(roots):
        raise FileNotFoundError(f"Biblioteksmappen saknas: {missing[0]}")

    def unreadable(directory):
        unread.append(str(directory))
        kept = _keep_unread(previous_items, directory, recursive)
        items.extend(kept)
        old = old_directories.get(str(directory))
        if old:      # never trusted by the next quick scan, but its subfolders are still known
            new_directories[str(directory)] = dict(old, mtime_ns=-1)
        return len(kept)

    for root in roots:
        found = 0
        if root in missing:
            unreadable(root)
            continue
        stack = [root]
        while stack:
            directory = stack.pop()
            key = str(directory)
            try:
                mtime_ns = os.stat(directory).st_mtime_ns
            except OSError:
                if directory == root or not _gone(directory):
                    found += unreadable(directory)
                continue
            old = old_directories.get(key)
            if (directories is not None and old and old.get("mtime_ns") == mtime_ns
                    and not any(path in reread for path in old.get("files", []))
                    and all(_unchanged(previous_items.get(path), probe) for path in old.get("files", []))):
                index = None
                if isolated() and old.get("files"):      # one listing for the whole folder, not one per video
                    try:
                        index = NameIndex.of_folder(directory)
                    except OSError:
                        if directory == root or not _gone(directory):
                            found += unreadable(directory)
                        continue
                counts["skipped"] += 1
                new_directories[key] = old
                for path in old.get("files", []):
                    item = dict(previous_items[path])
                    item["kind"] = overrides.get(path, _default_kind(root))
                    items.append(refresh_output_status(item, index))
                    counts["reused"] += 1
                    found += 1
                if progress and old.get("files"):
                    progress(str(root), found)
                stack.extend(Path(sub) for sub in reversed(old.get("subdirs", [])))
                continue
            try:
                with os.scandir(directory) as listing:
                    entries = list(listing)
            except OSError:
                if directory == root or not _gone(directory):
                    found += unreadable(directory)
                continue
            if directory == root and not entries and _keep_unread(previous_items, root):
                # An unmounted share is an empty folder. It proves nothing about what the library holds.
                found += unreadable(root)
                continue
            counts["listed"] += 1
            subdirs = sorted(entry.path for entry in entries if entry.is_dir(follow_symlinks=False))
            files = sorted(entry.name for entry in entries if not entry.is_dir(follow_symlinks=False))
            index = _index(files)
            stems = {}
            for name in files:
                if Path(name).suffix.lower() in VIDEO_EXTENSIONS:
                    stem = name_key(Path(name).stem)
                    stems[stem] = stems.get(stem, 0) + 1
            videos = []
            complete = True
            for filename in files:
                media = Path(directory, filename)
                if only is not None and str(media) not in only:
                    continue
                if media.suffix.lower() not in VIDEO_EXTENSIONS or media.is_symlink():
                    continue
                earlier = previous_items.get(str(media))
                try:
                    info = media.lstat()
                    if not stat.S_ISREG(info.st_mode):
                        continue
                except FileNotFoundError:
                    complete = False      # removed or renamed while the folder was read
                    continue
                except OSError:
                    complete = False
                    if earlier:
                        items.append(dict(earlier, unavailable=True))
                        found += 1
                    continue
                version = _version(info)
                proof = (earlier.get("content_proof") if earlier and earlier.get("video_id") == version
                         and earlier.get("video_ctime_ns") == info.st_ctime_ns
                         and str(media) not in reread else None) or content_proof(media)
                prior = earlier
                if prior and prior.get("video_id"):
                    # A changed identity is the same film only when the stored fingerprint, or an evident remount, says so.
                    # An equal identity with another fingerprint is another film.
                    if not _inherits(prior, version, proof):
                        prior = None
                elif prior and not prior.get("video_id") and prior.get("content_proof") not in (None, proof):
                    prior = None
                own = {lang: [] if isolated() else index.targets(media, lang) for lang in ("sv", "en")}
                preferred = {lang: next((name for name in own[lang] if name_key(name) == name_key(media.with_suffix(f".ai.{lang}.srt").name)),
                                        own[lang][0] if own[lang] else None) for lang in own}
                identity = episode_identity(media, root)
                probe_result = _reusable_probe(prior, info.st_size, info.st_mtime_ns)
                if probe_result is not None:
                    counts["reused"] += 1
                else:
                    probe_result = probe(media) if probe else {"status": "pending"}
                    counts["probed"] += 1 if probe else 0
                items.append(refresh_output_status({
                    "path": str(media), "name": media.name,
                    "size_bytes": info.st_size, "mtime_ns": info.st_mtime_ns,
                    "ai_sv_exists": bool(preferred["sv"]),
                    "ai_sv_path": str(media.with_name(preferred["sv"])) if preferred["sv"] else None,
                    "ai_en_exists": bool(preferred["en"]),
                    "video_id": version, "video_ctime_ns": info.st_ctime_ns, "content_proof": proof,
                    "ai_en_path": str(media.with_name(preferred["en"])) if preferred["en"] else None,
                    "kind": overrides.get(str(media), _default_kind(root)),
                    "probe": probe_result,
                    "embedded_sv_exists": has_embedded_swedish_subtitle(probe_result),
                    **_external(media, index, earlier, version, stems[name_key(media.stem)] > 1, proof or ""),
                    **identity,
                }, index))
                videos.append(str(media))
                found += 1
                if progress:
                    progress(str(root), found)
            # A folder changed within the last two seconds may change again within the same timestamp tick (a file added while it was
            # being read): it is not trusted, so the next quick scan reads it again (the "racy" case git also guards against).
            trusted = time.time_ns() - mtime_ns > 2_000_000_000
            new_directories[key] = {"mtime_ns": mtime_ns if trusted and complete else -1, "files": videos,
                                    "subdirs": [sub for sub in subdirs if not Path(sub).is_symlink()]}
            if recursive:
                stack.extend(Path(sub) for sub in reversed(new_directories[key]["subdirs"]))
    if state is not None:
        state.update(counts, directories=new_directories, unread=unread)
    return items
