"""SubSynq bootstrap: local status UI and persistent application identity."""
import gzip
import json
import hashlib
import logging
import os
import re
import contextlib
import sqlite3
import subtitle_publication as publication
import uuid
import secrets
import threading
import time
from datetime import datetime, timezone
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlencode, urlsplit, parse_qs, quote
from library import full_track_language, needs_swedish_subtitle, subtitle_sources
from library import SEASON_FOLDER, VIDEO_EXTENSIONS, episode_identity, has_embedded_swedish_subtitle, scan_library, subtitle_coverage
from probe import probe_media
from presentation import LANGUAGES as TRACK_LANGUAGES, format_file_size, render_tracks
from hardware import allowed_preferences, hardware_signature, load_hardware, render_hardware
import cloud_session
import cloud_lease
import extra_library
import extra_details
import extra_preview
import artwork
import artwork_settings
import subprocess
import job_execution
import job_history
import opensubtitles
from cloud_cost import load_profile, parse_profile, render_cloud_cost, render_cloud_market
from cloud_market import (PROVIDERS, catalog, load_keys, save_key, remove_key, normalize_gpu_query,
                          normalize_vram_bands)
from jobs import (deletion_version, ACTIVE, CANCELLABLE, CANCELLABLE_WAITING, delete_subtitle_now,
                  enqueue_delete, enqueue_job, enqueue_restart, initialize_jobs,
                  latest_events, latest_jobs, recent_events, request_cancel)
from i18n import LANGUAGES, t
import model_manager
import doubtful_report
import acoustic_report
import acoustic_view
import job_performance
import source_audit_view
import models_card
import scan_state
import auth
import subtitle_cleanup
from file_generation import same_generation
from subtitle_paths import existing_targets, is_target, subtitle_candidates, isolated as isolated_outputs  # noqa: F401

VERSION = "0.8.590"
CLEANUP_ROOTS = (Path("/movies"), Path("/tv"), Path("/extra"))
# Vast.ai and Runpod.io can both rent a server running the whole AI chain
# (ai/worker.py rent_cloud_chain() via cloud_gpu.py's provider facade). A saved
# key only makes a provider selectable once its rental code path exists.
CLOUD_RENTAL_PROVIDERS = ('vast', 'runpod')


def enabled_cloud_providers():
    return set(load_keys(CONFIG)) & set(CLOUD_RENTAL_PROVIDERS)
SCAN_TOKEN = secrets.token_urlsafe(32)
SCAN_LOCK = threading.Lock()
SCAN_STATUS = scan_state.ScanStatus()
LOGIN_LIMITER = auth.LoginLimiter()
TRUST_PROXY = os.environ.get("SUBSYNQ_TRUST_PROXY", "0").strip().lower() in ("1", "true", "yes")
CONFIG = Path(os.environ.get("SUBSYNQ_CONFIG", "/config"))
DATABASE = CONFIG / "subsynq.db"
PAGE = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
PAGE = PAGE.replace("{{interface_style}}", Path(__file__).with_name("interface.css").read_text(encoding="utf-8"))
ICON_DIR = Path(__file__).with_name("icons")
ICON_NAMES = ("subsynq", "whisper", "qwen", "gemma", "cpu", "ram", "gpu", "cloud")


def icon_img(name, size=16):
    """Inline <img> for one of the bundled icons in app/icons (served at /icons/<name>.svg)."""
    if name not in ICON_NAMES:
        return ""
    return f"<img class='ico' src='/icons/{name}.svg' width='{size}' height='{size}' alt=''>"

THEMES = {
    "auto": {"label": "Följ systemet", "desc": "Mörkt eller ljust efter enhetens eget systemval",
             "swatch": ("#0e1116", "#151a21", "#7aa7ff")},
    "mork": {"label": "Mörkt", "desc": "Standardtema, mörk yta", "swatch": ("#0e1116", "#151a21", "#7aa7ff")},
    "ljust": {"label": "Ljust", "desc": "Ljus yta, hög kontrast", "swatch": ("#f6f7f9", "#ffffff", "#2f6bff")},
    "midnatt": {"label": "Midnatt", "desc": "Djupblå med lila accent", "swatch": ("#0b1020", "#121a30", "#a78bfa")},
    "skog": {"label": "Skog", "desc": "Mörkgrön med varm accent", "swatch": ("#0f1512", "#16201b", "#e0b45a")},
    "barnsten": {"label": "Bärnsten", "desc": "Varm brun med orange accent", "swatch": ("#14100a", "#1c1610", "#f0a93a")},
    "y2k": {"label": "Y2K Cyber", "desc": "Levande gradient med neonglow och scanlines", "swatch": ("#05060f", "#10142a", "#ff2ec4"),
            "immersive": True, "grad": "linear-gradient(135deg,#4f6df5,#a855f7,#ec4899)"},
    "vapor": {"label": "Vaporwave", "desc": "Levande gradient med neonglow och scanlines", "swatch": ("#1a0b2e", "#2d1b4e", "#ff71ce"),
              "immersive": True, "grad": "linear-gradient(135deg,#38bdf8,#ff71ce)"},
    "synth": {"label": "Synthwave", "desc": "Levande solnedgångsgradient med neonglow och scanlines", "swatch": ("#180a12", "#2a1024", "#ff9e44"),
              "immersive": True, "grad": "linear-gradient(135deg,#ffe066,#ff9e44,#d6249f)"},
    "terminal": {"label": "Terminal", "desc": "Fosforgrön retro-CRT", "swatch": ("#060a06", "#0d150d", "#33ff66")},
    "neon": {"label": "Neon Tokyo", "desc": "Levande gradient med neonglow och scanlines", "swatch": ("#07030f", "#140a26", "#ff2e9a"),
             "immersive": True, "grad": "linear-gradient(135deg,#00b4d8,#7a5cff,#ff2e9a)"},
    "aurora": {"label": "Aurora", "desc": "Levande norrskensgradient med glow och scanlines", "swatch": ("#03120f", "#0a2420", "#35f0b8"),
               "immersive": True, "grad": "linear-gradient(135deg,#00e5a0,#18a8f0,#8f6bff)"},
    "lava": {"label": "Lava", "desc": "Levande eldgradient med glow och scanlines", "swatch": ("#150404", "#2a0b08", "#ff6a2b"),
             "immersive": True, "grad": "linear-gradient(135deg,#e6005c,#f0501a,#f2a900)"},
    "glaciar": {"label": "Glaciär", "desc": "Levande isgradient med glow och scanlines", "swatch": ("#040f1a", "#0a2236", "#7bdcff"),
                "immersive": True, "grad": "linear-gradient(135deg,#6fd6ff,#5b9bff,#a98bff)"},
    "arkad": {"label": "Arkad", "desc": "Levande spelhallsgradient med neonglow och scanlines", "swatch": ("#0a0720", "#181040", "#ffe600"),
              "immersive": True, "grad": "linear-gradient(135deg,#8a3dff,#ff3df0,#00b8ff)"},
    "matrix": {"label": "Matrix", "desc": "Levande grön kodgradient med glow och scanlines", "swatch": ("#010a03", "#06180b", "#00ff6a"),
               "immersive": True, "grad": "linear-gradient(135deg,#00ff6a,#00b84a)"},
    "nordic": {"label": "Nordic", "desc": "Ljus, sval blågrå yta", "swatch": ("#eef2f6", "#ffffff", "#2f629c")},
    "papper": {"label": "Papper", "desc": "Ljus, varm papperston", "swatch": ("#f5efe4", "#fffdf8", "#9a4a26")},
    "hav": {"label": "Hav", "desc": "Mörk djuphavsturkos", "swatch": ("#07161a", "#0d2328", "#3ed1c4")},
    "grafit": {"label": "Grafit", "desc": "Neutral mörk grafit med orange accent", "swatch": ("#121212", "#1b1b1d", "#ff8a3d")},
    "biograf": {"label": "Biograf", "desc": "Vinrött och guld", "swatch": ("#14080b", "#200d12", "#e2b24a")},
    "amber": {"label": "Amber", "desc": "Enfärgad bärnstensterminal", "swatch": ("#0a0700", "#140e00", "#ffb000")},
    "kontrastm": {"label": "Hög kontrast, mörk", "desc": "Svart yta, vit text, tydliga kanter", "swatch": ("#000000", "#0a0a0a", "#5cc8ff")},
    "kontrastl": {"label": "Hög kontrast, ljus", "desc": "Vit yta, svart text, tydliga kanter", "swatch": ("#ffffff", "#ffffff", "#0030c8")},
    "farg": {"label": "Färgblindsäker", "desc": "Blått och orange i stället för grönt och rött", "swatch": ("#0e1116", "#151a21", "#56b4e9")},
}
LAYOUTS = ("modernt", "oldschool")
DEFAULT_LAYOUT = "modernt"
LEGACY_LAYOUTS = {"ny": "modernt", "nuvarande": "oldschool"}
ACCENTS = {
    "": {"label": "Temats egen", "hex": None},
    "bla": {"label": "Blå", "hex": "#7aa7ff"},
    "lila": {"label": "Lila", "hex": "#a78bfa"},
    "turkos": {"label": "Turkos", "hex": "#2dd4bf"},
    "guld": {"label": "Guld", "hex": "#f5b73b"},
    "rosa": {"label": "Rosa", "hex": "#fb7185"},
}
LIBRARY_KIND_LABELS = (("movie", "Filmer"), ("episode", "Serier"), ("media", "Extra"))


def library_show(value, kind=None):
    if kind in scan_state.LIBRARY_ROOTS and value in extra_library.FILTERS:
        return value
    return "missing" if value == "missing" else "all"


def show_input(show):
    """Carry the selected library filter through actions and redirects."""
    if show in extra_library.FILTERS and show != "all":
        return f"<input type='hidden' name='return_show' value='{show}'>"
    return ""


def _show_query(kind, show):
    selected = library_show(show, kind)
    return "" if selected == "all" else "&show=" + selected


def library_return_path(kind, event, show="all"):
    if kind not in {"movie", "episode", "media"}:
        kind = "episode"
    return f"/library?kind={kind}&job={event}" + _show_query(kind, show)


def format_local_timestamp(iso_stamp):
    if not iso_stamp:
        return ""
    try:
        parsed = datetime.fromisoformat(iso_stamp)
    except ValueError:
        return str(iso_stamp)[:19].replace('T', ' ')
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone().strftime('%Y-%m-%d %H:%M:%S')


def jobs_signature(jobs):
    visible = sorted((str(job.get('id')), job.get('status'), job.get('progress'),
                      job.get('message'), job.get('updated_at')) for job in jobs.values())
    return hashlib.sha256(json.dumps(visible, ensure_ascii=False).encode('utf-8')).hexdigest()


def removal_version(item):
    path = item.get('ai_sv_path')
    if not path:
        return ''
    entry = item.get('sidecar_versions', {}).get(Path(path).name, {})
    return deletion_version(item['path'], path, item.get('video_id'), entry.get('file'),
                            item.get('video_ctime_ns'), entry.get('ctime_ns'), entry.get('sha256'), item.get('content_proof'))


def subtitle_is_stale(item, job):
    if item.get('ai_sv_state') == 'stale':
        return True
    if not job or job.get("status") != "completed":
        return False
    fingerprint_size = job.get("media_size_bytes")
    fingerprint_mtime = job.get("media_mtime_ns")
    if fingerprint_size is None or fingerprint_mtime is None:
        return False
    return (item.get("size_bytes") != fingerprint_size
            or item.get("mtime_ns") != fingerprint_mtime)


def remember_opensubtitles_notice(text):
    with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
        db.execute("INSERT OR REPLACE INTO metadata VALUES ('opensubtitles_notice', ?)", (str(text)[:600],))


def opensubtitles_notice():
    try:
        with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
            row = db.execute("SELECT value FROM metadata WHERE key='opensubtitles_notice'").fetchone()
        return row[0] if row else ''
    except sqlite3.Error:
        return ''


def runnable_library_item(library, media_path):
    """Return an explicitly scanned video that the worker is allowed to process."""
    return next((candidate for candidate in library.get("items", [])
                 if candidate.get("path") == media_path
                 and candidate.get("kind") in {"episode", "movie", "media"}), None)


def requested_audio_track(value, item):
    """The audio stream a user picked in the start form (None = automatic, English first). It must be a track
    the library scan saw in this file, so a stale page can never name a stream that is not there."""
    value = str(value or '').strip()
    if not value:
        return None
    probe = item.get('probe') or {}
    indexes = ({track.get('index') for track in probe.get('audio', [])}
               if probe.get('status') == 'ok' else set())
    try:
        index = int(value)
    except ValueError:
        index = None
    if index not in indexes:
        raise ValueError('Det valda ljudspåret finns inte i filen. Skanna om biblioteket och försök igen.')
    return index


AUDIO_TRACK_TITLE_LIMIT = 40


def render_audio_track_choice(item, lang="sv", *, selected=None):
    probe = item.get('probe') or {}
    tracks = probe.get('audio', []) if probe.get('status') == 'ok' else []
    if len(tracks) < 2:
        return ''
    from language_readers import choose_full_audio_track
    suggested = choose_full_audio_track(tracks)
    auto = t('audio_track_auto', lang)
    why = {'original': ('originalmarkering', 'original flag'), 'default': ('filens förval', 'file default'),
           'only': ('enda dialogspåret', 'only dialogue track'), 'first': ('dialogspår', 'dialogue track')}
    reason = why[suggested['method']][lang == 'en']
    summary = f"{auto} · {t('audio_track_word', lang)} {suggested['index']} · {reason}"
    if probe.get('audio_roles_version') != 1 and not any('original' in t or 'dub' in t for t in tracks):
        summary = auto + (' · Scan again to see suggested track' if lang == 'en' else
                          ' · Skanna om för att se föreslaget spår')
    options = [f"<option value=''>{escape(summary)}</option>"]
    for track in tracks:
        language = TRACK_LANGUAGES.get(str(track.get('language', 'und')).lower(), track.get('language', 'und'))
        parts = [f"{t('audio_track_word', lang)} {track['index']}", language, str(track.get('codec', '')).upper()]
        if track.get('channels'):
            parts.append(f"{track['channels']} {t('audio_track_channels', lang)}")
        if track.get('title'):
            # A long track name must not make the drop-down (and with it the table) as wide as the name.
            title = ' '.join(str(track['title']).split())
            parts.append(title if len(title) <= AUDIO_TRACK_TITLE_LIMIT else title[:AUDIO_TRACK_TITLE_LIMIT - 1].rstrip() + '…')
        for flag, sv, en in (('default','förval','default'), ('original','original','original'),
                             ('dub','dubbning','dubbed'), ('commentary','kommentar','commentary')):
            if track.get(flag):
                parts.append(en if lang == 'en' else sv)
        chosen = ' selected' if selected == track['index'] else ''
        options.append(f"<option value='{int(track['index'])}'{chosen}>{escape(' · '.join(part for part in parts if part))}</option>")
    return (f"<label class='audio-pick'>{escape(t('audio_track_label', lang))} "
            f"<select name='audio_track'>{''.join(options)}</select></label> ")


def sync_track_choice(item, job, lang):
    job = job or {}
    chosen = job.get('audio_track')
    if (not job.get('queued_proof') or job['queued_proof'] != item.get('content_proof')
            or job.get('queued_video') != item.get('video_id')):
        chosen = None
    return render_audio_track_choice(item, lang, selected=chosen)


class BusyError(Exception):
    """Raised when a library scan is already running."""


def _track_on_disk(media_path, name, entry):
    try:
        return publication.video_id(Path(media_path).with_name(name)) == (entry or {}).get('file')
    except (OSError, ValueError):
        return False


def keep_concurrent_updates(db, saved, items):
    """Do not overwrite a publication or deletion committed while files were being inspected."""
    current = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
    if not current or (saved and current[0] == saved[0]):
        return
    original = {m['path']: m for m in json.loads(saved[0]).get('items', [])} if saved else {}
    changes = {m['path']: m for m in json.loads(current[0]).get('items', []) if original.get(m['path']) != m}

    scanned = {item['path'] for item in items}
    items.extend(m for path, m in changes.items()
                 if path not in scanned and path not in original and Path(path).is_file())
    for index, item in enumerate(items):
        path = item['path']
        latest = changes.get(path)
        if not latest or item.get('unavailable'):
            continue
        old = original.get(path, {})
        if item == old:
            items[index] = latest
            continue
        # A new video or external track from this scan must not inherit the previous film's row.
        if any(item.get(k) != latest.get(k) for k in ('video_id', 'video_ctime_ns', 'content_proof')):
            continue
        for lang in ('sv', 'en'):
            for field in ('exists', 'path', 'state'):
                key = f'ai_{lang}_{field}'
                if latest.get(key) != old.get(key):
                    item[key] = latest.get(key)
        versions = item.setdefault('sidecar_versions', {})
        prior, newer = (row.get('sidecar_versions', {}) for row in (old, latest))
        for name in prior.keys() | newer.keys():
            if name not in newer:
                if not _track_on_disk(path, name, versions.get(name)):
                    versions.pop(name, None)
            elif prior.get(name) != newer[name]:
                if name in versions and _track_on_disk(path, name, versions[name]) and not _track_on_disk(path, name, newer[name]):
                    continue
                versions[name] = newer[name]

        fetched = opensubtitles.target_path(path).name
        if (latest.get('opensub_sv_exists') and not old.get('opensub_sv_exists')
                and _track_on_disk(path, fetched, newer.get(fetched))):
            item['opensub_sv_exists'] = True
            item['sidecar_langs'] = sorted({*(item.get('sidecar_langs') or ()), 'sv'})


def perform_library_scan(choice=scan_state.ALL, quick=False):
    """Scan one library ('movie', 'episode' or 'media') or all of them and persist the result. Shared by the
    scan buttons and the background automatic scan loop. A scan of one library keeps the others' earlier results.

    An unchanged file is never opened again (its earlier track inspection is kept). `quick` (the automatic scan) also skips every folder
    whose modification time is unchanged since the last scan, so a library where nothing was added is checked with one directory lookup
    per folder and the disks can spin down. The buttons still list every folder."""
    roots = scan_state.roots_for(choice, lambda root: Path(root).is_dir())
    if not SCAN_LOCK.acquire(blocking=False):
        raise BusyError("En skanning pågår redan.")
    try:
        SCAN_STATUS.start(choice, roots)
        try:
            overrides_path = CONFIG / "kind-overrides.json"
            overrides = json.loads(overrides_path.read_text(encoding="utf-8-sig")) if overrides_path.exists() else {}
            with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
                saved_directories = db.execute("SELECT value FROM metadata WHERE key='library_directories'").fetchone()
            earlier = json.loads(saved[0]) if saved else {}
            known_directories = json.loads(saved_directories[0]) if saved_directories else {}
            state = {}
            items = scan_library(roots, probe=probe_media, kind_overrides=overrides, progress=SCAN_STATUS.progress,
                                 previous=earlier.get("items") or [], directories=known_directories if quick else None, state=state)
            extra_library.remember_additions(items, earlier.get("items") or [], time.time_ns() // 1_000_000)
            unread = state.get("unread") or []
            result = scan_state.merge_scan(earlier, roots, items, datetime.now(timezone.utc).isoformat(), choice == scan_state.ALL, unread)
            if unread:
                logging.warning("Biblioteksskanning: %d mappar kunde inte läsas, tidigare uppgifter behålls där: %s",
                                len(unread), ", ".join(unread[:5]))
            directories = {path: record for path, record in known_directories.items() if not scan_state._under(path, roots)}
            directories.update(state.get("directories") or {})
            with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                db.execute("BEGIN IMMEDIATE")
                keep_concurrent_updates(db, saved, result['items'])
                result['items'].sort(key=scan_state._rank)
                publication.annotate(db, result['items'])
                db.execute("INSERT OR REPLACE INTO metadata VALUES ('library_scan', ?)", (json.dumps(result),))
                db.execute("INSERT OR REPLACE INTO metadata VALUES ('library_directories', ?)", (json.dumps(directories),))
            logging.info("Biblioteksskanning%s: %d mappar lästa, %d oförändrade hoppades över, %d filer undersökta, %d återanvända",
                         " (snabb)" if quick else "", state.get("listed", 0), state.get("skipped", 0), state.get("probed", 0), state.get("reused", 0))
        except Exception as error:  # noqa: BLE001 - the status must never stay on "running"
            SCAN_STATUS.fail(error if isinstance(error, FileNotFoundError)
                             else "Kunde inte läsa biblioteksmapparna eller spara resultatet.")
            raise
        SCAN_STATUS.finish(len(items))
    finally:
        SCAN_LOCK.release()
    return result


def render_scan_buttons(selected, library, scanning, token, lang="sv", show="all"):
    """One button for the library being viewed, one for everything, and when each was last scanned."""
    root = scan_state.LIBRARY_ROOTS[selected]
    connected = Path(root).is_dir()
    one_disabled = " disabled" if scanning or not connected else ""
    all_disabled = " disabled" if scanning else ""
    stamp = format_local_timestamp(scan_state.scanned_at_for(library, root)) or t("scan_never", lang)
    missing = ("" if connected else
               f"<p class='muted'>{escape(t('scan_optional_missing', lang).format(folder=root))}</p>")
    choices = (
        "<form action='/scan' method='post' class='scan-actions'>"
        f"<input type='hidden' name='kind' value='{escape(selected, quote=True)}'>"
        f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>{show_input(show)}"
        f"<button type='submit' name='library' value='{escape(selected, quote=True)}'{one_disabled}>"
        f"{escape(t('scan_btn_' + selected, lang))}</button>"
        f"<button type='submit' name='library' value='{scan_state.ALL}' class='secondary-button'{all_disabled}>"
        f"{escape(t('scan_btn_all', lang))}</button></form>")
    if selected in scan_state.LIBRARY_ROOTS:
        choices = (f"<details class='scan-menu'><summary>{escape(t('extra_scan', lang))}</summary>"
                   f"{choices}</details>")
    return choices + missing + f"<p class='muted'>{escape(t('scan_last', lang).format(folder=root, when=stamp))}</p>"


def run_background_scan(choice):
    """Run a scan started from a button, so the page can show live status instead of waiting for the answer."""
    try:
        settle_interrupted_files()
        perform_library_scan(choice)
    except BusyError:
        pass
    except (OSError, sqlite3.Error, ValueError):
        logging.exception("Library scan failed")


def _automatic_start(item, ignore_existing, origin):
    if item.get("unavailable"):
        return "Mappen kunde inte läsas vid senaste skanningen."
    if item.get("ai_sv_exists"):
        return "En AI-undertext finns redan för filen."
    if item.get("ambiguous_stem") and not isolated_outputs():
        return "Flera videor delar undertextens filnamn."
    # External tracks are checked against disk inside the queue transaction.
    if not ignore_existing and "embedded" in subtitle_sources(item):
        return "Filen har redan en inbäddad svensk undertext."
    if not ignore_existing and (item.get("probe") or {}).get("status") in ("error", "pending"):
        return "Spåranalysen behöver göras om."
    try:
        if not ignore_existing and not needs_swedish_subtitle(item):
            from library import known_external_tracks
            if known_external_tracks(item):
                return "Filen har redan en extern svensk undertext."
        enqueue_job(DATABASE, item["path"], item["name"], origin=origin,
                    expected_video=item.get("video_id"), ignore_existing=ignore_existing, scanned_item=item)
    except (ValueError, OSError) as error:
        return str(error)
    return None


def auto_start_missing_jobs(items, ignore_existing=False):
    """Queue a job for every scanned file that has never had one and still
    needs a Swedish subtitle. Files with a previous job (failed, cancelled,
    quality_failed, deleted...) are left for the user to restart by hand --
    auto-starting must never loop forever retrying a file that keeps failing."""
    jobs = latest_jobs(DATABASE)
    for item in items:
        if item.get("kind") not in {"episode", "movie", "media"}:
            continue
        previous = jobs.get(item["path"])
        if previous and ((not previous.get("queued_video") and previous.get("status") != "deleted")
                         or (previous.get("queued_video") and same_generation(
                             previous["queued_video"], item.get("video_id"), previous.get("queued_proof"),
                             item.get("content_proof")) is not False)):
            continue      # the same film, or no proof that it is another one
        try:
            _automatic_start(item, ignore_existing, "scan")
        except (sqlite3.Error, OSError):
            logging.exception("Automatisk köning misslyckades för %s", item["path"])


def remap_root(path_str, prefix, container_root):
    """Translate a path from Radarr/Sonarr's own filesystem view to SubSynq's,
    for the common case where the two containers mount the same host share
    at different container paths. An empty prefix means "assume they already
    match" -- the path is used exactly as the webhook sent it."""
    if prefix and path_str.startswith(prefix):
        return container_root + path_str[len(prefix):]
    return path_str


def resolve_webhook_media(path_str, container_root, prefix):
    """Validate a path from a Radarr/Sonarr webhook payload against SubSynq's
    own library roots -- never trust an external payload's path blindly."""
    remapped = remap_root(str(path_str), prefix, container_root)
    media = Path(remapped).resolve()
    root = Path(container_root).resolve()
    if not media.is_relative_to(root):
        raise ValueError(
            f"Sökvägen \"{path_str}\" ligger utanför {container_root} sett från SubSynq. "
            "Kontrollera rotmappen för Radarr/Sonarr under Inställningar.")
    if media.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError(f"Filändelsen stöds inte av SubSynq: {media.name}")
    if media.is_symlink() or not media.is_file():
        raise ValueError(f"Filen hittades inte på SubSynqs sida: {media}")
    return media


def resolve_webhook_media_per_root(path_str, root_prefixes):
    """Like resolve_webhook_media_any_root(), but each SubSynq root gets its
    own external prefix instead of one shared parent -- for a media server
    (Emby on Linux, in practice) that mounts movies and TV as two unrelated
    top-level directories rather than subfolders of a common parent."""
    for container_root, prefix in root_prefixes:
        remapped = remap_root(str(path_str), prefix, container_root)
        media = Path(remapped).resolve()
        root = Path(container_root).resolve()
        if not media.is_relative_to(root):
            continue
        if media.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(f"Filändelsen stöds inte av SubSynq: {media.name}")
        if media.is_symlink() or not media.is_file():
            raise ValueError(f"Filen hittades inte på SubSynqs sida: {media}")
        return media
    roots = ', '.join(root for root, _ in root_prefixes)
    raise ValueError(
        f"Sökvägen \"{path_str}\" ligger utanför {roots} sett från SubSynq. "
        "Kontrollera rotmapparna under Inställningar.")


def refresh_changed_view(media_path, *, wait=2):
    """The page showed older files than the disk holds. Read just this video again, so the next page shows the truth."""
    try:
        item = add_media_to_library(Path(media_path), wait=wait)
        return bool(item and publication.item_view(item))
    except (OSError, sqlite3.Error, ValueError):
        logging.exception("Den ändrade filen kunde inte läsas in igen")
        return False


def upgrade_legacy_views():
    """Backfill pre-fingerprint library rows once. Never discover new files or start work."""
    try:
        with contextlib.closing(sqlite3.connect(DATABASE)) as db:
            saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
            if not saved:
                return
        pending = [m for m in json.loads(saved[0]).get('items', [])
                   if 'content_proof' not in m and not m.get('unavailable') and m.get('path')]
        updated = 0
        for offset in range(0, len(pending), 64):
            try:
                updated += upgrade_view_batch(pending[offset:offset + 64])
            except (OSError, sqlite3.Error, ValueError):
                logging.exception("En grupp äldre biblioteksrader kunde inte uppdateras")
        if pending:
            logging.info("Äldre filuppgifter uppdaterade för %d av %d videor", updated, len(pending))
    except (OSError, sqlite3.Error, ValueError):
        logging.exception("Äldre biblioteksrader kunde inte kontrolleras")


def upgrade_view_batch(previous):
    # No lock or write transaction during disk reads. Only merge rows still identical to the snapshot.
    roots = [Path(root) for root in scan_state.LIBRARY_ROOTS.values()]
    before, folders = {}, {}
    for item in previous:
        media = Path(item['path'])
        root = next((r for r in roots if media.is_relative_to(r)), None)
        try:
            if root is None or media.resolve() != media or not media.is_file():
                continue
        except (OSError, RuntimeError):
            continue
        before[str(media)] = item
        folders[media.parent] = root
    if not folders:
        return 0
    fresh = {}
    for folder, root in folders.items():
        try:
            found = scan_library([folder], probe=probe_media, previous=before.values(), recursive=False, only=before)
        except (OSError, ValueError):
            continue
        for item in found:
            path = item['path']
            if path not in before or not publication.item_view(item):
                continue
            item.update(episode_identity(Path(path), root), kind=before[path]['kind'])
            fresh[path] = item
    if not fresh:
        return 0
    extra_library.remember_additions(fresh.values(), previous, time.time_ns() // 1_000_000)
    with SCAN_LOCK, publication.connection(DATABASE) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
        if not row:
            return 0
        library = json.loads(row[0])
        changed = []
        for index, item in enumerate(library['items']):
            path = item['path']
            if path in fresh and before[path] == item:
                library['items'][index] = fresh[path]
                changed.append(fresh[path])
        if changed:
            publication.annotate(db, changed)
            db.execute("UPDATE metadata SET value=? WHERE key='library_scan'", (json.dumps(library),))
        return len(changed)


def shown_versions(form):
    return {value for value in form.get('view_version', []) if value}


ALREADY_GONE = {'sv': 'Undertexten saknades redan. Ingen fil togs bort.',
                'en': 'The subtitle was already missing. No file was deleted.'}
BULK_GONE = {'sv': '{n} undertexter saknades redan. Inget togs bort för dem.',
             'en': '{n} subtitles were already missing. Nothing was deleted for them.'}
ENGLISH_TOO = {'sv': ' När engelska är påslaget ersätts även den engelska AI-filen, men bara om den är oförändrad sedan SubSynq skrev den.',
               'en': ' With English switched on, the English AI file is replaced too, but only if it is unchanged since SubSynq wrote it.'}


def confirm_rerun(key, item, lang):
    return t(key, lang) + (ENGLISH_TOO['en' if lang == 'en' else 'sv'] if item is None or item.get('ai_en_exists') else '')


def add_media_to_library(media, wait=60):
    root = next((Path(root) for root in scan_state.LIBRARY_ROOTS.values()
                 if str(media) == root or str(media).startswith(root.rstrip("/") + "/")), None)
    if root is None or media.resolve() != media or not media.is_file():
        return None
    overrides_path = CONFIG / "kind-overrides.json"
    overrides = json.loads(overrides_path.read_text(encoding="utf-8-sig")) if overrides_path.exists() else {}
    if not SCAN_LOCK.acquire(timeout=wait):
        return None              # a long scan is running; it finds the file itself
    try:
        with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
            saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
            saved_directories = db.execute("SELECT value FROM metadata WHERE key='library_directories'").fetchone()
        library = json.loads(saved[0]) if saved else {"items": []}
        directories = json.loads(saved_directories[0]) if saved_directories else {}
        found = [item for item in scan_library([media.parent], probe=probe_media, kind_overrides=overrides,
                                               previous=library.get("items") or [], recursive=False,
                                               reread=(str(media),), only={str(media)}) if item["path"] == str(media)]
        if not found:
            return None
        item = {**found[0], "kind": overrides.get(str(media), "episode" if root.name == "tv" else "movie" if root.name == "movies" else "media"),
                **episode_identity(media, root)}
        extra_library.remember_additions([item], library.get("items") or [], time.time_ns() // 1_000_000)
        items = [existing for existing in library.get("items") or [] if existing.get("path") != str(media)]
        position = next((index for index, existing in enumerate(items)
                         if scan_state._rank(existing) > scan_state._rank(item)
                         or (scan_state._rank(existing) == scan_state._rank(item) and str(existing.get("path")) > str(media))), len(items))
        library["items"] = items[:position] + [item] + items[position:]
        directories.pop(str(media.parent), None)
        with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
            db.execute("BEGIN IMMEDIATE")
            keep_concurrent_updates(db, saved, library["items"])
            item = library["items"][position]
            publication.annotate(db, [item])
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('library_scan', ?)", (json.dumps(library),))
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('library_directories', ?)", (json.dumps(directories),))
    finally:
        SCAN_LOCK.release()
    return item


def queue_webhook_media(media, ignore_existing, item=None):
    if item is None:
        # The incremental library update can be busy. Use the same sidecar parser for the fallback.
        if any(path.is_file() for path in existing_targets(media)):
            return "En AI-undertext finns redan för filen."
        item = next((entry for entry in scan_library([media.parent], recursive=False)
                     if entry["path"] == str(media)), None)
        if item is None:
            return "Filen finns inte längre i biblioteket."
        if not ignore_existing:
            item["probe"] = probe_media(media)
    return _automatic_start(item, ignore_existing, 'webhook')


def settle_interrupted_files():
    try:
        publication.settle_returned(DATABASE)
        publication.settle_removals(DATABASE)
        waiting = subtitle_cleanup.settle_trash(CONFIG / "trash")
        if waiting:
            logging.warning("Papperskorgen: %d omgångar väntar på åtkomst och är skyddade", len(waiting))
    except (OSError, sqlite3.Error, ValueError):
        logging.exception("Avbrutna filsteg kunde inte stämmas av")


def trash_purge_loop():
    """Empty subtitle-cleanup trash batches older than the saved retention (off by default)."""
    while True:
        try:
            removed = subtitle_cleanup.purge_old(CONFIG / "trash", subtitle_cleanup.load_retention(CONFIG))
            if removed:
                logging.info("Städa undertexter: %d filer i papperskorgen togs bort automatiskt", removed)
        except OSError:
            logging.exception("Automatic trash purge failed")
        time.sleep(6 * 3600)


def auto_scan_loop():
    interval_seconds = 300
    while True:
        time.sleep(interval_seconds)
        settle_interrupted_files()
        try:
            with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                metadata = dict(db.execute(
                    "SELECT key, value FROM metadata WHERE key IN "
                    "('auto_scan_enabled', 'auto_start_jobs', 'ignore_existing_subtitle')"))
        except sqlite3.Error:
            continue
        if metadata.get("auto_scan_enabled") != "1":
            continue
        try:
            result = perform_library_scan(quick=True)
        except (BusyError, OSError, sqlite3.Error, ValueError):
            continue
        if metadata.get("auto_start_jobs") == "1":
            auto_start_missing_jobs(result["items"], metadata.get("ignore_existing_subtitle") == "1")


def asr_display(job, lang):
    if not job or job.get('status') != 'transcribing' or os.getenv('SUBSYNQ_PIPELINE', 'standard') != 'standard':
        return job
    message, model = job.get('message'), job.get('model') or ''
    sv = lang == 'sv'
    if message == 'Whisper large-v3 läser hela det valda ljudspåret' and model.startswith('Whisper large-v3 (hela ljudspåret)'):
        return {**job, 'message': 'Förbereder ljudspåret och kontrollerar sparade kartor' if sv else 'Preparing audio and checking saved maps',
                'model': 'Whisper large-v3 → Silero VAD'}
    if message == 'Silero kartlägger möjliga talpauser efter Whispers språkkarta':
        return {**job, 'model': 'Silero VAD'}
    if message in ('Whisper läser hela ljudspåret', 'Whisper large-v3 läser hela det valda ljudspåret') and model.startswith('Whisper large-v3 · sammanhängande helfil'):
        return {**job, 'message': ('Whisper v3 läser hela ljudspåret' if sv else 'Whisper v3 is reading the full audio track')}
    return job


def render_media_row(item, nested=False, token="", job=None, ignore_existing=False, lang="sv", show="all", *, extra=False):
    sources = subtitle_sources(item)
    missing = needs_swedish_subtitle(item, ignore_existing)
    from_opensubtitles = bool(item.get("opensub_sv_exists")) and not item.get("ai_sv_exists") and not item.get("embedded_sv_exists")
    row_class = (" class='subtitle-missing'" if missing and not from_opensubtitles
                 else " class='subtitle-opensub'" if from_opensubtitles else "")
    episode = (f"<strong>{escape(item.get('episode_code') or t('episode_fallback', lang))}</strong> · "
              if nested else "")
    status_class = "opensub" if from_opensubtitles else "missing" if missing else "available"
    if "ai" in sources:
        status = t("status_ai_exists", lang)
    elif "embedded" in sources:
        status = t("status_embedded_exists", lang)
    elif from_opensubtitles:
        status = t("status_opensub_exists", lang)
    elif "external" in sources:
        status = t("status_external_exists", lang)
    else:
        status = t("status_missing", lang)
    job_html = ""
    cancel = view = fallback = ""
    if item.get("embedded_sv_exists") and not item.get("ai_sv_exists"):
        swedish_tracks = [track for track in item.get("probe", {}).get("subtitle", [])
                          if full_track_language(track) == "sv"]
        formats = ", ".join(sorted({str(track.get("codec", "undertext")).replace("hdmv_pgs_subtitle", "PGS")
                                    for track in swedish_tracks}))
        skip_note = t("skip_note_forced" if ignore_existing else "skip_note_default", lang)
        job_html = (f"<small class='job-message'>{escape(t('embedded_subtitle_note', lang))}"
                    f"{f' · {escape(formats)}' if formats else ''}. {escape(skip_note)}</small>")
    job = asr_display(job, lang)
    if job and job.get("status") in ("queued", "transcribing", "translating", "verifying", "writing", "cancel_requested",
                                     "delete_queued", "deleting", "restart_queued", "restarting"):
        labels = {"queued": t("queue_queued", lang), "transcribing": t("queue_transcribing", lang),
                  "translating": t("queue_translating", lang), "verifying": t("queue_verifying", lang),
                  "writing": t("queue_writing", lang), "cancel_requested": t("queue_cancel_requested", lang),
                  "delete_queued": t("queue_delete_queued", lang),
                  "deleting": t("queue_deleting", lang),
                  "restart_queued": t("queue_restart_queued", lang),
                  "restarting": t("queue_restarting", lang)}
        status_class = "working"
        status = f"{labels[job['status']]} · {job.get('progress', 0)} %"
        job_html = f"<small class='job-message'>{escape(job.get('message') or '')}</small>"
        if job['status'] in CANCELLABLE and token:
            cancel = (
                "<form action='/jobs/cancel' method='post' class='cancel-job-form preserve-seasons' "
                f"onsubmit=\"return confirm('{escape(t('confirm_cancel_job', lang), quote=True)}')\">"
                f"<input type='hidden' name='token' value='{escape(token)}'>"
                f"<input type='hidden' name='media_path' value='{escape(item['path'])}'>"
                f"<input type='hidden' name='return_kind' value='{escape(item['kind'])}'>{show_input(show)}"
                f"<input type='hidden' name='job_id' value='{int(job['id'])}'>"
                f"<button type='submit' class='small-button danger'>{escape(t('action_cancel_job', lang))}</button></form>"
            )
        if not extra:
            job_html += cancel
    elif job and job.get("status") == "failed":
        status_class = "failed"
        status = t("status_failed", lang)
        job_html = f"<small class='job-message'>{escape(job.get('message') or t('status_unknown_error', lang))}</small>"
    elif job and job.get("status") == "completed" and item.get('ai_sv_exists'):
        status_class = "available"
        status = t("status_ai_created", lang)
        job_html = f"<small class='job-message'>{escape(t('completed_scan_hint', lang))}</small>"
    elif job and job.get("status") == "completed":
        job_html = f"<small class='job-message'>{escape(t('completed_missing_file', lang))}</small>"
    elif job and job.get("status") == "quality_failed":
        status_class = "failed"
        status = t("status_rejected", lang)
        job_html = f"<small class='job-message'>{escape(job.get('message') or '')}</small>"
    elif job and job.get("status") == "deleted":
        job_html = f"<small class='job-message'>{escape(t('deleted_hint', lang))}</small>"
    elif job and job.get("status") == "cancelled":
        status_class = "failed"
        status = t("status_cancelled", lang)
        job_html = f"<small class='job-message'>{escape(job.get('message') or '')}</small>"
    if job and (job.get('hardware') or job.get('model')):
        details = ' · '.join(value for value in (job.get('hardware'), job.get('model')) if value)
        job_html += f"<small class='job-hardware'>{escape(t('used_hardware_model', lang))}: {escape(details)}</small>"
    active_statuses = {"queued", "transcribing", "translating", "verifying", "writing",
                       "cancel_requested", "delete_queued", "deleting",
                       "restart_queued", "restarting"}
    not_active = not job or job.get('status') not in active_statuses
    if item.get('ai_sv_exists') and token and not_active and subtitle_is_stale(item, job):
        job_html += (
            f"<small class='job-message'>{escape(t('stale_video_note', lang))}</small>"
            "<form action='/jobs/restart' method='post' class='restart-job-form preserve-seasons' "
            f"onsubmit=\"return confirm('{escape(confirm_rerun('confirm_restart', item, lang), quote=True)}')\">"
            f"<input type='hidden' name='token' value='{escape(token)}'>"
            f"<input type='hidden' name='media_path' value='{escape(item['path'])}'>"
            f"<input type='hidden' name='view_version' value='{publication.item_view(item)}'>"
            f"<input type='hidden' name='return_kind' value='{escape(item['kind'])}'>{show_input(show)}"
            f"<button type='submit' class='small-button'>{escape(t('action_rerun', lang))}</button></form>"
        )
    visible_delete = ''
    if item.get('ai_sv_exists') and token and not_active:
        # Remove the selected subtitle immediately from the file row.
        visible_delete = (
            "<form action='/jobs/delete' method='post' class='delete-job-form preserve-seasons' "
            f"onsubmit=\"return confirm('{escape(t('confirm_delete', lang), quote=True)}')\">"
            f"<input type='hidden' name='delete_version' value='{removal_version(item)}'>"
            f"<input type='hidden' name='token' value='{escape(token)}'>"
            f"<input type='hidden' name='media_path' value='{escape(item['path'])}'>"
            f"<input type='hidden' name='return_kind' value='{escape(item['kind'])}'>{show_input(show)}"
            f"<button type='submit' class='small-button danger'>{escape(t('action_delete', lang))}</button></form>"
        )
    if (item.get('ai_sv_exists') and item.get('ai_sv_path') and token and not_active
            and not subtitle_is_stale(item, job)):
        # The "Run again" button above covers a replaced video; this one recreates a subtitle the user is unhappy with.
        job_html += (
            "<form action='/jobs/restart' method='post' class='restart-job-form preserve-seasons' "
            f"onsubmit=\"return confirm('{escape(confirm_rerun('confirm_recreate', item, lang), quote=True)}')\">"
            f"<input type='hidden' name='token' value='{escape(token)}'>"
            f"<input type='hidden' name='media_path' value='{escape(item['path'])}'>"
            f"<input type='hidden' name='return_kind' value='{escape(item['kind'])}'>{show_input(show)}"
            f"<input type='hidden' name='view_version' value='{publication.item_view(item)}'>"
            "<input type='hidden' name='recreate' value='1'>"
            f"<button type='submit' class='small-button'>{escape(t('action_recreate', lang))}</button></form>"
        )
    if item.get('ai_sv_exists'):
        media_query = quote(item['path'], safe='')
        view = (f"<a class='small-link' href='/subtitles/view?media={media_query}'>"
                f"{escape(t('extra_view' if extra else 'action_view_subtitle', lang))}</a>")
        if not extra:
            job_html += view
    if item.get('unavailable'):
        job_html += f"<span class='small-note'>{escape(t('library_unavailable', lang))}</span>"
    for target in item.get('conflicts', []):
        job_html += f"<span class='small-note'>{escape(target.upper())} · {escape(t('conflict_note', lang))}</span>"
        if token and not_active:
            job_html += (
                "<form action='/jobs/conflict' method='post' class='conflict-form preserve-seasons' "
                f"onsubmit=\"return confirm('{escape(t('conflict_confirm', lang), quote=True)}')\">"
                f"<input type='hidden' name='token' value='{escape(token)}'>"
                f"<input type='hidden' name='media_path' value='{escape(item['path'])}'>"
                f"<input type='hidden' name='language' value='{escape(target)}'>"
                f"<input type='hidden' name='return_kind' value='{escape(item['kind'])}'>{show_input(show)}"
                f"<button type='submit' class='small-button'>{escape(t('conflict_keep', lang))}</button></form>")
    for target in ('sv', 'en'):
        state = item.get(f'ai_{target}_state')
        if item.get(f'ai_{target}_exists') and state in ('stale', 'unknown'):
            label = t('output_' + state, lang)
            job_html += f"<span class='small-note'>{target.upper()} · {escape(label)}</span>"
    if item.get('ai_en_exists'):
        media_query = quote(item['path'], safe='')
        job_html += (f"<a class='small-link' href='/subtitles/view?media={media_query}&lang=en'>"
                     f"{escape(t('action_view_english_subtitle', lang))}</a>")
    # A subtitle from OpenSubtitles is only the emergency fallback: SubSynq's own AI subtitle can still be made.
    shared = item.get("ambiguous_stem") and not isolated_outputs()
    can_start = not shared and not item.get("ai_sv_exists") and (missing or from_opensubtitles or ("external" in sources and "embedded" not in sources)) and (not job or job.get("status") in (
        "failed", "quality_failed", "completed", "deleted", "cancelled"))
    start_html = ""
    if can_start and token:
        retry = job and job.get('status') in ('failed', 'quality_failed')
        start_label = ('extra_retry' if retry else 'extra_create') if extra else 'action_create_subtitle'
        start_html = (
            "<form action='/jobs/start' method='post' class='start-job-form preserve-seasons'>"
            f"<input type='hidden' name='token' value='{escape(token)}'>"
            f"<input type='hidden' name='media_path' value='{escape(item['path'])}'>{show_input(show)}"
            f"<input type='hidden' name='view_version' value='{publication.item_view(item)}'>"
            f"{render_audio_track_choice(item, lang)}"
            f"<button type='submit' class='small-button'>{escape(t(start_label, lang))}</button></form>"
        )
    if token and not_active and not item.get('ambiguous_stem') and not item.get('ai_sv_exists') and opensubtitles.enabled(CONFIG):

        fallback = opensubtitles.render_button(item['path'], token, track_choice=sync_track_choice(item, job, lang),
                                                  return_kind=item.get('kind', ''),
                                                  return_show=show if show != 'all' else '')
    kind_label_keys = {'episode': 'kind_label_episode', 'movie': 'kind_label_movie'}
    kind_label = t(kind_label_keys.get(item.get('kind'), 'kind_label_media'), lang)
    can_delete = bool(item.get('ai_sv_exists')) and not_active and not shared
    bulk_box = ""
    if token and (can_start or can_delete):
        # Belongs to the single bulk form above the list (form= attribute), since
        # every row already holds its own forms and HTML forms cannot nest.
        bulk_box = (f"<input type='checkbox' class='bulk-check' name='media_path' form='bulk-form' "
                    f"value='{escape(item['path'], quote=True)}' data-start='{int(bool(can_start))}' "
                    f"data-delete='{int(can_delete)}' data-recreate='{int(can_delete)}' data-delete-version='{removal_version(item)}' data-view-version='{publication.item_view(item)}' aria-label='{escape(item['name'], quote=True)}'> ")
    if extra:
        primary = cancel if not not_active else view or start_html
        if not not_active:
            job_html += view
        return extra_library.row(item, lang, bulk_box, status, status_class, job, primary,
                                 job_html + fallback + visible_delete)
    start_html += visible_delete + fallback
    pill = f"<span class='subtitle-status {status_class}'>{status}</span>"
    if not not_active:
        # A job is working: its progress, message and cancel button stay in view.
        status_cell = pill + job_html
    elif job_html.strip():
        # Everything else (the reason a run failed, the models used, view / recreate / delete) sits behind the
        # status pill, so the list stays quiet; the main action (create the subtitle) stays visible below it.
        status_cell = (f"<details class='row-more'><summary title='{escape(t('row_more_hint', lang), quote=True)}'>"
                       f"{pill}</summary><div class='row-more-body'>{job_html}</div></details>{start_html}")
    else:
        status_cell = pill + start_html
    return (
        f"<tr{row_class}><td class='filename'>{bulk_box}{episode}{escape(item['name'])}<br>"
        f"<small>{escape(kind_label)} · "
        f"{format_file_size(item['size_bytes'])}</small>{render_tracks(item)}</td>"
        f"<td>{status_cell}</td></tr>"
    )


ACTIVE_JOB_STATUSES = frozenset({"queued", "transcribing", "translating", "verifying", "writing",
                                 "cancel_requested", "delete_queued", "deleting",
                                 "restart_queued", "restarting"})


def render_bulk_bar(selected, token, lang="sv", show="all", *, compact=False):
    """One form for acting on many ticked library rows at once (see render_media_row)."""
    def bulk_label(key):
        return escape(t(('extra_bulk_' if compact or selected == 'media' else 'bulk_') + key, lang))

    confirm_start = escape(t("bulk_confirm_start", lang), quote=True)
    confirm_delete = escape(t("bulk_confirm_delete", lang), quote=True)
    confirm_recreate = escape(confirm_rerun("bulk_confirm_recreate", None, lang), quote=True)
    return (
        "<form id='bulk-form' class='bulk-bar preserve-seasons' data-bulk-bar action='/jobs/bulk' method='post'>"
        f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
        f"<input type='hidden' name='return_kind' value='{escape(selected, quote=True)}'>{show_input(show)}"
        + (f"<small class='muted'>{escape(t('season_bulk_scope', lang))}</small>" if compact and selected=='episode' else '')
        + f"<p class='muted' data-bulk-hint hidden>{escape(t('bulk_none_usable', lang))}</p>"
        f"<p class='muted'><strong><span data-bulk-count>0</span> {escape(t('bulk_selected', lang))}</strong> · "
        f"<button type='button' class='small-button' data-bulk-select='start'>{bulk_label('select_missing')}</button> "
        f"<button type='button' class='small-button' data-bulk-select='delete'>{bulk_label('select_ai')}</button> "
        f"<button type='button' class='small-button' data-bulk-select='none'>{bulk_label('select_none')}</button></p>"
        "<p><button type='submit' name='action' value='start' class='small-button' "
        f"data-confirm='{confirm_start}'>{bulk_label('start')} (<span data-usable>0</span>)</button> "
        "<button type='submit' name='action' value='delete' class='small-button danger' "
        f"data-confirm='{confirm_delete}'>{bulk_label('delete')} (<span data-usable>0</span>)</button> "
        "<button type='submit' name='action' value='recreate' class='small-button danger' "
        f"data-confirm='{confirm_recreate}'>{bulk_label('recreate')} (<span data-usable>0</span>)</button></p>"
        "<p class='bulk-ask' data-bulk-ask hidden><strong data-bulk-ask-text></strong> "
        f"<button type='button' class='small-button' data-bulk-yes>{escape(t('bulk_ask_yes', lang))}</button> "
        f"<button type='button' class='small-button' data-bulk-no>{escape(t('bulk_ask_no', lang))}</button></p></form>")


def render_library_filter(selected, show, total, missing, lang="sv"):
    """Two links above the list: every file, or only the files that still need a Swedish subtitle."""
    def link(value, label, count):
        href = f"/library?kind={selected}" + ("&show=missing" if value == "missing" else "")
        current = " aria-current='true'" if show == value else ""
        return f"<a class='filter-button' href='{escape(href, quote=True)}'{current}>{escape(label)} ({count})</a>"
    return (f"<nav class='library-filter' aria-label='{escape(t('filter_label', lang), quote=True)}'>"
            f"<span class='filter-label'>{escape(t('filter_label', lang))}</span>"
            f"{link('all', t('filter_all', lang), total)}{link('missing', t('filter_missing', lang), missing)}</nav>")


LIBRARY_ROOT_NAMES = ("tv", "movies", "extra")
EXTRAS_FOLDER = re.compile(r"(specials?|extras?|featurettes?|bonus|behind the scenes|deleted scenes|trailers?)\b", re.IGNORECASE)


def series_identity(item):
    """(series, category) from the folder layout, so /tv/Animation/Sample Series B/Season 1/x.mkv is the series
    "Sample Series B" in the category "Animation" (a scan saved earlier named the series after the category folder).
    The folder above the LAST season folder is the series (an episode may sit in a folder of its own inside the season).
    Without a season folder the scan's choice stands, unless it named the category folder."""
    parts = Path(str(item.get("path") or "")).parts
    folders = list(parts[2:-1]) if len(parts) > 3 and parts[1] in LIBRARY_ROOT_NAMES else []
    stored = item.get("series") or ""
    season_index = max((index for index, folder in enumerate(folders) if SEASON_FOLDER.search(folder)), default=None)
    if season_index is not None and season_index >= 1:
        series_folders = folders[:season_index]
    elif len(folders) >= 2 and stored == folders[0]:
        series_folders = list(folders)
        while len(series_folders) > 1 and EXTRAS_FOLDER.match(series_folders[-1]):
            series_folders.pop()
        if len(series_folders) == 1:
            return stored, ""
    else:
        return stored, ""
    return series_folders[-1], " / ".join(series_folders[:-1])


LAZY_SERIES_MIN_EPISODES = 300      # bigger libraries load a series' seasons when the series is opened


def group_series(items, lang="sv"):
    grouped = {}
    for item in items:
        series, category = series_identity(item)
        grouped.setdefault((series or t("unknown_series", lang), category), {}).setdefault(
            item.get("season") or t("no_season", lang), []).append(item)
    return grouped


def series_group_name(series, category):
    return f"{category} / {series}" if category else series


def render_seasons(group_name, seasons, token, jobs, ignore_existing, lang, show="all", *, rich=False, defer=False):
    """The season blocks (with their episode rows) of ONE series."""
    output = []
    for season in sorted(seasons, key=lambda label: (
            seasons[label][0].get("season_number") is None,
            seasons[label][0].get("season_number") or 0, label.casefold())):
        episodes = sorted(seasons[season], key=lambda item: (
            item.get("episode_number") is None, item.get("episode_number") or 0,
            item["name"].casefold()))
        missing = sum(needs_swedish_subtitle(item, ignore_existing) for item in episodes)
        missing_text = (f" · {missing} {t('missing_subtitle_suffix', lang)}" if missing
                        else f" · {t('all_have_subtitle', lang)}")
        rows = "" if defer else "".join(
            render_media_row(item, nested=True, token=token, job=jobs.get(item['path']),
                             ignore_existing=ignore_existing, lang=lang, show=show, extra=rich) for item in episodes)
        index = f" data-index='{extra_library.season_index(episodes, jobs)}'" if rich else ""
        loading = (f"<small data-loading hidden>{escape(t('series_loading', lang))}</small>"
                   f"<button type='button' data-load-retry hidden>{escape(t('extra_retry', lang))}</button>"
                   if rich else "")
        cover = group_cover('season',group_name,season) if rich else ''
        season_key = escape(f"{group_name}␟{season}", quote=True)
        output.append(
            f"<details class='season-group' data-season='{season_key}'{index}><summary>"
            f"<span class='folder-icon' aria-hidden='true'></span> "
            f"{cover}<span class='season-label'>{escape(season)}</span> <small>{len(episodes)} {escape(t('episodes_count', lang))}{missing_text}</small></summary>{loading}"
            f"<table class='stack files'><thead><tr><th>{escape(t('table_header_episode', lang))}</th>"
            f"<th>{escape(t('table_header_subtitle', lang))}</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></details>")
    return "".join(output)


def render_series_body(items, group_name, token="", jobs=None, ignore_existing=False, lang="sv", show="all"):
    """The seasons of one series for the lazily loaded part of a big library, or None when there is no such series."""
    jobs = jobs or {}
    for (series, category), seasons in group_series(items, lang).items():
        if series_group_name(series, category) == group_name:
            return render_seasons(group_name, seasons, token, jobs, ignore_existing, lang, show)
    return None


def library_kind(query):
    kind = query.get('kind', ['media'])[0]
    if kind not in scan_state.LIBRARY_ROOTS:
        raise ValueError('Unknown library')
    return kind


def extra_resource(resource, query):
    kind = library_kind(query)
    roots = tuple(scan_state.LIBRARY_ROOTS.values())
    keys = set(query.get('ids', [''])[0].split(','))
    with contextlib.closing(sqlite3.connect(DATABASE, timeout=2)) as connection, connection as db:
        db.row_factory = sqlite3.Row
        items = extra_details.lookup(db, keys, roots, kind)
        if resource == 'reviews':
            return extra_details.reviews(db, CONFIG, items)
        if len(keys) != 1 or not items:
            raise ValueError('Unknown file')
        item = next(iter(items.values()))
        if resource == 'history':
            pref = db.execute("SELECT value FROM metadata WHERE key='ui_language'").fetchone()
            lang = 'en' if pref and pref[0] == 'en' else 'sv'
            before = int(query.get('before', [2**63-1])[0])
            return extra_details.history(db, CONFIG, item, before, lambda s: queue_status_label(s, lang))

        def busy():
            marks = ','.join('?' for status in ACTIVE_JOB_STATUSES)
            return SCAN_STATUS.running or db.execute(
                f'SELECT 1 FROM subtitle_jobs WHERE status IN ({marks}) LIMIT 1', tuple(ACTIVE_JOB_STATUSES)).fetchone()
        settings = artwork_settings.load(CONFIG)
        if not settings['video'] or (kind=='episode' and settings['shield']):
            return b''
        return extra_preview.thumbnail(item, item['mount'], busy, cache=False)


def artwork_busy():
    if SCAN_STATUS.running:
        return True
    working = ACTIVE_JOB_STATUSES - {'queued','restart_queued','delete_queued'}
    marks = ','.join('?' for _ in working)
    with contextlib.closing(sqlite3.connect(DATABASE,timeout=1)) as connection, connection as db:
        return bool(db.execute(f'SELECT 1 FROM subtitle_jobs WHERE status IN ({marks}) LIMIT 1',
                               tuple(working)).fetchone())


def group_cover(level, group_name, label=''):
    key = artwork.group_key(level,group_name,label)
    return (f"<span class='art-group' data-art='{key}' data-level='{level}' aria-hidden='true'>"
            "<span>◇</span></span>")


def extra_context(token, lang, kind):
    return extra_library._digest((token, lang, kind, opensubtitles.enabled(CONFIG), artwork_settings.load(CONFIG)['version']))


def series_stamp(items, jobs, ignore):
    # Progress changes should only refresh the affected row, not rebuild the tree.
    return extra_library._digest((ignore, [
        (m['_id'], m.get('series'), m.get('season'), m.get('episode_code'), m.get('mtime_ns'),
         m.get('size_bytes'), m.get('probe'), m.get('ai_sv_exists'), m.get('embedded_sv_exists'),
         subtitle_sources(m), m.get('ambiguous_stem'), (jobs.get(m['path']) or {}).get('status') in ('failed', 'quality_failed'))
        for m in items]))


# One bounded snapshot for consecutive batches from the same tab. Invalidate on
# scan, status or display changes. Progress only invalidates individual rows.
# Never cache a form token or mutate the snapshot used by another request.
_snapshot_lock = threading.Lock()
_snapshot_cache = None


def library_snapshot(raw, kind, show, jobs, ignore, lang):
    global _snapshot_cache
    version = (hashlib.sha256(raw).digest(), kind, show, {path:j.get("status") for path,j in jobs.items()}, ignore, lang)
    with _snapshot_lock:
        if _snapshot_cache and _snapshot_cache[0] == version:
            _, result, previous = _snapshot_cache
            if previous == jobs:
                return result
            counts, coverage, catalog, stamp = result
            changed = {}
            for path, job in jobs.items():
                if job == previous.get(path):
                    continue
                key = extra_library.media_key(path)
                if key in catalog:
                    item = catalog[key]
                    source = {k:v for k,v in item.items() if k not in ('_title','_id','_rev')}
                    revision = extra_library.row_revision(source, item['_title'], job, ignore)
                    changed[key] = dict(item, _rev=revision)
            if changed:
                result = counts, coverage, catalog | changed, stamp
            _snapshot_cache = version, result, jobs
            return result
        items = [m for m in json.loads(raw).get('items', []) if m.get('kind', 'media') == kind]
        counts, coverage, visible = extra_library.snapshot(
            items, jobs, ignore, show, ACTIVE_JOB_STATUSES, needs_swedish_subtitle)
        stamp = series_stamp(visible, jobs, ignore) if kind == 'episode' else ''
        result = counts, coverage, {m['_id']:m for m in visible}, stamp
        _snapshot_cache = (version, result, jobs) if len(raw) <= 16*1024*1024 else None
        return result


def extra_rows(query):
    """Authenticated read-only snapshot. An idle tab only requests short row revisions."""
    kind = library_kind(query)
    show = library_show(query.get('show', ['all'])[0], kind)
    requested = set(filter(None, query.get('ids', [''])[0].split(',')))
    if len(requested) > 60:
        raise ValueError('Too many rows')
    with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
        data = dict(db.execute("SELECT key,value FROM metadata WHERE key IN "
                               "('library_scan','ui_language','ignore_existing_subtitle')"))
    jobs = latest_jobs(DATABASE)
    ignore = data.get('ignore_existing_subtitle') == '1'
    lang = 'en' if data.get('ui_language') == 'en' else 'sv'
    counts, coverage, catalog, stamp = library_snapshot(
        (data.get('library_scan') or '{}').encode(), kind, show, jobs, ignore, lang)
    rows = {key: render_media_row(m, token=SCAN_TOKEN, job=jobs.get(m['path']), ignore_existing=ignore,
                                  lang=lang, show=show, extra=True)
            for key in requested if (m := catalog.get(key))}
    selected = requested or catalog
    # A new tree carries a full manifest once. Idle tabs need only expanded seasons.
    if kind == 'episode' and not requested and query.get('stamp', [''])[0] == stamp and 'watch' in query:
        selected = query['watch'][0].split(',')
    result = {'counts': counts, 'coverage': coverage, 'rows': rows, 'context': extra_context(SCAN_TOKEN, lang, kind),
              'versions': {key:catalog[key]['_rev'] for key in selected if key in catalog}}
    if kind == 'episode':
        result['stamp'] = stamp
        if not requested and query.get('stamp', [''])[0] != stamp:
            result['tree'] = render_library(list(catalog.values()), kind, SCAN_TOKEN, jobs, ignore, lang, show,
                                            rich=True, skeleton=True)
    return result


def render_extra_page(library, paths, items, jobs, ignore_existing, show, token, scanning, notice, lang, kind="media"):
    """One category per file. Active jobs take precedence over subtitle coverage."""
    counts, coverage, visible = extra_library.snapshot(
        items, jobs, ignore_existing, show, ACTIVE_JOB_STATUSES, needs_swedish_subtitle)
    percent = round(100 * coverage / len(items)) if items else 0
    labels = {key: t('extra_' + key, lang) for key in
              ('ai', 'embedded', 'opensub', 'external', 'none', 'unknown', 'eta', 'empty', 'no_match',
               'trailers', 'bonus', 'versions', 'other', 'approved', 'unrated', 'uncertain', 'retry',
               'loading', 'load_error', 'earlier', 'no_jobs', 'report', 'time', 'time_missing', 'remove',
               'saved', 'storage_error', 'full', 'no_video')}
    labels.update(matches=t('library_matches', lang), noneMissing=t('filter_none_missing', lang),
                  count=t('filter_count', lang), files=t('library_files', lang))
    title = t('library_files' if show == 'all' else 'filter_count', lang).format(shown=len(visible), total=len(items))
    config = escape(json.dumps(labels, ensure_ascii=False))
    meter = (f"<div class='coverage'><span><b data-share>{percent}%</b> "
             f"{escape(t('extra_coverage', lang))}</span>"
             f"<meter min='0' max='100' value='{percent}' aria-label='{escape(t('extra_coverage', lang))}'></meter></div>")
    compact = (f"<button type='button' class='extra-compact' aria-pressed='false'>"
               f"{escape(t('extra_compact', lang))}</button>")
    stamp = series_stamp(visible, jobs, ignore_existing) if kind == 'episode' else ''
    scan = render_scan_buttons(kind, library, scanning, token, lang, show)
    filters = extra_library.overview(counts, show, lang, kind)
    if items:
        listing = render_library(visible, kind, token, jobs, ignore_existing, lang, show, rich=True)
        prompt = escape(t('extra_search' if kind == 'media' else 'library_search_' + kind, lang), quote=True)
        sort = extra_library.sort_controls(lang, True, kind)
        controls = (f"<div class='extra-tools'><input type='search' class='extra-search' data-extra-search "
                    f"placeholder='{prompt}' aria-label='{prompt}' autocomplete='off'>{sort}{extra_library.toolbar(lang)}"
                    "<details class='extra-bulk'>"
                    f"<summary>{escape(t('extra_select', lang))} <span data-extra-count>0</span></summary>"
                    f"{render_bulk_bar(kind, token, lang, show, compact=True)}</details></div>")
        controls = extra_library.view_controls(lang, compact) + controls
    else:
        controls = ''
        listing = f"<p class='extra-empty'>{escape(t('no_video_files', lang))}</p>"
    folders = []
    for name, info in paths.items():
        state = ('extra_connected' if info['exists'] else
                 'extra_optional' if name in scan_state.OPTIONAL_ROOTS else 'extra_unavailable')
        folders.append(f"<tr><td><code>{escape(name)}</code></td><td>{escape(t(state, lang))}</td></tr>")
    shield = '1' if artwork_settings.load(CONFIG)['shield'] else '0'
    help_key = {'movie':'library_movie_help', 'episode':'library_series_help', 'media':'extra_help'}[kind]
    return ("<div class='extra-library'>"
            f"<div class='card extra-panel' data-show='{show}' data-locale='{lang}' data-labels='{config}' data-context='{extra_context(token, lang, kind)}' data-kind='{kind}' data-stamp='{stamp}' data-shield='{shield}'>"
            "<div class='extra-head'>"
            f"<h2 data-file-count>{escape(title)}</h2>{scan}</div>"
            f"{notice}{filters}{meter}{controls}"
            f"<button type='button' data-stale hidden>{escape(t('library_stale', lang))}</button>"
            f"<small data-offline role='status' hidden>{escape(t('extra_offline', lang))}</small>"
            f"<div class='library-list'>{listing}</div>"
            f"<p data-extra-empty role='status' hidden>{escape(t('extra_no_match', lang))}</p></div>"
            f"{extra_library.dialogs(lang)}"
            f"<details class='card extra-help'><summary>{escape(t('extra_info', lang))}</summary>"
            f"<p>{escape(t(help_key, lang))}</p><table><thead><tr>"
            f"<th>{escape(t('extra_folder', lang))}</th><th>{escape(t('models_col_state', lang))}</th>"
            f"</tr></thead><tbody>{''.join(folders)}</tbody></table></details></div>")


def render_library(items, selected, token="", jobs=None, ignore_existing=False, lang="sv", show="all", *, rich=False, skeleton=False):
    jobs = jobs or {}
    if selected != "episode":
        rows = "".join(render_media_row(item, token=token, job=jobs.get(item['path']),
                                         ignore_existing=ignore_existing, lang=lang, show=show,
                                         extra=rich or selected == "media") for item in items)
        heading = 'extra_heading' if selected == 'media' else 'table_header_file'
        subtitles = 'extra_subtitles' if selected == 'media' else 'table_header_subtitle'
        return (f"<table class='stack files'><thead><tr><th>{escape(t(heading, lang))}</th>"
                f"<th>{escape(t(subtitles, lang))}</th></tr></thead>"
                f"<tbody>{rows}</tbody></table>") if rows or rich or selected == 'media' else f"<p>{escape(t('no_video_files', lang))}</p>"
    grouped = group_series(items, lang)
    lazy = len(items) > LAZY_SERIES_MIN_EPISODES
    output = []
    for series, category in sorted(grouped, key=lambda key: (key[0].casefold(), key[1].casefold())):
        seasons = grouped[(series, category)]
        total_episodes = sum(len(episodes) for episodes in seasons.values())
        total_missing = sum(needs_swedish_subtitle(item, ignore_existing) for episodes in seasons.values()
                            for item in episodes)
        series_missing_text = (f" · {total_missing} {t('missing_subtitle_suffix', lang)}" if total_missing
                               else f" · {t('all_have_subtitle', lang)}")
        group_name = series_group_name(series, category)
        cover = group_cover('series',group_name) if rich else ''
        series_key = escape(group_name, quote=True)
        if rich:
            body = render_seasons(group_name, seasons, token, jobs, ignore_existing, lang, show,
                                  rich=True, defer=lazy or skeleton)
        elif lazy:
            body = (f"<div class='series-body' data-series-body data-failed='{escape(t('series_load_failed', lang), quote=True)}'>"
                    f"<p class='muted'>{escape(t('series_loading', lang))}</p></div>")
        else:
            body = render_seasons(group_name, seasons, token, jobs, ignore_existing, lang, show)
        lazy_attribute = " data-lazy='1'" if lazy and not rich else ""
        output.append(
            f"<details class='series-group' data-series='{series_key}'{lazy_attribute}><summary>"
            f"<span class='folder-icon' aria-hidden='true'></span> "
            f"{cover}<h3>{escape(series)}</h3> <small>{escape(category + ' · ') if category else ''}{len(seasons)} {escape(t('seasons_count', lang))} · "
            f"{total_episodes} {escape(t('episodes_count', lang))}{series_missing_text}</small></summary>"
            f"{body}</details>")
    return "".join(output) if output or rich else f"<p>{escape(t('no_episodes', lang))}</p>"


def initialize():
    CONFIG.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
        db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.executemany("INSERT OR IGNORE INTO metadata VALUES (?, ?)", [
            ("instance_id", str(uuid.uuid4())),
            ("created_at", datetime.now(timezone.utc).isoformat()),
            ("schema_version", "1"),
            ("hardware_preference", "auto"),
            ("theme", "mork"),
            ("accent", ""),
            ("ignore_existing_subtitle", "0"),
            ("auto_scan_enabled", "0"),
            ("auto_start_jobs", "0"),
            ("include_english_subtitle", "0"),
            ("webhook_token", secrets.token_urlsafe(24)),
            ("radarr_root_prefix", ""),
            ("sonarr_root_prefix", ""),
            ("jellyfin_movies_root_prefix", ""),
            ("jellyfin_tv_root_prefix", ""),
            ("emby_movies_root_prefix", ""),
            ("emby_tv_root_prefix", ""),
            ("ui_language", "sv"),
        ])
    initialize_jobs(DATABASE)
    settle_interrupted_files()
    if os.getenv('SUBSYNQ_PIPELINE','standard') == 'standard':
        cloud_lease.initialize(DATABASE)


def library_counts(items):
    counts = {}
    for kind, _label in LIBRARY_KIND_LABELS:
        matching = [item for item in items if item.get("kind", "media") == kind]
        with_subtitle = sum(not needs_swedish_subtitle(item) for item in matching)
        counts[kind] = (len(matching), with_subtitle)
    return counts


def library_subtitle_breakdown(items):
    """Per kind: how many files have Swedish/English/picture-based subtitles."""
    breakdown = {}
    for kind, _label in LIBRARY_KIND_LABELS:
        coverage = [subtitle_coverage(item) for item in items if item.get("kind", "media") == kind]
        breakdown[kind] = {
            "total": len(coverage),
            "sv": sum(1 for entry in coverage if entry["sv"]),
            "en": sum(1 for entry in coverage if entry["en"]),
            "image": sum(1 for entry in coverage if entry["image"]),
            "no_sv": sum(1 for entry in coverage if not entry["sv"]),
            "unprobed": sum(1 for entry in coverage if not entry["probed"]),
        }
    return breakdown


def render_subtitle_coverage(breakdown, lang="sv"):
    kind_keys = {"movie": "kind_movie", "episode": "kind_episode", "media": "kind_media"}
    if not any(row["total"] for row in breakdown.values()):
        return ""
    rows = "".join(
        f"<tr><td>{escape(t(kind_keys[kind], lang))}</td><td>{row['total']}</td><td>{row['sv']}</td>"
        f"<td>{row['en']}</td><td>{row['image']}</td><td>{row['no_sv']}</td></tr>"
        for kind, row in breakdown.items())
    unprobed = sum(row["unprobed"] for row in breakdown.values())
    unprobed_note = (f"<p class='muted'>{escape(t('coverage_unprobed', lang).format(count=unprobed))}</p>"
                     if unprobed else "")
    headers = "".join(f"<th>{escape(t(key, lang))}</th>" for key in (
        "coverage_col_total", "coverage_col_sv", "coverage_col_en",
        "coverage_col_image", "coverage_col_no_sv"))
    return (f"<div class='card'><h2>{escape(t('coverage_heading', lang))}</h2>"
            f"<p class='muted'>{escape(t('coverage_intro', lang))}</p>"
            f"<table><thead><tr><th></th>{headers}</tr></thead><tbody>{rows}</tbody></table>"
            f"{unprobed_note}</div>")


def active_job_count(jobs):
    return sum(1 for job in jobs.values() if job.get("status") in ACTIVE)


def accent_css_block(accent):
    info = ACCENTS.get(accent) or ACCENTS[""]
    if not info["hex"]:
        return ""
    hexcode = escape(info["hex"], quote=True)
    return (f"<style>:root[data-theme] {{ --ac:{hexcode}; --acb: color-mix(in srgb, {hexcode} 16%, transparent); }}</style>")


def render_sidebar(active, active_jobs, hardware, lang="sv", auth_enabled=False):
    def nav_link(href, label, key, count=None):
        classes = "active" if key == active else ""
        count_html = f"<span class='count'>{count}</span>" if count is not None else ""
        current = " aria-current='page'" if key == active else ""
        return f"<a{current} href='{escape(href, quote=True)}' class='{classes}'>{escape(label)}{count_html}</a>"

    kind_keys = {"movie": "kind_movie", "episode": "kind_episode", "media": "kind_media"}
    bibliotek_links = "".join(
        nav_link(f"/library?kind={kind}", t(kind_keys[kind], lang), f"library:{kind}")
        for kind, _label in LIBRARY_KIND_LABELS
    )
    nav_html = (
        "<div class='nav' role='navigation'>"
        + nav_link("/", t("nav_overview", lang), "overview")
        + nav_link("/queue", t("nav_queue", lang), "queue", active_jobs)
        + nav_link("/cleanup", t("nav_cleanup", lang), "cleanup")
        + "<div class='nav-library'>"
        + f"<div class='nav-heading'>{escape(t('nav_library_heading', lang))}</div>"
        + bibliotek_links
        + "</div>"
        + "<div class='nav-spacer' style='height:8px;'></div>"
        + f"<details class='nav-group'{' open' if str(active).startswith('settings') else ''}>"
        + f"<summary>{escape(t('nav_settings_heading', lang))}</summary>"
        + nav_link("/settings", t("nav_settings_general", lang), "settings:general")
        + nav_link("/settings/theme", t("nav_settings_theme", lang), "settings:theme")
        + nav_link("/settings/media", t("nav_settings_media", lang), "settings:media")
        + nav_link("/settings/cloud", t("nav_settings_cloud", lang), "settings:cloud")
        + nav_link("/settings/models", t("nav_settings_models", lang), "settings:models")
        + nav_link("/settings/security", t("nav_settings_security", lang), "settings:security")
        + nav_link("/settings/log", t("nav_settings_log", lang), "settings:log")
        + "</details>"
        + (nav_link("/logout", t("nav_logout", lang), "logout") if auth_enabled else "")
        + "</div>"
    )
    return (
        f"<div><div class='brand'>{icon_img('subsynq', 26)}<span>SubSynq</span></div>" + nav_html + "</div>"
        + render_lokal_motor(hardware, lang)
    )


def render_lokal_motor(hardware, lang="sv"):
    devices = {item["id"]: item for item in hardware["available"]}
    active = devices.get(hardware.get("active"))
    cpu = devices.get("cpu")
    gpu_candidates = [item for item in hardware["available"] if item["id"] != "cpu"]
    gpu = gpu_candidates[0] if gpu_candidates else None
    running = hardware.get("worker_status") == "running"
    resources = hardware.get("resources")
    if resources:
        cpu_fill = f"{resources['cpu_percent']}%"
        cpu_status = f"{resources['cpu_percent']:.0f} %"
        ram_used, ram_total = resources["ram_used_gb"], resources["ram_total_gb"]
        ram_fill = f"{(ram_used / ram_total * 100) if ram_total else 0:.0f}%"
        ram_status = f"{ram_used:.1f} / {ram_total:.1f} GB"
    else:
        cpu_fill = "60%" if running and active and active.get("id") == "cpu" else "6%"
        cpu_status = t("working", lang) if running and active and active.get("id") == "cpu" else t("idle", lang)
        ram_fill = "0%"
        ram_status = t("coming_later", lang)
    gpu_resources = hardware.get("gpu_resources")
    gpu_state_line = ""
    if gpu:
        gpu_running = running and active and active.get("id") == gpu["id"]
        gpu_colour = "var(--ac)" if gpu_running else "var(--wn)"
        gpu_state = t("working", lang) if gpu_running else (t("paused", lang) if not gpu["available"] else t("idle", lang))
        if gpu_resources:
            # Real VRAM usage when the GPU service answered recently -- more
            # informative than a flat "working/idle" guess, and lets the live
            # poll below show something actually changing, same as CPU/RAM.
            # The sidebar is narrow, so the working/idle/paused state gets its own
            # small line under the bar instead of sharing the figure's row.
            vram_used, vram_total = gpu_resources["vram_used_gb"], gpu_resources["vram_total_gb"]
            gpu_fill = f"{(vram_used / vram_total * 100) if vram_total else 0:.0f}%"
            gpu_status = f"{vram_used:.1f} / {vram_total:.1f} GB"
            gpu_state_line = f"<div class='meter-state' data-gpu-state>{escape(gpu_state)}</div>"
        else:
            gpu_status = gpu_state
            gpu_fill = "60%" if gpu_running else "0%"
        gpu_note = f"{escape(gpu['name'])} · {escape(gpu['backend'])}"
    else:
        gpu_status, gpu_fill, gpu_colour = t("none_found", lang), "0%", "var(--mut)"
        gpu_note = t("no_gpu_block_detected", lang)
    if hardware.get("resources_stale"):
        cpu_status = ram_status = gpu_status = "—"
        cpu_fill = ram_fill = gpu_fill = "0%"
        gpu_state_line = ""
    cpu_name = escape(cpu["name"]) if cpu else "CPU"
    note = t("cpu_active_for", lang).format(cpu=cpu_name, gpu=gpu_note)
    return (
        f"<div class='engine-card' data-engine-card><h4>{escape(t('local_engine_heading', lang))}</h4>"
        f"<div class='meter-row'><div class='meter-label'><span class='with-icon'>{icon_img('cpu', 14)}CPU</span>"
        f"<span data-cpu-status>{escape(cpu_status)}</span></div>"
        f"<div class='meter-track'><div class='meter-fill' data-cpu-fill "
        f"style='width:{cpu_fill};background:var(--ok);'></div></div></div>"
        f"<div class='meter-row'><div class='meter-label'><span class='with-icon'>{icon_img('ram', 14)}RAM</span>"
        f"<span data-ram-status>{escape(ram_status)}</span></div>"
        f"<div class='meter-track'><div class='meter-fill' data-ram-fill "
        f"style='width:{ram_fill};background:var(--ac);'></div></div></div>"
        f"<div class='meter-row'><div class='meter-label'><span class='with-icon'>{icon_img('gpu', 14)}GPU VRAM</span>"
        f"<span data-gpu-status>{escape(gpu_status)}</span></div>"
        f"<div class='meter-track'><div class='meter-fill' data-gpu-fill "
        f"style='width:{gpu_fill};background:{gpu_colour};'></div></div>{gpu_state_line}</div>"
        f"<div class='engine-note'>{note}</div>"
        "</div>"
    )


def render_stat_cards(counts, active_jobs, lang="sv"):
    cards = []
    kind_keys = {"movie": "kind_movie", "episode": "kind_episode", "media": "kind_media"}
    for kind, _label in LIBRARY_KIND_LABELS:
        label = t(kind_keys[kind], lang)
        total, with_subtitle = counts.get(kind, (0, 0))
        sub_text = t("stat_has_subtitle", lang).format(count=with_subtitle, total=total)
        cards.append(
            f"<a class='stat-card' href='/library?kind={kind}'><div class='label'>{escape(label.upper())}</div>"
            f"<div class='value'>{total}</div>"
            f"<div class='sub'>{escape(sub_text)}</div>"
            f"<meter min='0' max='{max(total, 1)}' value='{with_subtitle}' aria-label='{escape(sub_text)}'></meter></a>"
        )
    queue_sub = (t("jobs_queued_now", lang).format(count=active_jobs) if active_jobs
                else t("no_jobs_queued_now", lang))
    cards.append(
        f"<a class='stat-card accent' href='/queue'><div class='label'>{escape(t('queue_label', lang))}</div>"
        f"<div class='value'>{active_jobs}</div>"
        f"<div class='sub'>{escape(queue_sub)}</div></a>"
    )
    return "<div class='stat-grid'>" + "".join(cards) + "</div>"


def pipeline_steps(lang="sv"):
    return (
        ("transcribing", t("pipeline_transcribing", lang), ("Whisper v3 → Silero VAD → språkspecialister" if lang == "sv" else "Whisper v3 → Silero VAD → language specialists") if os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard' else t("pipeline_transcribing_desc", lang)),
        ("translating", t("pipeline_translating", lang), t("pipeline_translating_desc", lang)),
        ("verifying", t("pipeline_verifying", lang), t("pipeline_verifying_desc", lang)),
        ("writing", t("pipeline_writing", lang), t("pipeline_writing_desc", lang)),
    )


STEP_ENGINE_ICONS = {"transcribing": ("whisper", "qwen"), "translating": ("gemma",)}


def render_pipeline_steps(status, lang="sv", model=None):
    """Render the real pipeline stages from the job's own status, not a guess. The step that is running shows the
    model text the worker recorded for it (`model`: e.g. "Översättning med gemma3:27b"); the other steps say what
    they do without naming a model, because which Gemma runs depends on the card (a rented 24 GB card runs the
    27B, not the 12B the page used to claim for the whole job)."""
    steps = pipeline_steps(lang)
    order = [key for key, _label, _desc in steps]
    if status not in order:
        return None
    current_index = order.index(status)
    rows = []
    for index, (_key, label, desc) in enumerate(steps):
        if index < current_index:
            state, dot, step_status = "done", "✓", t("step_done", lang)
        elif index == current_index:
            state, dot, step_status = "active", "●", t("step_active", lang)
            desc = (str(model).strip() or desc) if model else desc
        else:
            state, dot, step_status = "waiting", str(index + 1), t("step_waiting", lang)
        rows.append(
            f"<div class='pipeline-step'><div class='step-dot {state}'>{dot}</div>"
            f"<div class='step-name'>{escape(label)}<br><small class='muted with-icon'>{''.join(icon_img(n, 14) for n in STEP_ENGINE_ICONS.get(_key, ()))}{escape(desc)}</small></div>"
            f"<div class='step-status'>{escape(step_status)}</div></div>"
        )
    return "".join(rows)


def render_overview_job_card(jobs, library_by_path, lang="sv"):
    active = next((job for job in jobs.values() if job.get("status") in (
        "queued", "transcribing", "translating", "verifying", "writing", "cancel_requested")), None)
    if not active:
        return (
            f"<div class='card'><h2>{escape(t('ongoing_job_heading', lang))}</h2>"
            f"<p class='muted'>{escape(t('no_active_jobs_worker_waiting', lang))}</p></div>"
        )
    active = asr_display(active, lang)
    name = library_by_path.get(active["media_path"], {}).get("name", active.get("media_name", ""))
    status_label = queue_status_label(active["status"], lang)
    progress = int(active.get("progress") or 0)
    activity = active.get('_performance_live')
    progress_line = escape(activity) if activity else f'{progress} %'
    steps_html = render_pipeline_steps(active["status"], lang, active.get("model"))
    steps_block = f"<div class='pipeline'>{steps_html}</div>" if steps_html else ""
    return (
        f"<div class='card'><h2>{escape(t('ongoing_job_heading', lang))}</h2>"
        f"<p class='muted'>{escape(name)} · {escape(status_label)}</p>"
        f"<div class='progress-track'><div class='progress-fill' style='width:{progress}%;'></div></div>"
        f"<p class='muted' style='margin:6px 0 0;font-size:12px;'>{progress_line} · {escape(active.get('message') or '')}</p>"
        f"{steps_block}"
        "</div>"
    )


QUEUE_STATUS_KEYS = {
    "queued": "queue_queued", "transcribing": "queue_transcribing", "translating": "queue_translating",
    "verifying": "queue_verifying", "writing": "queue_writing",
    "cancel_requested": "queue_cancel_requested", "delete_queued": "queue_delete_queued",
    "deleting": "queue_deleting", "restart_queued": "queue_restart_queued", "restarting": "queue_restarting",
    "completed": "queue_completed", "failed": "queue_failed", "quality_failed": "queue_quality_failed",
    "deleted": "queue_deleted", "cancelled": "queue_cancelled",
}


def queue_status_label(status, lang="sv"):
    key = QUEUE_STATUS_KEYS.get(status)
    return t(key, lang) if key else (status or "")


# A finished run of a file can be run again from the queue page ("Kör om"; the user 2026-10-25: a small button under the queue and the recent
# events). Only the file's LATEST run, and never one that is still queued or running.
RERUNNABLE_STATUSES = ('failed', 'quality_failed', 'completed', 'cancelled', 'deleted')


def retry_failed_job(database, media_path, job_id, *, replace_existing=False, shown=None):
    with contextlib.closing(sqlite3.connect(database)) as connection, connection as db:
        saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
        ignore = db.execute("SELECT value FROM metadata WHERE key='ignore_existing_subtitle'").fetchone()
    library = json.loads(saved[0]) if saved else {'items': []}
    item = runnable_library_item(library, media_path)
    job = latest_jobs(database).get(media_path)
    if item is None:
        raise ValueError('Filen finns inte i den aktuella biblioteksskanningen.')
    if (not job or job.get('id') != job_id
            or job.get('status') not in RERUNNABLE_STATUSES):
        raise ValueError('Körningen är inte längre den senaste avslutade för filen. Ladda om sidan.')
    if item.get('ai_sv_exists'):
        if not replace_existing or not item.get('ai_sv_path'):
            raise ValueError('En AI-undertext finns redan. Ladda om sidan och bekräfta omkörningen.')
        return enqueue_restart(database, item['path'], item['name'], item['ai_sv_path'], shown=shown)
    if item.get('embedded_sv_exists') and not (ignore and ignore[0] == '1'):
        raise ValueError('Filen har redan en inbäddad svensk undertext.')
    return enqueue_job(database, item['path'], item['name'], job.get('audio_track'), origin='retry', expected_video=item.get('video_id'),
                       shown=shown)


def render_message_badges(message, status):
    if status not in ("completed", "failed", "quality_failed", "cancelled"):
        return ""
    parts = [part.strip() for part in str(message or "").split(" · ") if part.strip()]
    if len(parts) < 2:
        return ""
    pills = []
    for part in parts:
        lowered = part.lower()
        kind = "wn" if ("kan vara fel" in lowered or "may be wrong" in lowered) else ("dg" if ("misslyck" in lowered or "failed" in lowered) else "neutral")
        shown = part if len(part) <= 90 else part[:87] + "…"
        pills.append(f"<span class='pill {kind}' title='{escape(part, quote=True)}'>{escape(shown)}</span>")
    return f"<div class='msg-badges'>{''.join(pills)}</div>"


def current_layout():
    try:
        with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
            row = db.execute("SELECT value FROM metadata WHERE key='layout'").fetchone()
    except sqlite3.Error:
        row = None
    value = LEGACY_LAYOUTS.get(row[0], row[0]) if row else DEFAULT_LAYOUT
    return value if value in LAYOUTS else DEFAULT_LAYOUT


def render_status_strip(jobs, hardware, lang="sv"):
    try:
        with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
            row = db.execute("SELECT value FROM metadata WHERE key='hardware_preference'").fetchone()
        preference = row[0] if row else "auto"
    except sqlite3.Error:
        preference = "auto"
    chips = []
    session = cloud_session.load(DATABASE)
    auto_cloud = (os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard' and preference == 'auto'
                  and (cloud_session.starting_gpu(session) or cloud_session.active_gpu(session)))
    if str(preference).startswith("cloud") or auto_cloud:
        chips.append(f"<span class='status-chip ac'><i></i>{escape(t('chip_mode_cloud', lang))}</span>")
        state = session.get("state", "off")
        key = {"ready": "chip_server_ready", "starting": "chip_server_starting", "failed": "chip_server_failed"}.get(state, "chip_server_off")
        colour = {"ready": "ok", "starting": "wn", "failed": "dg"}.get(state, "")
        chips.append(f"<a class='status-chip {colour}' href='/settings/cloud'><i></i>{escape(t(key, lang))}</a>")
    elif preference == "cpu":
        chips.append(f"<span class='status-chip ok'><i></i>{escape(t('chip_mode_cpu', lang))}</span>")
    else:
        devices = {item["id"]: item for item in hardware.get("available", [])}
        active = devices.get(hardware.get("active")) or devices.get("cpu")
        chips.append(f"<span class='status-chip ok'><i></i>{escape(t('chip_mode_device', lang).format(device=(active or {}).get('name', 'CPU')))}</span>")
    count = active_job_count(jobs)
    chips.append(f"<a class='status-chip{' ac' if count else ''}' href='/queue'><i></i>"
                 f"{escape(t('chip_queue', lang).format(count=count) if count else t('chip_queue_empty', lang))}</a>")
    return f"<div class='status-strip' role='status'>{''.join(chips)}</div>"


def job_number_html(job_id, lang="sv"):
    try:
        number = str(int(job_id))
    except (TypeError, ValueError):
        number = str(job_id or '').strip()
        if not number:
            return ''
    if number == '0':
        return ''
    return f"<span class='job-no' title='{escape(t('queue_job_number', lang).format(number=number), quote=True)}'>#{escape(number)}</span> "


def render_queue_job_row(job, library_by_path, token, *, cancellable, lang="sv", history_page=1):
    job = asr_display(job, lang)
    icons = {"movie": "🎬", "episode": "📺", "media": "🎞️"}
    kind = library_by_path.get(job.get("media_path"), {}).get("kind", "media")
    icon = icons.get(kind, "🎞️")
    status = job.get("status")
    label = queue_status_label(status, lang)
    pill_class = {"quality_failed": "dg", "failed": "dg", "cancelled": "neutral",
                  "completed": "ok", "deleted": "neutral"}.get(status, "neutral")
    detail_message = doubtful_report.job_message(CONFIG, job)
    message = escape(detail_message)
    badges_html = render_message_badges(detail_message, status)
    details = " · ".join(value for value in (job.get("hardware"), job.get("model")) if value)
    progress_html = ""
    cancel_html = ""
    retry_html = ""
    page_field = f"<input type='hidden' name='history_page' value='{int(history_page)}'>"
    item = library_by_path.get(job.get('media_path'))
    if not cancellable and status in RERUNNABLE_STATUSES and token and item:
        replace = bool(item.get('ai_sv_exists'))
        confirmation = (f" onsubmit=\"return confirm('{escape(confirm_rerun('confirm_restart', item, lang), quote=True)}')\""
                        if replace else '')
        retry_html = (
            f"<form action='/jobs/retry' method='post'{confirmation}>{page_field}"
            f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
            f"<input type='hidden' name='media_path' value='{escape(job.get('media_path') or '', quote=True)}'>"
            f"<input type='hidden' name='job_id' value='{int(job.get('id') or 0)}'>"
            f"<input type='hidden' name='view_version' value='{publication.item_view(item)}'>"
            f"<input type='hidden' name='replace_existing' value='{int(replace)}'>"
            f"<button type='submit' class='small-button'>{escape(t('action_retry_failed', lang))}</button></form>")
    delete_html = ""
    if (not cancellable and status in ('quality_failed', 'failed') and token and item and not item.get('ai_sv_exists')
            and opensubtitles.enabled(CONFIG)):

        retry_html += opensubtitles.render_button(job.get('media_path'), token, track_choice=sync_track_choice(item, job, lang))
    if not cancellable and status in RERUNNABLE_STATUSES and token and item and item.get('ai_sv_exists') and item.get('ai_sv_path'):
        # The user 2026-10-25: delete the subtitle from the queue page too, not only from the library lists.
        delete_html = (
            "<form action='/jobs/delete' method='post' "
            f"onsubmit=\"return confirm('{escape(t('confirm_delete', lang), quote=True)}')\">"
            f"<input type='hidden' name='delete_version' value='{removal_version(item)}'>"
            f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
            f"<input type='hidden' name='media_path' value='{escape(job.get('media_path') or '', quote=True)}'>"
            f"<input type='hidden' name='return_kind' value='queue'>{page_field}"
            f"<button type='submit' class='small-button danger'>{escape(t('action_delete', lang))}</button></form>")
    if cancellable:
        progress = int(job.get("progress") or 0)
        progress_html = (f"<div class='progress-track' style='margin-top:6px;'>"
                         f"<div class='progress-fill' style='width:{progress}%;'></div></div>")
        if job.get('_performance_live'):
            progress_html += f"<p class='muted'>{escape(job['_performance_live'])}</p>"
        steps_html = render_pipeline_steps(status, lang, job.get("model"))
        if steps_html:
            progress_html += f"<div class='pipeline tight'>{steps_html}</div>"
        if status in CANCELLABLE and token:
            cancel_html = (
                "<form action='/jobs/cancel' method='post' "
                f"onsubmit=\"return confirm('{escape(t('confirm_cancel_job', lang), quote=True)}')\">"
                f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
                f"<input type='hidden' name='media_path' value='{escape(job.get('media_path') or '', quote=True)}'>"
                "<input type='hidden' name='return_kind' value='queue'>"
                f"<input type='hidden' name='job_id' value='{int(job.get('id') or 0)}'>"
                f"<button type='submit' class='small-button danger'>{escape(t('action_cancel_short', lang))}</button></form>"
            )
    return (
        "<div class='queue-row' style='align-items:flex-start;flex-wrap:wrap;'>"
        f"<div class='kind-icon'>{icon}</div>"
        f"<div class='title'>{job_number_html(job.get('id'), lang)}{escape(job.get('media_name') or job.get('media_path') or '')}"
        f"<span class='job-msg-wrap{' has-badges' if badges_html else ''}'><br><small class='muted job-msg'>{message}</small>{badges_html}</span>{progress_html}"
        + (f"<br><small class='muted'>{escape(details)}</small>" if details else "")
        + (source_audit_view.queue_summary(CONFIG, job, job['_audit_instance'], lang)
           if job.get('_audit_instance') and status not in ('deleted', 'queued', 'restart_queued') else "")
        + (doubtful_report.queue_review(CONFIG, job.get('id'), lang) if status == 'completed' else "")
        + ("<br><small>" + doubtful_report.report_link(
            job['id'], lang, job_report=os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard') + "</small>"
           if status == 'completed' and doubtful_report.has_report(CONFIG, job.get('id') or 0) else "")
        + (f"<br><small><a href='/reports/acoustic?job={job['id']}'>{escape(t('acoustic_link', lang))}</a></small>"
           if acoustic_report.available(CONFIG, job) else "")
        + (f"<br><small><a href='/reports/performance?job={int(job['id'])}'>{escape(t('perf_link', lang))}</a></small>"
           if job_performance.available(CONFIG, job) else "")
        + "</div>"
        f"<span class='pill {pill_class}'>{escape(label)}</span>{cancel_html}{retry_html}{delete_html}</div>"
    )


PROCESSING_STATUSES = ("transcribing", "translating", "verifying", "writing", "cancel_requested", "restarting", "deleting")
# Waiting work of every kind: a re-run of a file that has an AI subtitle ("Kör om") waits as restart_queued and a removal as delete_queued.
# The menu counts them (jobs.ACTIVE) and so must the queue card (the user 2026-10-25: "3 i kö" in the menu, "Kö · 0" on the page).
WAITING_STATUSES = CANCELLABLE_WAITING


def paginate(items, page, per_page=7):
    page = max(1, page)
    total_pages = max(1, (len(items) + per_page - 1) // per_page)
    page = min(page, total_pages)
    start = (page - 1) * per_page
    return items[start:start + per_page], page, total_pages


def render_pagination(param, page, total_pages, base='/queue', lang="sv"):
    if total_pages <= 1:
        return ""
    previous_label = escape(t('pagination_previous', lang))
    next_label = escape(t('pagination_next', lang))
    prev_html = (f"<a href='{base}?{param}={page - 1}'>{previous_label}</a>" if page > 1
                else f"<span class='muted'>{previous_label}</span>")
    next_html = (f"<a href='{base}?{param}={page + 1}'>{next_label}</a>" if page < total_pages
                else f"<span class='muted'>{next_label}</span>")
    page_of = escape(t('pagination_page_of', lang).format(page=page, total=total_pages))
    return f"<div class='pagination'>{prev_html}<span class='muted'>{page_of}</span>{next_html}</div>"


def render_history_controls(visible_count, hidden_count, token, lang):
    def form(path, label, title=''):
        return (f"<form action='{path}' method='post' style='display:inline'>"
                f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
                f"<button type='submit' class='small-button' title='{escape(title, quote=True)}'>{escape(label)}</button></form>")
    parts = []
    if visible_count and token:
        parts.append(form('/jobs/history/clear', t('history_clear', lang), t('history_clear_hint', lang)))
    if hidden_count and token:
        parts.append(f"<span class='muted'>{escape(t('history_hidden_note', lang).format(n=hidden_count))}</span> "
                     + form('/jobs/history/show', t('history_show', lang)))
    return f"<p class='history-controls' style='display:flex;gap:10px;align-items:center;flex-wrap:wrap'>{' '.join(parts)}</p>" if parts else ''


def render_queue_content(library_items, jobs, token, queue_page=1, history_page=1, lang="sv", hidden_ids=frozenset()):
    library_by_path = {item["path"]: item for item in library_items}
    all_jobs = list(jobs.values())
    processing = sorted((job for job in all_jobs if job.get("status") in PROCESSING_STATUSES),
                        key=lambda job: job.get("updated_at") or "", reverse=True)
    queued = sorted((job for job in all_jobs if job.get("status") in WAITING_STATUSES),
                    key=lambda job: job.get("updated_at") or "")
    finished_all = sorted((job for job in all_jobs if job.get("status") not in ACTIVE),
                          key=lambda job: job.get("updated_at") or "", reverse=True)
    finished = [job for job in finished_all if job.get("id") not in hidden_ids]
    hidden_count = len(finished_all) - len(finished)

    processing_body = "".join(render_queue_job_row(job, library_by_path, token, cancellable=True, lang=lang)
                              for job in processing) or f"<p class='muted'>{escape(t('no_active_jobs', lang))}</p>"

    queued_items, queued_page, queued_pages = paginate(queued, queue_page)
    queued_body = "".join(render_queue_job_row(job, library_by_path, token, cancellable=True, lang=lang)
                          for job in queued_items) or f"<p class='muted'>{escape(t('no_queued_jobs', lang))}</p>"

    finished_items, history_page, history_pages = paginate(finished, history_page)
    finished_body = "".join(render_queue_job_row(job, library_by_path, token, cancellable=False, lang=lang, history_page=history_page)
                            for job in finished_items) or f"<p class='muted'>{escape(t('history_cleared_empty' if hidden_count else 'no_history_yet', lang))}</p>"

    return (
        f"<div data-jobs-signature='{jobs_signature(jobs)}'>"
        f"<div class='card'><h2>{escape(t('active_jobs_heading', lang))} · {len(processing)}</h2>{processing_body}</div>"
        f"<div class='card'><h2>{escape(t('queue_heading', lang))} · {len(queued)}</h2>{queued_body}"
        f"{render_pagination('queue_page', queued_page, queued_pages, lang=lang)}</div>"
        f"<div class='card'><h2>{escape(t('recent_events_heading', lang))}</h2>{render_history_controls(len(finished), hidden_count, token, lang)}{finished_body}"
        f"{render_pagination('page', history_page, history_pages, lang=lang)}</div></div>"
    )


def render_overview_content(library_items, jobs, hardware, preference, token, lang="sv",
                             cloud_providers=(), cloud_profile=None, after_hardware=""):
    counts = library_counts(library_items)
    queued = active_job_count(jobs)
    library_by_path = {item["path"]: item for item in library_items}
    return (
        render_hardware(hardware, preference, token, return_to="/", lang=lang,
                        cloud_providers=cloud_providers, cloud_profile=cloud_profile)
        + after_hardware
        + render_stat_cards(counts, queued, lang)
        + render_subtitle_coverage(library_subtitle_breakdown(library_items), lang)
        + render_overview_job_card(jobs, library_by_path, lang)
    )


def render_language_content(lang, token, saved=False):
    saved_notice = f"<p class='success' role='status'>{escape(t('language_saved', lang))}</p>" if saved else ""
    options = (("sv", "Svenska"), ("en", "English"))
    chips = "".join(
        f"<label class='accent-chip{' selected' if key == lang else ''}'>"
        "<input type='radio' name='ui_language' value='" + escape(key, quote=True) + "'"
        + (" checked" if key == lang else "") + " style='display:none;' "
        "onchange='this.closest(\"form\").requestSubmit()'>"
        f"{escape(label)}</label>"
        for key, label in options
    )
    return (
        "<div class='card'><h2>" + escape(t("ui_language_label", lang)) + "</h2>"
        + saved_notice
        + f"<p class='muted'>{escape(t('ui_language_note', lang))}</p>"
        "<form action='/settings/language' method='post'>"
        f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
        f"<div class='accent-row'>{chips}</div>"
        "</form></div>"
    )


def render_settings_content(theme, accent, hardware, preference, token, saved,
                            instance_id="", cloud_profile=None, cloud_saved=False,
                            ignore_existing_subtitle=False, automation_saved=False,
                            auto_scan_enabled=False, auto_start_jobs=False,
                            include_english_subtitle=False, lang="sv",
                            language_saved=False, cloud_providers=(), confirm_actions=True):
    automation_notice = ("<p class='success' role='status'>✓ Automatiseringen är sparad.</p>"
                         if automation_saved else "")
    ignore_checked = " checked" if ignore_existing_subtitle else ""
    scan_checked = " checked" if auto_scan_enabled else ""
    start_checked = " checked" if auto_start_jobs else ""
    english_checked = " checked" if include_english_subtitle else ""
    confirm_checked = " checked" if confirm_actions else ""
    return (
        render_language_content(lang, token, saved=language_saved)
        + render_hardware(hardware, preference, token, saved=saved, return_to="/settings", lang=lang,
                          cloud_providers=cloud_providers, cloud_profile=cloud_profile)
        + "<div class='card'><h2>Undertexter och jobb</h2>"
        + automation_notice
        + "<form action='/settings/automation' method='post'>"
        f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
        "<label class='checkbox-row'>"
        f"<input type='checkbox' name='ignore_existing_subtitle' value='1'{ignore_checked} "
        "onchange='this.closest(\"form\").requestSubmit()'>"
        "<span>Skapa AI-undertext även när en inbäddad eller annan svensk undertext redan finns "
        "(t.ex. PGS)</span></label>"
        "<p class='muted'>Normalt hoppar SubSynq över filer som redan har svensk textning. "
        "Aktivera det här om du vill att SubSynq ändå ska skapa en egen AI-undertext.</p>"
        "<label class='checkbox-row'>"
        f"<input type='checkbox' name='auto_scan_enabled' value='1'{scan_checked} "
        "onchange='this.closest(\"form\").requestSubmit()'>"
        "<span>Sök efter ny media automatiskt (var 5:e minut)</span></label>"
        "<p class='muted'>Normalt måste du klicka \"Skanna bibliotek\" själv. Aktivera det här "
        "för att låta SubSynq bevaka mapparna åt dig i bakgrunden. Bara mappar där något har lagts till, "
        "tagits bort eller bytt namn läses, och bara nya filer öppnas, så diskarna kan gå ner i viloläge. "
        "Med webhooks från Radarr, Sonarr eller Emby läggs ny media till direkt.</p>"
        "<label class='checkbox-row'>"
        f"<input type='checkbox' name='auto_start_jobs' value='1'{start_checked} "
        "onchange='this.closest(\"form\").requestSubmit()'>"
        "<span>Starta undertextjobb automatiskt för nyupptäckta filer</span></label>"
        "<p class='muted'>Gäller också webhooks från Radarr, Sonarr, Jellyfin och Emby: är den här av köar de inget jobb. "
        "Automatisk sökning ovan krävs för biblioteksskanningen. Gäller bara filer som aldrig haft ett "
        "jobb tidigare — en misslyckad eller underkänd fil körs aldrig om av sig själv.</p>"
        "<label class='checkbox-row'>"
        f"<input type='checkbox' name='include_english_subtitle' value='1'{english_checked} "
        "onchange='this.closest(\"form\").requestSubmit()'>"
        "<span>Skapa engelsk AI-undertext samtidigt (.ai.en.srt)</span></label>"
        "<p class='muted'>Svenska skapas alltid först och är det enda som kan underkänna jobbet. "
        "Engelska är ett tillägg ovanpå en redan godkänd svensk undertext — om den engelska "
        "kvalitetskontrollen underkänner texten sparas ingen engelsk fil, men den svenska påverkas "
        "inte.</p>"
        "<label class='checkbox-row'>"
        f"<input type='checkbox' name='confirm_actions' value='1'{confirm_checked} "
        "onchange='this.closest(\"form\").requestSubmit()'>"
        "<span>Be mig bekräfta (OK-ruta) innan jag startar moln-GPU, tar bort en undertext eller liknande</span></label>"
        "<p class='muted'>Av: åtgärderna utförs direkt, utan OK-ruta. Gäller alla sådana bekräftelser i SubSynq.</p>"
        "</form></div>"
        + "<div class='card'><h2>Installation</h2>"
        f"<p class='muted'>Installation: <code>{escape(instance_id)}</code><br>"
        "Identiteten ska vara densamma efter att containern återskapats.</p></div>"
    )


def webhook_code(path):
    """A webhook address. The page script completes it with the address this page was opened from."""
    return f"<code data-webhook-path='{escape(path, quote=True)}'>{escape(path)}</code>"


def render_media_settings_content(token, webhook_token, radarr_root_prefix, sonarr_root_prefix,
                                   jellyfin_movies_root_prefix="", jellyfin_tv_root_prefix="",
                                   emby_movies_root_prefix="", emby_tv_root_prefix="",
                                   saved=False, token_regenerated=False):
    saved_notice = ("<p class='success' role='status'>✓ Rotmapparna är sparade.</p>"
                    if saved else "")
    regenerated_notice = ("<p class='success' role='status'>✓ Ny webhook-token skapad – "
                          "uppdatera adresserna i Radarr/Sonarr/Jellyfin/Emby.</p>"
                          if token_regenerated else "")
    radarr_path = f"/webhooks/radarr?token={quote(webhook_token, safe='')}"
    sonarr_path = f"/webhooks/sonarr?token={quote(webhook_token, safe='')}"
    jellyfin_path = f"/webhooks/jellyfin?token={quote(webhook_token, safe='')}"
    emby_path = f"/webhooks/emby?token={quote(webhook_token, safe='')}"
    return (
        "<div class='card'><h2>Webhook-token</h2>"
        + regenerated_notice
        + "<p class='muted'>Samma token används av alla fyra kopplingar nedan. Skapar du en ny "
        "måste adresserna uppdateras i alla verktyg som redan använder den gamla.</p>"
        "<form action='/settings/webhook-token' method='post'>"
        f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
        "<button type='submit' class='small-button danger' "
        "onclick=\"return confirm('Skapa en ny webhook-token? De gamla adresserna slutar då "
        "fungera tills de uppdateras överallt.')\">Skapa ny token</button></form>"
        "</div>"
        "<div class='card'><h2>Radarr &amp; Sonarr</h2>"
        "<p class='muted'>Lägg till SubSynq som en \"Webhook\"-anslutning i Radarr respektive "
        "Sonarr (Settings → Connect), en per verktyg, för händelsen \"On Import\"/\"On Upgrade\". "
        "Använd hela adressen nedan. Den börjar med samma adress som du öppnade den här sidan med "
        "(Unraids IP-adress och port, till exempel <code>http://192.168.1.10:8765</code>). Använd inte "
        "containernamnet <code>subsynq</code>: Radarr, Sonarr, Jellyfin och Emby ligger oftast på ett annat "
        "Docker-nätverk och hittar inte det namnet.</p>"
        "<p class='muted'>Radarr: " + webhook_code(radarr_path) + "<br>"
        "Sonarr: " + webhook_code(sonarr_path) + "</p>"
        "<form action='/settings/media' method='post'>"
        f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
        + saved_notice +
        "<label>Radarr rotmapp (om Radarr ser filmerna under en annan sökväg än SubSynqs "
        "eget /movies)<br>"
        f"<input type='text' name='radarr_root_prefix' value='{escape(radarr_root_prefix, quote=True)}' "
        "placeholder='t.ex. /data/movies' style='width:100%;max-width:420px;'></label>"
        "<p class='muted'>Lämna tom om Radarr och SubSynq monterar samma mapp under samma "
        "sökväg (rekommenderat, och det vanliga på Unraid).</p>"
        "<label>Sonarr rotmapp (motsvarande för serier, jämfört med SubSynqs eget /tv)<br>"
        f"<input type='text' name='sonarr_root_prefix' value='{escape(sonarr_root_prefix, quote=True)}' "
        "placeholder='t.ex. /data/tv' style='width:100%;max-width:420px;'></label>"
        "<p class='muted'>Bara händelsen \"Download\" köar ett jobb, och bara när \"Starta undertextjobb automatiskt\" är på "
        "under Inställningar › Allmänt. Andra händelser, inklusive "
        "\"Test\", besvaras men ignoreras.</p>"
        "<p><button type='submit'>Spara rotmappar</button></p>"
        "</form>"
        "</div>"
        "<div class='card'><h2>Jellyfin</h2>"
        "<p class='muted'>Jellyfin saknar inbyggda webhooks och behöver ett tredjeparts "
        "webhook-plugin — dess mall måste skicka med filsökvägen, t.ex. som fältet <code>Path</code>. "
        "Exakt mallsyntax kan skilja mellan plugin-versioner; kontrollera din egen installations "
        "mallredigerare.</p>"
        "<p class='muted'>Jellyfin: " + webhook_code(jellyfin_path) + "</p>"
        "<form action='/settings/media' method='post'>"
        f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
        "<label>Jellyfin filmer-rotmapp (Jellyfins egen sökväg till filmbiblioteket, jämfört med "
        "SubSynqs eget /movies)<br>"
        f"<input type='text' name='jellyfin_movies_root_prefix' value='{escape(jellyfin_movies_root_prefix, quote=True)}' "
        "placeholder='t.ex. /data/movies' style='width:100%;max-width:420px;'></label>"
        "<label>Jellyfin serier-rotmapp (Jellyfins egen sökväg till seriebiblioteket, jämfört med "
        "SubSynqs eget /tv)<br>"
        f"<input type='text' name='jellyfin_tv_root_prefix' value='{escape(jellyfin_tv_root_prefix, quote=True)}' "
        "placeholder='t.ex. /data/tv' style='width:100%;max-width:420px;'></label>"
        "<p class='muted'>Fyll i båda om Jellyfin (vanligt på Linux) monterar filmer och serier som "
        "två helt separata rotmappar istället för en delad överordnad mapp.</p>"
        "<p><button type='submit'>Spara rotmappar</button></p>"
        "</form>"
        "</div>"
        "<div class='card'><h2>Emby</h2>"
        "<p class='muted'>Settings → Notifications → Webhooks (kräver Emby Premiere), händelsen "
        "\"Library – New content\".</p>"
        "<p class='muted'>Emby: " + webhook_code(emby_path) + "</p>"
        "<form action='/settings/media' method='post'>"
        f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
        "<label>Emby filmer-rotmapp (Embys egen sökväg till filmbiblioteket, jämfört med "
        "SubSynqs eget /movies)<br>"
        f"<input type='text' name='emby_movies_root_prefix' value='{escape(emby_movies_root_prefix, quote=True)}' "
        "placeholder='t.ex. /data/movies' style='width:100%;max-width:420px;'></label>"
        "<label>Emby serier-rotmapp (Embys egen sökväg till seriebiblioteket, jämfört med "
        "SubSynqs eget /tv)<br>"
        f"<input type='text' name='emby_tv_root_prefix' value='{escape(emby_tv_root_prefix, quote=True)}' "
        "placeholder='t.ex. /data/tv' style='width:100%;max-width:420px;'></label>"
        "<p class='muted'>Fyll i båda om Emby (vanligt på Linux) monterar filmer och serier som "
        "två helt separata rotmappar istället för en delad överordnad mapp.</p>"
        "<p><button type='submit'>Spara rotmappar</button></p>"
        "</form>"
        "</div>"
    )


def render_theme_content(theme, accent, token, saved):
    flat_cards = []
    immersive_cards = []
    for key, info in THEMES.items():
        bg, sur, ac = info["swatch"]
        selected = " selected" if key == theme else ""
        immersive = info.get("immersive", False)
        if immersive:
            swatch_html = f"<div class='theme-swatch grad' style='background-image:{info['grad']}'></div>"
            badge_html = "<span class='effects-badge'>⚡ Effekter</span>"
            card_class = f"theme-card immersive{selected}"
        else:
            swatch_html = f"<div class='theme-swatch'><span style='background:{bg}'></span><span style='background:{sur}'></span><span style='background:{ac}'></span></div>"
            badge_html = ""
            card_class = f"theme-card{selected}"
        card = (
            f"<label class='{card_class}'>"
            f"{swatch_html}"
            f"<div class='name'>{escape(info['label'])}{badge_html}</div><div class='desc'>{escape(info['desc'])}</div>"
            "<input type='radio' name='theme' value='" + escape(key, quote=True) + "'"
            + (" checked" if key == theme else "") + " style='display:none;' "
            "onchange='this.closest(\"form\").requestSubmit()'></label>"
        )
        (immersive_cards if immersive else flat_cards).append(card)
    immersive_section = (
        "<p class='immersive-heading'>Levande teman · gradient, neonglow &amp; scanlines</p>"
        f"<div class='theme-grid immersive-grid'>{''.join(immersive_cards)}</div>"
    ) if immersive_cards else ""
    accent_chips = []
    for key, info in ACCENTS.items():
        selected = " selected" if key == accent else ""
        accent_chips.append(
            f"<label class='accent-chip{selected}'>"
            "<input type='radio' name='accent' value='" + escape(key, quote=True) + "'"
            + (" checked" if key == accent else "") + " style='display:none;' "
            "onchange='this.closest(\"form\").requestSubmit()'>"
            f"{escape(info['label'])}</label>"
        )
    saved_notice = "<p class='success' role='status'>✓ Utseendet är sparat.</p>" if saved else ""
    layout = current_layout()
    layout_cards = "".join(
        f"<label class='theme-card{' selected' if key == layout else ''}'>"
        f"<div class='name'>{escape(t(label_key, 'sv'))}</div><div class='desc'>{escape(t(desc_key, 'sv'))}</div>"
        "<input type='radio' name='layout' value='" + escape(key, quote=True) + "'"
        + (" checked" if key == layout else "") + " style='display:none;' "
        "onchange='this.closest(\"form\").requestSubmit()'></label>"
        for key, label_key, desc_key in (("modernt", "layout_new", "layout_new_desc"), ("oldschool", "layout_old", "layout_old_desc")))
    layout_form = (
        f"<h2 style='margin-top:18px;'>{escape(t('layout_heading', 'sv'))}</h2>"
        f"<p class='muted'>{escape(t('layout_intro', 'sv'))}</p>"
        "<form action='/settings' method='post'>"
        f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
        f"<input type='hidden' name='theme' value='{escape(theme, quote=True)}'>"
        f"<input type='hidden' name='accent' value='{escape(accent, quote=True)}'>"
        f"<div class='theme-grid'>{layout_cards}</div></form>")
    return (
        "<div class='card'><h2>Tema</h2><p class='muted'>Välj färgtema. Hur sidorna ser ut (modernt eller old school) väljer du längre ned.</p>"
        f"{saved_notice}"
        "<form action='/settings' method='post'>"
        f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
        f"<input type='hidden' name='accent' value='{escape(accent, quote=True)}'>"
        f"<input type='hidden' name='layout' value='{escape(layout, quote=True)}'>"
        f"<div class='theme-grid'>{''.join(flat_cards)}</div>"
        f"{immersive_section}"
        "</form>"
        "<p class='muted' style='margin-top:14px;'>Accentfärg (åsidosätter temats egen):</p>"
        "<form action='/settings' method='post'>"
        f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
        f"<input type='hidden' name='theme' value='{escape(theme, quote=True)}'>"
        f"<input type='hidden' name='layout' value='{escape(layout, quote=True)}'>"
        f"<div class='accent-row'>{''.join(accent_chips)}</div>"
        "</form>"
        f"{layout_form}"
        "<div class='settings-preview'>"
        "<span class='pill ok'>Klar</span><span class='pill wn'>Granska</span><span class='pill neutral'>Väntar</span>"
        "<div class='progress-track' style='flex:1;min-width:120px;'><div class='progress-fill' style='width:64%;'></div></div>"
        "<button type='button'>Exempelknapp</button>"
        "</div></div>"
    )


def render_log_content(events, page, total_pages, lang="sv"):
    if events:
        rows = []
        for event in events:
            status = event.get('status')
            label = queue_status_label(status, lang)
            pill_class = {"quality_failed": "dg", "failed": "dg", "cancelled": "neutral",
                          "completed": "ok", "deleted": "neutral"}.get(status, "neutral")
            stamp = format_local_timestamp(event.get('updated_at'))
            name = escape(event.get('media_name') or event.get('media_path') or '')
            message = escape(event.get('message') or '')
            rows.append(
                "<div class='queue-row' style='align-items:flex-start;flex-wrap:wrap;'>"
                f"<div class='title'>{name}<br><small class='muted'>{stamp} · {message}</small></div>"
                f"<span class='pill {pill_class}'>{escape(label)}</span></div>"
            )
        list_html = "".join(rows)
    else:
        list_html = f"<p class='muted'>{escape(t('no_jobs_run_yet', lang))}</p>"
    return (
        f"<div class='card'><h2>{escape(t('log_heading', lang))}</h2>"
        f"<p class='muted'>{escape(t('log_intro', lang))}</p>"
        + list_html + render_pagination('log_page', page, total_pages, base='/settings/log', lang=lang)
        + "</div>"
        f"<div class='card' data-log-console><h2>{escape(t('live_heading', lang))}</h2>"
        f"<p class='muted'>{escape(t('live_intro', lang))}</p>"
        f"<pre class='log-terminal' id='log-terminal'>{escape(t('waiting_for_events', lang))}</pre></div>"
    )


def auth_settings():
    """(password hash, session secret); the hash is empty when no password is set."""
    try:
        with contextlib.closing(sqlite3.connect(f"{DATABASE.as_uri()}?mode=ro", uri=True, timeout=5)) as connection, connection as db:
            stored = dict(db.execute("SELECT key, value FROM metadata WHERE key IN "
                                     "('auth_password_hash', 'auth_secret', 'ui_language')"))
    except sqlite3.Error:
        return "", ""
    return stored.get("auth_password_hash", ""), stored.get("auth_secret", "")


def ui_language_setting():
    try:
        with contextlib.closing(sqlite3.connect(f"{DATABASE.as_uri()}?mode=ro", uri=True, timeout=5)) as connection, connection as db:
            row = db.execute("SELECT value FROM metadata WHERE key='ui_language'").fetchone()
    except sqlite3.Error:
        return "sv"
    return row[0] if row and row[0] in LANGUAGES else "sv"


def confirm_actions_enabled():
    try:
        with contextlib.closing(sqlite3.connect(f"{DATABASE.as_uri()}?mode=ro", uri=True, timeout=5)) as connection, connection as db:
            row = db.execute("SELECT value FROM metadata WHERE key='confirm_actions'").fetchone()
    except sqlite3.Error:
        return True
    return not row or row[0] != "0"


def render_page(page_title, active_nav, content, theme, accent, jobs, hardware, token, lang="sv"):
    is_extra = active_nav in ('library:media', 'library:episode', 'library:movie')
    body = PAGE.replace("{{extra_script}}", extra_library.SCRIPT if is_extra else '')
    body = body.replace("{{extra_style}}", extra_library.STYLE if is_extra else '')
    body = body.replace("{{ui_lang}}", "en" if lang == "en" else "sv")
    body = body.replace("{{theme}}", escape(theme, quote=True))
    body = body.replace("{{confirm}}", "1" if confirm_actions_enabled() else "0")
    body = body.replace("{{layout}}", escape(current_layout(), quote=True))
    body = body.replace("{{status_strip}}", render_status_strip(jobs, hardware, lang))
    body = body.replace("{{accent_css}}", accent_css_block(accent))
    body = body.replace("{{version}}", VERSION)
    body = body.replace("{{page_title}}", escape(page_title))
    body = body.replace("{{running_label}}", escape(t("running", lang)))
    body = body.replace("{{sidebar}}", render_sidebar(active_nav, active_job_count(jobs), hardware, lang,
                                                      auth_enabled=bool(auth_settings()[0])))
    banners = scan_state.render_scan_banner(SCAN_STATUS.snapshot(), lang)
    return body.replace("{{content}}", banners + content)


def status(*, read_only=False):
    mode = "ro" if read_only else "rw"
    with contextlib.closing(sqlite3.connect(f"{DATABASE.as_uri()}?mode={mode}", uri=True, timeout=2)) as connection, connection as db:
        # A real write verifies that /config is still usable, without changing metadata.
        if not read_only:
            db.execute("UPDATE metadata SET value=value WHERE key='instance_id'")
        metadata = dict(db.execute("SELECT key, value FROM metadata"))
    if not metadata.get("instance_id"):
        raise RuntimeError("Missing application identity")
    hardware = load_hardware(CONFIG)
    preference = metadata.get("hardware_preference", "auto")
    if preference not in allowed_preferences(hardware, enabled_cloud_providers()):
        preference = "auto"
    if os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard':
        session = cloud_session.load(DATABASE)
        hardware["auto_cloud_device"] = cloud_session.active_gpu(session)
        hardware["auto_cloud_starting"] = cloud_session.starting_gpu(session)
        hardware["selection_signature"] = ';'.join((
            hardware_signature(hardware), preference, session['state'],
            hardware["auto_cloud_device"] or '', str(bool(session.get('stop_requested'))),
        ))
    theme = metadata.get("theme", "mork")
    if theme not in THEMES:
        theme = "mork"
    accent = metadata.get("accent", "")
    if accent not in ACCENTS:
        accent = ""
    ignore_existing_subtitle = metadata.get("ignore_existing_subtitle", "0") == "1"
    auto_scan_enabled = metadata.get("auto_scan_enabled", "0") == "1"
    auto_start_jobs = metadata.get("auto_start_jobs", "0") == "1"
    include_english_subtitle = metadata.get("include_english_subtitle", "0") == "1"
    confirm_actions = metadata.get("confirm_actions", "1") != "0"
    ui_language = metadata.get("ui_language", "sv")
    if ui_language not in LANGUAGES:
        ui_language = "sv"
    return {
        "status": "ok", "app": "SubSynq", "version": VERSION,
        "stage": "library", "instance_id": metadata["instance_id"],
        "created_at": metadata["created_at"],
        "hardware_preference": preference,
        "cloud_cost_profile": load_profile(metadata.get("cloud_cost_profile")),
        "hardware": hardware,
        "ignore_existing_subtitle": ignore_existing_subtitle,
        "auto_scan_enabled": auto_scan_enabled,
        "auto_start_jobs": auto_start_jobs,
        "include_english_subtitle": include_english_subtitle,
        "confirm_actions": confirm_actions,
        "ui_language": ui_language,
        "theme": theme,
        "accent": accent,
        "paths": {str(path): {"exists": path.is_dir()} for path in
                  [CONFIG, Path("/movies"), Path("/tv"), Path("/extra"), Path("/models")]},
    }


SLOW_REQUEST_SECONDS = 2.0
GZIP_MIN_BYTES = 1024


def format_request_time(seconds):
    """The ' 0.012s' that ends every access-log line; a request slower than SLOW_REQUEST_SECONDS is marked."""
    return f" {seconds:.3f}s" + (" LÅNGSAM" if seconds >= SLOW_REQUEST_SECONDS else "")


CLIENT_TIMING_MS = ("total", "blocked", "dns", "connect", "ttfb", "download", "dom", "load", "unload", "redirect",
                    "rtt", "slowest_ms")


def format_client_timing(form):
    """A log line from the numbers the browser measured for its own page load (Navigation Timing), so a page that
    "takes 6 seconds" can be told apart: the network (connect, ttfb, download) or the phone (dom, load). Everything
    the browser sends is cut down to digits and a few safe characters first."""
    def clean(name, allowed, limit):
        return re.sub(rf"[^{allowed}]", "", form.get(name, [""])[0])[:limit]

    def milliseconds(name):
        try:
            value = int(float(form.get(name, [""])[0]))
        except ValueError:
            return None
        return value if 0 <= value <= 3_600_000 else None

    measured = ", ".join(f"{name} {value} ms" for name in CLIENT_TIMING_MS
                         if (value := milliseconds(name)) is not None and name != "slowest_ms")
    slowest = clean("slowest", "A-Za-z0-9/_.:-", 60)
    slowest_ms = milliseconds("slowest_ms")
    size = clean("size", "0-9", 9)
    return (f"Klienttid {clean('page', 'A-Za-z0-9/_.-', 60) or '?'} ({clean('type', 'a-z_-', 16) or '?'}, "
            f"{clean('protocol', 'A-Za-z0-9./-', 12) or '?'}, nät {clean('ect', 'a-z0-9-', 8) or '?'}): {measured or 'inga tider'}"
            + (f", {size} B" if size else "")
            + (f", långsammast {slowest} {slowest_ms} ms" if slowest and slowest_ms is not None else ""))


class WebServer(ThreadingHTTPServer):
    # Accept a burst before its first short scan finishes so concurrent requests can share that scan.
    request_queue_size = max(16, ThreadingHTTPServer.request_queue_size)


class Handler(BaseHTTPRequestHandler):
    def parse_request(self):
        parsed = super().parse_request()
        self._request_started = time.monotonic()
        return parsed

    def log_request(self, code="-", size="-"):
        """The standard access line plus how long the server worked on it (up to the moment the answer starts;
        sending the body is not counted), so a slow page shows up in the log."""
        started = getattr(self, "_request_started", None)
        took = format_request_time(time.monotonic() - started) if started is not None else ""
        self.log_message('"%s" %s %s%s', self.requestline, str(code), str(size), took)

    def review_changed_view(self, form, kind):
        # Never replay an old confirmation, even when the new files can be read immediately.
        refreshed = refresh_changed_view(form.get('media_path', [''])[0])
        event = 'review' if refreshed else 'unverified'
        if kind == 'queue':
            location = '/queue?job=' + event
            page = form.get('history_page', [''])[0]
            if re.fullmatch(r'[1-9][0-9]{0,8}', page) and page != '1':
                location += '&page=' + page
        else:
            location = library_return_path(kind, event, form.get('return_show', [''])[0])
        self.send_response(303)
        self.send_header('Location', location)
        self.send_header('Content-Length', '0')
        self.end_headers()

    def do_POST(self):
        path = urlsplit(self.path).path
        if path in ('/webhooks/radarr', '/webhooks/sonarr', '/webhooks/jellyfin', '/webhooks/emby'):
            self.handle_webhook(path)
            return
        if self.path not in ("/scan", '/hardware', '/settings', '/settings/automation',
                             '/settings/media', '/settings/artwork', '/api/art/refresh', '/settings/webhook-token', '/settings/language',
                             '/cloud-cost', '/cloud-key', '/cloud-key/remove', '/cloud-refresh',
                             '/cloud-offer', '/jobs/start', '/jobs/retry', '/jobs/delete', '/jobs/restart', '/jobs/conflict', '/jobs/cancel', '/jobs/execution',
                             '/cleanup/trash', '/cleanup/restore', '/cleanup/empty', '/cleanup/retention', '/cleanup/rewrap',
                             '/jobs/bulk', '/jobs/history/clear', '/jobs/history/show', '/models/remove', '/models/update', '/models/pack', '/models/pause', '/login', '/settings/security',
                             '/api/client-timing', '/cloud/session/start', '/cloud/session/stop', '/cloud/session/check',
                             '/settings/opensubtitles', '/jobs/opensubtitles', '/settings/translation'):
            self.respond(404, "text/plain", "Sidan saknas")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            # A page of ticked paths can be far larger than a settings form.
            if not 0 < length <= (2_000_000 if self.path in ('/cleanup/trash', '/jobs/bulk') else 32768):
                raise ValueError()
            self.connection.settimeout(5)
            form = parse_qs(self.rfile.read(length).decode("utf-8"))
        except (ValueError, OSError):
            self.respond(400, "text/plain", "Ogiltig begäran")
            return
        password_hash, session_secret = auth_settings()
        if self.path == '/login':
            self.handle_login(form, password_hash, session_secret)
            return
        if password_hash and not self.authenticated(session_secret):
            self.respond(403, "text/plain", "Logga in först.")
            return
        if self.path == "/api/client-timing":
            # Only written to the log (a browser's sendBeacon cannot carry the page token); a logged-in session is
            # still required when a password is set.
            logging.info("%s", format_client_timing(form))
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        if not secrets.compare_digest(form.get("token", [""])[0], SCAN_TOKEN):
            self.respond(403, "text/plain", "Ladda om sidan och försök igen.")
            return
        if self.path == '/settings/translation':
            import translation_settings
            result = translation_settings.change(DATABASE, form)
            self.send_response(303)
            self.send_header('Location', '/settings/models?draft=' + result + '#translation-resume')
            self.end_headers()
            return
        if self.path == '/api/art/refresh':
            self.serve_artwork(form,bool(password_hash),True)
            return
        if self.path == '/settings/artwork':
            try:
                result = artwork_settings.change(CONFIG,{k:v[0] for k,v in form.items()},bool(password_hash))
            except ValueError:
                result = 'invalid'
            except (OSError,RuntimeError):
                result = 'failed'
            if self.headers.get('Accept')=='application/json':
                self.respond(200,'application/json',json.dumps({'result':result}))
            else:
                self.send_response(303)
                self.send_header('Location','/settings/media?art='+result+'#artwork')
                self.send_header('Content-Length','0')
                self.end_headers()
            return
        if self.path in ('/cloud-key', '/cloud-key/remove', '/cloud-refresh', '/cloud-offer'):
            provider = form.get('provider', [''])[0]
            if provider not in PROVIDERS:
                self.respond(400, 'text/plain', 'Välj Vast.ai eller Runpod.')
                return
            try:
                gpu_query = normalize_gpu_query(form.get('gpu_query', [''])[0]) if provider == 'vast' else ''
                vram_bands = normalize_vram_bands(form.get('vram', []))
                if self.path == '/cloud-key':
                    new_key = form.get('api_key', [''])[0].strip()
                    try:
                        cloud_lease.change_key(DATABASE, CONFIG, provider, new_key)
                    except cloud_lease.Blocked:
                        cloud_lease.recover_key(DATABASE, CONFIG, provider, new_key)
                elif self.path == '/cloud-key/remove':
                    cloud_lease.change_key(DATABASE, CONFIG, provider, None)
                elif self.path == '/cloud-refresh':
                    catalog(CONFIG, provider, force=True, gpu_query=gpu_query, vram_bands=vram_bands)
                else:
                    offer_id = form.get('offer_id', [''])[0]
                    # Must match the exact list the <select> was just rendered
                    # from, not force a brand-new live fetch -- a forced
                    # refetch here raced the marketplace itself (offers can
                    # be taken by someone else within seconds) and made a
                    # valid selection look like it "no longer exists".
                    result = catalog(CONFIG, provider, gpu_query=gpu_query, vram_bands=vram_bands)
                    offer = next((item for item in result['offers'] if item['id'] == offer_id), None)
                    if offer is None:
                        self.respond(409, 'text/plain', 'Erbjudandet finns inte längre. Uppdatera listan och välj igen.')
                        return
                    with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                        row = db.execute("SELECT value FROM metadata WHERE key='cloud_cost_profile'").fetchone()
                        profile = load_profile(row[0] if row else None)
                        # The offer's own country and machine travel with the price: the rental tries that
                        # machine and country first instead of whatever is cheapest in Europe.
                        country = offer.get('country') or ''
                        profile.update(provider=provider, gpu=offer['gpu'],
                                       compute_hourly=offer['price'], storage_hourly=None,
                                       transfer_per_gb=None, currency='USD', country=country,
                                       machine_id=offer.get('machine_id') if country else None,
                                       vram_gb=offer.get('vram_gb'))
                        db.execute("INSERT OR REPLACE INTO metadata VALUES ('cloud_cost_profile', ?)",
                                   (json.dumps(profile, ensure_ascii=False),))
            except cloud_lease.Blocked as error:
                self.respond(409, 'text/plain', str(error))
                return
            except (ValueError, OSError, sqlite3.Error):
                self.respond(400, 'text/plain', 'Molninställningen kunde inte sparas.')
                return
            event = {'/cloud-key': 'key', '/cloud-key/remove': 'removed',
                     '/cloud-refresh': 'refreshed', '/cloud-offer': 'offer'}[self.path]
            self.send_response(303)
            self.send_header('Location', f'/settings/cloud?provider={provider}&saved={event}'
                             + (f'&gpu={quote(gpu_query, safe="")}' if gpu_query else '')
                             + ''.join(f'&vram={band}' for band in vram_bands))
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/jobs/execution':
            if os.getenv('SUBSYNQ_PIPELINE', 'standard') != 'standard':
                self.respond(404, 'text/plain', 'Sidan saknas')
                return
            try:
                job_execution.save(DATABASE, form.get('execution_mode', [''])[0])
            except (ValueError, sqlite3.Error) as error:
                self.respond(400, 'text/plain', str(error))
                return
            destination = form.get('return', ['/'])[0]
            if (destination.split('?', 1)[0] not in ('/', '/library', '/queue', '/settings')
                    or destination.startswith('//') or '\r' in destination or '\n' in destination):
                destination = '/'
            self.send_response(303)
            self.send_header('Location', destination)
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/hardware':
            hardware = load_hardware(CONFIG)
            preference = form.get('preference', [''])[0]
            if preference not in allowed_preferences(hardware, enabled_cloud_providers()):
                self.respond(400, 'text/plain', 'Enheten är inte tillgänglig.')
                return
            return_to = form.get('return', ['/'])[0]
            if return_to not in ('/', '/settings'):
                return_to = '/'
            try:
                with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                    if os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard':
                        job_execution.save_preference(db, preference)
                    else:
                        db.execute("INSERT OR REPLACE INTO metadata VALUES ('hardware_preference', ?)", (preference,))
            except (sqlite3.Error, ValueError):
                self.respond(503, 'text/plain', 'Valet kunde inte sparas.')
                return
            self.send_response(303)
            self.send_header('Location', f'{return_to}?saved=hardware')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/cloud-cost':
            try:
                profile = parse_profile(form)
            except (TypeError, ValueError):
                self.respond(400, 'text/plain', 'Ogiltiga kostnadsuppgifter.')
                return
            try:
                with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                    db.execute("INSERT OR REPLACE INTO metadata VALUES ('cloud_cost_profile', ?)",
                               (json.dumps(profile, ensure_ascii=False),))
            except sqlite3.Error:
                self.respond(503, 'text/plain', 'Kostnadsplanen kunde inte sparas.')
                return
            self.send_response(303)
            self.send_header('Location', '/settings/cloud?saved=cloud')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/settings':
            theme = form.get('theme', ['mork'])[0]
            accent = form.get('accent', [''])[0]
            layout = LEGACY_LAYOUTS.get(form.get('layout', [''])[0], form.get('layout', [''])[0])
            if theme not in THEMES or accent not in ACCENTS or (layout and layout not in LAYOUTS):
                self.respond(400, 'text/plain', 'Ogiltigt utseendeval.')
                return
            try:
                with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                    saved_rows = [('theme', theme), ('accent', accent)] + ([('layout', layout)] if layout else [])
                    db.executemany("INSERT OR REPLACE INTO metadata VALUES (?, ?)", saved_rows)
            except sqlite3.Error:
                self.respond(503, 'text/plain', 'Valet kunde inte sparas.')
                return
            self.send_response(303)
            self.send_header('Location', '/settings/theme?saved=1')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/settings/security':
            self.handle_security(form, password_hash, session_secret)
            return
        if self.path == '/settings/automation':
            ignore_existing = '1' if form.get('ignore_existing_subtitle', [''])[0] == '1' else '0'
            auto_scan = '1' if form.get('auto_scan_enabled', [''])[0] == '1' else '0'
            auto_start = '1' if form.get('auto_start_jobs', [''])[0] == '1' else '0'
            include_english = '1' if form.get('include_english_subtitle', [''])[0] == '1' else '0'
            confirm_actions = '1' if form.get('confirm_actions', [''])[0] == '1' else '0'
            try:
                with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                    db.executemany("INSERT OR REPLACE INTO metadata VALUES (?, ?)", [
                        ('ignore_existing_subtitle', ignore_existing),
                        ('auto_scan_enabled', auto_scan),
                        ('auto_start_jobs', auto_start),
                        ('include_english_subtitle', include_english),
                        ('confirm_actions', confirm_actions),
                    ])
            except sqlite3.Error:
                self.respond(503, 'text/plain', 'Valet kunde inte sparas.')
                return
            self.send_response(303)
            self.send_header('Location', '/settings?saved=automation')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/settings/media':
            # Radarr/Sonarr, Jellyfin and Emby are now three separate forms on
            # the same page -- each submit only carries its own fields, so only
            # the keys actually present here should be touched (a missing key
            # must NOT be treated as "clear this to empty").
            fields = ('radarr_root_prefix', 'sonarr_root_prefix',
                      'jellyfin_movies_root_prefix', 'jellyfin_tv_root_prefix',
                      'emby_movies_root_prefix', 'emby_tv_root_prefix')
            updates = [(key, form[key][0].strip()) for key in fields if key in form]
            try:
                with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                    db.executemany("INSERT OR REPLACE INTO metadata VALUES (?, ?)", updates)
            except sqlite3.Error:
                self.respond(503, 'text/plain', 'Rotmapparna kunde inte sparas.')
                return
            self.send_response(303)
            self.send_header('Location', '/settings/media?saved=media')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/settings/webhook-token':
            try:
                with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                    db.execute("INSERT OR REPLACE INTO metadata VALUES ('webhook_token', ?)",
                               (secrets.token_urlsafe(24),))
            except sqlite3.Error:
                self.respond(503, 'text/plain', 'Token kunde inte skapas om.')
                return
            self.send_response(303)
            self.send_header('Location', '/settings/media?saved=token')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/settings/language':
            language = form.get('ui_language', ['sv'])[0]
            if language not in LANGUAGES:
                self.respond(400, 'text/plain', 'Okänt språk.')
                return
            try:
                with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                    db.execute("INSERT OR REPLACE INTO metadata VALUES ('ui_language', ?)", (language,))
            except sqlite3.Error:
                self.respond(503, 'text/plain', 'Språkvalet kunde inte sparas.')
                return
            self.send_response(303)
            self.send_header('Location', '/settings?saved=language')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path in ('/models/pause', '/models/remove', '/models/pack', '/models/update'):
            # Re-evaluate the posted action, even for an old browser tab. On a
            # fresh installation the manager may not have published a file yet.
            guard = (self.path in ('/models/remove', '/models/update') or form.get('remove')
                     or (self.path == '/models/pack' and form.get('enabled') == ['1'])
                     or (self.path == '/models/pause' and form.get('paused') == ['0']))
            if guard and (Path(CONFIG) / 'models-status.json').exists():
                current = models_card.load_status(CONFIG) or {}
                if (not current or current.get('status_error')
                        or any(m.get('status_unknown') or m.get('unsupported') for m in current['models']
                               if self.path in ('/models/remove', '/models/update')
                               or m['id'] in form.get('id', []) or m.get('language') in form.get('language', []))):
                    self.respond(409, 'text/plain', 'Modellstatus kan inte verifieras. Kontrollera Modeller.')
                    return
        if self.path == '/models/pause':
            if os.getenv('SUBSYNQ_PIPELINE', 'standard') != 'standard':
                self.respond(404, 'text/plain', 'Sidan saknas')
                return
            try:
                from model_pause import set_paused
                value = form.get('paused', [''])[0]
                if value not in ('0','1'):
                    raise ValueError('Ogiltigt pausval.')
                set_paused(CONFIG, form.get('id', [''])[0], value == '1')
            except ValueError as error:
                self.respond(400, 'text/plain', str(error))
                return
            except OSError:
                self.respond(503, 'text/plain', 'Pausvalet kunde inte sparas.')
                return
            self.send_response(303)
            self.send_header('Location', '/settings/models')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path in ('/models/remove', '/models/update') and model_manager.read_only_models():
            self.respond(403, 'text/plain', 'Modellerna är skrivskyddade.')
            return
        if self.path == '/models/update':
            # Only a request: the worker checks for newer versions and, for the models you ticked,
            # downloads the new version and removes the old one once no subtitle job is running.
            keys = [key for key in form.get('key', []) if 0 < len(key) <= 300][:50]
            check = form.get('check', [''])[0] == '1'
            fetch = form.get('fetch', [''])[0]
            if fetch:
                status = models_card.load_status(CONFIG) or {}
                allowed = {f"{m['kind']}|{m['name']}" for m in status.get('models', [])
                           if m.get('inactive') and m.get('state') in ('pending', 'error')}
                if keys or check or fetch not in allowed:
                    self.respond(400, 'text/plain', 'Modellen kan inte hämtas separat.')
                    return
            if not keys and not check and not fetch:
                self.respond(400, 'text/plain', 'Inget markerat.')
                return
            try:
                request = {'keys': keys, 'check': check, 'requested_at': datetime.now(timezone.utc).isoformat()}
                if fetch:
                    request['fetch'] = fetch
                model_manager._write_json(CONFIG / model_manager.UPDATE_REQUEST_FILE, request)
            except OSError as error:
                self.respond(503, 'text/plain', f'Begäran kunde inte sparas: {error}')
                return
            logging.info('Modelluppdatering begärd: %d modeller, kontroll=%s', len(keys), check)
            self.send_response(303)
            self.send_header('Location', '/settings/models?requested=' + ('fetch' if fetch else 'update' if keys else 'check'))
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/models/pack':
            # Switch an optional language pack on or off; the worker's model manager downloads a pack that was switched on.
            # A whole language (`language`, the Models page: Spanish switches both its models) or one model (`id`).
            pack_id = form.get('id', [''])[0]
            language = form.get('language', [''])[0]
            specs = model_manager.load_catalogue(model_manager.catalogue_paths(str(CONFIG))).specs
            known = {spec.id for spec in specs if spec.optional}
            remove = form.get('remove', [])
            if remove and model_manager.read_only_models():
                self.respond(403, 'text/plain', 'Modellagret är skrivskyddat.')
                return
            if form.get('enabled') not in (['1'], ['0']) or ('confirm' in form and not remove):
                self.respond(400, 'text/plain', 'Ogiltigt språkval.')
                return
            switch_on = form.get('enabled') == ['1']
            if switch_on and model_manager.read_only_models():
                # Language preferences may still change, but a missing reader would require a download.
                targets = {spec.id for spec in specs if spec.optional and
                           ((spec.language == language or language in model_manager.pack_codes(spec.language))
                            if language else spec.id == pack_id)}
                snapshot = models_card.load_status(CONFIG) or {}
                installed = {m['id'] for m in snapshot.get('models', []) if m.get('state') == 'present'}
                if targets - installed:
                    self.respond(403, 'text/plain', 'Modellagret är skrivskyddat.')
                    return
            if remove:
                # The exact list shown in the confirmation must still match the whole language pack.
                keys = {s.key for s in specs if s.optional and language and s.language == language}
                if (form.get('enabled') != ['0'] or pack_id or set(remove) != keys
                        or form.get('confirm') != ['remove'] or len(form.get('language', [])) != 1):
                    self.respond(400, 'text/plain', 'Kontrollera språkpaketet och försök igen.')
                    return
            try:
                if language:
                    model_manager.set_language(CONFIG, language, switch_on, specs, remove=remove)
                elif pack_id in known:
                    model_manager.set_pack(CONFIG, pack_id, switch_on, specs)
                else:
                    raise ValueError(pack_id)
            except ValueError:
                self.respond(400, 'text/plain', 'Okänt språkpaket.')
                return
            except OSError as error:
                self.respond(503, 'text/plain', f'Valet kunde inte sparas: {error}')
                return
            logging.info('Språkpaket %s: %s', language or pack_id, 'på' if switch_on else 'av')
            self.send_response(303)
            self.send_header('Location', '/settings/models?requested=' + ('remove' if remove else 'pack'))
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/models/remove':
            # The worker rechecks the installation ledger and active roles before removing anything.
            keys = [key for key in form.get('key', []) if 0 < len(key) <= 300][:50]
            if not keys:
                self.respond(400, 'text/plain', 'Inga modeller är markerade.')
                return
            try:
                model_manager.request_removal(CONFIG, keys)
            except OSError as error:
                self.respond(503, 'text/plain', f'Begäran kunde inte sparas: {error}')
                return
            logging.info('Borttagning av %d gamla modeller begärd', len(keys))
            self.send_response(303)
            self.send_header('Location', '/settings/models?requested=1')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path in ('/cleanup/trash', '/cleanup/restore', '/cleanup/empty', '/cleanup/retention', '/cleanup/rewrap'):
            trash_dir = CONFIG / 'trash'
            try:
                if self.path == '/cleanup/rewrap':
                    scan = subtitle_cleanup.load_scan(CONFIG)
                    chosen = [item['path'] for item in scan['items'] if subtitle_cleanup.is_subsynq_subtitle(item.get('name', ''))]
                    if not chosen:
                        raise ValueError('Inga undertexter från SubSynq hittades; skanna först.')
                    batch, changed, unchanged, failed = subtitle_cleanup.rewrap_files(chosen, CLEANUP_ROOTS, trash_dir)
                    # The count on the button follows at once: what was laid out no longer needs it.
                    for item in scan['items']:
                        if item['path'] in chosen and Path(item['path']).exists():
                            item['rewrap'] = subtitle_cleanup.needs_rewrap(item['path'])
                            item['size'] = Path(item['path']).stat().st_size
                    subtitle_cleanup.save_scan(CONFIG, scan['items'], now=scan['scanned_at'])
                    for failed_path, reason in failed:
                        logging.warning('AI-undertext formades inte om: %s (%s)', failed_path, reason)
                    logging.info('Städa undertexter: %d AI-undertexter formades om (original i %s), %d redan rätt, %d misslyckades',
                                 changed, batch, unchanged, len(failed))
                    location = f'/cleanup?rewrapped={changed}&failed={len(failed)}'
                elif self.path == '/cleanup/trash':
                    scan = subtitle_cleanup.load_scan(CONFIG)
                    if form.get('mode', [''])[0] == 'filtered':
                        chosen = [item['path'] for item in subtitle_cleanup.apply_filters(
                            scan['items'], subtitle_cleanup.parse_filters(form))]
                    else:
                        chosen = form.get('path', [])
                    if not chosen:
                        raise ValueError('Inga undertexter är markerade.')
                    batch, moved, failed = subtitle_cleanup.trash_files(chosen, CLEANUP_ROOTS, trash_dir)
                    for failed_path, reason in failed:
                        logging.warning('Undertext flyttades inte till papperskorgen: %s (%s)', failed_path, reason)
                    logging.info('Städa undertexter: %d filer flyttade till papperskorgen (%s), %d misslyckades',
                                 moved, batch, len(failed))
                    subtitle_cleanup.save_scan(
                        CONFIG, [item for item in scan['items'] if Path(item['path']).exists()],
                        now=scan['scanned_at'])
                    location = f'/cleanup?moved={moved}&failed={len(failed)}'
                elif self.path == '/cleanup/restore':
                    restored, skipped = subtitle_cleanup.restore_batch(
                        form.get('batch', [''])[0], CLEANUP_ROOTS, trash_dir)
                    logging.info('Städa undertexter: %d filer återställda, %d hoppades över', restored, len(skipped))
                    # Put the restored files straight back into the list instead of making
                    # the user rescan by hand.
                    try:
                        restored_jobs = latest_jobs(DATABASE)
                    except sqlite3.Error:
                        restored_jobs = {}
                    subtitle_cleanup.save_scan(CONFIG, subtitle_cleanup.mark_stale(
                        subtitle_cleanup.scan_srt(CLEANUP_ROOTS), restored_jobs))
                    location = f'/cleanup?restored={restored}&skipped={len(skipped)}'
                elif self.path == '/cleanup/retention':
                    days = subtitle_cleanup.save_retention(CONFIG, int(form.get('days', ['0'])[0] or 0))
                    removed = subtitle_cleanup.purge_old(trash_dir, days)
                    logging.info('Städa undertexter: papperskorgen töms efter %d dagar (%d filer togs bort nu)',
                                 days, removed)
                    location = f'/cleanup?retention={days}'
                else:
                    emptied = subtitle_cleanup.empty_trash(trash_dir)
                    logging.info('Städa undertexter: papperskorgen tömdes (%d filer)', emptied)
                    location = f'/cleanup?emptied={emptied}'
            except (ValueError, KeyError, OSError) as error:
                logging.warning('Städa undertexter misslyckades: %s', error)
                self.respond(400, 'text/plain', f'Kunde inte slutföra: {error}')
                return
            self.send_response(303)
            self.send_header('Location', location)
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path in ('/cloud/session/start', '/cloud/session/stop', '/cloud/session/check'):
            # A cloud session (app/cloud_session.py): the page only asks; the worker rents, keeps and destroys the server.
            try:
                cloud_session.request(DATABASE, self.path.rsplit('/', 1)[1],
                                      plan_version=form.get('plan_version', [''])[0],
                                      reset_cloud_default=os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard')
            except (ValueError, sqlite3.Error) as error:
                self.respond(400, 'text/plain', str(error))
                return
            # Back to the page the button was pressed on (overview, queue or Moln-GPU), where the card is.
            back = urlsplit(self.headers.get('Referer') or '').path
            self.send_response(303)
            self.send_header('Location', back if back in ('/', '/queue', '/settings/cloud') else '/queue')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/settings/opensubtitles':
            action = form.get('action', [''])[0]
            try:
                if action == 'save':
                    opensubtitles.save_settings(CONFIG, enabled=form.get('enabled', [''])[0] == '1',
                                                automatic=form.get('automatic', [''])[0] == '1',
                                                api_key=form.get('api_key', [''])[0], username=form.get('username', [''])[0],
                                                password=form.get('password', [''])[0])
                    notice = 'Inställningarna för OpenSubtitles är sparade.'
                elif action == 'forget':
                    opensubtitles.forget_settings(CONFIG)
                    notice = 'Nyckel, användarnamn och lösenord för OpenSubtitles är borttagna.'
                elif action == 'test':
                    notice = opensubtitles.test_login(CONFIG, f'SubSynq v{VERSION}')
                else:
                    raise ValueError('Okänt val.')
            except (ValueError, OSError, opensubtitles.OpenSubtitlesError) as error:
                notice = f'OpenSubtitles: {error}'
            remember_opensubtitles_notice(notice)
            self.send_response(303)
            self.send_header('Location', '/settings?saved=opensubtitles#opensubtitles')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/jobs/opensubtitles':
            media_path = form.get('media_path', [''])[0]
            try:
                with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                    saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
                item = runnable_library_item(json.loads(saved[0]) if saved else {'items': []}, media_path)
                if item is None:
                    raise ValueError('Filen finns inte i den aktuella biblioteksskanningen.')
                track = requested_audio_track(form.get('audio_track', [''])[0], item)
                version = item.get('video_id') or publication.video_id(Path(item['path']))
                try:
                    result = opensubtitles.fetch(CONFIG, item['path'], f'SubSynq v{VERSION}', expected_video=version)
                except opensubtitles.NeedsTimingCheck as check:
                    # The timing check needs the worker's speech detector: hand the file over (worker: opensubtitles_request_loop).
                    with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                        db.execute("BEGIN IMMEDIATE")
                        row = db.execute("SELECT value FROM metadata WHERE key='opensubtitles_requests'").fetchone()
                        pending = [r for r in (json.loads(row[0]) if row else []) if r.get('media_path') != item['path']]
                        db.execute("INSERT OR REPLACE INTO metadata VALUES ('opensubtitles_requests', ?)",
                                   (json.dumps(pending + [{'media_path': item['path'], 'video_id': version, 'audio_track': track}]),))
                    raise opensubtitles.OpenSubtitlesError(f"{item['name']}: {check} Det tar ungefär en halv minut; ladda om sidan.") from check
                opensubtitles.mark_in_library(DATABASE, item['path'], video=version)
                notice = (f"{item['name']}: svensk undertext hämtad från OpenSubtitles (matchad på {result['how']}"
                          + (f", utgåva {result['release']}" if result.get('release') else '') + ')'
                          + (f" · {result['remaining']} nedladdningar kvar i dag" if result.get('remaining') is not None else '') + '.')
            except (ValueError, OSError, sqlite3.Error, opensubtitles.OpenSubtitlesError) as error:
                notice = f'OpenSubtitles: {error}'
            remember_opensubtitles_notice(notice)
            return_kind = form.get('return_kind', [''])[0]
            self.send_response(303)
            self.send_header('Location', library_return_path(return_kind, 'opensubtitles', form.get('return_show', [''])[0])
                             if return_kind else '/queue?saved=opensubtitles')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/jobs/retry':
            try:
                retry_failed_job(DATABASE, form.get('media_path', [''])[0],
                                 int(form.get('job_id', ['0'])[0]),
                                 replace_existing=form.get('replace_existing', ['0'])[0] == '1', shown=shown_versions(form))
            except publication.ViewChanged:
                return self.review_changed_view(form, 'queue')
            except (ValueError, sqlite3.Error, OSError) as error:
                self.respond(400, 'text/plain', str(error))
                return
            self.send_response(303)
            self.send_header('Location', '/queue?job=queued')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/jobs/start':
            media_path = form.get('media_path', [''])[0]
            try:
                with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                    saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
                    ignore_row = db.execute(
                        "SELECT value FROM metadata WHERE key='ignore_existing_subtitle'").fetchone()
                library = json.loads(saved[0]) if saved else {'items': []}
                ignore_existing = bool(ignore_row) and ignore_row[0] == '1'
                item = runnable_library_item(library, media_path)
                if item is None:
                    raise ValueError('Filen finns inte i den aktuella biblioteksskanningen.')
                if item.get('ai_sv_exists'):
                    raise ValueError('Avsnittet har redan en svensk AI-undertext.')
                if item.get('embedded_sv_exists') and not ignore_existing:
                    raise ValueError('Avsnittet har redan en inbäddad svensk undertext.')
                enqueue_job(DATABASE, item['path'], item['name'],
                            requested_audio_track(form.get('audio_track', [''])[0], item), scanned_item=item, expected_video=item.get('video_id'),
                            shown=shown_versions(form))
            except publication.ViewChanged:
                return self.review_changed_view(form, item['kind'])
            except (ValueError, sqlite3.Error, OSError) as error:
                self.respond(400, 'text/plain', str(error))
                return
            self.send_response(303)
            self.send_header('Location', library_return_path(item['kind'], 'queued', form.get('return_show', [''])[0]))
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/jobs/bulk':
            action = form.get('action', [''])[0]
            return_kind = form.get('return_kind', ['episode'])[0]
            media_paths = list(dict.fromkeys(form.get('media_path', [])))
            if action not in ('start', 'delete', 'recreate') or not media_paths:
                self.respond(400, 'text/plain', 'Inget markerat.')
                return
            try:
                with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                    saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
                    ignore_row = db.execute(
                        "SELECT value FROM metadata WHERE key='ignore_existing_subtitle'").fetchone()
                library = json.loads(saved[0]) if saved else {'items': []}
                ignore_existing = bool(ignore_row) and ignore_row[0] == '1'
                jobs_now = latest_jobs(DATABASE)
            except (sqlite3.Error, OSError, ValueError):
                self.respond(503, 'text/plain', 'Biblioteket kunde inte läsas.')
                return
            done = skipped = changed = gone = 0
            # Same rules as the single-file buttons; a file that no longer qualifies
            # (or already has an active job) is skipped, never forced.
            for media_path in media_paths:
                item = runnable_library_item(library, media_path)
                job = jobs_now.get(media_path)
                try:
                    if item is None or (job and job.get('status') in ACTIVE_JOB_STATUSES):
                        raise ValueError('not eligible')
                    if action == 'start':
                        if (item.get('ai_sv_exists') or (item.get('ambiguous_stem') and not isolated_outputs())
                                or not needs_swedish_subtitle(item, ignore_existing)):
                            raise ValueError('not eligible')
                        enqueue_job(DATABASE, item['path'], item['name'], expected_video=item.get('video_id'),
                                    shown=shown_versions(form))
                    else:
                        if not item.get('ai_sv_exists') or not item.get('ai_sv_path'):
                            raise ValueError('not eligible')
                        if action == 'recreate':
                            enqueue_restart(DATABASE, item['path'], item['name'], item['ai_sv_path'], shown=shown_versions(form))
                        elif delete_subtitle_now(DATABASE, item['path'], item['name'], item['ai_sv_path'],
                                                 confirmed=set(form.get('delete_version', []))) is None:
                            gone += 1
                            skipped += 1
                            continue
                    done += 1
                except publication.ViewChanged:
                    refresh_changed_view(media_path, wait=0)
                    changed += 1
                    skipped += 1
                except (ValueError, sqlite3.Error, OSError):
                    skipped += 1
            logging.info('Flervalsåtgärd %s: %d köade, %d hoppades över', action, done, skipped)
            self.send_response(303)
            self.send_header('Location', library_return_path(return_kind, 'bulk', form.get('return_show', [''])[0])
                             + f'&bulk_action={action}&done={done}&skipped={skipped}'
                             + (f'&gone={gone}' if gone else '') + ('&review=1' if changed else ''))
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/jobs/delete':
            media_path = form.get('media_path', [''])[0]
            try:
                with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                    saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
                library = json.loads(saved[0]) if saved else {'items': []}
                item = next((candidate for candidate in library['items']
                             if candidate.get('path') == media_path), None)
                job = latest_jobs(DATABASE).get(media_path)
                if item is None:
                    raise ValueError('Undertextfilen finns inte i den aktuella biblioteksskanningen.')
                active_statuses = {'queued', 'transcribing', 'translating', 'verifying', 'writing',
                                   'cancel_requested', 'delete_queued', 'deleting',
                                   'restart_queued', 'restarting'}
                if job and job.get('status') in active_statuses:
                    raise ValueError('Ett aktivt jobb måste avslutas innan AI-undertexten kan tas bort.')

                removed = (delete_subtitle_now(DATABASE, item['path'], item['name'], item['ai_sv_path'],
                                               confirmed=set(form.get('delete_version', [])))
                           if item.get('ai_sv_exists') and item.get('ai_sv_path') else None)
            except publication.ViewChanged:
                kind = 'queue' if form.get('return_kind', [''])[0] == 'queue' else item['kind']
                return self.review_changed_view(form, kind)
            except (ValueError, sqlite3.Error, OSError) as error:
                self.respond(400, 'text/plain', str(error))
                return
            self.send_response(303)
            event = 'gone' if removed is None else 'deleted'
            self.send_header('Location', f'/queue?job={event}' if form.get('return_kind', [''])[0] == 'queue'
                             else library_return_path(item['kind'], event, form.get('return_show', [''])[0]))
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path in ('/jobs/history/clear', '/jobs/history/show'):
            try:
                if self.path.endswith('clear'):
                    job_history.hide(DATABASE, [job['id'] for job in latest_jobs(DATABASE).values() if job.get('status') not in ACTIVE])
                else:
                    job_history.show_all(DATABASE)
            except (sqlite3.Error, ValueError):
                self.respond(503, 'text/plain', 'Listan kunde inte ändras.')
                return
            self.send_response(303)
            self.send_header('Location', '/queue')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/jobs/conflict':
            # One language at a time: the visible file is kept and the other versions stay saved beside it.
            media_path = form.get('media_path', [''])[0]
            try:
                with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                    saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
                item = runnable_library_item(json.loads(saved[0]) if saved else {'items': []}, media_path)
                if item is None:
                    raise ValueError('Filen finns inte i den aktuella biblioteksskanningen.')
                kept = publication.keep_current_file(DATABASE, item['path'], form.get('language', [''])[0])
                logging.info('Filkonflikt avslutad, %d versioner bevarade', len(kept))
            except (ValueError, sqlite3.Error, OSError) as error:
                self.respond(400, 'text/plain', str(error))
                return
            self.send_response(303)
            self.send_header('Location', library_return_path(item['kind'], 'conflict', form.get('return_show', [''])[0]))
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/jobs/restart':
            media_path = form.get('media_path', [''])[0]
            try:
                with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                    saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
                library = json.loads(saved[0]) if saved else {'items': []}
                item = next((candidate for candidate in library['items']
                             if candidate.get('path') == media_path and candidate.get('ai_sv_exists')), None)
                job = latest_jobs(DATABASE).get(media_path)
                if item is None or not item.get('ai_sv_path'):
                    raise ValueError('Undertextfilen finns inte i den aktuella biblioteksskanningen.')
                active_statuses = {'queued', 'transcribing', 'translating', 'verifying', 'writing',
                                   'cancel_requested', 'delete_queued', 'deleting',
                                   'restart_queued', 'restarting'}
                if job and job.get('status') in active_statuses:
                    raise ValueError('Ett aktivt jobb måste avslutas innan filen kan köras om.')
                if not subtitle_is_stale(item, job) and form.get('recreate', ['0'])[0] != '1':
                    raise ValueError('Videofilen matchar fortfarande undertexten; ingen omkörning behövs.')
                enqueue_restart(DATABASE, item['path'], item['name'], item['ai_sv_path'], shown=shown_versions(form))
            except publication.ViewChanged:
                return self.review_changed_view(form, item['kind'])
            except (ValueError, sqlite3.Error, OSError) as error:
                self.respond(400, 'text/plain', str(error))
                return
            self.send_response(303)
            self.send_header('Location', library_return_path(item['kind'], 'restarting', form.get('return_show', [''])[0]))
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/jobs/cancel':
            media_path = form.get('media_path', [''])[0]
            try:
                job_id = int(form.get('job_id', ['0'])[0])
                request_cancel(DATABASE, job_id, media_path)
            except (ValueError, sqlite3.Error) as error:
                self.respond(400, 'text/plain', str(error))
                return
            self.send_response(303)
            return_kind = form.get('return_kind', [''])[0]
            if return_kind == 'queue':
                destination = '/queue'
            else:
                with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                    saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
                library = json.loads(saved[0]) if saved else {'items': []}
                item = runnable_library_item(library, media_path)
                destination = library_return_path(item['kind'] if item else 'episode', 'cancelled',
                                                  form.get('return_show', [''])[0])
            self.send_header('Location', destination)
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        choice = form.get("library", [scan_state.ALL])[0]
        try:
            scan_state.roots_for(choice, lambda root: Path(root).is_dir())
        except ValueError:
            self.respond(400, "text/plain", "Välj filmer, serier, extra eller allt.")
            return
        if SCAN_LOCK.locked():
            self.respond(409, "text/plain", "En skanning pågår redan.")
            return
        # The scan runs in the background; every page shows its live status until it is done.
        before = SCAN_STATUS.snapshot()["started"]
        threading.Thread(target=run_background_scan, args=(choice,), daemon=True).start()
        deadline = time.monotonic() + 2
        while SCAN_STATUS.snapshot()["started"] == before and time.monotonic() < deadline:
            time.sleep(0.02)    # let the status card show up on the page we redirect to
        self.send_response(303)
        selected = form.get("kind", ["episode"])[0]
        self.send_header("Location", "/library?kind=" + (selected if selected in ("movie", "episode", "media") else "episode")
                         + _show_query(selected, form.get("return_show", [""])[0]))
        self.send_header("Content-Length", "0")
        self.end_headers()

    # --- optional password login -------------------------------------------------------------------------------------
    def client_key(self):
        """Who a login attempt comes from. Behind a proxy (SUBSYNQ_TRUST_PROXY=1) the proxy's own header is used."""
        if TRUST_PROXY:
            forwarded = (self.headers.get("CF-Connecting-IP") or self.headers.get("X-Forwarded-For") or "")
            forwarded = forwarded.split(",")[0].strip()
            if forwarded:
                return forwarded[:64]
        return self.client_address[0]

    def secure_request(self):
        return self.headers.get("X-Forwarded-Proto", "").strip().lower() == "https"

    def authenticated(self, session_secret):
        return auth.session_valid(session_secret, auth.cookie_from_header(self.headers.get("Cookie", "")))

    def redirect(self, location, cookie=None):
        self.send_response(303)
        self.send_header("Location", location)
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def handle_login(self, form, password_hash, session_secret):
        lang = ui_language_setting()
        next_path = auth.safe_next(form.get("next", ["/"])[0])
        if not password_hash:
            self.redirect("/")
            return
        key = self.client_key()
        wait = LOGIN_LIMITER.blocked(key)
        if wait:
            self.respond(429, "text/html", auth.render_login_page(
                lang, t("login_locked", lang).format(seconds=wait), next_path))
            return
        password = form.get("password", [""])[0]
        if auth.verify_password(password, password_hash):
            LOGIN_LIMITER.success(key)
            self.redirect(next_path, auth.set_cookie_header(auth.make_session(session_secret), self.secure_request()))
            return
        LOGIN_LIMITER.failure(key)
        self.respond(401, "text/html", auth.render_login_page(lang, t("login_wrong", lang), next_path))

    def handle_security(self, form, password_hash, session_secret):
        action = form.get("action", [""])[0]
        current = form.get("current_password", [""])[0]
        key = self.client_key()

        def fail(code):
            self.redirect(f"/settings/security?error={code}")

        if action in ("set", "remove") and password_hash:
            if LOGIN_LIMITER.blocked(key):
                fail("locked")
                return
            if not auth.verify_password(current, password_hash):
                LOGIN_LIMITER.failure(key)
                fail("current")
                return
            LOGIN_LIMITER.success(key)
        try:
            if action == "set":
                new = form.get("new_password", [""])[0]
                if new != form.get("repeat_password", [""])[0]:
                    fail("mismatch")
                    return
                if not auth.MIN_LENGTH <= len(new) <= auth.MAX_LENGTH:
                    fail("short")
                    return
                secret = auth.new_secret()
                with contextlib.closing(sqlite3.connect(DATABASE, timeout=10)) as connection, connection as db:
                    db.execute("INSERT OR REPLACE INTO metadata VALUES ('auth_password_hash', ?)", (auth.hash_password(new),))
                    db.execute("INSERT OR REPLACE INTO metadata VALUES ('auth_secret', ?)", (secret,))
                self.redirect("/settings/security?saved=set",
                              auth.set_cookie_header(auth.make_session(secret), self.secure_request()))
            elif action == "remove":
                with contextlib.closing(sqlite3.connect(DATABASE, timeout=10)) as connection, connection as db:
                    db.execute("DELETE FROM metadata WHERE key IN ('auth_password_hash', 'auth_secret')")
                self.redirect("/settings/security?saved=removed", auth.clear_cookie_header(self.secure_request()))
            elif action == "logout_all" and password_hash:
                with contextlib.closing(sqlite3.connect(DATABASE, timeout=10)) as connection, connection as db:
                    db.execute("INSERT OR REPLACE INTO metadata VALUES ('auth_secret', ?)", (auth.new_secret(),))
                self.redirect("/login", auth.clear_cookie_header(self.secure_request()))
            else:
                self.respond(400, "text/plain", "Ogiltig åtgärd.")
        except sqlite3.Error:
            logging.exception("Saving the password settings failed")
            self.respond(503, "text/plain", "Inställningen kunde inte sparas.")

    def handle_webhook(self, path):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 262144:
                raise ValueError()
            self.connection.settimeout(5)
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, OSError, json.JSONDecodeError):
            self.respond(400, "text/plain", "Ogiltig begäran")
            return
        query = parse_qs(urlsplit(self.path).query)
        try:
            with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                metadata = dict(db.execute(
                    "SELECT key, value FROM metadata WHERE key IN "
                    "('webhook_token','radarr_root_prefix','sonarr_root_prefix',"
                    "'jellyfin_movies_root_prefix','jellyfin_tv_root_prefix',"
                    "'emby_movies_root_prefix','emby_tv_root_prefix',"
                    "'ignore_existing_subtitle','auto_start_jobs')"))
        except sqlite3.Error:
            self.respond(503, "text/plain", "Databasen är inte tillgänglig just nu.")
            return
        if not secrets.compare_digest(query.get('token', [''])[0], metadata.get('webhook_token', '\0')):
            self.respond(403, "text/plain", "Ogiltig eller saknad webhook-token.")
            return
        try:
            if path in ('/webhooks/radarr', '/webhooks/sonarr'):
                event_type = payload.get('eventType')
                if event_type != 'Download':
                    # Radarr/Sonarr also send Test/Grab/Rename/health-check
                    # events on the same webhook -- answer 200 for all of
                    # them so the *arr side never disables the connection as
                    # "failing", but only a real Download (import) event
                    # should queue a subtitle job.
                    self.respond(200, 'application/json',
                                 json.dumps({'status': 'ignored', 'eventType': event_type}))
                    return
                if path == '/webhooks/radarr':
                    file_path = payload['movieFile']['path']
                    media = resolve_webhook_media(file_path, '/movies', metadata.get('radarr_root_prefix', ''))
                else:
                    file_path = payload['episodeFile']['path']
                    media = resolve_webhook_media(file_path, '/tv', metadata.get('sonarr_root_prefix', ''))
            elif path == '/webhooks/emby':
                # Emby's own built-in webhook (Emby Premiere) fires "library.new"
                # for a newly added item, with the file path under Item.Path.
                event_type = payload.get('Event')
                if event_type != 'library.new':
                    self.respond(200, 'application/json',
                                 json.dumps({'status': 'ignored', 'eventType': event_type}))
                    return
                file_path = payload['Item']['Path']
                media = resolve_webhook_media_per_root(file_path, (
                    ('/movies', metadata.get('emby_movies_root_prefix', '')),
                    ('/tv', metadata.get('emby_tv_root_prefix', '')),
                    ('/extra', ''),
                ))
            else:
                # Jellyfin has no built-in webhook -- it needs a third-party
                # plugin whose notification JSON is user-templated, so the
                # exact field names vary by plugin/version. Accept the most
                # common ones instead of assuming one exact schema.
                event_type = payload.get('NotificationType') or payload.get('Event')
                if event_type and event_type.lower() not in ('itemadded', 'library.new'):
                    self.respond(200, 'application/json',
                                 json.dumps({'status': 'ignored', 'eventType': event_type}))
                    return
                file_path = (payload.get('Path') or payload.get('ItemPath')
                            or (payload.get('Item') or {}).get('Path'))
                if not file_path:
                    raise ValueError(
                        'Ingen filsökväg hittades i webhook-anropet. Kontrollera att din Jellyfin '
                        'webhook-mall skickar med sökvägen, t.ex. som fältet "Path".')
                media = resolve_webhook_media_per_root(file_path, (
                    ('/movies', metadata.get('jellyfin_movies_root_prefix', '')),
                    ('/tv', metadata.get('jellyfin_tv_root_prefix', '')),
                    ('/extra', ''),
                ))
        except (KeyError, TypeError, ValueError) as error:
            self.respond(400, 'text/plain', str(error))
            return
        # Show the file immediately even when automatic jobs are disabled.
        try:
            added = add_media_to_library(media)
        except (OSError, sqlite3.Error, ValueError):
            logging.exception('Webhook: filen kunde inte läggas till i biblioteket')
            added = None
        if metadata.get('auto_start_jobs') != '1':
            # The same switch as for the library scan: with "Starta undertextjobb automatiskt" off, nothing starts a
            # (billable) job by itself, and that includes the webhooks. Real case 2026-10-16: Sonarr imported an
            # episode and its webhook queued a cloud job although the setting was off.
            self.respond(200, 'application/json', json.dumps({
                'status': 'skipped',
                'reason': 'Automatisk jobbstart är av under Inställningar, så webhooken köar inget jobb.'}))
            return
        reason = queue_webhook_media(media, metadata.get('ignore_existing_subtitle') == '1', item=added)
        if reason:
            self.respond(200, 'application/json', json.dumps({'status': 'skipped', 'reason': reason}))
            return
        self.respond(200, 'application/json', json.dumps({'status': 'queued', 'media': str(media)}))

    def serve_artwork(self, query, protected, refresh=False):
        def arg(key):
            return query.get(key,[''])[0]
        try:
            options = artwork_settings.load(CONFIG,protected)
            source, payload = artwork.get(DATABASE,scan_state.LIBRARY_ROOTS.values(),series_identity,
                options,arg('kind'),arg('level'),arg('id'),arg('size'),artwork_busy,refresh)
            if options['version']!=artwork_settings.load(CONFIG,protected)['version']:
                raise extra_preview.Busy
        except (extra_preview.Busy,sqlite3.Error,subprocess.TimeoutExpired):
            self.respond(503,'application/json','{}')
            return
        except (OSError,ValueError,TypeError):
            source,payload = 'none',b''
        self.send_response(200 if payload else 404)
        self.send_header('Content-Type','image/jpeg')
        self.send_header('X-Art-Source',source)
        self.send_header('Content-Length',str(len(payload)))
        self.send_header('Cache-Control','private, no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        if payload:
            try:
                self.wfile.write(payload)
            except (BrokenPipeError,ConnectionResetError):
                pass  # The user scrolled past this picture.

    def do_GET(self):
        path = urlsplit(self.path).path
        icon_match = re.fullmatch(r'/icons/([a-z]+)\.(svg|png)', path)
        if icon_match and icon_match.group(1) in ICON_NAMES:
            try:
                data = (ICON_DIR / f'{icon_match.group(1)}.{icon_match.group(2)}').read_bytes()
            except OSError:
                self.respond(404, 'text/plain', 'Ikonen saknas')
                return
            self.send_response(200)
            self.send_header('Content-Type', 'image/svg+xml' if icon_match.group(2) == 'svg' else 'image/png')
            self.send_header('Content-Length', str(len(data)))
            # The icons never change within a version: let the phone keep them instead of fetching nine files per page.
            self.send_header('Cache-Control', 'public, max-age=86400')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(data)
            return
        password_hash, session_secret = auth_settings()
        query_string = urlsplit(self.path).query
        if path == '/login':
            next_path = auth.safe_next(parse_qs(query_string).get('next', ['/'])[0])
            if not password_hash or self.authenticated(session_secret):
                self.redirect(next_path)
                return
            self.respond(200, 'text/html', auth.render_login_page(ui_language_setting(), '', next_path))
            return
        if path == '/logout':
            self.redirect('/login' if password_hash else '/', auth.clear_cookie_header(self.secure_request()))
            return
        if password_hash and not self.authenticated(session_secret):
            if path == '/health':
                # The container health check only needs to know that the service is alive.
                self.respond(200, 'application/json', json.dumps({'status': 'ok'}))
                return
            if path.startswith('/api/'):
                self.respond(401, 'application/json', json.dumps({'error': 'Logga in först.'}))
                return
            self.redirect('/login?next=' + quote(path + ('?' + query_string if query_string else ''), safe=''))
            return
        if path == '/api/art':
            self.serve_artwork(parse_qs(query_string),bool(password_hash))
            return
        if path in ('/api/extra/thumb', '/api/extra/history', '/api/extra/reviews'):
            resource = path.rsplit('/', 1)[1]
            try:
                payload = extra_resource(resource, parse_qs(query_string))
            except (extra_preview.Busy, sqlite3.Error):
                self.respond(503, 'application/json', '{}')
                return
            except (OSError, ValueError, subprocess.TimeoutExpired):
                self.respond(404, 'application/json', '{}')
                return
            if resource == 'thumb':
                self.send_response(200 if payload else 404)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(payload)))
                self.send_header('Cache-Control', 'private, no-store')
                self.send_header('X-Content-Type-Options', 'nosniff')
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.respond(200, 'application/json', json.dumps(payload, ensure_ascii=False))
            return
        if path == '/api/extra/rows':
            try:
                payload = extra_rows(parse_qs(query_string))
            except (sqlite3.Error, OSError, ValueError):
                self.respond(503, 'application/json', '{}')
                return
            tag = '"' + extra_library._digest(payload) + '"'
            if self.headers.get('If-None-Match') == tag:
                self.send_response(304)
                self.send_header('ETag', tag)
                self.send_header('Cache-Control', 'private, no-store')
                self.end_headers()
            else:
                self.respond(200, 'application/json', json.dumps(payload, ensure_ascii=False), etag=tag)
            return
        if path == '/reports/acoustic' and not acoustic_report.enabled():
            self.respond(404, "text/plain", "Not found")
            return
        if path == '/reports/performance' and not job_performance.enabled():
            self.respond(404, "text/plain", "Not found")
            return
        if path == '/api/scan-status':
            self.respond(200, 'application/json', json.dumps(SCAN_STATUS.snapshot()))
            return
        if path == '/api/models':
            self.respond(200, 'application/json', json.dumps(models_card.load_status(CONFIG) or {}))
            return
        if path == '/cleanup/view':
            try:
                preview = subtitle_cleanup.preview_text(
                    parse_qs(urlsplit(self.path).query).get('path', [''])[0], CLEANUP_ROOTS)
            except (ValueError, OSError):
                self.respond(404, 'text/plain', 'Undertexten saknas')
                return
            self.respond(200, 'text/plain', preview)
            return
        if path in ('/subtitles/view', '/subtitles/file'):
            query = parse_qs(urlsplit(self.path).query)
            media_path = query.get('media', [''])[0]
            lang = query.get('lang', ['sv'])[0]
            lang = lang if lang in ('sv', 'en') else 'sv'
            exists_key, path_key = f'ai_{lang}_exists', f'ai_{lang}_path'
            try:
                with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                    saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
                library = json.loads(saved[0]) if saved else {'items': []}
                item = next(candidate for candidate in library['items']
                            if candidate.get('path') == media_path and candidate.get(exists_key))
                subtitle = Path(item[path_key]).resolve()
                allowed = tuple(Path(root).resolve() for root in ('/tv', '/movies', '/extra'))
                if isolated_outputs():
                    if subtitle.parent != Path(media_path).resolve().parent or not is_target(
                            Path(media_path).with_name(subtitle.name), media_path, lang):
                        raise ValueError()
                elif not any(subtitle.is_relative_to(root) for root in allowed):
                    raise ValueError()
                content = subtitle.read_text(encoding='utf-8-sig')
            except (StopIteration, KeyError, OSError, ValueError):
                self.respond(404, 'text/plain', 'Undertexten saknas')
                return
            if path == '/subtitles/file':
                self.respond(200, 'application/x-subrip', content)
                return
            file_query = f"{quote(media_path, safe='')}&lang={lang}"
            body = ("<!doctype html><html lang='sv'><meta charset='utf-8'><meta name='viewport' "
                    "content='width=device-width,initial-scale=1'><title>SubSynq · Undertext</title>"
                    "<style>:root{color-scheme:dark;font-family:system-ui;background:#101820;color:#e9eff3}"
                    "body{max-width:900px;margin:5vh auto;padding:0 24px}a{color:#8bf0c1}"
                    "pre{white-space:pre-wrap;background:#192630;border:1px solid #30414d;border-radius:12px;"
                    "padding:18px;line-height:1.55}</style>"
                    f"<p><a href='/library?kind={escape(item.get('kind', 'episode'))}'>← Till biblioteket</a></p>"
                    f"<h1>{escape(item['name'])} ({'Svenska' if lang == 'sv' else 'Engelska'})</h1>"
                    f"<p><a href='/subtitles/file?media={file_query}'>"
                    "Öppna eller ladda ner SRT-filen</a></p>"
                    f"<pre>{escape(content)}</pre></html>")
            self.respond(200, 'text/html', body)
            return
        if path == '/library/series':
            # The seasons of one series, loaded when the series is opened in a big library.
            group = parse_qs(query_string).get('series', [''])[0]
            try:
                data = status()
                with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                    saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
                library = json.loads(saved[0]) if saved else {'items': []}
                jobs = latest_jobs(DATABASE)
            except (sqlite3.Error, OSError, RuntimeError, ValueError):
                self.respond(503, 'text/plain', 'Biblioteket kunde inte läsas.')
                return
            show = library_show(parse_qs(query_string).get('show', [''])[0], 'episode')
            episodes = [item for item in library['items'] if item.get('kind', 'media') == 'episode']
            _, _, episodes = extra_library.snapshot(episodes, jobs, data['ignore_existing_subtitle'], show,
                                                     ACTIVE_JOB_STATUSES, needs_swedish_subtitle)
            body = render_series_body(episodes, group, SCAN_TOKEN, jobs, data['ignore_existing_subtitle'], data['ui_language'], show)
            if body is None:
                self.respond(404, 'text/plain', 'Serien finns inte i den aktuella skanningen.')
                return
            self.respond(200, 'text/html', body)
            return
        if path not in ("/", "/library", "/settings", "/settings/theme", "/settings/media", "/settings/cloud", "/settings/security",
                        "/settings/log", "/settings/models", "/queue", "/cleanup", "/report", "/reports/acoustic", "/reports/performance", "/health", "/api/status", "/api/library",
                        "/api/jobs", "/api/log"):
            self.respond(404, "application/json", json.dumps({"error": "Not found"}))
            return
        try:
            data = status(read_only=True) if path in ("/reports/acoustic", "/reports/performance") else status()
            with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                saved = db.execute("SELECT value FROM metadata WHERE key='library_scan'").fetchone()
            library = json.loads(saved[0]) if saved else {"scanned_at": None, "items": []}
        except (sqlite3.Error, OSError, RuntimeError):
            logging.exception("Configuration health check failed")
            self.respond(503, "application/json", json.dumps({"status": "error", "error": "Configuration unavailable"}))
            return
        if path == '/api/jobs':
            self.respond(200, 'application/json', json.dumps({'signature': jobs_signature(latest_jobs(DATABASE))}))
            return
        if path == '/api/log':
            self.respond(200, 'application/json', json.dumps({'events': latest_events(DATABASE)}))
            return
        if path in ("/", "/library", "/settings", "/settings/theme", "/settings/media", "/settings/security",
                    "/settings/cloud", "/settings/log", "/settings/models", "/queue", "/cleanup", "/report", "/reports/acoustic",
                    "/reports/performance"):
            query = parse_qs(urlsplit(self.path).query)
            jobs = latest_jobs(DATABASE)
            display_hardware = dict(data["hardware"])
            cloud_providers = enabled_cloud_providers()
            active_job = next((job for job in jobs.values() if job.get('status') in (
                'queued', 'transcribing', 'translating', 'verifying', 'writing', 'cancel_requested'
            )), None)
            if active_job:
                used = str(active_job.get('hardware') or '').lower()
                display_hardware['worker_status'] = 'running'
                cloud_match = re.search(r'moln-gpu \(([a-z0-9]+)\)', used)
                display_hardware['active'] = (
                    f'cloud-{cloud_match.group(1)}' if cloud_match
                    else 'amd-rx-9070-xt' if 'radeon' in used or '9070' in used
                    else 'cpu' if 'cpu' in used else None)
                if active_job.get('model'):
                    display_hardware['asr_model'] = active_job['model']
            if path == "/":
                content = render_overview_content(library["items"], jobs, display_hardware,
                                                   data["hardware_preference"], SCAN_TOKEN,
                                                   data["ui_language"], cloud_providers,
                                                   data["cloud_cost_profile"],
                                                   after_hardware=cloud_session.render(
                                                       cloud_session.load(DATABASE), data["hardware_preference"], SCAN_TOKEN,
                                                       always_button=bool(cloud_providers) and os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard',
                                                       lang=data["ui_language"]))
                page_title, active_nav = t("page_title_overview", data["ui_language"]), "overview"
            elif path == "/settings":
                content = render_settings_content(data["theme"], data["accent"], display_hardware,
                                                   data["hardware_preference"], SCAN_TOKEN,
                                                   query.get("saved", [""])[0] == "hardware",
                                                   data["instance_id"],
                                                   data["cloud_cost_profile"],
                                                   query.get("saved", [""])[0] == "cloud",
                                                   data["ignore_existing_subtitle"],
                                                   query.get("saved", [""])[0] == "automation",
                                                   data["auto_scan_enabled"],
                                                   data["auto_start_jobs"],
                                                   data["include_english_subtitle"],
                                                   data["ui_language"],
                                                   query.get("saved", [""])[0] == "language",
                                                   cloud_providers, data["confirm_actions"])
                content += opensubtitles.render_card(opensubtitles.load_settings(CONFIG), SCAN_TOKEN,
                                                     opensubtitles_notice() if query.get("saved", [""])[0] == "opensubtitles" else '')
                page_title, active_nav = t("page_title_settings_general", data["ui_language"]), "settings:general"
            elif path == "/settings/theme":
                content = render_theme_content(data["theme"], data["accent"], SCAN_TOKEN,
                                                query.get("saved", [""])[0] == "1")
                page_title, active_nav = t("page_title_settings_theme", data["ui_language"]), "settings:theme"
            elif path == "/settings/media":
                with contextlib.closing(sqlite3.connect(DATABASE)) as connection, connection as db:
                    secrets_row = dict(db.execute(
                        "SELECT key, value FROM metadata WHERE key IN "
                        "('webhook_token','radarr_root_prefix','sonarr_root_prefix',"
                        "'jellyfin_movies_root_prefix','jellyfin_tv_root_prefix',"
                        "'emby_movies_root_prefix','emby_tv_root_prefix')"))
                content = artwork_settings.render(CONFIG,SCAN_TOKEN,bool(password_hash),secrets_row,
                    data["ui_language"],query.get("art",[""])[0]) + render_media_settings_content(
                    SCAN_TOKEN, secrets_row.get('webhook_token', ''),
                    secrets_row.get('radarr_root_prefix', ''),
                    secrets_row.get('sonarr_root_prefix', ''),
                    secrets_row.get('jellyfin_movies_root_prefix', ''),
                    secrets_row.get('jellyfin_tv_root_prefix', ''),
                    secrets_row.get('emby_movies_root_prefix', ''),
                    secrets_row.get('emby_tv_root_prefix', ''),
                    saved=query.get("saved", [""])[0] == "media",
                    token_regenerated=query.get("saved", [""])[0] == "token")
                page_title, active_nav = t("page_title_settings_media", data["ui_language"]), "settings:media"
            elif path == "/settings/security":
                saved = query.get("saved", [""])[0]
                error = query.get("error", [""])[0]
                content = auth.render_security_content(
                    SCAN_TOKEN, bool(password_hash), data["ui_language"],
                    saved if saved in ("set", "removed") else "",
                    error if error in ("current", "mismatch", "short", "locked") else "")
                page_title, active_nav = t("page_title_settings_security", data["ui_language"]), "settings:security"
            elif path == "/settings/cloud":
                provider = query.get('provider', [data['cloud_cost_profile']['provider']])[0]
                if provider not in PROVIDERS:
                    provider = 'vast'
                try:
                    gpu_query = normalize_gpu_query(query.get('gpu', [''])[0]) if provider == 'vast' else ''
                except ValueError:
                    gpu_query = ''
                vram_bands = normalize_vram_bands(query.get('vram', []))
                saved_event = query.get('saved', [''])[0]
                notices = {name: t(f'cc_notice_{name}', data["ui_language"]) for name in ('key', 'removed', 'refreshed', 'offer')}

                content = (cloud_session.render(cloud_session.load(DATABASE), data["hardware_preference"], SCAN_TOKEN, always_button=True,
                                                lang=data["ui_language"])
                           + render_cloud_market(provider, provider in load_keys(CONFIG),
                                                 catalog(CONFIG, provider, gpu_query=gpu_query,
                                                         vram_bands=vram_bands), SCAN_TOKEN,
                                                 notices.get(saved_event, ''), gpu_query, vram_bands,
                                                 lang=data["ui_language"])
                           + render_cloud_cost(data['cloud_cost_profile'], SCAN_TOKEN,
                                               saved_event == 'cloud', lang=data["ui_language"]))
                page_title, active_nav = t("page_title_settings_cloud", data["ui_language"]), "settings:cloud"
            elif path == "/queue":
                def parse_page(name):
                    try:
                        return max(1, int(query.get(name, ["1"])[0]))
                    except ValueError:
                        return 1
                if job_performance.enabled():
                    jobs = {k: dict(j, _performance_live=job_performance.live(
                        CONFIG, j, data['instance_id'], data['ui_language'])) for k, j in jobs.items()}
                if os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard':
                    jobs = {k: dict(j, _audit_instance=data['instance_id']) for k, j in jobs.items()}
                content = render_queue_content(library["items"], jobs, SCAN_TOKEN,
                                                parse_page("queue_page"), parse_page("page"),
                                                data["ui_language"], job_history.hidden_ids(DATABASE))
                content = cloud_session.render(
                    cloud_session.load(DATABASE), data["hardware_preference"], SCAN_TOKEN,
                    always_button=bool(cloud_providers) and os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard',
                    lang=data["ui_language"]) + content
                if query.get("saved", [""])[0] == "opensubtitles" and opensubtitles_notice():
                    content = (f"<div class='card'><h2>OpenSubtitles</h2><p role='status'>{escape(opensubtitles_notice())}</p></div>"
                               + content)
                page_title, active_nav = t("page_title_queue", data["ui_language"]), "queue"
            elif path == "/cleanup":
                # A submitted filter form always carries "kind"; a plain visit (menu link,
                # reload, redirect after a move) falls back to the last-used filters.
                request_started = time.time()
                try:
                    if "kind" in query:
                        cleanup_filters = subtitle_cleanup.parse_filters(query)
                        subtitle_cleanup.save_filters(CONFIG, cleanup_filters)
                    else:
                        cleanup_filters = subtitle_cleanup.load_filters(CONFIG)
                    if query.get("scan", [""])[0] == "1":
                        # One scan at a time: clicks that arrive while it runs wait and share its result.
                        subtitle_cleanup.scan_if_needed(CONFIG, CLEANUP_ROOTS, jobs, request_started)
                        # Redirect so a reload shows the saved result instead of rescanning.
                        self.send_response(303)
                        self.send_header("Location", "/cleanup?" + urlencode(
                            subtitle_cleanup.filter_query(cleanup_filters)))
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                except OSError:
                    logging.exception("Subtitle cleanup scan failed")
                    self.respond(503, "text/plain", "Skanningen misslyckades. Se loggen.")
                    return
                ui_lang = data["ui_language"]
                notice = ""
                for key in ("moved", "restored", "emptied", "retention", "rewrapped"):
                    if key in query:
                        notice = t(f"cleanup_notice_{key}", ui_lang).format(n=query[key][0][:9])
                        extra = query.get("failed", query.get("skipped", ["0"]))[0][:9]
                        if extra not in ("", "0"):
                            notice += " " + t("cleanup_notice_extra", ui_lang).format(n=extra)
                        break
                try:
                    cleanup_page = max(1, int(query.get("page", ["1"])[0]))
                except ValueError:
                    cleanup_page = 1
                retention_days = subtitle_cleanup.load_retention(CONFIG)
                subtitle_cleanup.purge_old(CONFIG / "trash", retention_days)
                content = subtitle_cleanup.render_cleanup_content(
                    subtitle_cleanup.load_scan(CONFIG), cleanup_filters,
                    subtitle_cleanup.list_trash(CONFIG / "trash"), SCAN_TOKEN, notice, cleanup_page,
                    retention_days=retention_days, lang=ui_lang, scanning=subtitle_cleanup.scan_running())
                page_title, active_nav = t("page_title_cleanup", data["ui_language"]), "cleanup"
            elif path == "/reports/acoustic":
                job = acoustic_report.selected(query_string, jobs, job_history.hidden_ids(DATABASE))
                if job is None:
                    self.respond(404, "text/plain", "Not found")
                    return
                lang = data["ui_language"]
                try:
                    snapshot = acoustic_report.load(CONFIG, job, data["instance_id"])
                    content = acoustic_view.render(snapshot, lang)
                except (OSError, ValueError, TypeError, KeyError, OverflowError, RuntimeError):
                    content = acoustic_view.unavailable(lang)
                page_title, active_nav = t("acoustic_link", lang), "queue"
            elif path == "/reports/performance":
                job = job_performance.selected(query_string, jobs, job_history.hidden_ids(DATABASE))
                if job is None:
                    self.respond(404, "text/plain", "Not found")
                    return
                lang = data["ui_language"]
                try:
                    measured = job_performance.load(CONFIG, job, data["instance_id"])
                    content = job_performance.render(measured, job, lang)
                except (OSError, ValueError, TypeError, KeyError, OverflowError, RuntimeError, RecursionError):
                    content = job_performance.unavailable(lang)
                page_title, active_nav = t("perf_link", lang), "queue"
            elif path == "/report":
                try:
                    report_job = int(query.get("job", ["0"])[0])
                except ValueError:
                    report_job = 0
                content = doubtful_report.render_report_content(doubtful_report.load_report(CONFIG, report_job), data["ui_language"])
                page_title, active_nav = t("page_title_doubtful", data["ui_language"]), "queue"
            elif path == "/settings/models":
                content = models_card.render_models_page(
                    models_card.load_status(CONFIG), SCAN_TOKEN, data["ui_language"],
                    requested=query.get("requested", [""])[0])
                import translation_settings
                content += translation_settings.render(DATABASE, SCAN_TOKEN, data['ui_language'],
                                                       query.get('draft', [''])[0])
                page_title, active_nav = t("page_title_settings_models", data["ui_language"]), "settings:models"
            elif path == "/settings/log":
                try:
                    log_page = max(1, int(query.get("log_page", ["1"])[0]))
                except ValueError:
                    log_page = 1
                events, log_page, log_total_pages = recent_events(DATABASE, log_page)
                content = render_log_content(events, log_page, log_total_pages, data["ui_language"])
                page_title, active_nav = t("page_title_settings_log", data["ui_language"]), "settings:log"
            else:
                selected = query.get("kind", ["episode"])[0]
                if selected not in ("movie", "episode", "media"):
                    selected = "episode"
                show = library_show(query.get("show", [""])[0], selected)
                everything = [item for item in library["items"] if item.get("kind", "media") == selected]
                queued_notice = ('<p class="success" role="status">✓ Undertextjobbet är köat. Statusen visas vid avsnittet.</p>'
                                 if query.get('job', [''])[0] == 'queued' else '')
                if query.get('job', [''])[0] == 'deleted':
                    queued_notice = '<p class="success" role="status">✓ AI-undertexten är borttagen.</p>'
                if query.get('job', [''])[0] == 'opensubtitles' and opensubtitles_notice():
                    queued_notice = f'<p class="success" role="status">{escape(opensubtitles_notice())}</p>'
                if query.get('job', [''])[0] == 'bulk':
                    notice_key = {'start': 'bulk_notice_started', 'recreate': 'bulk_notice_recreated'}.get(
                        query.get('bulk_action', [''])[0], 'bulk_notice_deleted')
                    queued_notice = ('<p class="success" role="status">' + escape(t(notice_key, data["ui_language"]).format(
                        done=query.get("done", ["0"])[0][:9], skipped=query.get("skipped", ["0"])[0][:9])) + '</p>')
                    if re.fullmatch('[1-9][0-9]{0,8}', query.get('gone', [''])[0]):
                        gone_note = BULK_GONE['en' if data['ui_language'] == 'en' else 'sv'].format(n=query['gone'][0])
                        queued_notice += f'<p role="status">{escape(gone_note)}</p>'
                    if query.get('review', [''])[0] == '1':
                        message = escape(t('bulk_review', data['ui_language']))
                        queued_notice += f'<p role="alert">{message}</p>'
                kind_keys = {"movie": "kind_movie", "episode": "kind_episode", "media": "kind_media"}
                kind_label = t(kind_keys.get(selected, "kind_media"), data["ui_language"])
                content = render_extra_page(library, data["paths"], everything, jobs,
                                            data["ignore_existing_subtitle"], show, SCAN_TOKEN,
                                            SCAN_STATUS.running, queued_notice, data["ui_language"], selected)
                page_title, active_nav = kind_label, f"library:{selected}"
            event = query.get('job', [''])[0]
            if path in ('/queue', '/library') and event in ('review', 'unverified'):
                notice = escape(t('view_' + event, data["ui_language"]))
                content = f'<div class="card" role="alert">{notice}</div>' + content
            elif path in ('/queue', '/library') and event == 'gone':
                notice = escape(ALREADY_GONE['en' if data['ui_language'] == 'en' else 'sv'])
                content = f'<div class="card" role="status">{notice}</div>' + content
            body = render_page(page_title, active_nav, content, data["theme"], data["accent"],
                                jobs, display_hardware, SCAN_TOKEN, data["ui_language"])
            self.respond(200, "text/html", body)
        else:
            self.respond(200, "application/json", json.dumps(library if path == "/api/library" else data))

    def respond(self, code, content_type, body, *, etag=None):
        payload = body.encode("utf-8")
        compressed = len(payload) >= GZIP_MIN_BYTES and "gzip" in self.headers.get("Accept-Encoding", "").lower()
        if compressed:      # pages are 40-70 KB of text and travel over a phone link: ~10 KB instead
            payload = gzip.compress(payload, compresslevel=5, mtime=0)
        self.send_response(code)
        if etag:
            self.send_header('ETag', etag)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        if compressed:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    initialize()
    threading.Thread(target=upgrade_legacy_views, daemon=True).start()
    threading.Thread(target=auto_scan_loop, daemon=True).start()
    threading.Thread(target=trash_purge_loop, daemon=True).start()
    logging.info("SubSynq %s listening on port 8080", VERSION)
    WebServer(("0.0.0.0", 8080), Handler).serve_forever()
