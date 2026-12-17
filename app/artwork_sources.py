"""Read-only artwork adapters for Emby, Radarr, Sonarr and TMDB.

Contract (used by the cache/web/GUI layer, which owns everything else):

* ``validate_url(url) -> str``: normalised ``scheme://host[:port][/base]``;
  ``ValueError`` when the URL is not an acceptable LAN/public HTTP(S) origin.
* ``test_connection(provider, cfg, deadline) -> bool``: checks the server's
  identity/authentication only (never library media). ``False`` means the
  server answered but is not the expected product.
* ``fetch(provider, cfg, target, deadline) -> bytes``: raw JPEG/PNG/WebP
  (max 8 MiB) or ``b''`` on a miss. ``PermissionError`` on 401/403,
  ``TimeoutError``/``OSError`` on transient failures, ``ValueError`` on
  invalid input or a host that resolves to a forbidden address.
* ``Building`` means that an index is still being built. Retry later.
* ``clear()``: drops every in-memory id index.

``deadline`` is an absolute ``time.monotonic()`` value in seconds.

Security properties: standard library only; every request goes to one
validated origin whose DNS answer is checked and then pinned (the socket
connects to the checked IP, TLS still verifies the configured name);
redirects are refused; secrets travel only in headers and never appear in
exception messages; response sizes are capped; image bytes stay in memory.
Matching is by exact mapped file/folder path (never by title); TMDB is used
only with ids the caller supplies.
"""
from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import math
import posixpath
import re
import socket
import ssl
import threading
import time
import unicodedata
from collections import OrderedDict
from typing import Any, Callable, NamedTuple
from urllib.parse import quote, urlencode, urlsplit

PROVIDERS = ("emby", "radarr", "sonarr", "tmdb")
LEVELS = ("movie", "series", "season", "episode", "extra")

IMAGE_LIMIT = 8 * 1024 * 1024
JSON_LIMIT = 4 * 1024 * 1024
INDEX_JSON_LIMIT = 24 * 1024 * 1024  # Radarr/Sonarr full movie/series lists
INDEX_MAX_ENTRIES = 50_000           # per source/root/kind
INDEX_TTL = 600.0                    # seconds
INDEX_MAX = 8                        # cached indexes (LRU)
EMBY_PAGE = 500
EMBY_MAX_PAGES = INDEX_MAX_ENTRIES // EMBY_PAGE
TMDB_SIZE = "w780"
USER_AGENT = "artwork-client/1"


class _Origin(NamedTuple):
    scheme: str
    host: str
    port: int
    base: str  # '' or '/prefix' without trailing slash


_TMDB_API = _Origin("https", "api.themoviedb.org", 443, "")
_TMDB_IMG = _Origin("https", "image.tmdb.org", 443, "")


class _TooLarge(OSError):
    """Body exceeded the configured cap."""


class _Refused(OSError):
    """Request refused by policy (e.g. a redirect); message is already safe."""


# --------------------------------------------------------------------------
# Address policy
# --------------------------------------------------------------------------
_BLOCKED_NETS = tuple(ipaddress.ip_network(n) for n in (
    "0.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16",
    "192.0.0.0/24", "192.0.2.0/24", "198.18.0.0/15", "198.51.100.0/24",
    "203.0.113.0/24", "224.0.0.0/4", "240.0.0.0/4", "168.63.129.16/32",
    "::/128", "::1/128", "100::/64", "2001::/32", "2001:db8::/32",
    "2002::/16", "64:ff9b::/96", "64:ff9b:1::/48", "fe80::/10", "fec0::/10",
    "ff00::/8", "fd00:ec2::254/128",
))
_BLOCKED_NAMES = ("localhost", "metadata", "metadata.google.internal",
                  "instance-data", "metadata.azure.com")


def _ip_allowed(ip: ipaddress._BaseAddress, public_only: bool) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (ip.is_loopback or ip.is_link_local or ip.is_multicast
            or ip.is_unspecified or ip.is_reserved):
        return False
    if any(ip in net for net in _BLOCKED_NETS if net.version == ip.version):
        return False
    if public_only:
        return ip.is_global
    return ip.is_global or ip.is_private


_LABEL = re.compile(r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$")
_NUMERICISH = re.compile(r"^(0x[0-9a-f]*|[0-9]+)$")
_BASE_PATH = re.compile(r"^(/[A-Za-z0-9._~-]+)*$")


def validate_url(url: str) -> str:
    """Return the normalised origin URL or raise ValueError."""
    if not isinstance(url, str):
        raise ValueError("url must be a string")
    url = url.strip()
    if not url or len(url) > 2048 or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
        raise ValueError("invalid url")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise ValueError("invalid url") from None
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError("url must use http or https")
    if "@" in parts.netloc or parts.username or parts.password:
        raise ValueError("credentials in url are not allowed")
    if parts.query or parts.fragment or "?" in url or "#" in url:
        raise ValueError("query/fragment not allowed in url")
    host = (parts.hostname or "").lower()
    if not host:
        raise ValueError("url has no host")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("invalid port")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None:
        if not _ip_allowed(ip, public_only=False):
            raise ValueError("address not allowed")
        host_out = f"[{ip.compressed}]" if ip.version == 6 else ip.compressed
    else:
        host = host.rstrip(".")
        labels = host.split(".")
        if (len(host) > 253 or not all(_LABEL.match(label) for label in labels)
                or all(_NUMERICISH.match(label) for label in labels)):
            raise ValueError("invalid host name")
        if host in _BLOCKED_NAMES or host.endswith(".localhost"):
            raise ValueError("host name not allowed")
        host_out = host
    path = parts.path.rstrip("/")
    if not _BASE_PATH.match(path) or any(seg in (".", "..") for seg in path.split("/")):
        raise ValueError("invalid base path")
    default = 443 if scheme == "https" else 80
    port_out = "" if port in (None, default) else f":{port}"
    return f"{scheme}://{host_out}{port_out}{path}"


def _origin(url: str) -> _Origin:
    norm = validate_url(url)
    parts = urlsplit(norm)
    default = 443 if parts.scheme == "https" else 80
    return _Origin(parts.scheme, parts.hostname, parts.port or default, parts.path)


# --------------------------------------------------------------------------
# HTTP client: pinned IP, no redirects, capped bodies, masked errors
# --------------------------------------------------------------------------
def _remaining(deadline: float, label: str) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError(f"{label}: deadline exceeded")
    return left


_DNS = threading.BoundedSemaphore(4)


def _resolve(host: str, port: int, public_only: bool, label: str, deadline=None) -> str:
    if not _DNS.acquire(blocking=False):
        raise TimeoutError()
    done = threading.Event()
    infos = []

    def lookup():
        try:
            infos.extend(socket.getaddrinfo(host, port, type=socket.SOCK_STREAM,
                                            flags=socket.AI_NUMERICSERV))
        except (OSError, UnicodeError):
            pass
        finally:
            _DNS.release()
            done.set()

    threading.Thread(target=lookup, daemon=True).start()
    if not done.wait(_remaining(deadline, label) if deadline is not None else 5):
        raise TimeoutError()
    if not infos:
        raise OSError()
    addrs = []
    for info in infos:
        try:
            addrs.append(ipaddress.ip_address(info[4][0].split("%", 1)[0]))
        except ValueError:
            raise ValueError(f"{label}: address not allowed") from None
    # Every answer must pass: mixed answers are a DNS-rebinding signal.
    if not addrs or not all(_ip_allowed(a, public_only) for a in addrs):
        raise ValueError(f"{label}: address not allowed")
    return addrs[0].compressed


def _http(origin: _Origin, path: str, headers: dict, deadline: float, limit: int,
          public_only: bool, label: str) -> tuple[int, bytes]:
    """One GET to ``origin`` + ``path``. Returns (status, body); body only for 200."""
    if not path.startswith("/") or any(c in path for c in "\r\n\x00 #"):
        raise ValueError(f"{label}: invalid request path")
    conn = resp = None
    try:
        remaining = _remaining(deadline, label)
        ip = _resolve(origin.host, origin.port, public_only, label, deadline)
        remaining = _remaining(deadline, label)
        sock = socket.create_connection((ip, origin.port), timeout=remaining)
        if origin.scheme == "https":
            ctx = ssl.create_default_context()
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            try:
                sock = ctx.wrap_socket(sock, server_hostname=origin.host)
            except BaseException:
                sock.close()
                raise
        conn = http.client.HTTPConnection(origin.host, origin.port, timeout=remaining)
        conn.sock = sock
        conn.putrequest("GET", path, skip_host=True, skip_accept_encoding=True)
        default = 443 if origin.scheme == "https" else 80
        host_hdr = f"[{origin.host}]" if ":" in origin.host else origin.host
        if origin.port != default:
            host_hdr += f":{origin.port}"
        conn.putheader("Host", host_hdr)
        conn.putheader("User-Agent", USER_AGENT)
        conn.putheader("Connection", "close")
        for name, value in headers.items():
            conn.putheader(name, value)
        conn.endheaders()
        sock.settimeout(_remaining(deadline, label))
        # Parse the response ourselves so http.client never closes the socket
        # under us (we keep adjusting its timeout to the absolute deadline).
        resp = http.client.HTTPResponse(sock, method="GET")
        resp.begin()
        status = resp.status
        if 300 <= status < 400:
            raise _Refused(f"{label}: redirect refused (HTTP {status})")
        if status == 429:
            error = _Refused(f"{label}: HTTP 429")
            delay = resp.getheader("Retry-After") or ""
            error.retry_after = int(delay) if re.fullmatch(r"[0-9]{1,6}", delay) else 60
            raise error
        if status != 200:
            return status, b""
        length = resp.getheader("Content-Length")
        if length and length.strip().isdigit() and int(length) > limit:
            raise _TooLarge(f"{label}: response too large")
        buf = bytearray()
        while True:
            sock.settimeout(_remaining(deadline, label))
            chunk = resp.read1(65536)
            if not chunk:
                break
            buf += chunk
            if len(buf) > limit:
                raise _TooLarge(f"{label}: response too large")
        return status, bytes(buf)
    except (_TooLarge, _Refused):
        raise
    except TimeoutError:
        raise TimeoutError(f"{label}: timeout") from None
    except ssl.SSLCertVerificationError:
        raise OSError(f"{label}: TLS certificate rejected") from None
    except ValueError as exc:
        if str(exc).startswith(f"{label}: "):
            raise
        raise OSError(f"{label}: invalid response ({type(exc).__name__})") from None
    except (OSError, http.client.HTTPException) as exc:
        raise OSError(f"{label}: connection failed ({type(exc).__name__})") from None
    finally:
        if resp is not None:
            resp.close()
        if conn is not None:
            conn.close()


class _Ctx(NamedTuple):
    provider: str
    origin: _Origin
    headers: dict
    public_only: bool
    keyhash: str


def _check_status(ctx: _Ctx, status: int) -> None:
    if status in (401, 403):
        raise PermissionError(f"{ctx.provider}: access denied (HTTP {status})")


def _json(ctx: _Ctx, path: str, deadline: float, limit: int = JSON_LIMIT) -> Any:
    """Parsed JSON, or None for 404/410."""
    headers = dict(ctx.headers, Accept="application/json")
    status, body = _http(ctx.origin, ctx.origin.base + path, headers, deadline, limit,
                         ctx.public_only, ctx.provider)
    _check_status(ctx, status)
    if status in (404, 410):
        return None
    if status != 200:
        raise OSError(f"{ctx.provider}: HTTP {status}")
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise OSError(f"{ctx.provider}: invalid JSON response") from None


def _is_image(data: bytes) -> bool:
    return (data[:3] == b"\xff\xd8\xff"
            or data[:8] == b"\x89PNG\r\n\x1a\n"
            or (data[:4] == b"RIFF" and data[8:12] == b"WEBP"))


def _image(ctx: _Ctx, origin: _Origin, path: str, headers: dict, deadline: float) -> bytes:
    try:
        status, body = _http(origin, path, dict(headers, Accept="image/*"), deadline,
                             IMAGE_LIMIT, ctx.public_only, ctx.provider)
    except _TooLarge:
        return b""
    _check_status(ctx, status)
    if status in (400, 404, 410, 415) or 200 < status < 300:
        return b""
    if status != 200:
        raise OSError(f"{ctx.provider}: HTTP {status}")
    return body if _is_image(body) else b""


# --------------------------------------------------------------------------
# Config, target and path mapping
# --------------------------------------------------------------------------
def _key(cfg: dict) -> str:
    key = cfg.get("key") if isinstance(cfg, dict) else None
    if (not isinstance(key, str) or not key or len(key) > 4096
            or any(ord(c) < 33 or ord(c) > 126 for c in key)):
        raise ValueError("missing or invalid key")
    return key


def _ctx(provider: str, cfg: dict) -> _Ctx:
    if provider not in PROVIDERS:
        raise ValueError("unknown provider")
    if not isinstance(cfg, dict):
        raise ValueError("cfg must be a dict")
    key = _key(cfg)
    keyhash = hashlib.sha256(key.encode()).hexdigest()[:16]
    if provider == "tmdb":
        return _Ctx(provider, _TMDB_API, {"Authorization": f"Bearer {key}"}, True, keyhash)
    url = cfg.get("url")
    if not isinstance(url, str):
        raise ValueError("missing url")
    origin = _origin(url)
    header = {"X-Emby-Token": key} if provider == "emby" else {"X-Api-Key": key}
    return _Ctx(provider, origin, header, False, keyhash)


def _check_deadline(deadline: Any) -> float:
    if isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not math.isfinite(deadline):
        raise ValueError("deadline must be a finite monotonic time")
    return float(deadline)


def _opt_int(target: dict, name: str, minimum: int) -> int | None:
    value = target.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum or value > 10**9:
        raise ValueError(f"invalid {name}")
    return value


def _target(target: dict) -> dict:
    if not isinstance(target, dict):
        raise ValueError("target must be a dict")
    level = target.get("level")
    if level not in LEVELS:
        raise ValueError("invalid level")
    return {
        "level": level,
        "unique": target.get("unique") is True,
        "path": target.get("path"),
        "root": target.get("root"),
        "season": _opt_int(target, "season", 0),
        "episode": _opt_int(target, "episode", 0),
        "imdb": _opt_int(target, "imdb", 1),
        "tmdb": _opt_int(target, "tmdb", 1),
    }


def _is_windows(path: str) -> bool:
    return bool(re.match(r"^[A-Za-z]:/", path)) or path.startswith("//")


def _norm(path: str, windows: bool) -> str:
    p = unicodedata.normalize("NFC", path).replace("\\", "/")
    lead = "//" if p.startswith("//") else ""
    p = lead + re.sub(r"/+", "/", p[len(lead):]).rstrip("/")
    return p.casefold() if windows else p


class _Mapped(NamedTuple):
    root: str       # local root, e.g. '/tv'
    ext_root: str   # normalised provider-side root
    ext_path: str   # normalised provider-side path of target
    windows: bool


def _map(cfg: dict, target: dict) -> _Mapped:
    roots = cfg.get("roots")
    root, path = target["root"], target["path"]
    if not isinstance(roots, dict) or not isinstance(root, str) or root not in roots:
        raise ValueError("target root is not configured")
    if (not isinstance(path, str) or not path.startswith("/") or "\x00" in path
            or "\\" in path or len(path) > 4096):
        raise ValueError("invalid target path")
    path = path.rstrip("/")
    if posixpath.normpath(path) != path or not path.startswith(root.rstrip("/") + "/"):
        raise ValueError("target path is not inside its root")
    ext = roots[root]
    if not isinstance(ext, str) or not ext.strip() or "\x00" in ext or len(ext) > 4096:
        raise ValueError("invalid root mapping")
    windows = _is_windows(ext.replace("\\", "/"))
    ext_root = _norm(ext, windows)
    rel = path[len(root.rstrip("/")):]
    return _Mapped(root, ext_root, _norm(ext_root + rel, windows), windows)


def _under(path: str, root: str) -> bool:
    return path.startswith(root + "/")


def _ancestors(m: _Mapped):
    """Provider-side ancestors of ``m.ext_path`` strictly below the root."""
    p = m.ext_path
    for _ in range(32):
        parent = p.rsplit("/", 1)[0]
        if parent == p or not _under(parent, m.ext_root):
            return
        yield parent
        p = parent


# --------------------------------------------------------------------------
# In-memory index cache
# --------------------------------------------------------------------------
_LOCK = threading.Lock()
_INDEX: "OrderedDict[tuple, tuple[float, Any]]" = OrderedDict()
_CHILDREN = OrderedDict()
_BUILD_LOCKS: dict = {}
_GEN = 0


def clear() -> None:
    """Drop every cached index (e.g. after settings change)."""
    global _GEN
    with _LOCK:
        _GEN += 1
        _INDEX.clear()
        _CHILDREN.clear()
        _BUILD_LOCKS.clear()


def _cached(key: tuple, deadline: float, label: str, build: Callable[[], Any]) -> Any:
    with _LOCK:
        hit = _CHILDREN.get(key)
        if hit and time.monotonic() - hit[0] < INDEX_TTL:
            _CHILDREN.move_to_end(key)
            return hit[1]
        if len(_BUILD_LOCKS) > 4 * INDEX_MAX:
            for k in [k for k, lk in _BUILD_LOCKS.items() if not lk.locked()]:
                del _BUILD_LOCKS[k]
        lock = _BUILD_LOCKS.setdefault(key, threading.Lock())
        gen = _GEN
    if not lock.acquire(timeout=_remaining(deadline, label)):
        raise TimeoutError(f"{label}: deadline exceeded")
    try:
        with _LOCK:
            hit = _CHILDREN.get(key)
            if hit and time.monotonic() - hit[0] < INDEX_TTL:
                return hit[1]
        value = build()
        with _LOCK:
            if gen == _GEN:
                _CHILDREN[key] = (time.monotonic(), value)
                _CHILDREN.move_to_end(key)
                while len(_CHILDREN) > 48:
                    _CHILDREN.popitem(last=False)
        return value
    finally:
        lock.release()


class Building(Exception):
    """Retry later while a shared index finishes."""


_PENDING = {}
_BUILDERS = threading.BoundedSemaphore(2)


def _large_index(key, deadline, label, build):
    with _LOCK:
        hit = _INDEX.get(key)
        if hit and time.monotonic() - hit[0] < INDEX_TTL:
            _INDEX.move_to_end(key)
            return hit[1]
        generation = _GEN
        job = (generation, key)
        if job not in _PENDING:
            if not _BUILDERS.acquire(blocking=False):
                raise Building()
            result = {}
            done = threading.Event()
            _PENDING[job] = done, result

            def run():
                try:
                    value = build(time.monotonic() + 40)
                    with _LOCK:
                        if generation != _GEN:
                            raise Building()
                        _INDEX[key] = time.monotonic(), value
                        _INDEX.move_to_end(key)
                        while len(_INDEX) > INDEX_MAX:
                            _INDEX.popitem(last=False)
                    result["value"] = value
                except Exception as error:
                    result["error"] = error
                finally:
                    with _LOCK:
                        _PENDING.pop(job, None)
                        _BUILDERS.release()
                        done.set()

            threading.Thread(target=run, daemon=True).start()
        else:
            done, result = _PENDING[job]
    if not done.wait(min(3, _remaining(deadline, label))):
        raise Building()
    if "error" in result:
        raise result["error"]
    return result["value"]


def _ikey(ctx: _Ctx, *parts) -> tuple:
    o = ctx.origin
    return (ctx.provider, o.scheme, o.host, o.port, o.base, ctx.keyhash) + parts


def _put(index: dict, path: Any, value: Any, m: _Mapped) -> None:
    if isinstance(path, str) and path and len(index) < INDEX_MAX_ENTRIES:
        p = _norm(path, m.windows)
        if _under(p, m.ext_root):
            if index.setdefault(p, value) != value:
                index[p] = None  # a path with two identities is unusable


# --------------------------------------------------------------------------
# Emby
# --------------------------------------------------------------------------
_EMBY_ID = re.compile(r"^[A-Za-z0-9-]{1,64}$")
_EMBY_TYPES = {"movie": "Movie", "series": "Series", "extra": "Movie,Video,Episode,MusicVideo"}


def _emby_folders(ctx: _Ctx, m: _Mapped, deadline: float) -> list[str]:
    data = _json(ctx, "/Library/VirtualFolders", deadline)
    out = []
    for folder in data if isinstance(data, list) else []:
        if not isinstance(folder, dict):
            continue
        fid = folder.get("ItemId") or folder.get("Id")
        locs = folder.get("Locations") or []
        if not isinstance(fid, str) or not _EMBY_ID.match(fid) or not isinstance(locs, list):
            continue
        for loc in locs:
            if not isinstance(loc, str) or not loc:
                continue
            ln = _norm(loc, m.windows)
            if ln == m.ext_root or _under(m.ext_root, ln) or _under(ln, m.ext_root):
                out.append(fid)
                break
    return out


def _emby_index(ctx: _Ctx, m: _Mapped, kind: str, deadline: float) -> dict:
    generation = _GEN

    def build(deadline):
        index: dict = {}
        for fid in _emby_folders(ctx, m, deadline):
            start = 0
            for _ in range(EMBY_MAX_PAGES):
                if generation != _GEN:
                    raise Building()
                q = urlencode({"ParentId": fid, "Recursive": "true",
                               "IncludeItemTypes": _EMBY_TYPES[kind], "Fields": "Path",
                               "StartIndex": start, "Limit": EMBY_PAGE,
                               "EnableImages": "false", "EnableUserData": "false"})
                data = _json(ctx, f"/Items?{q}", deadline)
                items = data.get("Items") if isinstance(data, dict) else None
                if not isinstance(items, list):
                    break
                for it in items:
                    if isinstance(it, dict) and isinstance(it.get("Id"), str) and _EMBY_ID.match(it["Id"]):
                        _put(index, it.get("Path"), it["Id"], m)
                start += len(items)
                total = data.get("TotalRecordCount")
                if (len(items) < EMBY_PAGE or len(index) >= INDEX_MAX_ENTRIES
                        or (isinstance(total, int) and start >= total)):
                    break
        return index
    return _large_index(_ikey(ctx, "index", m.root, m.ext_root, kind), deadline, ctx.provider, build)


def _emby_children(ctx: _Ctx, m: _Mapped, sid: str, what: str, season: int | None,
                   deadline: float) -> list:
    def build():
        params = {"Fields": "Path", "EnableImages": "false", "EnableUserData": "false",
                  "Limit": 2000}
        if what == "Episodes" and season is not None:
            params["Season"] = season
        data = _json(ctx, f"/Shows/{sid}/{what}?{urlencode(params)}", deadline)
        items = data.get("Items") if isinstance(data, dict) else None
        out = []
        for it in items if isinstance(items, list) else []:
            if isinstance(it, dict) and isinstance(it.get("Id"), str) and _EMBY_ID.match(it["Id"]):
                out.append((it["Id"], it.get("IndexNumber"), it.get("Path")))
        return out
    return _cached(_ikey(ctx, what, sid, season), deadline, ctx.provider, build)


def _emby_fetch(ctx: _Ctx, cfg: dict, t: dict, deadline: float) -> bytes:
    m = _map(cfg, t)
    level = t["level"]
    item = None
    if level in ("movie", "extra"):
        item = _emby_index(ctx, m, level, deadline).get(m.ext_path)
    elif level in ("series", "season"):
        sid = _emby_index(ctx, m, "series", deadline).get(m.ext_path)
        if sid and level == "series":
            item = sid
        elif sid and t["season"] is not None:
            choices = {iid for iid, number, _ in _emby_children(ctx, m, sid, "Seasons", None, deadline)
                       if number == t["season"] and not isinstance(number, bool)}
            if len(choices) == 1:
                item = choices.pop()
    elif level == "episode":
        series = _emby_index(ctx, m, "series", deadline)
        sid = next((series[p] for p in _ancestors(m) if p in series), None)
        if sid:
            children = _emby_children(ctx, m, sid, "Episodes", t["season"], deadline)
            choices = {iid for iid, number, path in children
                       if isinstance(path, str) and _norm(path, m.windows) == m.ext_path
                       and (number is None or (type(number) is int and number == t["episode"]))}
            if len(choices) == 1:
                item = choices.pop()
    if not item:
        return b""
    path = f"{ctx.origin.base}/Items/{quote(item)}/Images/Primary?maxWidth=1000&quality=90"
    return _image(ctx, ctx.origin, path, ctx.headers, deadline)


# --------------------------------------------------------------------------
# Radarr / Sonarr
# --------------------------------------------------------------------------
def _arr_paths(data, m, movie):
    index = {}
    for it in data if isinstance(data, list) else []:
        if not isinstance(it, dict) or type(it.get("id")) is not int or it["id"] <= 0:
            continue
        folder = it.get("path")
        if not movie:
            _put(index, folder, it["id"], m)
            continue
        mf = it.get("movieFile") or {}
        if not isinstance(mf, dict):
            continue
        file = mf.get("path")
        relative = mf.get("relativePath")
        if not file and isinstance(folder, str) and isinstance(relative, str) and relative:
            file = folder.rstrip("/\\") + "/" + relative
        _put(index, file or folder, (it["id"], it.get("tmdbId"), it.get("imdbId")), m)
    return index


def _arr_index(ctx: _Ctx, m: _Mapped, deadline: float) -> dict:
    kind = "movie" if ctx.provider == "radarr" else "series"

    def build(end):
        data = _json(ctx, f"/api/v3/{kind}", end, INDEX_JSON_LIMIT)
        return _arr_paths(data, m, kind == "movie")
    return _large_index(_ikey(ctx, "index", m.root, m.ext_root, kind), deadline, ctx.provider, build)


def _radarr_match(index, m, t):
    path = m.ext_path
    if path not in index and t["unique"]:
        path = path.rsplit("/", 1)[0]
    hit = index.get(path)
    if not hit:
        return None
    iid, tmdb, imdb = hit
    if t["tmdb"] and tmdb and t["tmdb"] != tmdb:
        return None
    if t["imdb"] and imdb and imdb != f"tt{t['imdb']:07d}":
        return None
    return iid


def _cover_path(ctx: _Ctx, url: Any, arr_id: int) -> str | None:
    if not isinstance(url, str):
        return None
    path = url.split("?", 1)[0]
    pat = rf"^{re.escape(ctx.origin.base)}/(?:api/v3/)?MediaCover/{arr_id}/([A-Za-z0-9_-]{{1,80}}\.(?:jpg|jpeg|png|webp))$"
    found = re.fullmatch(pat, path, re.I)
    return f"{ctx.origin.base}/api/v3/mediacover/{arr_id}/{found[1]}" if found else None


def _arr_fetch(ctx: _Ctx, cfg: dict, t: dict, deadline: float) -> bytes:
    level = t["level"]
    if ctx.provider == "radarr" and level != "movie":
        return b""
    if ctx.provider == "sonarr" and level not in ("series", "season"):
        return b""  # Sonarr keeps no local episode art; extras are not Sonarr's
    m = _map(cfg, t)
    arr_id = None
    if ctx.provider == "radarr":
        if t["tmdb"]:  # cheap filtered lookup, still verified by exact path
            results = _json(ctx, f"/api/v3/movie?tmdbId={t['tmdb']}", deadline)
            arr_id = _radarr_match(_arr_paths(results, m, True), m, t)
        if arr_id is None:
            arr_id = _radarr_match(_arr_index(ctx, m, deadline), m, t)
    else:
        arr_id = _arr_index(ctx, m, deadline).get(m.ext_path)
    if not arr_id:
        return b""
    path = f"{ctx.origin.base}/api/v3/mediacover/{arr_id}/poster.jpg"
    if level == "season":
        if t["season"] is None:
            return b""
        series = _cached(_ikey(ctx, "seasons", arr_id), deadline, ctx.provider,
                         lambda: _json(ctx, f"/api/v3/series/{arr_id}", deadline))
        path = None
        for s in (series.get("seasons") or []) if isinstance(series, dict) else []:
            if isinstance(s, dict) and s.get("seasonNumber") == t["season"]:
                for img in s.get("images") or []:
                    if isinstance(img, dict) and img.get("coverType") == "poster":
                        path = path or _cover_path(ctx, img.get("url"), arr_id)
        if not path:
            return b""  # only remote (third-party) URLs: never followed
    return _image(ctx, ctx.origin, path, ctx.headers, deadline)


# --------------------------------------------------------------------------
# TMDB
# --------------------------------------------------------------------------
_TMDB_FILE = re.compile(r"^/[A-Za-z0-9_-]{1,64}\.(jpg|jpeg|png|webp)$")
_LANG = re.compile(r"^[A-Za-z]{2}([-_][A-Za-z]{2})?$")


def _tmdb_lang(cfg: dict) -> str:
    lang = cfg.get("language") or "en"
    if not isinstance(lang, str) or not _LANG.match(lang):
        raise ValueError("invalid language")
    return lang[:2].lower()


def _num(v: Any) -> float:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0


def _tmdb_pick(images: Any, lang: str) -> str | None:
    valid = [i for i in images if isinstance(i, dict) and isinstance(i.get("file_path"), str)
             and _TMDB_FILE.match(i["file_path"])] if isinstance(images, list) else []
    for pref in (lang, "en", None):
        group = [i for i in valid if i.get("iso_639_1") == pref]
        if group:
            return max(group, key=lambda i: (_num(i.get("vote_average")), _num(i.get("vote_count"))))["file_path"]
    return valid[0]["file_path"] if valid else None


def _tmdb_fetch(ctx: _Ctx, cfg: dict, t: dict, deadline: float) -> bytes:
    level = t["level"]
    if level == "extra":
        return b""
    lang = _tmdb_lang(cfg)
    tid = t["tmdb"]
    if t["imdb"]:
        found = _json(ctx, f"/3/find/tt{t['imdb']:07d}?external_source=imdb_id", deadline)
        bucket = "movie_results" if level == "movie" else "tv_results"
        results = found.get(bucket) if isinstance(found, dict) else None
        first = results[0] if isinstance(results, list) and len(results) == 1 else None
        cand = first.get("id") if isinstance(first, dict) else None
        if tid and cand != tid:
            return b""
        tid = cand if isinstance(cand, int) and not isinstance(cand, bool) and cand > 0 else None
    if not tid:
        return b""
    q = urlencode({"include_image_language": f"{lang},en,null"})
    key = "posters"
    if level == "movie":
        path = f"/3/movie/{tid}/images?{q}"
    elif level == "series":
        path = f"/3/tv/{tid}/images?{q}"
    elif level == "season":
        if t["season"] is None:
            return b""
        path = f"/3/tv/{tid}/season/{t['season']}/images?{q}"
    else:
        if t["season"] is None or t["episode"] is None:
            return b""
        path = f"/3/tv/{tid}/season/{t['season']}/episode/{t['episode']}/images?{q}"
        key = "stills"
    data = _json(ctx, path, deadline)
    file_path = _tmdb_pick(data.get(key) if isinstance(data, dict) else None, lang)
    if not file_path:
        return b""
    # No credentials are sent to the image CDN.
    return _image(ctx, _TMDB_IMG, f"/t/p/{TMDB_SIZE}{file_path}", {}, deadline)


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def test_connection(provider: str, cfg: dict, deadline: float) -> bool:
    """Verify reachability, credentials and product identity (no media)."""
    deadline = _check_deadline(deadline)
    ctx = _ctx(provider, cfg)
    if provider == "emby":
        data = _json(ctx, "/System/Info", deadline)
        return isinstance(data, dict) and isinstance(data.get("Id"), str) and bool(data.get("Version"))
    if provider in ("radarr", "sonarr"):
        data = _json(ctx, "/api/v3/system/status", deadline)
        return isinstance(data, dict) and str(data.get("appName", "")).lower() == provider
    data = _json(ctx, "/3/authentication", deadline)
    return isinstance(data, dict) and data.get("success") is True


test_connection.__test__ = False  # not a test case for pytest collectors


def fetch(provider: str, cfg: dict, target: dict, deadline: float) -> bytes:
    """Raw artwork bytes for ``target`` or b'' when the provider has none."""
    deadline = _check_deadline(deadline)
    ctx = _ctx(provider, cfg)
    t = _target(target)
    _remaining(deadline, provider)
    if provider == "emby":
        return _emby_fetch(ctx, cfg, t, deadline)
    if provider in ("radarr", "sonarr"):
        return _arr_fetch(ctx, cfg, t, deadline)
    return _tmdb_fetch(ctx, cfg, t, deadline)
