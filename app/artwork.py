"""Artwork for visible library items. No paths from clients, no image files in /config."""
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
import hashlib
import json
import os
import re
import sqlite3
import stat
import subprocess
import threading
import time

import artwork_sources as sources
import extra_preview
from extra_library import media_key
from library import SEASON_FOLDER, EPISODE_CODE, VIDEO_EXTENSIONS
from opensubtitles import parse_nfo_ids

LIMIT = 16 * 1024 * 1024
MAX_INPUT = 8 * 1024 * 1024
SIZES = {'small': (160, 240), 'card': (400, 600)}
FILES = {'movie':'movie', 'media':'extra', 'episode':'episode'}
NETWORK = {'movie': ('emby','radarr','tmdb'), 'episode': ('emby','tmdb'),
           'series': ('emby','sonarr','tmdb'), 'season': ('emby','sonarr','tmdb'), 'extra': ('emby',)}
_cache = OrderedDict()
_bytes = 0
_inflight = set()
_lock = threading.Lock()
_index_lock = threading.Lock()
_slots = threading.BoundedSemaphore(2)
_index = {}
_version = None
_denied = {}
_reader = _database = _stamp = None
_cooldown = {}


def clear():
    global _bytes
    with _lock:
        _cache.clear()
        _bytes = 0
        _denied.clear()
        _cooldown.clear()
    sources.clear()


def group_key(level, name, label=''):
    # Group names alone are not trusted. All members in the unfiltered scan must agree.
    return media_key([level, name, label])


def series_paths(path, root, name):
    folders = path.relative_to(root).parts[:-1]
    for i in reversed(range(len(folders))):
        match = SEASON_FOLDER.search(folders[i])
        if i and match and folders[i-1] == name:
            folder = root.joinpath(*folders[:i])
            return folder, folder / folders[i]
    if folders and folders[-1] == name:
        return path.parent, None
    return None, None


def build_index(items, roots, identity):
    entries = {}
    groups = defaultdict(set)
    counts = Counter(Path(m['path']).parent for m in items)
    stems = Counter(str(Path(m['path']).with_suffix('')).casefold() for m in items)
    for m in items:
        path = Path(m['path'])
        kind = m.get('kind','media')
        root = next((r for r in roots if path.is_relative_to(r)), None)
        if not root or '..' in path.parts or path.suffix.lower() not in VIDEO_EXTENSIONS or kind not in FILES:
            continue
        season, episode = m.get('season_number'), m.get('episode_number')
        file = dict(path=str(path), mount=root, root=str(root), level=FILES[kind], kind=kind,
                    season=season, episode=episode, imdb=None, tmdb=None,
                    probe={'duration_seconds':(m.get('probe') or {}).get('duration_seconds')},
                    unique=counts[path.parent]==1 and path.parent!=root,
                    unique_stem=stems[str(path.with_suffix('')).casefold()]==1,
                    size_bytes=m.get('size_bytes'), mtime_ns=m.get('mtime_ns'))
        entries[kind, FILES[kind], media_key(str(path))] = file
        if kind != 'episode':
            continue
        series, category = identity(m)
        folder, sub = series_paths(path, root, series)
        file['show'] = folder
        if not series:
            continue
        name = f'{category} / {series}' if category else series
        groups['series',group_key('series',name)].add((root, folder, None, None))
        if m.get('season'):
            groups['season',group_key('season',name,m['season'])].add((root,folder,sub,season))
    for (level, key), members in groups.items():
        if len(members) != 1:
            continue
        root, folder, sub, number = next(iter(members))
        if not folder or (level=='season' and (not isinstance(number,int) or not 0 <= number <= 9999)):
            continue
        entries['episode', level, key] = dict(path=str(folder), root=str(root), mount=root, show=folder,
            level=level, season=number, season_dir=sub, episode=None, imdb=None, tmdb=None)
    return entries


def lookup(database, roots, identity, kind, level, key):
    global _version, _index, _reader, _database, _stamp
    if not re.fullmatch('[a-f0-9]{24}',key) or level not in NETWORK or kind not in FILES:
        raise ValueError()
    roots = tuple(map(Path, roots))
    # data_version is meaningful only on the same connection. Never hold a read transaction.
    if not _index_lock.acquire(timeout=.35):
        raise extra_preview.Busy
    try:
        info = os.stat(database)
        location = (str(database),info.st_dev,info.st_ino)
        if _database != location:
            if _reader is not None:
                _reader.close()
            _database = _stamp = None
            _reader = sqlite3.connect(Path(database).absolute().as_uri()+'?mode=ro', uri=True,
                                      isolation_level=None,timeout=2,check_same_thread=False)
            _database = location
        stamp = (roots,_reader.execute('PRAGMA data_version').fetchone()[0])
        if _stamp != stamp:
            row = _reader.execute("SELECT CAST(value AS BLOB) FROM metadata WHERE key='library_scan'").fetchone()
            if not row:
                raise ValueError()
            revision = (roots, hashlib.sha256(row[0]).digest())
            if _version != revision:
                _index = build_index(json.loads(row[0]).get('items',[]), roots, identity)
                _version = revision
            _stamp = stamp
        item = _index.get((kind,level,key))
        if not item:
            raise ValueError()
        return dict(item), _version
    finally:
        _index_lock.release()


def read_sidecar(root, path, limit):
    """Walk relative to the configured mount and reject links, pipes and excess data."""
    parts = path.relative_to(root).parts
    if not parts or '..' in parts:
        return b''
    directory = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        fd = os.open(root, directory)
        try:
            for part in parts[:-1]:
                child = os.open(part, directory, dir_fd=fd)
                os.close(fd)
                fd = child
            handle = os.open(parts[-1],os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,dir_fd=fd)
            with os.fdopen(handle,'rb') as stream:
                info = os.fstat(handle)
                if stat.S_ISREG(info.st_mode) and 0 < info.st_size <= limit:
                    data = stream.read(limit+1)
                    if len(data)<=limit:
                        return data
        finally:
            os.close(fd)
    except OSError:
        pass
    return b''


def local_names(item):
    path = Path(item['path'])
    level = item['level']
    if level == 'series':
        yield path / 'poster'
        yield path / 'folder'
    elif level == 'season':
        n = item['season']
        yield path / f'season{n:02d}-poster'
        if n == 0:
            yield path / 'season-specials-poster'
        if item['season_dir']:
            yield item['season_dir'] / 'poster'
    else:
        if item['unique_stem']:
            for suffix in (('-poster','','-thumb') if level=='movie' else ('-thumb','','-poster')):
                yield path.with_name(path.stem+suffix)
        if level=='movie' and item['unique']:
            yield path.parent / 'poster'
            yield path.parent / 'folder'


def with_ids(item):
    """No title search, no network paths from XML, no episode ids treated as series ids."""
    path = Path(item['path'])
    def ids(p):
        return parse_nfo_ids(read_sidecar(item['mount'],p,200000).decode('utf-8','replace'))
    if item['level'] == 'extra':
        return item
    if item['level']=='movie':
        record = ids(path.with_suffix('.nfo')) if item['unique_stem'] else {}
        shared = ids(path.parent/'movie.nfo') if item['unique'] else {}
        if any(record[k]!=shared[k] for k in ('imdb','tmdb') if k in record and k in shared):
            return None
        record = {**shared,**record}
    else:
        if not item.get('show'):
            return None
        record = ids(item['show']/'tvshow.nfo')
        if item['level']=='episode':
            numbers = EPISODE_CODE.findall(path.stem)
            if (not item['unique_stem'] or item['episode'] is None or item['season'] is None
                or len(numbers)>1 or re.search(r'E\d{1,3}[\s._-]*(?:E|-)\d',path.stem,re.I)
                or (numbers and tuple(map(int,numbers[0])) != (item['season'],item['episode']))):
                return None
            own = ids(path.with_suffix('.nfo'))
            if any(k in own and own[k]!=item[k] for k in ('episode','season')):
                return None
    def valid(k):
        n = record.get(k)
        return n if isinstance(n,int) and 0 < n <= 10**9 else None
    return dict(item, imdb=valid('imdb'), tmdb=valid('tmdb'))


def normalize(data, size, wide, deadline):
    if not data or len(data)>MAX_INPUT:
        return b''
    if data.startswith(b'\xff\xd8\xff') and data.endswith(b'\xff\xd9'):
        codec = 'mjpeg'
    elif data.startswith(b'\x89PNG\r\n\x1a\n') and b'acTL' not in data:
        codec = 'png'
    elif data[:4]==b'RIFF' and data[8:12]==b'WEBP' and b'ANIM' not in data:
        codec = 'webp'
    else:
        return b''
    w,h = SIZES[size]
    if wide:
        w,h = (256,144) if size=='small' else (512,288)
    command = ['nice','-n','15','ffmpeg','-nostdin','-v','error','-threads','1','-filter_threads','1',
               '-max_pixels','16000000','-max_alloc','67108864','-protocol_whitelist','pipe',
               '-f','image2pipe','-c:v',codec,'-i','pipe:0','-frames:v','1','-an','-sn','-dn',
               '-vf',f'scale={w}:{h}:force_original_aspect_ratio=decrease,setsar=1',
               '-map_metadata','-1','-c:v','mjpeg','-q:v','4','-threads','1','-f','image2pipe','pipe:1']
    result = subprocess.run(command, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            timeout=max(.01,deadline-time.monotonic()))
    image = result.stdout
    return image if not result.returncode and image.startswith(b'\xff\xd8') and len(image)<=384*1024 else b''


def decode(func, *args):
    if not extra_preview._LOCK.acquire(timeout=.45):
        raise extra_preview.Busy
    try:
        return func(*args)
    finally:
        extra_preview._LOCK.release()


def resolve(item, options, size, busy, deadline):
    level = item['level']
    wide = level in ('episode','extra')
    target = None
    for name in options['order'] + ['video']:
        if time.monotonic() >= deadline:
            raise extra_preview.Busy
        if name == 'local' and options['local']:
            for base in local_names(item):
                for ext in ('.jpg','.jpeg','.png','.webp','.JPG','.JPEG','.PNG','.WEBP'):
                    raw = read_sidecar(item['mount'], Path(str(base)+ext), MAX_INPUT)
                    if raw:
                        if busy():
                            raise extra_preview.Busy
                        data = decode(normalize, raw, size, wide, deadline)
                        if data:
                            return name,data
        elif name == 'video' and options['video'] and level in FILES.values():
            if busy():
                raise extra_preview.Busy
            data = extra_preview.thumbnail(item,item['mount'],busy,cache=False,deadline=deadline)
            if data:
                return name,data
        elif name in NETWORK[level]:
            cfg = options['providers'].get(name)
            state = (options['version'],name)
            with _lock:
                blocked = time.monotonic() < _denied.get(state,0) or time.monotonic()<_cooldown.get(state,0)
            if not cfg or not cfg['enabled'] or blocked or (name!='tmdb' and not cfg['roots'].get(item['root'])):
                continue
            if target is None:
                target = with_ids(item) or {}
            if not target or (name=='tmdb' and not (target.get('imdb') or target.get('tmdb'))):
                continue
            try:
                raw = sources.fetch(name,cfg,target,deadline)
            except PermissionError:
                with _lock:
                    _denied[state] = time.monotonic()+300
                continue
            except sources.Building:
                raise extra_preview.Busy
            except ValueError:
                continue  # invalid item or mapping, other items can still match
            except OSError as err:
                with _lock:
                    _cooldown[state] = time.monotonic()+min(300,max(15,getattr(err,'retry_after',0) or 0))
                continue
            if raw:
                if busy():
                    raise extra_preview.Busy
                data = decode(normalize,raw,size,wide,deadline)
                if data:
                    return name,data
    if level=='season':
        name,data = resolve(dict(item,level='series',season=None), options,size,busy,deadline)
        if data:
            return 'series-'+name,data
    return 'none',b''


def get(database, roots, identity, options, kind, level, key, size, busy, refresh=False):
    """Bound requests and aggregate duplicate work without queuing a thread per image."""
    global _bytes
    if size not in SIZES:
        raise ValueError()
    item, revision = lookup(database,roots,identity,kind,level,key)
    if level=='episode' and options['shield']:
        return 'hidden',b''
    cache_key = (revision,options['version'],kind,level,key,size)
    with _lock:
        cached = None if refresh else _cache.get(cache_key)
        if cached and time.monotonic() < cached[0]:
            _cache.move_to_end(cache_key)
            return cached[1:]
        if cache_key in _inflight or not _slots.acquire(blocking=False):
            raise extra_preview.Busy
        _inflight.add(cache_key)
    try:
        if refresh:
            with _lock:
                for k in list(_cache):
                    if k[:-1]==cache_key[:-1]:
                        _bytes -= len(_cache.pop(k)[2])
                _denied.clear()
            sources.clear()
        source, image = resolve(item,options,size,busy,time.monotonic()+5)
        with _lock:
            if cache_key in _cache:
                _bytes -= len(_cache.pop(cache_key)[2])
            transient = any(v>time.monotonic() for v in _cooldown.values())
            ttl = 30 if transient else (900 if image else 120)
            _cache[cache_key] = time.monotonic()+ttl,source,image
            _bytes += len(image)
            while _bytes > LIMIT or len(_cache)>1024:
                _bytes -= len(_cache.popitem(last=False)[1][2])
        return source,image
    finally:
        with _lock:
            _inflight.remove(cache_key)
        _slots.release()
