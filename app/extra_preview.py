"""Read one frame of an indexed library video. No files are created on disk."""
from contextlib import contextmanager
from collections import OrderedDict
import os
from pathlib import Path
import stat
import subprocess
import threading
import time

from library import VIDEO_EXTENSIONS

_LOCK = threading.Lock()
MAX_JPEG = 96 * 1024


@contextmanager
def video(item, root):
    root = Path(root)
    path = Path(item['path'])
    parts = path.relative_to(root).parts
    if (item.get('kind') not in ('movie', 'episode', 'media') or '..' in parts or not parts
            or path.suffix.lower() not in VIDEO_EXTENSIONS):
        raise ValueError('Not a library video')
    # Open every component beneath the fixed mount without following links.
    flags = os.O_RDONLY | os.O_NOFOLLOW
    directory = os.open(root, flags | os.O_DIRECTORY)
    try:
        for folder in parts[:-1]:
            child = os.open(folder, flags | os.O_DIRECTORY, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(parts[-1], flags | os.O_NONBLOCK, dir_fd=directory)
    finally:
        os.close(directory)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_size != item.get('size_bytes')
                or info.st_mtime_ns != item.get('mtime_ns')):
            raise ValueError('Stale scan')
        yield fd, (info.st_dev, info.st_ino, info.st_ctime_ns, info.st_size)


def frame(fd, at, timeout=5):
    command = ['nice', '-n', '15', 'ffmpeg', '-nostdin', '-v', 'error', '-threads', '1',
               '-filter_threads', '1', '-max_alloc', '67108864', '-max_pixels', '35400000',
               '-protocol_whitelist', 'file', '-format_whitelist', 'matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,avi,mpegts',
               '-probesize', '4000000', '-analyzeduration', '2000000', '-ss', str(at),
               '-noaccurate_seek', '-i', f'/proc/self/fd/{fd}', '-map', '0:V:0', '-an', '-sn', '-dn',
               '-frames:v', '1', '-vf', 'scale=384:216:force_original_aspect_ratio=decrease,setsar=1',
               '-threads', '1', '-c:v', 'mjpeg', '-q:v', '5', '-f', 'image2pipe', 'pipe:1']
    result = subprocess.run(command, pass_fds=(fd,), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            stdin=subprocess.DEVNULL, timeout=timeout)
    data = result.stdout
    if not result.returncode and len(data) <= MAX_JPEG and data.startswith(b'\xff\xd8') and data.endswith(b'\xff\xd9'):
        return data
    return b''


# At most 72 * 96 KiB of compressed image data. Even cache hits must reopen
# and verify the scanned file. A busy worker never triggers a new decoder.
class Busy(Exception):
    pass


_cache = OrderedDict()


def thumbnail(item, root, busy, *, cache=True, deadline=None):
    if not _LOCK.acquire(timeout=.45 if deadline else 0):
        raise Busy
    try:
        with video(item, root) as (fd, identity):
            if cache and identity in _cache:
                _cache.move_to_end(identity)
                return _cache[identity]
            if busy():
                raise Busy
            try:
                duration = float((item.get('probe') or {}).get('duration_seconds') or 0)
            except (TypeError, ValueError):
                duration = 0
            at = round(min(duration * .18, 60), 2) if duration > 1 else 0
            try:
                data = frame(fd, at) if deadline is None else frame(fd, at, max(.01,deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                return b''
            if not cache:
                return data
            _cache[identity] = data
            if len(_cache) > 72:
                _cache.popitem(last=False)
            return data
    finally:
        _LOCK.release()
