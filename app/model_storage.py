import os
from pathlib import Path
import stat
import threading
import time

_lock=threading.Lock()
_cached=None
CACHE_SECONDS=60


def scan_bytes(root):
    total=0;seen=set();pending=[Path(root)]
    try:
        while pending:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    if entry.is_symlink():continue
                    info=entry.stat(follow_symlinks=False)
                    key=(info.st_dev,info.st_ino)
                    if key in seen:continue
                    seen.add(key)
                    if stat.S_ISDIR(info.st_mode):pending.append(Path(entry.path))
                    elif stat.S_ISREG(info.st_mode):total+=info.st_size
    except OSError:
        return None  # An incomplete read must never be presented as the total.
    return total


def used_bytes(root=Path('/models')):
    global _cached
    root=Path(root)
    with _lock:
        now=time.monotonic()
        if _cached is not None and _cached[0]==root and now<_cached[1]:return _cached[2]
        value=scan_bytes(root)
        _cached=(root,now+CACHE_SECONDS,value)
        return value
