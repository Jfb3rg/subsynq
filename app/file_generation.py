import hashlib
import json
import os
import stat

SAMPLES = 9
BLOCK = 65536


def identity(info):
    return json.dumps([info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns])


def content_proof(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return None
        size, found = info.st_size, hashlib.sha256(str(info.st_size).encode())
        offsets = ({0} if size <= BLOCK else
                   {index * (size - BLOCK) // (SAMPLES - 1) for index in range(SAMPLES)})
        for offset in sorted(offsets):
            found.update(os.pread(fd, BLOCK, offset))
        if identity(os.fstat(fd)) != identity(info):
            return None
        return 'sampled.v1.' + found.hexdigest()
    except OSError:
        return None
    finally:
        os.close(fd)


def _parts(version):
    try:
        value = json.loads(version)
        return value if isinstance(value, list) and len(value) == 4 else None
    except (TypeError, ValueError):
        return None


def same_generation(old, new, old_proof=None, new_proof=None):
    left, right = _parts(old), _parts(new)
    if left is None or right is None:
        return None
    if left == right:
        return not (old_proof and new_proof and not callable(new_proof) and new_proof != old_proof)
    if left[2:] != right[2:]:
        return False
    if not old_proof:
        return None
    proof = new_proof() if callable(new_proof) else new_proof
    return None if not proof else proof == old_proof


def remounted(old, new):
    left, right = _parts(old), _parts(new)
    return bool(left and right and left[0] != right[0] and left[1:] == right[1:])
