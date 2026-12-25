import math
from pathlib import Path
import re
import subprocess
from time import monotonic


def _window(path, start, timeout):
    # Seek before the proposed start so there is a preceding frame. Keep
    # the clip-local PTS, including the offset of its first decoded frame.
    base = max(0., start - .60)
    result = subprocess.run([
        'ffmpeg', '-nostdin', '-v', 'error', '-protocol_whitelist', 'file',
        '-threads', '1', '-filter_threads', '1', '-ss', f'{base:.6f}', '-t', '0.85',
        '-i', str(path), '-map', '0:V:0', '-an', '-sn', '-dn', '-frames:v', '120',
        '-vf', 'scale=160:90,scdet=threshold=10,metadata=mode=print:file=-',
        '-f', 'null', '-'], capture_output=True, timeout=timeout, check=True)
    if result.stderr:
        return None
    stamps = [base + float(t) for t in re.findall(rb'pts_time:([0-9.]+)', result.stdout)]
    if (len(stamps) < 3 or stamps[0] > max(0., start - .34) or stamps[-1] < start
            or any(not 0 < b - a <= .1 for a, b in zip(stamps, stamps[1:]))):
        return None
    return [base + float(t) for t in re.findall(rb'lavfi.scd.time=([0-9.]+)', result.stdout)]


def measure(media, proposals):
    measured, cuts = set(), set()
    deadline = monotonic() + 2.
    attempts = 0
    for proposal in proposals:
        if proposal['status'] != 'proposed' or 'boundaries_unknown' not in proposal['preview_reasons']:
            continue
        remaining = deadline - monotonic()
        if attempts >= 3 or remaining < .1:
            break
        try:
            path = Path(media)
            if not path.is_absolute() or path.is_symlink() or not path.is_file() or not path.stat().st_size:
                break
            attempts += 1
            start = proposal['start_ms']
            found = _window(path, start / 1000, remaining)
            if found is not None and all(math.isfinite(t) for t in found):
                measured.add(start)
                cuts.update(found)
        except (OSError, ValueError, TypeError, subprocess.SubprocessError):
            break
    return measured, sorted(cuts)
