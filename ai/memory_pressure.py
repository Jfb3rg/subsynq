from pathlib import Path

EVENTS = ('high', 'max', 'oom', 'oom_kill')
RECLAIM = 'reclaim'
def _counters(path, keys):
    values = dict(row.split() for row in path.read_text().splitlines())
    result = tuple(int(values[k]) for k in keys)
    if any(value < 0 for value in result):
        raise ValueError(path.name)
    return result


def pressure(root=Path('/sys/fs/cgroup'), host_psi=Path('/proc/pressure/memory'), vmstat=Path('/proc/vmstat')):
    # The high watermark is often disabled. Count hard-limit hits as well
    # as time stalled reclaiming memory, including on hosts with high=max.
    # Only where PSI is absent in both the cgroup and the host (the files do not
    # exist), use direct reclaim in the cgroup and on the host instead. The
    # sample is tagged so that two different sources never compare as equal.
    try:
        events = _counters(root/'memory.events', EVENTS)
        try:
            some = (root/'memory.pressure').read_text().splitlines()[0]
        except FileNotFoundError:
            try:
                host_psi.read_bytes()
            except FileNotFoundError:
                return ((RECLAIM,) + events + _counters(root/'memory.stat', ('pgscan_direct', 'pgsteal_direct'))
                        + _counters(vmstat, ('pgscan_direct',)))
            return (None,)
        if some.startswith('some '):
            total = int(some.split('total=')[1])
            if total >= 0:
                return events + (total,)
    except (OSError, KeyError, ValueError, IndexError):
        pass
    return (None,)


def pressure_change(before, after):
    def source(sample):
        return RECLAIM if sample[:1] == (RECLAIM,) else 'psi'
    if (not before or not after or None in before or None in after
            or source(before) != source(after) or len(before) != len(after)):
        return 'pressure_unknown'
    if any(b < a for a, b in zip(before, after) if not isinstance(a, str)):
        return 'pressure_unknown'  # a reset counter cannot show the interval
    return None if before == after else 'pressure_changed'
