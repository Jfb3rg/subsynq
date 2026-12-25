import hashlib
import json
import os
import sys
from contextlib import contextmanager
from time import monotonic

import cpu_performance as performance
from language_regions import AUDIO_CLASSES, IntervalCache, audio_class, audio_span, selection_report

TASKS = ('primary', 'gap_words', 'unread')
SEEN_LIMIT = 4000


def parse(value):
    value = str(value if value is not None else '').strip()
    if value in ('', '0'):
        return False
    if value == '1':
        return True
    print('VARNING: SUBSYNQ_GAP_INDEX har ett ogiltigt värde; delat intervallindex är avstängt.',
          file=sys.stderr, flush=True)
    return False


INDEX = parse(os.getenv('SUBSYNQ_GAP_INDEX'))

_FIELDS = ('calls', 'decoded_ms', 'unique_ms', 'overlap_ms', 'ms', 'words', 'empty', 'rejected', 'errors')
METRICS = (tuple(f'gap_{task}_{code}' for task in TASKS[1:] for code in AUDIO_CLASSES)
           + tuple(f'gap_{task}_{field}' for task in TASKS[1:] for field in _FIELDS)
           + tuple(f'gap_{task}_findings' for task in TASKS[1:])
           + ('gap_selection_regions', 'gap_selection_overlap_ms',
              'gap_selection_same_audio', 'gap_index_builds', 'gap_index_hits', 'gap_index_unkeyed',
              'gap_ledger_error'))
_KNOWN = frozenset(METRICS)


def add(name, value=1):
    if name in _KNOWN and value:
        performance.add(name, value)


def source_identity(plan):
    parts = {}
    for key in ('audio_track', 'track', 'selected_track', 'channel', 'sample_rate', 'pcm_sha256', 'audio_sha256'):
        value = plan.get(key) if isinstance(plan, dict) else None
        if isinstance(value, (str, int)) and not isinstance(value, bool):
            parts[key] = value
    inventory = plan.get('inventory') if isinstance(plan, dict) else None
    if isinstance(inventory, dict):
        for key in ('pcm_sha256', 'audio_sha256', 'selected_track', 'sample_rate', 'pcm_samples'):
            value = inventory.get(key)
            if isinstance(value, (str, int)) and not isinstance(value, bool):
                parts['inventory_' + key] = value
    if not any(k.endswith('_sha256') and isinstance(v,str) and len(v)==64 for k,v in parts.items()):
        return None
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:32]


def task_identity(window, task):
    reader = window.get('reader') if isinstance(window.get('reader'), dict) else {}
    key = [task, reader.get('id'), reader.get('revision'), reader.get('local_path', reader.get('name')),
           window.get('language'), *(bool(window.get(k)) for k in
                                     ('no_vad', 'independent_languages', 'align_language', 'generalist')),
           sorted(window.get('allowed_languages') or ()), window.get('speaker'),
           *(audio_span({'start': window.get('context_start'), 'end': window.get('context_end')}) or (None, None))]
    try:
        raw = json.dumps(key, sort_keys=True, default=str)
    except (TypeError, ValueError):
        raw = repr(key)
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


class Ledger:

    def __init__(self, plan):
        self.plan = plan
        store = plan.get('gap_accounting') if isinstance(plan.get('gap_accounting'), dict) else None
        if store is None or store.get('attempt') != _attempt_marker(plan):
            store = plan['gap_accounting'] = {'method': 'gap-accounting-v1', 'attempt': _attempt_marker(plan),
                                              'index': '1' if INDEX else '0', 'seen': [], 'totals': {},
                                              'seeded': False}
        self.store = store
        self.source = source_identity(plan)
        if not store['seeded']:
            for reading in plan.get('readings') or ():
                if isinstance(reading, dict) and not reading.get('second_reading'):
                    s = audio_span(reading)
                    if s:
                        self._see(s, task_identity(reading, 'primary'))
            store['seeded'] = True

    def _see(self, span, identity):
        seen = self.store['seen']
        if len(seen) < SEEN_LIMIT:
            seen.append([span[0], span[1], identity, self.source])
        else:
            self.store['seen_dropped'] = self.store.get('seen_dropped', 0) + 1

    def _seen(self):
        return [((a, b), t, src) for a, b, t, src in self.store['seen']]

    def begin(self, task, window, *, extended=False):
        try:
            s = audio_span(window)
            if not s:
                return None
            identity = task_identity(window, task)
            code, overlap = audio_class(s, identity, self.source, self._seen(), extended=extended)
            return {'task': task, 'class': code, 'span': s, 'identity': identity, 'overlap': overlap,
                    'started': monotonic()}
        except Exception:
            self._error()
            return None

    def end(self, entry, *, outcome='timed', error=False):
        if entry is None:
            return
        try:
            s, task = entry['span'], entry['task']
            # A failed request is no proof that the service actually decoded the clip.
            decoded = 0 if error else (s[1] - s[0]) // 16
            totals = self._totals(task)
            totals[entry['class']] += 1
            totals['calls'] += 1
            totals['decoded_ms'] += decoded
            totals['overlap_ms'] += min(decoded, entry['overlap'] // 16)
            totals['unique_ms'] += max(0, decoded - entry['overlap'] // 16)
            totals['ms'] += int((monotonic() - entry['started']) * 1000)
            totals['empty'] += outcome == 'empty'
            totals['rejected'] += outcome == 'rejected'
            totals['errors'] += bool(error)
            if not error:
                self._see(s, entry['identity'])
        except Exception:
            self._error()

    def selection(self, regions):
        try:
            report = selection_report(regions, self.plan.get('readings') or (), self.source)
            self.store['selection'] = report
            return report
        except Exception:
            self._error()
            return None

    def _totals(self, task):
        return self.store['totals'].setdefault(task, dict.fromkeys((*AUDIO_CLASSES, *_FIELDS), 0))

    def added(self, task, words):
        try:
            self._totals(task)['words'] += max(0, int(words))
        except Exception:
            self._error()

    def findings(self, task, count):
        try:
            self.store.setdefault('findings_remaining', {})[task] = max(0, int(count))
        except Exception:
            self._error()

    def _error(self):
        self.store['errors'] = self.store.get('errors', 0) + 1

    def publish(self, task):
        totals = self.store['totals'].get(task) or {}
        published = self.store.setdefault('published', {}).setdefault(task, {})
        for key, value in totals.items():
            delta = value - published.get(key, 0)
            if delta > 0:
                add(f'gap_{task}_{key}', delta)
            published[key] = value
        if task == 'unread':
            selection = self.store.get('selection') or {}
            add('gap_selection_regions', selection.get('regions', 0))
            add('gap_selection_overlap_ms', selection.get('overlap_ms', 0))
            add('gap_selection_same_audio', selection.get('identical', 0) + selection.get('same_audio_other_task', 0))
        add(f'gap_{task}_findings', (self.store.get('findings_remaining') or {}).get(task, 0))
        if self.store.get('errors'):
            add('gap_ledger_error', self.store['errors'])
            self.store['errors'] = 0


def _attempt_marker(plan):
    value = plan.get('attempt') if isinstance(plan, dict) else None
    return value if type(value) is int else None


@contextmanager
def phase(context=None, enabled=None):
    enabled = INDEX if enabled is None else enabled
    if not enabled:
        yield None
        return
    cache = IntervalCache(context)
    try:
        yield cache
    finally:
        add('gap_index_builds', cache.builds)
        add('gap_index_hits', cache.hits)
        add('gap_index_unkeyed', cache.unkeyed)
        cache.clear()
