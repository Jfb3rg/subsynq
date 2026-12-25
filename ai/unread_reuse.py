import os
import sys
from contextlib import contextmanager
from functools import wraps
from time import monotonic

import cpu_performance as performance
import reader_reuse as model_reuse
import load_policy

PARTS = ('reuse', 'shadow')
CHOICES = {'': (), '0': (), '1': PARTS, 'reuse': ('reuse',), 'shadow': ('shadow',)}
GRID = 16000
MARGIN = 2400
SPEECH = ('candidate', 'generalist')


def parse(value):
    choice = CHOICES.get(str(value if value is not None else '').strip().lower())
    if choice is None:
        print('VARNING: SUBSYNQ_REUSE_UNREAD har ett ogiltigt värde; försöket för oläst tal är avstängt.',
              file=sys.stderr, flush=True)
        return frozenset()
    return frozenset(choice)


MODE = parse(os.getenv('SUBSYNQ_REUSE_UNREAD'))


def mode_name(mode):
    return '1' if set(mode) == set(PARTS) else next(iter(mode), '0')


# ---- fixed metric names (cpu_performance.add) ------------------------------------------------
RELEASES = ('no_receiver', 'other_reader', 'settings_changed', 'attempt_changed', 'profile_missing', 'budget',
            'owner_changed', 'released_elsewhere', 'receiver_failed', 'aligned', 'rejected_reading', 'not_loaded',
            'error', 'cancelled', 'paused', 'interrupted')
INELIGIBLE = ('unsupported', 'nested', 'kind')
MARGINS = ('budget', 'stale', 'pressure_unknown', 'pressure_changed', 'owner')
REUSE_KEYS = ('reads', 'holds', 'offered', 'done', 'verified', 'rejected', 'held_ms', 'released_held_ms',
              *('release_' + r for r in RELEASES), *('ineligible_' + r for r in INELIGIBLE),
              *('rejected_' + m for m in MARGINS))
SHADOW_KEYS = ('planned', 'performed', 'empty', 'overlapping', 'rejected', 'recovered', 'edges', 'fragments',
               'edge_new', 'edge_remaining', 'words_added', 'new_word_ms', 'reread_word_ms', 'other_voice_ms',
               'same_audio_same_task', 'same_audio_other_task', 'overlap_audio', 'overlap_audio_ms',
               'would_skip', 'skip_ok', 'skip_lost', 'read_added', 'read_empty', 'verdict_agrees',
               'verdict_rejected', 'shadow_error')
METRICS = (tuple('unread_reuse_' + key for key in REUSE_KEYS) + tuple('unread_' + key for key in SHADOW_KEYS)
           + ('unread_pass_ms', 'unread_unknown_code'))
_KNOWN = frozenset(METRICS)


def add(name, value=1):
    performance.add(name if name in _KNOWN else 'unread_unknown_code', value)


def grid(seconds):
    return round(float(seconds) * GRID)


def span(item):
    try:
        a, b = grid(item['start']), grid(item['end'])
    except (KeyError, TypeError, ValueError):
        return None
    return (a, b) if b > a else None


def union(spans):
    result = []
    for a, b in sorted(s for s in spans if s):
        if b <= a:
            continue
        if result and result[-1][1] >= a:
            result[-1] = (result[-1][0], max(result[-1][1], b))
        else:
            result.append((a, b))
    return result


def intersect(left, right):
    left, right, result, i, j = union(left), union(right), [], 0, 0
    while i < len(left) and j < len(right):
        a, b = max(left[i][0], right[j][0]), min(left[i][1], right[j][1])
        if a < b:
            result.append((a, b))
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return result


def subtract(spans, covered):
    result = []
    covered = union(covered)
    for a, b in union(spans):
        cursor = a
        for c, d in covered:
            if d <= cursor or c >= b:
                continue
            if c > cursor:
                result.append((cursor, c))
            cursor = max(cursor, d)
        if cursor < b:
            result.append((cursor, b))
    return result


def total_ms(spans):
    return sum(b - a for a, b in union(spans)) // 16


def word_grid(row):
    from speech_intervals import word_spans
    return [(round(a * GRID), round(b * GRID)) for a, b in word_spans(row) if round(b * GRID) > round(a * GRID)]


def decode(attempt):
    return (attempt.get('language'), *(bool(attempt.get(k)) for k in
                                       ('no_vad', 'independent_languages', 'align_language', 'generalist')))


def clip_samples(attempt):
    s = span(attempt) if attempt else None
    return s[1] - s[0] if s else None


# ---- part 5: bounded sequence of adjacent reads -----------------------------------------------
class _Plain:

    def __init__(self, worker, models):
        self.worker, self.models = worker, models

    def begin(self):
        pass

    def read_done(self, attempt):
        pass

    def after(self, ok):
        self.models.release_whisper()
        self.models.release_qwen()
        self.worker.release_cloud_gpu_memory()

    def settle(self, attempt, native, follow):
        pass


class _Sequence(model_reuse._Window):

    def __init__(self, worker, models, job_id, record, backend):
        super().__init__(models, 'unread', job_id, record, backend)
        self.worker = worker
        self.profiles = []          # (clip samples, measured upper bound of working bytes) on this owner
        self.before = None
        self.next_samples = None
        self.cloud_released = False

    # fixed names only
    def metric(self, name):
        return 'unread_reuse_' + name

    def count(self, key, value=1):
        add('unread_reuse_' + key, value)

    def rejected(self, margin):
        if margin:
            self.record['budget_check'] = margin
        add('unread_reuse_rejected_' + (margin or 'owner'))

    def attempt_ok(self):
        job = getattr(self.worker, 'MODEL_JOB', None)
        number, job_id = getattr(job, 'attempt', None), getattr(job, 'job_id', None)
        return (type(number) is int and type(job_id) is int and type(self.job_id) is int
                and number == getattr(self.models, 'attempt', None) and job_id == self.job_id)

    def working_need(self, samples):
        if samples is None or not any(length >= samples for length, _ in self.profiles):
            return None
        return max(bound for _, bound in self.profiles)

    def margin_reason(self):
        reason = super().margin_reason()
        if reason is not None or self.remote:
            return reason
        need = self.working_need(self.next_samples)
        return 'budget' if need is None or not model_reuse.budget_ok(need) else None

    def flush_remote(self):
        release, self.release_remote = self.release_remote, None
        if release:
            self.cloud_released = True
            release()

    def release_cloud(self):
        if self.release_remote is not None:
            self.flush_remote()
        elif not self.cloud_released:
            self.cloud_released = True
            self.worker.release_cloud_gpu_memory()

    def begin(self):
        self.cloud_released = False
        self.before = None
        self.memory.point('before_load')
        if self.remote:
            return
        self.initial_pressure = model_reuse.pressure()   # fresh sample for this read; never an older one
        current = performance.memory().get('current')
        self.before = current if type(current) is int and current >= 0 else None

    def read_done(self, attempt):
        self.memory.stop_compute()
        self.memory.point('after_compute')
        self.count('reads')
        self.record['reads'] = self.record.get('reads', 0) + 1
        if self.offered:
            self.received(True)
        if not self.remote and self.before is not None:
            # memory.peak bounds every byte this read used (peak is a lifetime maximum, so the
            # bound may be too high, never too low). Missing or inconsistent: no profile.
            peak, length = performance.memory().get('peak'), clip_samples(attempt)
            if type(peak) is int and peak >= self.before and length:
                self.profiles.append((length, peak - self.before))

    def received(self, used):
        if self.offered and used and not self.attempt_ok():
            held, self.held, self.offered = self.held, None, False
            self.executor(held['reader'], 'rejected', 'attempt_changed')
            self.record.update(outcome='rejected', reason='attempt_changed', held_ms=self.elapsed(held))
            self.count('rejected')
            return
        super().received(used)
        if self.record.get('outcome') == 'done' and 'reason' not in self.record:
            self.record['done'] = self.record.get('done', 0) + 1

    def ordinary(self, reason):
        if reason:
            self.count(('ineligible_' if reason == 'kind' else 'release_') + reason)
            releases = self.record.setdefault('releases', {})
            releases[reason] = releases.get(reason, 0) + 1
        self.models.release_whisper()
        self.release_cloud()
        self.memory.point('released', models=self.models)

    def after(self, ok):
        self.memory.stop_compute()               # also after a failed read: the sampler never outlives it
        if ok:
            self.models.release_qwen()      # Qwen never stays beside held Whisper weights
            return
        if self.held is not None:
            self.drop('receiver_failed' if self.offered else 'rejected_reading')
        self.models.release_whisper()
        self.models.release_qwen()
        self.release_cloud()
        self.memory.point('released', models=self.models)

    def settle(self, attempt, native, follow):
        reader = attempt.get('reader')
        if self.held is not None:          # an unconfirmed handoff never carries over
            self.drop('owner_changed')
        reason = ('aligned' if not native
                  else 'kind' if not model_reuse.eligible(reader)
                  else 'not_loaded' if not model_reuse.loaded_for(self.models, reader, self.backend)
                  else 'attempt_changed' if not self.attempt_ok()
                  else 'owner_changed' if not model_reuse.owner(self.models, self.job_id, reader).revision
                  else None)
        if reason:
            self.ordinary(reason)
            return
        if self.remote:
            self.release_remote = self.worker.release_cloud_gpu_memory
        self.hold(reader)
        self.held['decode'] = decode(attempt)
        self.next_samples = clip_samples(follow)
        if follow is None:
            self.drop('no_receiver')
        elif (follow.get('reader') or {}).get('id') != reader['id']:
            self.drop('other_reader')
        elif decode(follow) != self.held['decode']:
            self.drop('settings_changed')
        elif not self.remote and self.working_need(self.next_samples) is None:
            self.drop('profile_missing')
        else:
            self.offer(follow.get('reader'))
        if self.held is None:
            self.ordinary(None)


# ---- part 7: shadow proposal compared with the real outcome --------------------------------------
def _guard(fn):
    @wraps(fn)
    def guarded(self, *args, **kwargs):
        try:
            return fn(self, *args, **kwargs)
        except Exception:
            self.errors += 1
            return None
    return guarded


class _NoShadow:
    def plan_region(self, attempts):
        pass

    def predict(self, index, region, attempt, rows):
        return None

    def observe(self, entry, status, **outcome):
        pass

    def finish(self):
        pass


class _Shadow:
    def __init__(self, plan, units, regions, store):
        self.plan, self.units, self.regions, self.store = plan, units, regions, store
        self.entries = store['attempts'] = []
        self.planned = 0
        self.errors = 0
        self.edges = {}
        self.findings_before = [dict(f) for f in plan.get('boundary_findings') or () if isinstance(f, dict)]

    @_guard
    def plan_region(self, attempts):
        self.planned += len(attempts)

    @_guard
    def predict(self, index, region, attempt, rows):
        from speech_intervals import compatible, speaker
        from translation_qa import source_is_cut_off
        window = span(attempt)
        owner = span({'start': region['owner_start'], 'end': region['owner_end']})
        if not window or not owner:
            return None
        a, b = window
        ordered = sorted((r for r in rows if span(r)), key=lambda r: (r['start'], r['end']))
        near = [i for i, r in enumerate(ordered) if span(r)[0] <= b + MARGIN and span(r)[1] >= a - MARGIN]
        reasons = []
        speech = intersect([span(u) for u in self.units if u.get('status') in SPEECH], [owner])
        # fitting_rows refuses overlap with ANY row, so free time is measured against all rows.
        if intersect(subtract([window], [span(r) for r in ordered]), speech):
            reasons.append('free_speech')
        if any(source_is_cut_off(ordered, i) for i in near):
            reasons.append('cut_word')
        if self.edges.get(index) or any(
                f.get('status') == 'unresolved' and span(f) and span(f)[0] < b and span(f)[1] > a
                for f in self.plan.get('boundary_findings') or () if isinstance(f, dict)):
            reasons.append('uncertain_edge')
        if (any(span(u) and span(u)[0] < b and span(u)[1] > a and u.get('status') in SPEECH and (
                (u.get('language') and region.get('language') and u['language'] != region['language'])
                or (speaker(u) is not None and speaker(u) != speaker(region))) for u in self.units)
                or any(not compatible(region, ordered[i]) and span(ordered[i])[0] < b and span(ordered[i])[1] > a
                       for i in near)):
            reasons.append('other_voice')
        compatible_words = union(w for i in near if compatible(region, ordered[i]) for w in word_grid(ordered[i]))
        other = union(span(ordered[i]) for i in near if not compatible(region, ordered[i]))
        audio, overlap = 'new', []
        key = (attempt.get('reader') or {}).get('id'), decode(attempt)
        for record in self.plan.get('readings') or ():
            s = span(record) if isinstance(record, dict) else None
            if not s:
                continue
            if s == window:
                same = ((record.get('reader') or {}).get('id'), decode(record)) == key
                audio = 'same_task' if same else audio if audio == 'same_task' else 'other_task'
            elif s[0] < b and s[1] > a:
                overlap.append((max(a, s[0]), min(b, s[1])))
        if audio == 'new' and overlap:
            audio = 'overlap'
        entry = {'region': index, 'extended': bool(attempt.get('extended_context')),
                 'prediction': 'read' if reasons else 'skip', 'reasons': reasons, 'audio': audio,
                 'overlap_audio_ms': total_ms(overlap), 'clip_ms': (b - a) // 16,
                 '_words': compatible_words, '_other': other, '_region': region}
        self.entries.append(entry)
        return entry

    @_guard
    def observe(self, entry, status, *, decoded=(), kept=(), dropped=(), edges=None, fragment=False, reading=None):
        if entry is None:
            return
        region = entry.pop('_region')
        before, other = entry.pop('_words'), entry.pop('_other')
        language = region.get('language')
        lost = []
        added = sum(len(word_grid(r)) or 1 for r in kept)
        if kept:
            lost.append('words')
        if fragment:
            lost.append('fragment')
        if edges and (edges.get('prefix') or edges.get('suffix')):
            lost.append('edge')
            self.edges[entry['region']] = True
        if status == 'rejected':
            lost.append('finding')
        observed = [o.get('language') for o in (reading or {}).get('language_observations') or () if isinstance(o, dict)]
        if any(code and language and code != language for code in observed) or any(
                (r.get('source_language') or language) != language for r in decoded):
            lost.append('language_switch')
        new_words = union(w for r in decoded for w in word_grid(r))
        entry.update(status=status, lost=lost, words_added=added,
                     empty=status == 'timed' and not decoded, overlapping=len(dropped),
                     new_word_ms=total_ms(subtract(union(w for r in kept for w in word_grid(r)), before)),
                     reread_word_ms=total_ms(intersect(new_words, before)),
                     other_voice_ms=total_ms(intersect(new_words, other)))
        entry['verdict'] = (('skip_lost' if lost else 'skip_ok') if entry['prediction'] == 'skip'
                            else 'read_added' if lost else 'read_empty')

    @_guard
    def finish(self):
        for entry in self.entries:
            for key in ('_words', '_other', '_region'):
                entry.pop(key, None)
        ids = {f.get('id') for f in self.findings_before}
        spans = [span(r) for r in self.regions if span(r)]
        result = summarize(self.entries)
        result.update(planned=self.planned,
                      edge_new=sum(1 for f in self.plan.get('boundary_findings') or ()
                                   if isinstance(f, dict) and f.get('id') not in ids),
                      edge_remaining=sum(1 for f in self.findings_before if f.get('status') == 'unresolved'
                                         and span(f) and intersect([span(f)], spans)),
                      errors=self.errors)
        self.store['shadow'] = result
        for key in ('planned', 'performed', 'empty', 'overlapping', 'rejected', 'recovered', 'edges', 'fragments',
                    'edge_new', 'edge_remaining', 'words_added', 'new_word_ms', 'reread_word_ms', 'other_voice_ms',
                    'same_audio_same_task', 'same_audio_other_task', 'overlap_audio', 'overlap_audio_ms',
                    'would_skip', 'skip_ok', 'skip_lost', 'read_added', 'read_empty'):
            if result.get(key):
                add('unread_' + key, result[key])
        if result['verdict'] in ('agrees', 'rejected'):
            add('unread_verdict_' + result['verdict'])
        if self.errors:
            add('unread_shadow_error', self.errors)


def summarize(entries):
    counts = dict.fromkeys(('performed', 'empty', 'overlapping', 'rejected', 'recovered', 'edges', 'fragments',
                            'words_added', 'new_word_ms', 'reread_word_ms', 'other_voice_ms',
                            'same_audio_same_task', 'same_audio_other_task', 'overlap_audio', 'overlap_audio_ms',
                            'would_skip', 'skip_ok', 'skip_lost', 'read_added', 'read_empty', 'skip_ms'), 0)
    for entry in entries:
        if not isinstance(entry, dict) or 'verdict' not in entry:
            continue
        lost = entry.get('lost') or ()
        counts['performed'] += 1
        counts['empty'] += bool(entry.get('empty'))
        counts['overlapping'] += bool(entry.get('overlapping'))
        counts['rejected'] += entry.get('status') == 'rejected'
        counts['recovered'] += 'words' in lost
        counts['edges'] += 'edge' in lost
        counts['fragments'] += 'fragment' in lost
        for key in ('words_added', 'new_word_ms', 'reread_word_ms', 'other_voice_ms', 'overlap_audio_ms'):
            counts[key] += int(entry.get(key) or 0)
        audio = entry.get('audio')
        counts['same_audio_same_task'] += audio == 'same_task'
        counts['same_audio_other_task'] += audio == 'other_task'
        counts['overlap_audio'] += audio == 'overlap'
        counts['would_skip'] += entry.get('prediction') == 'skip'
        counts[entry['verdict']] += 1
        if entry['verdict'] == 'skip_ok':
            counts['skip_ms'] += int(entry.get('clip_ms') or 0)
    counts['verdict'] = ('rejected' if counts['skip_lost'] else 'agrees' if counts['would_skip']
                         else 'no_skip' if counts['performed'] else 'no_data')
    return counts


def replay(plan):
    store = (plan or {}).get('unread_reuse') if isinstance(plan, dict) else None
    entries = store.get('attempts') if isinstance(store, dict) else None
    return summarize(entries if isinstance(entries, list) else [])


# ---- the pass ------------------------------------------------------------------------------------
class _Pass:
    def __init__(self, sequence, shadow):
        self.sequence, self.shadow = sequence, shadow

    def __getattr__(self, name):
        target = self.sequence if name in ('begin', 'read_done', 'after', 'settle') else self.shadow
        return getattr(target, name)


@contextmanager
def unread_pass(worker, models, job, device, plan, units, regions, mode=None):
    mode = MODE if mode is None else frozenset(mode)
    if not mode:
        yield _Pass(_Plain(worker, models), _NoShadow())
        return
    started = monotonic()
    store = plan['unread_reuse'] = {'mode': mode_name(mode)}
    shadow = _Shadow(plan, units, regions, store) if 'shadow' in mode else _NoShadow()
    sequence = _Plain(worker, models)
    claimed = False
    if 'reuse' in mode:
        record = store['handoff'] = {'transition': 'unread', 'phase': 'gaps', 'model': None, 'outcome': 'none',
                                     'holds': 0, 'offered': 0}
        backend = load_policy.backend(device, getattr(models, 'remote', None) is not None)
        reason = ('unsupported' if not backend else 'nested'
                  if id(models) in model_reuse._windows or id(models) in model_reuse._claims else None)
        if reason:
            record.update(outcome='ineligible', reason=reason)
            add('unread_reuse_ineligible_' + reason)
        else:
            sequence = _Sequence(worker, models, job.get('id'), record, backend)
            model_reuse._claims.add(id(models))
            model_reuse._unread_traces[id(models)] = sequence
            claimed = True
    try:
        yield _Pass(sequence, shadow)
    except BaseException as error:
        store['interrupted'] = model_reuse.failure(error)
        if isinstance(sequence, _Sequence):
            sequence.memory.stop_compute()
            try:
                sequence.close(store['interrupted'])
            except Exception as cleanup:
                print(f'VARNING: Modellen kunde inte avlastas efter avbrottet: {type(cleanup).__name__}', flush=True)
        raise
    else:
        if isinstance(sequence, _Sequence):
            sequence.close(None)
            if getattr(models, 'active', None) is not None:
                models.release_whisper()
    finally:
        if claimed:
            model_reuse._unread_traces.pop(id(models), None)
            model_reuse._claims.discard(id(models))
        shadow.finish()
        add('unread_pass_ms', int((monotonic() - started) * 1000))
