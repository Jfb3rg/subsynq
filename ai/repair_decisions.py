from collections import Counter
import hashlib
import json

VERSION = 590
REPORT_LIMIT = 64
STORE = '_repair_decisions'


def digest(text):
    return hashlib.sha256(' '.join(str(text).split()).encode()).hexdigest()[:16]


def source_version(row):
    basis = [row.get(k) for k in ('source', 'start', 'end', 'source_language')]
    return hashlib.sha256(json.dumps(basis, ensure_ascii=False, default=str).encode()).hexdigest()[:16]


def _book(job, key):
    return job.setdefault(STORE, {}).setdefault(key, dict(entries=[], without={}))


def reset(job, key):
    (job.get(STORE) or {}).pop(key, None)


def _find(book, row_id, before, text):
    old, new = digest(before), digest(text)
    same = [e for e in reversed(book['entries']) if (e['id'], e['text']) == (row_id, new)]
    waiting = next((e for e in same if e['outcome'] == 'open'), None)
    if waiting:

        waiting['before'] = old
        return waiting
    return next((e for e in same if e['before'] == old), None)


def propose(job, key, row, text, route):
    book = _book(job, key)
    entry = _find(book, row['id'], row[key], text)
    if entry is None:
        entry = dict(n=len(book['entries']) + 1, id=row['id'], target=key, route=route, source_version=source_version(row),
                     before=digest(row[key]), text=digest(text), steps=[], outcome='open')
        book['entries'].append(entry)
    elif entry['outcome'] != 'adopted':
        entry['outcome'] = 'open'
    return entry


def decide(job, key, row, text, step, reason, outcome):
    entry = _find(_book(job, key), row['id'], row[key], text) or propose(job, key, row, text, 'unknown')
    entry['steps'].append(dict(step=step, reason=str(reason)[:80]))
    entry['outcome'] = outcome
    return entry


def keep(job, key, row, text, step, reason):
    return decide(job, key, row, text, step, reason, 'kept')


def observe(job, key, before, proposed, route):
    for a, b in zip(before, proposed):
        if a[key] != b[key]:
            propose(job, key, a, b[key], route)


def filtered(job, key, before, wanted, got, step, reason):
    for a, b, c in zip(before, wanted, got):
        if a[key] != b[key] and c[key] == a[key]:
            keep(job, key, a, b[key], step, reason)


def close(job, key, ids, before, proposed, step, reason):
    going = {(a['id'], digest(b[key])) for a, b in zip(before, proposed) if a[key] != b[key]}
    for entry in _book(job, key)['entries']:
        if entry['outcome'] == 'open' and entry['id'] in ids and (entry['id'], entry['text']) not in going:
            entry['steps'].append(dict(step=step, reason=reason))
            entry['outcome'] = 'kept'


def without_proposal(job, key, ids, reason):
    book = _book(job, key)
    known = {e['id'] for e in book['entries']}
    for i in ids:
        if i not in known:
            book['without'].setdefault(i, reason)


def comparison(job, key, before, proposed, entry):
    step = 'targeted_comparison' if entry.get('targeted') else 'alternative_comparison' if entry.get('alternative') else 'comparison'
    shown = {r['id']: r for r in entry.get('proposed') or ()}
    current = {r['id']: r for r in before}
    wanted = {r['id']: r for r in proposed}
    for i, outcome in (entry.get('outcomes') or {}).items():
        text = (shown.get(i) or wanted.get(i) or {}).get(key)
        if i not in current or text is None or text == current[i][key]:
            continue
        reason = outcome if entry.get('status') == 'compared' else f"{outcome}:{entry.get('error_kind') or entry['status']}"
        decide(job, key, current[i], text, step, reason, 'adopted' if outcome.startswith('adopted_') else 'kept')


def settle_review(job, key, rows):
    book = (job.get(STORE) or {}).get(key)
    if not book or not (book['entries'] or book['without']):
        return None
    final = {r['id']: digest(r.get(key) or '') for r in rows}
    latest = {}
    for entry in book['entries']:
        if entry['outcome'] in ('open', 'adopted') and final.get(entry['id']) == entry['text']:
            latest[entry['id']] = entry
    for entry in book['entries']:
        stands = final.get(entry['id']) == entry['text']
        if entry['outcome'] == 'open':
            entry['steps'].append(dict(step='review_end', reason='stopped_before_decision'))
            entry['outcome'] = 'adopted' if stands else 'kept'
        elif entry['outcome'] == 'adopted' and latest.get(entry['id']) is not entry:
            entry['steps'].append(dict(step='review_end', reason='replaced_later'))
            entry['outcome'] = 'superseded'
        if entry['outcome'] == 'adopted':
            entry['file'] = 'not_written'
    return summary(job, key)


def settle_export(job, key, *, state=None, reverted=(), texts=None, unclear=(), reason='amount_contradiction'):
    book = (job.get(STORE) or {}).get(key)
    if not book:
        return
    for entry in book['entries']:
        if entry['outcome'] != 'adopted':
            continue
        if entry['id'] in reverted:
            entry['steps'].append(dict(step='export', reason=reason))
            entry['outcome'] = 'reverted'
            entry.pop('file', None)
        elif state:
            entry['file'] = state
        elif texts is not None:
            entry['file'] = ('unverified' if entry['id'] in unclear or entry['id'] not in texts else
                             'verified' if digest(texts[entry['id']]) == entry['text'] else 'changed')
    stored = (job.get('review_decisions') or {}).get(key)
    if isinstance(stored, dict) and 'ledger' in stored:
        stored['ledger'] = summary(job, key)


def read_back(cues, owners):
    if len(cues) != len(owners):
        return dict(texts={}, unclear={i for ids in owners for i in ids})
    texts, unclear = {}, set()
    for (_start, _end, text), ids in zip(cues, owners):
        if len(ids) == 1:
            texts.setdefault(ids[0], []).append(text)
        else:
            unclear.update(ids)
    return dict(texts={i: ' '.join(parts) for i, parts in texts.items()}, unclear=unclear)


def summary(job, key):
    book = job[STORE][key]
    entries = book['entries']

    ordered = sorted(entries, key=lambda e: (e['outcome'] == 'kept', e['n']))
    listed, rest = ordered[:REPORT_LIMIT], ordered[REPORT_LIMIT:]
    last = lambda e: ':'.join((e['steps'][-1]['step'], e['steps'][-1]['reason'])) if e['steps'] else 'none'
    return dict(version=VERSION, target=key, total=len(entries),
                outcomes=dict(Counter(e['outcome'] for e in entries)),
                reasons=dict(Counter(last(e) for e in entries)),
                file=dict(Counter(e['file'] for e in entries if 'file' in e)),
                without_proposal=dict(Counter(book['without'].values())),
                listed=[{**{k: e[k] for k in ('n', 'id', 'route', 'source_version', 'before', 'text', 'outcome')},
                         **({'file': e['file']} if 'file' in e else {}), 'steps': [dict(s) for s in e['steps']]}
                        for e in listed],
                omitted=len(rest), omitted_outcomes=dict(Counter(e['outcome'] for e in rest)))
