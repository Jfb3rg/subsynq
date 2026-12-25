from copy import deepcopy
import json
import re

FIELDS = ('id', 'source', 'start', 'end', 'source_reader', 'source_language', 'asr_source_sha256')


CONTEXT = ('speaker', 'speaker_id', 'source_unclear', 'pause_check', 'pause_words',
            'source_pause', 'source_warning', 'track', 'audio_track', 'clip_boundary',
            'break_before', 'break_after', 'words', 'source_revision', 'language',
            'asr_words', 'speaker_scope', 'speaker_verified', 'reading_parents', 'reading_origin', 'clip_id',
            'audio_version', 'source_disputed', 'pause_word_uncertain', 'source_language_basis',
            'source_language_raw', 'track_version', 'source_punctuation')


def decision_basis(row, target):
    origin = (row.get('translation_origins') or {}).get(target) or {}
    fields = ('source_language','language_basis','kind','target_language','source_sha256')
    return {**{k:row[k] for k in ('translation_source_language','translation_context') if k in row},
            **({'translation_origins':{target:{k:origin[k] for k in fields if k in origin}}} if origin else {})}


def reviewed_snapshot(row, target):
    return {**deepcopy(decision_basis(row, target)), **{k: row.get(k) for k in (*FIELDS, target)},
            **{k: deepcopy(row[k]) for k in CONTEXT if k in row}}


def identity(row, target=None):
    # Include speaker zero and explicit boundaries. JSON survives snapshot
    # round trips while keeping list/dict evidence hashable.
    return tuple(row.get(key) for key in FIELDS) + (
        json.dumps({**(decision_basis(row, target) if target else {}), **{k: row[k] for k in CONTEXT if k in row}}, sort_keys=True, ensure_ascii=False),)


def wording(text):
    return re.sub(r'\s+', ' ', str(text)).strip().casefold()


def review_stages(report):
    # Later repair rounds can each review a different candidate. New reports
    # carry their own immutable snapshots; old complex rounds cannot be guessed.
    complex_rounds = bool(report.get('cluster_review') or report.get('extra_repair_reviews'))
    for key in ('reviews', 'repair_reviews', 'final_review', 'cluster_review', 'extra_repair_reviews'):
        audits = report.get(key, [])
        if not isinstance(audits, list):
            raise ValueError('Invalid review history.')
        fallback = (report.get('original_rows', report.get('rows', [])) if key == 'reviews'
                    else [] if complex_rounds else report.get('rows', []))
        for entry in audits:
            for audit in entry if isinstance(entry, list) else [entry]:
                if not isinstance(audit, dict):
                    raise ValueError('Invalid review entry.')
                if audit.get('status') in ('reviewer_error', 'split', 'source_check_invalid','source_checked','source_check','skipped','pending'):
                    continue
                yield audit, audit.get('reviewed_rows', fallback)


def rejected_wordings(report, target_key='sv'):
    rejected = {}
    for audit, snapshot in review_stages(report):
        bad = {flag.get('id') for flag in audit.get('flags', [])}
        for row in snapshot:
            text = row.get(target_key)
            if row.get('id') in bad and isinstance(text, str) and text.strip():
                prior = rejected.setdefault(row['id'], [])
                if wording(text) not in {wording(old) for old in prior}:
                    prior.append(text)
    return rejected


def rejected_reasons(report):
    reasons = {}
    for audit, _snapshot in review_stages(report):
        for flag in audit.get('flags', []):
            text = ' '.join(str(flag.get('reason', '')).split())
            if flag.get('id') not in reasons and len(text) >= 10 and text.casefold().strip('.!') not in ('none', 'n/a', 'ingen anmärkning', 'no defect found'):
                reasons[flag['id']] = text
    return reasons


def approved_rows(report, sources, candidates, target_key='sv'):
    if report.get('target_key', target_key) != target_key:
        return {}
    saved = report['rows']
    if (not isinstance(saved, list) or len(saved) != len(sources) or len(candidates) != len(sources)
            or len({row['id'] for row in sources}) != len(sources)):
        return {}
    accepted, rejected = set(), set()
    for audit, snapshot in review_stages(report):
        ids, bad, flags = audit['ids'], audit['bad_ids'], audit['flags']
        if (not all(isinstance(value, list) for value in (ids, bad, flags, snapshot))
                or len(set(ids)) != len(ids) or not set(bad).issubset(ids)
                or any(not isinstance(flag, dict) or flag.get('id') not in ids for flag in flags)):
            raise ValueError('Invalid review coverage.')
        by_id = {row['id']: row for row in snapshot}
        if len(by_id) != len(snapshot) or not set(ids).issubset(by_id):
            raise ValueError('Review snapshot does not match ids.')
        bad = set(bad) | {flag['id'] for flag in flags}
        if report.get('focused_review'):
            comparisons = audit['comparisons']
            if (not isinstance(comparisons, list) or [item['id'] for item in comparisons] != ids
                    or any(type(item.get('meaning_preserved')) is not bool for item in comparisons)):
                raise ValueError('Invalid comparison coverage.')
            # A program-recorded, already known source-only warning is not a
            # rejected target wording. It may be retained WITH that warning,
            # never as confirmed source, while other rows are translated again.
            kept = audit.get('unclear_source_kept', [])
            if (not isinstance(kept,list) or any(not isinstance(f,dict)
                    or f.get('category')!='source_uncertain' or f.get('id') not in ids for f in kept)):
                raise ValueError('Invalid known source-warning evidence.')
            source_only = {f['id'] for f in kept if by_id[f['id']].get('source_unclear') is True}
            bad.update(item['id'] for item in comparisons if (not item['meaning_preserved']
                       and item['id'] not in source_only)
                       or item.get('scope_preserved') is False)
        for row_id in ids:
            row = by_id[row_id]
            if not isinstance(row.get(target_key), str) or not row[target_key].strip():
                raise ValueError('Missing reviewed wording.')
            key = (identity(row, target_key), wording(row[target_key]))
            (rejected if row_id in bad else accepted).add(key)
    # Remaining deterministic/source findings veto reuse even after a clean LLM verdict.
    remaining = report.get('remaining_findings', {})
    veto = set(remaining.get('hard', [])) | set(remaining.get('soft', []))
    veto.update(f['id'] for f in report.get('open_findings', ()) if isinstance(f, dict) and 'id' in f)
    veto.update(report.get('context_changed', ()))
    originals = {row['id']: row for row in report.get('original_rows', saved)}
    result = {}
    for pos, (source, candidate, stored) in enumerate(zip(sources, candidates, saved)):
        if any(identity(sources[i]) != identity(saved[i]) or identity(candidates[i], target_key) != identity(saved[i], target_key)
               or candidates[i].get(target_key) != saved[i].get(target_key)
               for i in (pos-1, pos+1) if 0 <= i < len(saved)):
            continue
        if identity(source) != identity(candidate) or identity(candidate, target_key) != identity(stored, target_key):
            continue
        if (bool(source.get('source_unclear')) != bool(stored.get('source_unclear'))
                or bool(candidate.get('source_unclear')) != bool(stored.get('source_unclear'))):
            continue
        # A failed repair may have saved its candidate before updating the caller's
        # list. Only the recorded original can establish that exact hand-off.
        if candidate.get(target_key) != stored.get(target_key):
            original = originals.get(source['id'], {})
            if identity(original) != identity(source) or original.get(target_key) != candidate.get(target_key):
                continue
        key = (identity(stored, target_key), wording(stored.get(target_key)))
        if source['id'] not in veto and key in accepted - rejected:
            result[source['id']] = dict(stored)
    return result
