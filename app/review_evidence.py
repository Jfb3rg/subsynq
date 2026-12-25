import re
from collections import defaultdict

from sentence_facts import amounts, finding
from translation_facts import valid_fact


def bind(flags, rows, key, *, confirmed=()):
    from translation_qa import name_key, proper_name_forms, NAME_TITLES
    if not flags:
        return
    by_id = {r['id']: r for r in rows}
    forms = proper_name_forms([r.get('source', '') for r in rows])
    for flag in flags:
        row = by_id.get(flag['id'])
        if not row or row.get('source_unclear') or flag.get('category') != 'meaning':
            continue
        source = row.get('source', '')
        phrase = flag.get('source_quote') or ''
        if (not phrase or source.count(phrase) != 1 or not re.search(
                r'(?<!\w)' + re.escape(phrase) + r'(?!\w)', source)):
            continue
        language = row.get('source_language')
        if re.search(r'\d', phrase) and amounts(phrase, language) and amounts(phrase, language) == amounts(source, language):
            flag.update(required_fact=phrase, evidence_rule='amount', evidence_language=language)
            continue
        ref = phrase
        if valid_fact(flag, source, row.get(key, '')) and flag['fact']['role'] in ('term', 'person', 'reference'):
            ref = flag['fact']['source']
        # Bind only a unique spelling in the source, not a whole quoted sentence.
        if (ref in forms.get(name_key(ref), ()) and len(forms[name_key(ref)]) == 1
                and re.search(r'(?<!\w)' + re.escape(ref) + r'(?!\w)', source)
                and source.count(ref) == 1 and not re.search(r'\s', ref)):
            prefix, _, suffix = source.partition(ref)
            previous = re.search(r'(\w+)\.?\s*$', prefix.casefold())
            if ref not in confirmed and not (previous and previous[1] in NAME_TITLES):
                continue  # places, organisations and other capitals may need translation
            flag.update(required_fact=ref, evidence_rule='name',
                        possessive=bool(re.match(r"['’]s\b", suffix, re.I)))


def satisfied(flag, actual, key):
    expected = flag.get('required_fact')
    if not isinstance(expected, str) or not expected.strip():
        return False
    if flag.get('evidence_rule') == 'amount':
        wanted = amounts(expected, flag.get('evidence_language'))
        return bool(wanted) and wanted == amounts(actual, key)
    suffix = ''
    if flag.get('possessive'):
        suffix = {'sv': 's?', 'da': 's?', 'no': 's?', 'nb': 's?', 'nn': 's?', 'en': "(?:['’]s)?"}.get(key, '')
    return bool(re.search(r'(?<!\w)' + re.escape(expected) + suffix + r'(?!\w)', actual, re.I))


def missing_required(flags, candidate, key):
    return any(f.get('evidence_rule') in ('name', 'amount') and not satisfied(f, candidate, key)
               for f in flags)


def remember(job, reviews, rows, key):
    by_id = {r['id']: r for r in rows}
    tracked = []
    for check in reviews:
        for f in check.get('flags', ()):
            if not f.get('required_fact') and f.get('category') != 'meaning':
                continue
            current = by_id.get(f['id'], {})
            issue = finding(f, current, key)
            issue['reviewed_text'] = ' '.join(current.get(key, '').split())
            tracked.append(issue)
    job.setdefault('_review_evidence', {})[key] = tracked


def recheck(job, rows, key, owners, parsed):
    tracked = job.get('_review_evidence', {}).get(key)
    if not tracked:
        return
    by_id = {r['id']: r for r in rows}
    texts = defaultdict(list)
    shared = set()
    for ids, cue in zip(owners, parsed):
        if len(ids) != 1:
            shared.update(ids)
        else:
            texts[ids[0]].append(cue[2])
    remaining = job.setdefault('review_findings', {}).setdefault(key, [])
    known = {f.get('finding_id') for f in remaining}
    for flag in tracked:
        i = flag['id']
        if flag['finding_id'] in known:
            continue
        actual = ' '.join(' '.join(texts[i]).split())
        if actual and i not in shared and i in by_id:
            if flag.get('required_fact'):
                if satisfied(flag, actual, key):
                    continue
            elif actual == flag['reviewed_text']:
                continue
        public = {k:v for k,v in flag.items() if k != 'reviewed_text'}
        remaining.append(dict(public, final_evidence='unverified'))
        known.add(flag['finding_id'])
    job.setdefault('review_counts', {}).setdefault(key, {})['remaining'] = len(remaining)
