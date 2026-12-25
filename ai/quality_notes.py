import re
import hashlib

_NOTE = re.compile(
    r'(?:otydlig[ta]?|oklar[ta]?|osäker[ta]?|ohörbar[ta]?|svårtolka[td])\s+'
    r'(?:källmaterial(?:et)?|källtext(?:en)?|källjud(?:et)?|originalljud(?:et)?|översättning(?:en)?)'
    r'|(?:källmaterialet|källtexten|källjudet|originalljudet)\s+(?:är\s+)?(?:otydligt?|oklart?|svårtolkat)'
    r'|(?:unclear|inaudible|ambiguous)\s+(?:source(?: material| audio| text)?|original audio)', re.I)
_ANNOTATION = re.compile(r'\(([^()\n]+)\)|\[([^\[\]\n]+)\]')


def dialogue_only(text, source):
    # An annotation, quotation or spoken reference in the source can itself
    # be translated. Never rely on literal equality across languages.
    if _ANNOTATION.search(source) or _NOTE.search(source) or any(c in source for c in '"«»“”'):
        return text.strip()

    def replace(match):
        note = (match.group(1) or match.group(2)).strip().rstrip('.!?').strip()
        if _NOTE.fullmatch(note) and match.group() not in source:
            return ''
        return match.group()

    return _ANNOTATION.sub(replace, text).strip()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def check_rows(worker, job, rows, report, *, target_key='sv', target_language='Swedish'):
    for row in rows:
        before = row[target_key]
        dialogue = dialogue_only(before, row.get('source', ''))
        if dialogue == before.strip():
            if _NOTE.search(before) and _ANNOTATION.search(before):
                report.setdefault('ambiguous_notes', []).append(row['id'])
            continue
        entry = {'id': row['id'], 'before': before}
        report.setdefault('quality_notes', []).append(entry)
        if not dialogue:
            token = (target_key, row['id'], digest(row['source']))
            tried = job.setdefault('_note_attempts', set())
            if token in tried:
                raise worker.SourceQualityError('Kvalitetskommentaren saknar en ren översättning.')
            tried.add(token)
            retry, = worker.translate(job, [dict(row, _note_retry=True)], target_key=target_key,
                                      target_language=target_language, refused={row['id']: [before]})
            if any(retry.get(k, row.get(k)) != row.get(k) for k in ('id', 'source', 'start', 'end')):
                raise worker.SourceQualityError('Omöversättningen ändrade källan.')
            dialogue = dialogue_only(retry[target_key], row['source'])
            if not dialogue:
                raise worker.SourceQualityError('Kvalitetskommentaren saknar en ren översättning.')
            for field in ('translation_source_language', 'translation_context'):
                row.pop(field, None)
                if field in retry:
                    row[field] = retry[field]
            origins = dict(row.get('translation_origins') or {})
            origins.pop(target_key, None)
            current = (retry.get('translation_origins') or {}).get(target_key)
            if current:
                origins[target_key] = current
            row['translation_origins'] = origins
            entry['translated_again'] = True
        origins = dict(row.get('translation_origins') or {})
        if target_key in origins:
            origins[target_key] = dict(origins[target_key], target_sha256=digest(dialogue),
                                      note_removed_from=digest(before))
            row['translation_origins'] = origins
        row[target_key] = entry['after'] = dialogue


def require_clean(worker, rows, key):
    if any(dialogue_only(r[key], r.get('source', '')) != r[key].strip() for r in rows):
        raise worker.SourceQualityError('En kvalitetskommentar tillkom efter granskningen.')
