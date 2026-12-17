import re

from asr_consensus import normalized


_NOTE = re.compile(
    r'(?:otydlig[ta]?|oklar[ta]?|osäker[ta]?|ohörbar[ta]?|svårtolka[td])\s+'
    r'(?:källmaterial(?:et)?|källtext(?:en)?|källjud(?:et)?|originalljud(?:et)?|översättning(?:en)?)'
    r'|(?:källmaterialet|källtexten|källjudet|originalljudet)\s+(?:är\s+)?(?:otydligt?|oklart?|svårtolkat)'
    r'|(?:unclear|inaudible|ambiguous)\s+(?:source(?: material| audio| text)?|original audio)', re.I)
_ANNOTATION = re.compile(r'\(([^()\n]+)\)|\[([^\[\]\n]+)\]')


def dialogue_only(text, source):
    def replace(match):
        note = (match.group(1) or match.group(2)).strip().rstrip('.!?').strip()
        if _NOTE.fullmatch(note) and match.group() not in source:
            return ''
        return match.group()

    return _ANNOTATION.sub(replace, text).strip()


def check_rows(worker, job, rows, report):
    for row in rows:
        before = row['sv']
        dialogue = dialogue_only(before, row['source'])
        if dialogue == before.strip():
            continue
        entry = {'id': row['id'], 'before': before}
        report.setdefault('quality_notes', []).append(entry)
        # Translate just the affected cue, so adjacent dialogue cannot enter the replacement.
        retry, = worker.translate(job, [row], refused={row['id']: [before]})
        candidate = retry['sv'].strip()
        if candidate and dialogue_only(candidate, row['source']) == candidate and (
                not dialogue or normalized(dialogue) == normalized(candidate)):
            row['sv'] = candidate
        elif dialogue:
            row['sv'] = dialogue
        else:
            raise worker.SourceQualityError('Kvalitetskommentaren saknar en ren översättning.')
        entry['after'] = row['sv']
