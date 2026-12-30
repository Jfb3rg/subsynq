import re

VERSION = 'target-repeat-590-v1'
MAXIMUM_GAP = 1.2
MAXIMUM_WORDS = 10
SOURCE_REACH = 4
SAME_SOUND = .05

GRAMMAR = frozenset(('det den de att som på i om för av var till med då så är har '
                     'that had is it her in on was the you to do der die das den dem sie ist war que se le la les').split())
_WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
_STOP = re.compile(r'[^\w\s\'"”’»)\]]')


def _tokens(text):
    return [(m.group().casefold().replace('’', "'"), m.end()) for m in _WORD.finditer(str(text or ''))]


def _edge(left, right):
    for count in range(min(len(left), len(right), MAXIMUM_WORDS), 0, -1):
        if left[-count:] == right[:count]:
            return count
    return 0


def _source_repeats(left, right):
    near = [(t, n) for n, t in enumerate(reversed(left[-SOURCE_REACH:]))]
    return any(t == other and (len(t) > 3 or n + m <= 1) for t, n in near for m, other in enumerate(right[:SOURCE_REACH]))


def _doubled(tokens, run):
    size = len(run)
    return any(tokens[i:i + size] == run == tokens[i + size:i + 2 * size] for i in range(len(tokens) - 2 * size + 1))


def _one_sound(first, second):
    left, right = first.get('asr_words') or first.get('words') or [], second.get('asr_words') or second.get('words') or []
    try:
        a, b = left[-1], right[0]
        same = [t for t, _ in _tokens(a['text'])] == [t for t, _ in _tokens(b['text'])]
        return same and (min(a['end'], b['end']) > max(a['start'], b['start'])
                         or abs(a['start'] - b['start']) <= SAME_SOUND and abs(a['end'] - b['end']) <= SAME_SOUND)
    except (IndexError, KeyError, TypeError):
        return False


def _connected(first, second, end, source, target):
    if end is None or second.get('start') is None:
        return False
    gap = second['start'] - end
    language = first.get('source_language')
    if language and second.get('source_language') and language != second['source_language']:
        return False
    if gap <= MAXIMUM_GAP:
        return True
    return (bool(language) and language == second.get('source_language')
            and first.get('start') is not None and gap <= end - first['start']
            and source[:1].islower() and target[:1].islower())


def findings(rows, target_key='sv'):
    from speech_intervals import speaker_relation
    result = []
    for first, second in zip(rows, rows[1:]):
        texts = [str(r.get(target_key) or '').strip() for r in (first, second)]
        sources = [str(r.get('source') or '').strip() for r in (first, second)]
        if not all((*texts, *sources)) or first.get('id') == second.get('id'):
            continue
        left, right = _tokens(texts[0]), _tokens(texts[1])
        count = _edge([t for t, _ in left], [t for t, _ in right])
        if not count:
            continue
        run = [t for t, _ in right[:count]]
        finding = {'id': second['id'], 'row_ids': [first['id'], second['id']], 'target_quote': texts[1][:right[count - 1][1]].lstrip(),
                   'source_quote': sources[1], 'check': VERSION}
        said = [[t for t, _ in _tokens(s)] for s in sources]
        if _edge(*said) and _one_sound(first, second):
            finding.update(source_quote=said[1][0], kind='asr_duplicate', category='source_uncertain', reason=(
                f'Samma ljud står sist i rad {first["id"]} och först i rad {second["id"]} i källtexten. '
                'Det är en fråga om avlyssningen, inte om översättningen.'))
            result.append(finding)
            continue
        end = first.get('reading_time_source_end', first.get('end'))
        if (not _connected(first, second, end, sources[1], texts[1])
                or speaker_relation(first, second)[0] == 'different'
                or count == len(left) == len(right)
                or _STOP.search(texts[0][left[-1][1]:]) or _STOP.search(texts[1][:right[0][1] - len(right[0][0])])
                or re.search(r'[.!?…。！？]["\'”’»)\]]*$', sources[0])
                or _source_repeats(*said)
                or count == 1 and (run[0] in GRAMMAR or len(run[0]) < 2)
                or _doubled([t for t, _ in left], run) or _doubled([t for t, _ in right], run)):
            continue
        finding.update(kind='target_repeat', category='meaning', reason=(
            f'”{finding["target_quote"]}” står sist i rad {first["id"]} och först i rad {second["id"]}, men källan säger det en gång. '
            'Pröva båda raderna tillsammans och låt ordet stå i den rad där meningen kräver det.'))
        result.append(finding)
    return result


def flags(rows, target_key='sv'):
    return findings(rows, target_key)


def requests(rows, target_key='sv', *, known=()):
    asked = {(flag.get('id'), tuple(flag.get('row_ids') or ())) for flag in known if flag.get('check') == VERSION}
    result = []
    for finding in findings(rows, target_key):
        if finding['kind'] != 'target_repeat':
            continue
        by_id = {row['id']: row for row in rows if row['id'] in finding['row_ids']}
        for row_id in finding['row_ids']:
            row = by_id[row_id]
            if (row_id, tuple(finding['row_ids'])) not in asked and not any(row.get(k) for k in ('source_unclear', 'locked', 'protected', target_key + '_protected')):
                result.append({**finding, 'id': row_id, 'source_quote': str(row['source'])})
    return result
