"""Line layout of a written subtitle: at most two lines of at most 42 characters, as Swedish television and streaming services show them.

Example Series 4x03 (regression caseMain 0.8.366) was written one line per cue, 89 of 479 lines longer than 42 characters and the longest 107: on a 65-inch
television a line reached from edge to edge. Only line breaks and, for a cue that does not fit two lines, a split into consecutive cues are added;
no word is changed, added or dropped, and the review never sees the layout."""
import re
import unicodedata

MAX_LINE = 42
MAX_LINES = 2
MINIMUM_PART_SECONDS = 1.0

# A line should not end on a word that belongs to the next one (an article, a preposition, a possessive, "att" before its verb).
_HOLDS_NEXT = {'en', 'ett', 'den', 'det', 'de', 'dem', 'i', 'på', 'av', 'till', 'från', 'med', 'om', 'för', 'under', 'över', 'vid', 'mot', 'hos', 'utan',
               'min', 'mitt', 'mina', 'din', 'ditt', 'dina', 'sin', 'sitt', 'sina', 'hans', 'hennes', 'vår', 'vårt', 'våra', 'er', 'ert', 'era', 'deras',
               'att', 'som', 'och', 'men', 'eller', 'så', 'när', 'om', 'än', 'the', 'a', 'an', 'of', 'to', 'in', 'on', 'at', 'for', 'and', 'but', 'or',
               'mr', 'mrs', 'ms', 'dr', 'herr', 'fru'}
# A new line reads well before a conjunction.
_STARTS_CLAUSE = {'och', 'men', 'eller', 'att', 'som', 'när', 'om', 'eftersom', 'medan', 'innan', 'fast', 'för', 'så', 'tills', 'där', 'vilket',
                  'and', 'but', 'or', 'that', 'which', 'when', 'because', 'while', 'before', 'so'}



_END_MARKS = ('.', '!', '?', '…', '।', '॥', '。', '！', '？')
_CLAUSE_MARKS = (',', ';', ':', '–', '—', '、', '，', '；', '：')
# Wide (CJK/kana/hangul/full-width) characters: written without spaces between words, each counted as two columns.
_WIDE = re.compile(r'[\u1100-\u115f\u2e80-\u303e\u3041-\u33ff\u3400-\u4dbf\u4e00-\u9fff\ua960-\ua97f\uac00-\ud7a3\uf900-\ufaff\ufe30-\ufe4f\uff00-\uff60\uffe0-\uffe6]')
_WIDE_RANGES = '\u1100-\u115f\u2e80-\u303e\u3041-\u33ff\u3400-\u4dbf\u4e00-\u9fff\ua960-\ua97f\uac00-\ud7a3\uf900-\ufaff\ufe30-\ufe4f\uff00-\uff60\uffe0-\uffe6'
_OPENING = '「『（〈《【(\\['
_CLOSING = '、。，．！？!?…」』）〉》】)\\]ー〜～'

# a word boundary or a column of their own.
WORD_MARKS = ''.join(sorted({re.escape(chr(code)) for code in range(0x300, 0x10000) if unicodedata.category(chr(code)).startswith('M')}))

_WIDE_UNIT = re.compile(f'[{_OPENING}]*(?:[^\\s{_WIDE_RANGES}{_OPENING}{_CLOSING}]+|\\S[{WORD_MARKS}]*)[{_CLOSING}]*')


def ends_sentence(word):
    word = str(word).rstrip('"\'”’»)]」』）')
    if not word.endswith(_END_MARKS):
        return False
    bare = re.sub(r'[^\w]', '', word.casefold())
    if not bare:
        return False
    if word.endswith('.') and not word.endswith('..') and (bare.isdigit() or bare in _HOLDS_NEXT):
        return False
    return True


def has_content(text):
    return any(char.isalnum() for char in str(text))


def is_wide(text):
    return bool(_WIDE.search(str(text)))


def units(text):
    out = []
    for token in str(text).split():
        if not _WIDE.search(token):
            out.append(token)
            continue
        pieces = _WIDE_UNIT.findall(token)
        if ''.join(pieces) != token:
            out.append(token)
        else:
            out.extend(pieces)
    return out


def width(text):
    return sum(2 if _WIDE.match(char) else 0 if unicodedata.category(char) in ('Mn', 'Me', 'Cf') else 1 for char in str(text))


def _penalty(words, cut):
    """How badly a break before words[cut] reads: lower is better."""
    left, right = ' '.join(words[:cut]), ' '.join(words[cut:])
    last, nxt = words[cut - 1], words[cut]
    score = abs(width(left) - width(right))
    bare = re.sub(r'[^\w]', '', last.casefold())
    if ends_sentence(last):
        score -= 30
    elif last.endswith(_CLAUSE_MARKS):
        score -= 18
    elif re.sub(r'[^\w]', '', nxt.casefold()) in _STARTS_CLAUSE:
        score -= 8
    if bare in _HOLDS_NEXT and not last.endswith((',', '.', '!', '?', '…', ';', ':')):
        score += 40
    if re.match(r'^\d', nxt) and re.search(r'\d$', bare):
        score += 40
    if re.fullmatch(r'\d+\.', last):
        score += 40          # "3. maj": an ordinal belongs to the word after it
    return score


def protected_cut(words, cut):
    left, right = words[cut-1], words[cut]
    return bool((left[-1].isdigit() and (right[0].isdigit() or
                 re.fullmatch(r'(?:[%‰°$€£¥]|kg|g|mg|ml|km|cm|mm|m|kr|eur|usd|mph|km/h|°[cf])[.,!?]?', right, re.I)))
                or (left in ('$', '€', '£', '¥', '+', '−', '-') and right[0].isdigit()))


def validate_cues(cues, duration_ms=None):
    previous = 0
    for start, end, text in cues:
        a, b = round(start * 1000), round(end * 1000)
        if not text.strip() or a < previous or b <= a or (duration_ms is not None and b > duration_ms):
            raise ValueError('Ogiltig tid eller tom text i SRT.')
        previous = b


def wrap_lines(text, max_line=MAX_LINE):
    """The text on one line, or on two lines at the break that reads best; None when it does not fit two lines of max_line."""
    text = ' '.join(str(text).split())
    if is_wide(text):
        return _wrap_wide(text, max_line)
    if width(text) <= max_line:
        return text
    words = text.split(' ')
    cuts = [cut for cut in range(1, len(words)) if not protected_cut(words, cut) and width(' '.join(words[:cut])) <= max_line and width(' '.join(words[cut:])) <= max_line
            and has_content(' '.join(words[:cut])) and has_content(' '.join(words[cut:]))]
    if not cuts:
        return None
    best = min(cuts, key=lambda cut: (_penalty(words, cut), cut))
    return ' '.join(words[:best]) + '\n' + ' '.join(words[best:])


def _wrap_wide(text, max_line):
    if width(text) <= max_line:
        return text
    best = None
    for cut, left, right in _wide_cuts(text):
        if width(left) <= max_line and width(right) <= max_line:
            score = abs(width(left) - width(right)) - (30 if ends_sentence(left) else 18 if left.endswith(_CLAUSE_MARKS) else 0)
            if best is None or (score, cut) < best[0]:
                best = ((score, cut), left, right)
    return None if best is None else best[1] + '\n' + best[2]


def _wide_cuts(text):
    positions, offset = [], 0
    for token in text.split(' '):
        for piece in units(token):
            offset = text.index(piece, offset) + len(piece)
            positions.append(offset)
    for position in positions[:-1]:
        left, right = text[:position].rstrip(' '), text[position:].lstrip(' ')
        if left and right and has_content(left) and has_content(right):
            yield position, left, right


def _split_points(words):
    """Word positions where a cue may be split, best first: after a sentence end, then a comma, then before a conjunction, then anywhere."""
    def rank(cut):
        last, nxt = words[cut - 1], re.sub(r'[^\w]', '', words[cut].casefold())
        if not has_content(' '.join(words[:cut])) or not has_content(' '.join(words[cut:])):
            return 9
        if ends_sentence(last):
            return 0
        if last.endswith(_CLAUSE_MARKS):
            return 1
        if nxt in _STARTS_CLAUSE:
            return 2
        return 3
    return sorted((cut for cut in range(1, len(words)) if not protected_cut(words, cut)), key=lambda cut: (rank(cut), abs(width(' '.join(words[:cut])) - width(' '.join(words[cut:])))))


_SENTENCE_END = re.compile(r'[.!?…।॥。！？]["\'”’»)\]」』）]*\s*$')
MAXIMUM_JOIN_GAP = .5
MAXIMUM_JOINED_SECONDS = 7.0
# A wide-script cue that fits two lines but is shown longer than this is still split at an inner sentence end (13.5 s of Japanese gave a first cue
# of two sentences for 9.15 s although each sentence could stand on its own). Never at a clause mark or elsewhere, never below MINIMUM_PART_SECONDS.
MAXIMUM_WIDE_CUE_SECONDS = 7.0


def join_fragments(cues, max_line=MAX_LINE):
    """[(start, end, text)] with a cue that ends inside a sentence joined to the next one when that continues it in lower case right after (at most
    MAXIMUM_JOIN_GAP later) and the two fit one cue of two lines (Example Series 4x02, regression case: "Den" / "större bilden som gör dig" / "precis den
    farligaste mannen på jorden, …" came as three cues). The words stay as they are; only the cue boundary between them goes."""
    result = []
    for start, end, text in cues:
        text = ' '.join(str(text).split())
        if result:
            previous_start, previous_end, previous = result[-1]
            first = next((char for char in text if char.isalpha()), '')
            joined = f'{previous} {text}'
            if (previous and first.islower() and (not _SENTENCE_END.search(previous) or not ends_sentence(previous.split()[-1])) and 0 <= float(start) - float(previous_end) <= MAXIMUM_JOIN_GAP
                    and float(end) - float(previous_start) <= MAXIMUM_JOINED_SECONDS and wrap_lines(joined, max_line) is not None):
                result[-1] = (previous_start, end, joined)
                continue
        result.append((start, end, text))
    return result


def layout_cues(cues, max_line=MAX_LINE):
    """All cues of a file laid out: fragments of one sentence joined (join_fragments), then each cue on at most two lines (layout_cue). Repeated
    until nothing changes (at most four rounds): a cue split in time can be joined again with its neighbour into one better cue, and a laid-out
    file laid out once more must stay exactly the same (3 of 260 real files changed on a second round before)."""
    current = [(start, end, ' '.join(str(text).split())) for start, end, text in cues]
    for _ in range(4):
        laid_out = [part for start, end, text in join_fragments(current, max_line) for part in layout_cue(start, end, text, max_line)]
        flat = [(start, end, join_lines(text.splitlines())) for start, end, text in laid_out]
        if flat == current:
            return laid_out
        current = flat
    return laid_out


def readable_pair(start, end, text, old_cut, minimum_ms, max_line=MAX_LINE):
    start_ms, end_ms = round(start * 1000), round(end * 1000)
    words = text.split()
    if end_ms - start_ms < 2 * minimum_ms or len(' '.join(words)) > 4 * max_line + 3:
        return None
    previous_penalty = _penalty(words, old_cut)
    for cut in _split_points(words):
        if _penalty(words, cut) > previous_penalty:
            continue
        last = words[cut-1]
        if (last.casefold() in _HOLDS_NEXT or
                (last[-1].isdigit() and words[cut][0].isdigit())):
            continue
        left, right = ' '.join(words[:cut]), ' '.join(words[cut:])
        first_ms = round((end_ms - start_ms) * len(left) / (len(left) + len(right)))
        if min(first_ms, end_ms - start_ms - first_ms) < minimum_ms:
            continue
        head, tail = wrap_lines(left, max_line), wrap_lines(right, max_line)
        if head and tail:
            middle = (start_ms + first_ms) / 1000
            return [(start, middle, head), (middle, end, tail)]
    return None


def layout_cue(start, end, text, max_line=MAX_LINE):
    """[(start, end, text with at most two lines)] for one cue. A cue that does not fit two lines is split at the point that reads best into
    consecutive cues that each fit, the time divided by length; a cue too short to give each part a second keeps its long lines."""
    text = ' '.join(str(text).split())
    wrapped = wrap_lines(text, max_line)
    if wrapped is not None and is_wide(text) and float(end) - float(start) > MAXIMUM_WIDE_CUE_SECONDS:
        parts = _layout_wide(start, end, text, max_line, sentences_only=True)
        if len(parts) > 1:
            return parts
    if wrapped is not None or not text:
        return [(start, end, wrapped if wrapped is not None else text)]
    if is_wide(text):
        return _layout_wide(start, end, text, max_line)
    words = text.split(' ')
    for cut in _split_points(words):
        first, second = ' '.join(words[:cut]), ' '.join(words[cut:])
        duration = float(end) - float(start)
        middle = round(float(start) + duration * width(first) / (width(first) + width(second)), 3)
        if middle - float(start) < MINIMUM_PART_SECONDS or float(end) - middle < MINIMUM_PART_SECONDS:
            continue
        head = layout_cue(start, middle, first, max_line)
        tail = layout_cue(middle, end, second, max_line)
        if all(width(line) <= max_line for _, _, part in head + tail for line in part.split('\n')):
            return head + tail
    # Too short to split: the best two lines, even if longer than max_line.
    cut = min(_split_points(words), default=None, key=lambda c: (abs(len(' '.join(words[:c])) - len(' '.join(words[c:]))), c)) if len(words) > 1 else None
    return [(start, end, text if cut is None else ' '.join(words[:cut]) + '\n' + ' '.join(words[cut:]))]


def _layout_wide(start, end, text, max_line, sentences_only=False):
    duration = float(end) - float(start)
    def rank(item):
        _, left, right = item
        return (0 if ends_sentence(left) else 1 if left.endswith(_CLAUSE_MARKS) else 2, abs(width(left) - width(right)))
    for _, first, second in sorted(_wide_cuts(text), key=rank):
        if sentences_only and not ends_sentence(first):
            continue
        middle = round(float(start) + duration * width(first) / (width(first) + width(second)), 3)
        if middle - float(start) < MINIMUM_PART_SECONDS or float(end) - middle < MINIMUM_PART_SECONDS:
            continue
        head = layout_cue(start, middle, first, max_line)
        tail = layout_cue(middle, end, second, max_line)
        if all(width(line) <= max_line for _, _, part in head + tail for line in part.split('\n')):
            return head + tail
    return [(start, end, text)]


_TIMING = re.compile(r'^\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*$')


def _seconds(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, '0')) / 1000


def _timestamp(seconds):
    millis = round(max(0.0, float(seconds)) * 1000)
    hours, millis = divmod(millis, 3600000)
    minutes, millis = divmod(millis, 60000)
    secs, millis = divmod(millis, 1000)
    return f'{hours:02}:{minutes:02}:{secs:02},{millis:03}'


def parse_srt(text):
    """[(start, end, text)] of a plain SRT file, the cue's lines joined with spaces; None when any block is not a numbered, timed cue."""
    cues = []
    for block in re.split(r'\n\s*\n', str(text).replace('\r\n', '\n').strip()):
        lines = block.split('\n')
        timing = _TIMING.match(lines[1]) if len(lines) >= 3 and lines[0].strip().isdigit() else None
        if not timing:
            return None
        values = timing.groups()
        cues.append((_seconds(*values[:4]), _seconds(*values[4:]), join_lines(line.strip() for line in lines[2:] if line.strip())))
    return cues


def join_lines(lines):
    text = ''
    for line in lines:
        if text and not (_WIDE.match(text[-1]) and _WIDE.match(line[0])):
            text += ' '
        text += line
    return text


def format_srt(cues):
    return '\n'.join(f'{number}\n{_timestamp(start)} --> {_timestamp(end)}\n{text}\n' for number, (start, end, text) in enumerate(cues, 1))


def relayout_srt(text, max_line=MAX_LINE):
    """The file laid out like a newly written subtitle (layout_cues), or None when it cannot be read as SRT, has no line longer than
    max_line, or would come out exactly as it is (a cue too short to split keeps its two long lines: there is nothing to do). Every word stays,
    in order; only line breaks, the joining of a sentence's fragments and the splitting of a cue change."""
    cues = parse_srt(text)
    if not cues or all(width(line) <= max_line for line in str(text).replace('\r\n', '\n').split('\n')):
        return None
    laid_out = layout_cues(cues, max_line)
    if units(' '.join(t for _, _, t in laid_out)) != units(' '.join(t for _, _, t in cues)):
        return None
    result = format_srt(laid_out)
    if result.strip() == str(text).replace('\r\n', '\n').strip():
        return None
    return result


def needs_relayout(text, max_line=MAX_LINE):
    """True when relayout_srt would change the file."""
    return relayout_srt(text, max_line) is not None
