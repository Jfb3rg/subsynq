import hashlib
import math
import re
import unicodedata as ud


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def compact(char):
    return ud.name(char, '').startswith(('CJK ', 'HIRAGANA ', 'KATAKANA ', 'BOPOMOFO '))


def comparison(text):
    text = ud.normalize('NFC', str(text)).lower().replace('’', "'").replace('ʼ', "'")
    key = []
    for i, char in enumerate(text):
        left = text[i-1] if i else ''
        right = text[i+1:i+2]
        if char in '.,:،' and left.isnumeric() and right.isnumeric():
            key.append(char)
        elif char.isspace() or char in '.,!?;:…。「」『』，！？、।॥"“”«»':
            if key and key[-1] != ' ':
                key.append(' ')
        else:
            if key and key[-1] == ' ' and len(key) > 1 and compact(key[-2]) and compact(char):
                key.pop()
            key.append(char)
    return ''.join(key).strip()


def word(token):
    return (any(c.isalpha() for c in token) and
            all(ud.category(c)[0] in 'LM' or c in "'’ʼ-" for c in token))


def aligned_words(row, native, candidate, edits):
    def keys(text):
        return [comparison(t) for t in text.split()]

    if not any(c.isalpha() and c.lower() == c.upper()
               for edit in edits for c in edit['before'] + edit['after']):
        return True
    if (not isinstance(native, list) or len(native) != 1 or not spans(row)
            or not spans(native[0])):
        return False
    old = keys(row['source'])
    new = keys(candidate)
    if len(old) != len(new) or keys(native[0]['source']) != new:
        return False
    if len(edits) > max(1, int(.4 * sum(sum(c.isalpha() for c in t) > 1 for t in old))):
        return False
    for part, tokens in ((row, old), (native[0], new)):
        words = part['asr_words']
        if (len(words) != len(tokens) or
                any(comparison(w['text']) != token or w.get('native_pieces')
                    or w['end'] <= w['start'] for w, token in zip(words, tokens))):
            return False
        for edit in edits:
            i = edit['index']
            # No letter-by-letter substitutions or extension of the budget
            # from an artificial space after every character.
            if (sum(c.isalpha() for c in tokens[i]) < 2 or
                    sum(c.isalpha() for c in tokens[i]) != sum(c.isalpha() for c in new[i])):
                return False
            if not any(old[j] == new[j] and sum(c.isalpha() for c in tokens[j]) >= 2
                       for j in (i-1, i+1) if 0 <= j < len(tokens)):
                return False
    return True


def spans(row):
    from language_readers import text_offsets
    from speech_intervals import speaker
    if not isinstance(row, dict) or not isinstance(row.get('source'), str):
        return None
    text = row['source']
    words = row.get('asr_words')
    if not text or not isinstance(words, list) or not words:
        return None
    original = row.get('source_before_punctuation', text)
    if row.get('asr_source_sha256') not in (None, digest(original)):
        return None
    positions = text_offsets(original, words)
    if not positions:
        return None
    previous = zero = 0
    for part, (pos, end) in zip(words, positions):
        a, b = part.get('start'), part.get('end')
        if (any(type(t) not in (int, float) or not math.isfinite(t) for t in (a, b))
                or a < 0 or a < previous - .00001 or b < a
                or a < row.get('start', a) - .001 or b > row.get('end', b) + .001):
            return None
        if ((part.get('language') and part['language'] != row.get('source_language'))
                or (speaker(part) is not None and speaker(part) != speaker(row))
                or part.get('source_start', pos) != pos or part.get('source_end', end) != end):
            return None
        zero += a == b
        previous = b
    if zero * 5 > len(words):
        return None
    if original == text:
        return positions
    if row.get('punctuated_source') != text or comparison(original) != comparison(text):
        return None
    # Match the spoken code points one-to-one, allowing only restored case and
    # sentence punctuation. A new mark belongs with the preceding piece.
    letters = [i for i,c in enumerate(text) if c.isalnum() or ud.category(c).startswith('M')]
    result = []
    i = left = 0
    for part in words:
        chars = [c for c in part['text'] if c.isalnum() or ud.category(c).startswith('M')]
        if not chars or i+len(chars) > len(letters):
            return None
        if any(c.lower() != text[letters[i+n]].lower() for n,c in enumerate(chars)):
            return None
        i += len(chars)
        end = letters[i] if i < len(letters) else len(text)
        while left < end and text[left].isspace():
            left += 1
        right = end
        while right > left and text[right-1].isspace():
            right -= 1
        if comparison(part['text']) != comparison(text[left:right]):
            return None
        result.append((left,right))
        left = end
    return result if i == len(letters) else None


def project(row, candidate, edits, positions):
    tokens = list(re.finditer(r'\S+', row['source']))
    by_span = {span: i for i, span in enumerate(positions)}
    changes = {}
    for edit in edits:
        token = tokens[edit['index']]
        index = by_span.get(token.span())
        if index is None or token.group() != edit['before']:
            return None
        original = row['asr_words'][index]
        if (original['start'] >= original['end'] or original.get('native_pieces')
                or original.get('protected') or original.get('confirmed')):
            return None
        changes[index] = edit['after']
    parts, output = [], []
    cursor = shift = 0
    for i, ((a, b), original) in enumerate(zip(positions, row['asr_words'])):
        replacement = changes.get(i, row['source'][a:b])
        output.extend((row['source'][cursor:a], replacement))
        part = dict(original, source_start=a+shift, source_end=a+shift+len(replacement))
        if part['text'] != replacement:
            part['text'] = replacement
        parts.append(part)
        shift += len(replacement) - (b-a)
        cursor = b
    output.append(row['source'][cursor:])
    text = ''.join(output)
    if text != candidate:
        return None
    proposed = dict(source=text, asr_words=parts, asr_source_sha256=digest(text))
    check = {**row, **proposed}
    check.pop('source_before_punctuation', None)
    if spans(check) is None:
        return None
    return proposed


def safe_edit(row, proposal, rows):
    from speech_timing import _deficit, wrap_lines, visible_text
    peers = [r for r in rows if r.get('id') == row['id']]
    if len(peers) != 1 or peers[0] is not row:
        return False
    before, after = row['source'], proposal['source']
    start, end = round(row['start'] * 1000), round(row['end'] * 1000)
    if (end <= start or _deficit(start, end, after) > _deficit(start, end, before)
            or not wrap_lines(visible_text(after))):
        return False
    words = proposal['asr_words']
    ids = [w['id'] for w in words if w.get('id') is not None]
    if len(set(ids)) != len(ids):
        return False
    # An edit must not consume another row's evidence. Word and row times
    # themselves are immutable, even when two speakers talk simultaneously.
    for original, changed in zip(row['asr_words'], words, strict=True):
        if original['text'] == changed['text']:
            continue
        for other in rows:
            if other is row:
                continue
            if (other.get('start', end/1000) < changed['end']
                    and other.get('end', start/1000) > changed['start']):
                return False
    return True
