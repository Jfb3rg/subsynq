from functools import lru_cache
import math

SAMPLE_SECONDS = 1 / 16000
SERIAL_SECONDS = .0005
_NOISE = 1e-7


def in_order(previous_end, start):
    return start >= previous_end - SAMPLE_SECONDS - _NOISE


def inside(row, start, end):
    return (start >= row.get('start', start) - SERIAL_SECONDS - _NOISE
            and end <= row.get('end', end) + SERIAL_SECONDS + _NOISE)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


@lru_cache(maxsize=4096)
def _same_text(source, texts):
    from source_units import comparison
    from language_readers import text_offsets
    return (comparison(' '.join(texts)) == comparison(source)
            or text_offsets(source, [{'text': text} for text in texts]) is not None)


def text_reason(row, words):
    source = row.get('source')
    if not isinstance(source, str) or not source.strip():
        return None
    texts = tuple(word.get('text') or word.get('word') for word in words)
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        return None
    return None if _same_text(source, tuple(text.strip() for text in texts)) else 'text_changed'


def reason(row, words=None):
    words = (row.get('words') or row.get('asr_words')) if words is None else words
    if not isinstance(words, list) or not words or not all(isinstance(word, dict) for word in words):
        return 'missing'
    previous = None
    for word in words:
        start, end = word.get('start'), word.get('end')
        if not finite(start) or not finite(end):
            return 'not_finite'
        if start < 0 or end < start:
            return 'reversed'
        if previous is not None and not in_order(previous, start):
            return 'overlap'
        if not inside(row, start, end):
            return 'outside_row'
        previous = end
    return text_reason(row, words)
