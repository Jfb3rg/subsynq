import unicodedata


def kept(char, include_marks=False):
    # Qwen's published tokenizer retains L/N and straight apostrophes.
    return char == "'" or unicodedata.category(char)[0] in (('L','M','N') if include_marks else ('L','N'))


def source_items(text, items, *, include_marks=False):
    positions = [i for i,char in enumerate(text) if kept(char,include_marks)]
    spoken = ''.join(text[i] for i in positions)
    if not spoken or not items:
        raise ValueError('Tidsättaren gav inga fullständiga ord för primäravskriften.')
    result, cursor, previous = [], 0, 0
    for item in items:
        token = ''.join(char for char in str(item.get('text') or '') if kept(char,include_marks))
        if not token or not spoken.startswith(token,cursor):
            raise ValueError('Tidsättarens ord stämmer inte med den oförändrade primäravskriften.')
        cursor += len(token)
        end = positions[cursor] if cursor < len(positions) else len(text)
        result.append({'text':text[previous:end].strip(),'start':item['start'],'end':item['end']})
        previous = end
    if cursor != len(spoken):
        raise ValueError('Tidsättaren saknar ord i primäravskriften.')
    return result
