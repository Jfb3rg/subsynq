import hashlib
import re

from translation_qa import (direct_address_place_name, person_name_geography, person_name_references,
                            repair_french_stage_calque, repair_open_swedish_time_range, repair_swedish_agreement, repair_swedish_auxiliary_continuation,
                            repair_swedish_passive)


LANGUAGES = {
    'en': 'English', 'sv': 'Swedish', 'de': 'German', 'fr': 'French',
    'es': 'Spanish', 'it': 'Italian', 'pt': 'Portuguese', 'nl': 'Dutch',
    'da': 'Danish', 'no': 'Norwegian', 'nb': 'Norwegian', 'nn': 'Norwegian',
    'fi': 'Finnish', 'pl': 'Polish', 'cs': 'Czech', 'ru': 'Russian',
    'uk': 'Ukrainian', 'tr': 'Turkish', 'ar': 'Arabic', 'hi': 'Hindi',
    'ta': 'Tamil', 'ja': 'Japanese', 'ko': 'Korean', 'zh': 'Chinese',
    'yue': 'Cantonese',
}
MAX_SOURCE_BYTES = 800
HINT_MAX_CHARS = 400
# Conservative UTF-8 byte bound, leaving 512 generation tokens and room for
# the installed turn template inside the 2048-token context. Never truncate.
MAX_PROMPT_BYTES = 1700
# The fidelity clause (about 250 bytes) is part of every request, so the budget grew by the same amount: the room for context and refused wordings is
# what it was (1400 bytes) before the clause.
_CONTEXT_INSTRUCTION = (
    'The original-language passage below is background data only. Use it to resolve references and meaning. '
    'Do not translate or repeat the background. Translate only the text in the final user turn.\n\nCONTEXT:\n')
_TURN_MARKERS = ('<start_of_turn>', '<end_of_turn>')
# Gemma 4's own template markers (its thinking channel showed up in raw answers: "<|channel>thought <channel|>"). Never in an input, never in an answer.
_ALL_MARKERS = _TURN_MARKERS + ('<|channel>', '<channel|>', '<|turn>', '<turn|>')
_PLAIN_CONTEXT_INSTRUCTION = (
    'The original-language passage below is background data only. Use it to resolve references and meaning. '
    'Do not translate or repeat the background. Translate only the text after TASK.\n\nCONTEXT:\n')


def plain_background(prompt, background):
    return 'BACKGROUND (do not translate or repeat it):\n' + background + '\n\nTASK:\n' + prompt


def uses_plain_background(model):
    return str(model).lower().startswith('gemma4')


def background_turn(prompt, background):
    # Match the installed TranslateGemma turn template. A completed background
    # exchange must precede the independent trained translation request.
    return ('<start_of_turn>user\n'+background+'<end_of_turn>\n'
            '<start_of_turn>model\nI will use that passage only as background and translate only the next requested text.'
            '<end_of_turn>\n<start_of_turn>user\n'+prompt+'<end_of_turn>\n<start_of_turn>model\n')



# No code in the app filters or softens words, but the models do: measured on 18 lines, "Go fuck yourself" became "Gå och dra", "pussy" "feg", "whore"
# "prostituerad", "Suck my dick" stayed English. The instruction itself now asks for swearing, insults and vulgar, sexual or sensitive words at their full
# strength. It sits inside the translation instruction, so the request keeps its plain shape (no background turn).
FIDELITY_CLAUSE = (', and keeping swearing, insults and vulgar, sexual or sensitive words at their full strength (Swedish equivalents such as fan, jävla, skit, '
                   'helvete, hora, fitta, kuk), never softened, omitted or censored')
FIDELITY_CLAUSE_GENERIC = ', and keeping swearing, insults and vulgar, sexual or sensitive words at their full strength, never softened, omitted or censored'


def fidelity_clause(target):
    return FIDELITY_CLAUSE if target == 'sv' else FIDELITY_CLAUSE_GENERIC


class TranslationRejected(ValueError):
    pass


def language_code(value):
    value = str(value or '').strip().lower()
    value = {'nb': 'no', 'nn': 'no', 'nob': 'no', 'nno': 'no'}.get(value, value)
    if value in LANGUAGES:
        return value
    return next((code for code, label in LANGUAGES.items() if label.lower() == value), None)


# the start got the whole sentence while the continuation got a sentence of its own ("Glöm inte bort mig." / "glöm bort mig." - the opposite of the speech).
# Only a DANGLING start (one or two words, no end mark) and the row that continues it (lower case, soon after) are told so; every other row is asked as before.
DANGLING_WORDS = 2
FRAGMENT_MAX_GAP = 8.      # seconds between the start and its continuation
_SENTENCE_END = ('.', '!', '?', '…', '"', '»', '”', ')', ':', ';')


def fragment_note(fragment, target_name):
    if not fragment:
        return ''
    kind, other = fragment
    other = ' '.join(str(other or '').split())
    if kind == 'after':
        return (f'The requested text is only the BEGINNING of a sentence. The rest of the sentence, "{other}", is subtitled separately: translate only the requested text, '
                f'not the rest, so that the requested text followed by the rest reads as one correct {target_name} sentence.')
    if kind == 'before':
        return (f'The requested text is only the CONTINUATION of a sentence that began with "{other}" in the previous subtitle: translate only the requested text, '
                f'without repeating or translating the beginning, so that the beginning followed by the requested text reads as one correct {target_name} sentence.')
    return ''


def _words(text):
    return re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)?", str(text))


def _dangling(text):
    text = str(text).strip()
    return bool(text) and not text.endswith(_SENTENCE_END) and 0 < len(_words(text)) <= DANGLING_WORDS


def _lower_start(text):
    for letter in str(text).strip():
        if letter.isalpha():
            return letter.islower()
    return False


def _comparable(text):
    return [word.casefold() for word in re.findall(r"[^\W_]+", str(text))]


def continuation_from_joined(start_translation, joined_translation):
    start, whole = _comparable(start_translation), str(joined_translation or '').split()
    if not start or len(whole) <= 0:
        return None
    taken = 0
    for index, token in enumerate(whole):
        words = _comparable(token)
        if taken + len(words) > len(start) or words != start[taken:taken + len(words)]:
            return None
        taken += len(words)
        if taken == len(start):
            rest = ' '.join(whole[index + 1:]).strip()
            return rest or None
    return None


def fragment_of(row, context_rows, positions, languages, source):
    index = positions.get(row['id'])
    if index is None:
        return None
    if _dangling(row['source']) and index + 1 < len(context_rows):
        following = context_rows[index + 1]
        if (language_code(languages.get(following['id'])) == source and _lower_start(following['source'])
                and 0 <= float(following.get('start', 0)) - float(row.get('end', 0)) <= FRAGMENT_MAX_GAP):
            return ('after', str(following['source']).strip())
    if index and _lower_start(row['source']):
        before = context_rows[index - 1]
        if (_dangling(before['source']) and language_code(languages.get(before['id'])) == source
                and 0 <= float(row.get('start', 0)) - float(before.get('end', 0)) <= FRAGMENT_MAX_GAP):
            return ('before', str(before['source']).strip())
    return None


def build_request(model, text, source_language, target_language, *, context=None, rejected=(), hint='', fragment=None):
    source, target = language_code(source_language), language_code(target_language)
    if not source or not target:
        raise TranslationRejected('TranslateGemma kräver ett fastställt språk för den aktuella raden.')
    text = str(text).strip()
    if not text or len(text.encode('utf-8')) > MAX_SOURCE_BYTES:
        raise TranslationRejected('Raden är tom eller för lång för TranslateGemmas provkontext.')
    # Use the installed TranslateGemma translation request; background uses
    # Only the requested source is translated. Context is original text,
    # never an invented summary, prior translation or a reviewer's suggestion.
    prompt = (
        f'You are a professional {LANGUAGES[source]} ({source}) to '
        f'{LANGUAGES[target]} ({target}) translator. Your goal is to accurately '
        f'convey the meaning and nuances of the original {LANGUAGES[source]} text '
        f'while adhering to {LANGUAGES[target]} grammar, vocabulary, and cultural '
        f'sensitivities{fidelity_clause(target)}.\nProduce only the {LANGUAGES[target]} translation, without '
        f'any additional explanations or commentary. Please translate the following '
        f'{LANGUAGES[source]} text into {LANGUAGES[target]}:\n\n\n{text}'
    )
    if any(marker in text for marker in _ALL_MARKERS):
        raise TranslationRejected('Källtexten innehåller modellens styrmarkörer.')
    plain = uses_plain_background(model)
    wrap = plain_background if plain else background_turn
    background = ''
    if rejected:
        previous = '\n'.join(rejected)
        if any(marker in previous for marker in _ALL_MARKERS):
            previous = ''  # Never replay protocol tokens from a rejected model answer.
        note = 'Previous target wordings were REJECTED. Produce a fresh faithful translation of only the requested excerpt. '
        detailed = note+'Do not return these rejected targets:\n'+previous
        # Whole rejected answers can themselves be overflowing context. Keep
        # every wording forbidden in the program; do not truncate it into hints.
        background = detailed if previous and len(wrap(prompt,detailed).encode())<=MAX_PROMPT_BYTES else note
    hint = ' '.join(str(hint or '').split())
    if hint and len(hint) <= HINT_MAX_CHARS and not any(marker in hint for marker in _ALL_MARKERS):
        # What the review objected to, for a fresh wording (fresh_wording): as part of the completed background exchange, never after the text, which a
        # translation model would translate too. The review can be wrong about a line, so the model is told to go by the source.
        remark = ('A reviewer objected to an earlier wording of the requested text. The remark can be wrong; translate the source faithfully, '
                  f'in natural subtitle language. Remark: {hint}')
        if len(wrap(prompt, (background + '\n\n' if background else '') + remark).encode()) <= MAX_PROMPT_BYTES:
            background += ('\n\n' if background else '') + remark
    note = fragment_note(fragment, LANGUAGES[target])
    if note and not any(marker in note for marker in _ALL_MARKERS) and len(wrap(prompt, (background + '\n\n' if background else '') + note).encode()) <= MAX_PROMPT_BYTES:
        background += ('\n\n' if background else '') + note
    if context is not None:
        if not isinstance(context, str) or not context.strip() or any(marker in context for marker in _ALL_MARKERS):
            raise TranslationRejected('Källsammanhanget är tomt eller ogiltigt.')
        background += ('\n\n' if background else '')+(_PLAIN_CONTEXT_INSTRUCTION if plain else _CONTEXT_INSTRUCTION)+context
    raw = bool(background) and not plain
    if background:
        prompt = wrap(prompt,background)
    if len(prompt.encode('utf-8')) > MAX_PROMPT_BYTES:
        raise TranslationRejected('TranslateGemmas inmatning överskrider provets kontextbudget.')
    return {'model': model, 'prompt': prompt, **({'raw':True} if raw else {}), 'stream': False, 'think': False,
            'keep_alive': '5m', 'options': {
                'temperature': 0, 'num_ctx': 2048, 'num_predict': 512,
                'num_thread': 6, 'seed': 61}}


def context_request(model, row, source, target, context_rows, positions, languages, rejected=()):
    index = positions.get(row['id'])
    if index is None or context_rows[index]['source'] != row['source']:
        raise TranslationRejected('Källraden stämmer inte med sammanhangets avskrift.')
    fragment = fragment_of(row, context_rows, positions, languages, source)
    base = build_request(model, row['source'], source, target, rejected=rejected, fragment=fragment)
    if rejected:
        return base, {'mode':'isolated_retry','ids':[row['id']], 'total_rows':len(context_rows),
                      'source_sha256':hashlib.sha256(str(row['source']).encode()).hexdigest(),
                      'context_sha256':hashlib.sha256(str(row['source']).strip().encode()).hexdigest(),
                      'protocol':'separate-background-turn-v1',
                      'rejected_sha256':[hashlib.sha256(str(text).encode()).hexdigest() for text in rejected]}
    first = last = index
    selected = [str(row['source']).strip()]
    active = base
    left, right = index > 0, index+1 < len(context_rows)
    while left or right:
        for direction in (-1, 1):
            if not (left if direction == -1 else right):
                continue
            candidate_index = first-1 if direction == -1 else last+1
            candidate = context_rows[candidate_index]
            text = str(candidate.get('source') or '').strip()
            proposed = [text, *selected] if direction == -1 else [*selected, text]
            request = None
            if text and language_code(languages.get(candidate['id'])) == source:
                try:
                    request = build_request(model, row['source'], source, target, context='\n'.join(proposed), rejected=rejected, fragment=fragment)
                except TranslationRejected:
                    pass  # A whole neighbor does not fit; never jump over it or trim its words.
            if request is None:
                if direction == -1:
                    left = False
                else:
                    right = False
                continue
            active, selected = request, proposed
            if direction == -1:
                first -= 1
                left = first > 0
            else:
                last += 1
                right = last+1 < len(context_rows)
    ids = [item['id'] for item in context_rows[first:last+1]]
    metadata = {'mode': 'full' if len(ids) == len(context_rows) and len(ids) > 1
                else 'window' if len(ids) > 1 else 'single_row',
                'ids': ids, 'total_rows': len(context_rows),
                'source_sha256': hashlib.sha256(str(row['source']).encode()).hexdigest(),
                'context_sha256': hashlib.sha256('\n'.join(selected).encode()).hexdigest(),
                'protocol':'separate-background-turn-v1',
                'rejected_sha256':[hashlib.sha256(str(text).encode()).hexdigest() for text in rejected]}
    if fragment:
        metadata['fragment'] = fragment[0]
    return active, metadata


# A fresh wording is asked for with sampling: the greedy answer (temperature 0) is the very text the review refused, and asking again with the same
# settings gives it again. The review is untouched: whatever is returned here goes to the same review as any translation.
FRESH_ATTEMPTS = 6
FRESH_SAMPLING = {'temperature': 0.8, 'top_p': 0.95}
FRESH_FIRST_SEED = 11


def normalized(value):
    return re.sub(r'\s+', ' ', str(value)).strip().casefold()


def complete_answer(response, source):
    text = response.get('response') if isinstance(response, dict) else None
    if (not isinstance(response, dict) or response.get('done_reason') != 'stop' or not isinstance(text, str)
            or not text.strip() or any(marker in text for marker in _ALL_MARKERS)
            or ('EXCERPT TO TRANSLATE:' in text and 'EXCERPT TO TRANSLATE:' not in source)):
        return None
    return ' '.join(text.split())


def fresh_wording(models, text, source_language, target_language, *, forbidden, cancelled, attempts=FRESH_ATTEMPTS, first_seed=FRESH_FIRST_SEED, hint=''):
    seen = {normalized(old) for old in forbidden}
    made = 0
    for name, call in models:
        for attempt in range(attempts):
            cancelled()
            request = build_request(name, text, source_language, target_language, hint=hint)
            request['options'] = {**request['options'], **FRESH_SAMPLING, 'seed': first_seed + attempt}
            response = call(request)
            made += 1
            if response is None:
                break
            answer = complete_answer(response, text)
            if answer and normalized(answer) not in seen:
                return {'text': answer, 'model': name, 'attempts': attempt + 1}, made
    return None, made


def translate_rows(rows, *, model, target_key, target_language,
                   identify_language, call, cancelled, refused=None,
                   context_rows=None, context_languages=None, alternatives=(), reasons=None):
    result = []
    languages = dict(context_languages or {})
    positions = {row['id']: index for index, row in enumerate(context_rows or [])}
    if context_rows is not None and len(positions) != len(context_rows):
        raise TranslationRejected('Sammanhanget har dubbla rad-ID:n.')
    for row in rows:
        cancelled()
        # A language explicitly confirmed for this exact text outranks a
        # whole-file hint. Otherwise identify this cue with the judgment model;
        # the file's majority language must not hide short language switches.
        normalize_words = lambda s: re.findall(r"[^\W\d_]+", str(s).casefold())
        words = row.get('confirmed_source_words') or []
        confirmed = (row.get('confirmed_language') if words and
                     normalize_words(' '.join(words)) == normalize_words(row['source']) else None)
        source = language_code(confirmed) or language_code(identify_language(row))
        if not source:
            raise TranslationRejected(f"Språket för rad {row['id']} kunde inte fastställas.")
        languages[row['id']] = source
    names = person_name_references(context_rows) if context_rows and target_key == 'sv' else {}
    done = {}                  # id -> the translation made in this call (the start of a cut sentence is known when its continuation is translated)
    for row in rows:
        cancelled()
        source = languages[row['id']]
        target = language_code(target_language)
        if source == target:
            result.append({**row, target_key: row['source']})
            done[row['id']] = row['source']
            continue
        metadata = None
        previous = (refused or {}).get(row['id'], ())
        if target == 'sv' and source in ('en', 'fr') and context_rows is not None:
            index = positions.get(row['id'])
            if (index is not None and context_rows[index]['source'] == row['source']
                    and direct_address_place_name(context_rows, index)
                    and not any(normalized(row['source']) == normalized(old) for old in previous)):
                text = row['source'].strip()
                done[row['id']] = text
                result.append({**row, target_key: text, 'translation_context': {'mode': 'verified_address'}})
                continue
        request = build_request(model, row['source'], source, target, rejected=previous)
        if context_rows is not None:
            request, metadata = context_request(model, row, source, target, context_rows, positions, languages, rejected=previous)
        response = call(request)
        text = complete_answer(response, row['source'])
        if text is None:
            raise TranslationRejected(f"TranslateGemma gav inget komplett svar för rad {row['id']}.")
        fragment = (metadata or {}).get('fragment')
        if fragment == 'after' and not previous and text.endswith('.') and not text.endswith('...'):
            text = text[:-1].rstrip()                       # a dangling start is no sentence: no full stop
        if fragment == 'before' and not previous and context_rows is not None:
            start_row = context_rows[positions[row['id']] - 1]
            if start_row['id'] in done:
                whole = call(build_request(model, f"{start_row['source'].strip()} {row['source'].strip()}", source, target))
                whole_text = complete_answer(whole, f"{start_row['source']} {row['source']}")
                rest = continuation_from_joined(done[start_row['id']], whole_text) if whole_text else None
                if rest:
                    text = rest
                    metadata = {**metadata, 'joined_sentence': True}
        if any(normalized(text) == normalized(old) for old in previous):
            found, made = fresh_wording([(model, call), *alternatives], row['source'], source, target, forbidden=previous, cancelled=cancelled,
                                        first_seed=FRESH_FIRST_SEED + 10 * len(previous), hint=(reasons or {}).get(row['id'], ''))
            if found is None:
                metadata = {**(metadata or {}), 'fresh_wording': {'model': None, 'attempts': made, 'exhausted': True}}
            else:
                text = found['text']
                metadata = {**(metadata or {}), 'fresh_wording': {'model': found['model'], 'attempts': found['attempts']}}
        name = names.get(row['id'])
        if source == 'fr' and name and (geography := person_name_geography(text, name)):
            corrected = text[:geography.start(1)] + name + text[geography.end(1):]
            if not any(normalized(corrected) == normalized(old) for old in previous):
                text = corrected
                metadata = {**(metadata or {}), 'person_name_preserved': name}
        if source == 'fr' and target == 'sv':
            corrected = repair_french_stage_calque(row['source'], text)
            if corrected != text and not any(normalized(corrected) == normalized(old) for old in previous):
                text = corrected
                metadata = {**(metadata or {}), 'reflexive_meaning_repaired': True}
        if target == 'sv':
            corrected = repair_swedish_passive(repair_swedish_agreement(text))
            corrected = repair_open_swedish_time_range(row['source'], corrected)
            index = positions.get(row['id'])
            if source == 'fr' and index:
                before = context_rows[index-1]
                previous_target = done.get(before['id']) or before.get(target_key) or ''
                corrected = repair_swedish_auxiliary_continuation(before, row, previous_target, corrected)
            if corrected != text and not any(normalized(corrected) == normalized(old) for old in previous):
                text = corrected
                metadata = {**(metadata or {}), 'swedish_grammar_repaired': True}
        done[row['id']] = text
        result.append({**row, target_key: text,
                       **({'translation_context': metadata} if metadata is not None else {})})
    return result
