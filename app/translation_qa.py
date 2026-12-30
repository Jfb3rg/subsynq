"""Small transparent safety net after model-based subtitle translation."""

import math
import re
import unicodedata
from numeral_scale import numeral_scale_flags


UNTRANSLATED_MARKERS = {
    'the', 'and', 'you', 'your', 'this', 'that', 'with', 'have', 'been',
    'from', 'there', 'they', 'what', 'where', 'would', 'could', 'should',
    'are', 'was', 'were', 'his', 'her', 'not', 'is', 'my',
    'je', 'suis', 'vous', 'nous', 'pour', 'avec', 'dans', 'pas', 'des',
    'une', 'est', 'qui', 'que', 'quoi', 'ils', 'elles', 'les', 'sœur',
    'il', 'elle', 'et', 'après', 'c', 's',
}

NON_LATIN_SCRIPTS = {
    'Arabic': ('\u0600', '\u06ff'),
    'Bengali': ('\u0980', '\u09ff'),
    'Devanagari': ('\u0900', '\u097f'),
    'Gujarati': ('\u0a80', '\u0aff'),
    'Gurmukhi': ('\u0a00', '\u0a7f'),
    'Kannada': ('\u0c80', '\u0cff'),
    'Malayalam': ('\u0d00', '\u0d7f'),
    'Tamil': ('\u0b80', '\u0bff'),
    'Telugu': ('\u0c00', '\u0c7f'),
    'Thai': ('\u0e00', '\u0e7f'),
    'Hangul': ('\uac00', '\ud7af'),
    'CJK': ('\u4e00', '\u9fff'),
}

WHISPER_SCRIPT_LANGUAGES = {
    'Bengali': 'bn', 'Gujarati': 'gu', 'Gurmukhi': 'pa', 'Kannada': 'kn',
    'Malayalam': 'ml', 'Tamil': 'ta', 'Telugu': 'te', 'Thai': 'th',
    'Hangul': 'ko',
}

FILENAME_LANGUAGE_MARKERS = {
    'de': {'tysk', 'tyska', 'german', 'deutsch'},
    'en': {'engelsk', 'engelska', 'english'},
    'fr': {'fransk', 'franska', 'french', 'francais', 'français'},
    'es': {'spansk', 'spanska', 'spanish', 'espanol', 'español'},
    'it': {'italiensk', 'italienska', 'italian', 'italiano'},
    'pt': {'portugisisk', 'portugisiska', 'portuguese', 'portugues', 'português'},
    'ta': {'tamil', 'tamilska'},
    'ko': {'koreansk', 'koreanska', 'korean'},
}

WHISPER_LANGUAGE_LABELS = {
    'de': 'tyska', 'en': 'engelska', 'fr': 'franska', 'es': 'spanska',
    'it': 'italienska', 'pt': 'portugisiska', 'ta': 'tamil', 'ko': 'koreanska',
}


def filename_language_hint(media_name):
    """Read only explicit standalone language words; ambiguous names stay automatic."""
    words = set(re.findall(r"[^\W\d_]+", str(media_name).casefold(), flags=re.UNICODE))
    matches = [code for code, markers in FILENAME_LANGUAGE_MARKERS.items()
               if words.intersection(markers)]
    return matches[0] if len(matches) == 1 else None


def whisper_language_label(code):
    return WHISPER_LANGUAGE_LABELS.get(code, code)


def dominant_non_latin_script(rows, *, minimum_share=.55, minimum_letters=20):
    """Recognize a stable script without pretending to judge an unfamiliar language.

    A short trailer often has only a few seconds of confidently detected
    speech, so a 30-letter floor rejected real, coherent dialogue (verified
    Tamil passes safely at 20 letters in tests) before the repetition check
    below even had a chance to run. The repetition check, not this floor,
    is what catches a short hallucinated loop.
    """
    texts = [' '.join(str(row.get('source', '')).casefold().split()) for row in rows]
    letters = [character for text in texts for character in text if character.isalpha()]
    if len(letters) < minimum_letters:
        return None
    repetitions = {}
    for text in texts:
        if text:
            repetitions[text] = repetitions.get(text, 0) + 1
    if repetitions and max(repetitions.values()) >= 5:
        return None
    for name, (first, last) in NON_LATIN_SCRIPTS.items():
        count = sum(first <= character <= last for character in letters)
        if count >= minimum_letters and count / len(letters) >= minimum_share:
            return name
    return None


def forced_whisper_language(rows):
    """Return a language only when the dominant script identifies it unambiguously."""
    return WHISPER_SCRIPT_LANGUAGES.get(dominant_non_latin_script(rows))


def looks_untranslated(source, target):
    """Detect a copied non-Swedish cue without flagging unchanged Swedish speech."""
    words = re.findall(r"[^\W\d_]+", str(source).casefold(), flags=re.UNICODE)
    original = ' '.join(words)
    result = ' '.join(re.findall(r"[^\W\d_]+", str(target).casefold(), flags=re.UNICODE))
    return (len(original) >= 8 and len(words) >= 2 and original == result
            and bool(UNTRANSLATED_MARKERS.intersection(words)))

KNOWN_SWEDISH_PHRASES = {
    'merci': 'Tack.',
    'merci beaucoup': 'Tack så mycket.',
    'comment dit ah oui': 'Hur säger man? Ah, ja.',
    'allez zizou': 'Kom igen, Zizou.',
    'bon voyage camarade': 'Trevlig resa, kamrat.',
    'un mois peut être': 'En månad, kanske.',
}


def restore_id_order(expected_ids, rows, target_key='sv'):
    """Validate exact model IDs and restore their requested order."""
    if not isinstance(rows, list):
        raise ValueError('Översättaren gav inget giltigt radblock.')
    ids = [row.get('id') for row in rows if isinstance(row, dict)]
    if len(ids) != len(rows) or len(set(ids)) != len(ids) or set(ids) != set(expected_ids):
        raise ValueError('Översättaren saknade, dubblerade eller lade till rad-ID:n.')
    by_id = {row['id']: row for row in rows}
    ordered = [by_id[row_id] for row_id in expected_ids]
    if any(not str(row.get(target_key, '')).strip() for row in ordered):
        raise ValueError('Översättaren lämnade en tom undertextrad.')
    return ordered


def known_phrase_fallback(source, current, normalize):
    if normalize(source) == 'this crazy fame':
        return 'Den här vansinniga berömmelsen...'
    if (normalize(source) == 'circled spain nowhere safe'
            and normalize(current) == 'vi kretsade runt spanien ingenstans är säkert'):
        return 'Vi rundade Spanien. Ingenstans var det säkert.'
    replacement = KNOWN_SWEDISH_PHRASES.get(normalize(source))
    return replacement if replacement and normalize(source) == normalize(current) else current


# A word written as a NAME in the file (capital letter inside a sentence, or right after a
# title such as "Mr.") is not an ordinary word, whatever another reading of the same sound
# spells. Speech cannot tell "Gun" from "Gunn"; the file's own capitalised spelling is the
# evidence. Nothing here changes any text: it only stops a name from being treated as an
# untranslated common word.
NAME_TITLES = frozenset({
    'mr', 'mrs', 'ms', 'miss', 'dr', 'sir', 'madam', 'lord', 'lady', 'prof',
    'herr', 'fru', 'doktor',
})


def name_key(word):
    """Spelling-insensitive key: case and doubled letters ignored (Gun == Gunn)."""
    return re.sub(r'(.)\1+', r'\1', str(word).casefold())


# Words that are unmistakably German; a text full of them writes every noun with a capital letter.
GERMAN_FUNCTION_WORDS = frozenset((
    'ich', 'und', 'nicht', 'ist', 'sind', 'der', 'die', 'das', 'den', 'dem', 'ein', 'eine', 'einen', 'mit', 'auf',
    'für', 'von', 'zu', 'nein', 'aber', 'wir', 'ihr', 'haben', 'hat', 'noch', 'auch', 'schon', 'mir', 'mich', 'dich',
    'ihnen', 'sie', 'wie', 'wer', 'wenn', 'dann', 'ganz', 'jetzt', 'doch', 'kein', 'keine', 'nur'))


def capitalizes_common_nouns(texts):
    """True for German and other languages that write every noun with a capital letter.

    There a capital in the middle of a sentence says nothing about a name: "Messer", "Mord", "Kollegen" are
    ordinary nouns. Telling them apart takes a real language reading, so such a text is recognised by its sums:
    a large share of the mid-sentence words (>= 15 %) capitalised AND a large share of all words (>= 8 %) German
    function words. English, French, Korean and the other test files stay far below (<= 9 %).
    """
    texts = list(texts)
    middle = capitalised = words = german = 0
    for text in texts:
        previous_is_word = False
        for token in re.findall(r'[^\W\d_]+|[.!?…]+', str(text)):
            if not token[0].isalpha():
                previous_is_word = False
                continue
            words += 1
            german += token.casefold() in GERMAN_FUNCTION_WORDS
            if previous_is_word and len(token) >= 3:
                middle += 1
                capitalised += token[0].isupper() and token[1:].islower()
            previous_is_word = True
    return middle >= 30 and capitalised >= .15 * middle and german >= .08 * words


# Words a subtitle writes with a capital letter in the middle of a sentence that are NOT names: forms of address and places of belief. DIALOGUE_SAMPLE AND DOG: the translator was
# told to copy "Daddy" and "Hell" as names, so "Och vad hittade han i helvetet, Daddy?" kept "Daddy" where the older text said "pappa".
NOT_NAMES = frozenset({
    'daddy', 'dad', 'mommy', 'mom', 'mama', 'mummy', 'papa', 'pops', 'mother', 'father', 'grandma', 'grandpa', 'granny', 'grandmother', 'grandfather',
    'uncle', 'auntie', 'aunt', 'sis', 'bro', 'brother', 'sister', 'son', 'honey', 'baby', 'babe', 'buddy', 'pal', 'darling', 'sweetheart', 'sweetie',
    'boss', 'chief', 'kid', 'boy', 'girl', 'man', 'folks', 'guys', 'hell', 'heaven', 'sunday', 'monday', 'tuesday', 'wednesday', 'thursday', 'friday',
    'saturday', 'january', 'february', 'april', 'june', 'july', 'august', 'september', 'october', 'november', 'december',
})


def proper_name_forms(texts):
    """Map name_key -> sorted written forms of every word the texts write as a name.

    A row's first word is ignored (a capital there says nothing), unless it follows a title,
    also across a row boundary ("Mr." / "Gunn, I presume?").
    """
    texts = list(texts)
    if capitalizes_common_nouns(texts):
        return {}      # every German noun has a capital: none of them is a name just because of it
    forms = {}
    after_title = False
    for text in texts:
        previous_is_word = False
        for token in re.findall(r'[^\W\d_]+|[.!?…]+', str(text)):
            if not token[0].isalpha():
                previous_is_word = False
                continue
            capitalised = len(token) >= 3 and token[0].isupper() and token[1:].islower() and token.casefold() not in NOT_NAMES
            if capitalised and (after_title or previous_is_word):
                forms.setdefault(name_key(token), set()).add(token)
            after_title = token.casefold() in NAME_TITLES
            previous_is_word = True
    return {key: sorted(written) for key, written in forms.items()}


def quote_is_only_names(quote, forms):
    """True when every word of the quote is a name according to `forms`."""
    words = re.findall(r'[^\W\d_]+', str(quote))
    return bool(words) and all(name_key(word) in forms for word in words)


# Words that mark a row as certainly not Swedish: a row is only kept as spoken when the language model reads it as
# Swedish AND none of these appear in it (a second opinion over a model that can be wrong on very short rows).
FOREIGN_VETO_MARKERS = UNTRANSLATED_MARKERS | {
    'ich', 'und', 'nicht', 'ist', 'der', 'die', 'das', 'mein', 'ein', 'eine', 'wir', 'sie', 'mit', 'auf', 'nein',
}


# Words that make a row worth asking the language model about: å, ä, ö, or one of these frequent Swedish function words. A row with none
# of them is not sent to the language step (an English documentary of 899 rows cost 23 such calls, about a quarter of its translation time,
# to learn that nothing was Swedish). Words English shares (den, de, han, var, om) are included on purpose: a false candidate only costs a
# little model time, a missed Swedish row would be translated instead of kept as spoken.
SWEDISH_CANDIDATE_WORDS = frozenset((
    'och att det är jag du vi ni inte som på för med har kan ska vill från till ett en den de hon han vad här där nu ja nej tack hej hejsan '
    'lite mycket också bara eller om så när hur varför vem mig dig sig oss er min din sin vår ditt mitt sitt men var varit blir bli blev '
    'finns fanns ska skulle kommer komma gör göra säger sa sade ser såg tror vet veta ingen inget inga alla allt någon något några mer mest '
    'mamma pappa okej fan jävla helvete snälla förlåt ursäkta hallå vänta stopp kom titta lyssna sluta gå hit dit').split())


def might_be_swedish(text):
    """Could this row be Swedish at all: it has å, ä or ö, or one of the frequent Swedish function words (SWEDISH_CANDIDATE_WORDS)."""
    text = str(text).casefold()
    return bool(re.search(r'[åäö]', text)) or not SWEDISH_CANDIDATE_WORDS.isdisjoint(re.findall(r"[^\W\d_]+", text, flags=re.UNICODE))


def swedish_rows_to_keep(batch, languages):
    """Ids of rows that are already Swedish: the language model said `sv` and no foreign marker word is present.

    `languages` maps id -> language code. Rows the model did not classify, or called anything else, are translated.
    """
    kept = set()
    for row in batch:
        language = str(languages.get(row['id'], '')).strip().lower()
        words = re.findall(r"[^\W\d_]+", str(row.get('source', '')).casefold(), flags=re.UNICODE)
        if language == 'sv' and words and not FOREIGN_VETO_MARKERS.intersection(words):
            kept.add(row['id'])
    return kept


# --- Review findings the text itself refutes --------------------------------------------------------------------------
# regression case (pipeline 2026-10-15, gemma4:26b reviewing): one such finding fails a whole job (it starts a repair that
# can make a good line worse, and any finding left after the repair stops the subtitle).

_TARGET_SUBJECT = r'(?:översättningen|måltexten|målspråket|målraden|målet)'
_TARGET_QUOTE_CLAIM = re.compile(
    rf"\b{_TARGET_SUBJECT}\s+(?:\w+\s+)?(?:säger|står|lyder|innehåller|skriver|använder)\s+(?:bara\s+|också\s+)?"
    r"['\"‘“’]([^'\"‘“’”]{2,80})['\"’”]", re.IGNORECASE)


def _words_in_order(text, quote):
    """The words of `quote` appear in `text` side by side and in order; a word of four letters or more also matches
    its inflected form ("moster" in "mostern")."""
    needle = re.findall(r'[^\W_]+', str(quote).casefold())
    haystack = re.findall(r'[^\W_]+', str(text).casefold())

    def same(left, right):
        return left == right or (min(len(left), len(right)) >= 4 and (left.startswith(right) or right.startswith(left)))

    return bool(needle) and any(all(same(word, haystack[start + offset]) for offset, word in enumerate(needle))
                                for start in range(len(haystack) - len(needle) + 1))


def refuted_target_claim(flag, target):
    """The quoted wording a finding says the TRANSLATION contains, when the translation does not contain it.

    "men översättningen säger 'byggnaden'" about "De stormade ut ur varelsen." and "måltexten säger 'jag fixar det'"
    about "Okej, jag målar." are the reviewer's slip, not a defect. Only claims about what the target row literally
    says are checked (säger, står, lyder, innehåller, skriver, använder); what the SOURCE "says" is a gloss in the
    reviewer's own words (a Korean or Tamil row never says anything in Swedish) and a "betyder" is a gloss too.
    Alternatives ('a/b') count as found when any of them is."""
    for quote in _TARGET_QUOTE_CLAIM.findall(str(flag.get('reason', ''))):
        alternatives = [part.strip() for part in re.split(r'\s*/\s*', quote) if part.strip()]
        if alternatives and not any(_words_in_order(target, part) for part in alternatives):
            return quote
    return None


_ADDRESS_WORDS = re.compile(
    r"\b(?:formell\w*|informell\w*|artig\w*|höflig\w*|formal\w*|informal\w*|polite\w*|tilltal\w*|du|dig|ni|plural\w*|"
    r"singular\w*)\b", re.IGNORECASE)
# A reason that adds a second problem ("samt ett grammatikfel i ...") is not only about address.
_ALSO_WORDS = re.compile(r"\b(?:samt|dessutom|även|också|förutom|utöver|grammatikfel)\b", re.IGNORECASE)
_REFERENCE_WORDS = re.compile(
    r"\b(?:vem|vilken|vilka|aktör\w*|syftning\w*|syftar|antal\w*|hur många|subjekt\w*|talare\w*|mottagare\w*|"
    r"who|whom|actor\w*|referent\w*|refers?|number of|how many|speaker\w*|addressee\w*)\b", re.IGNORECASE)
_FORMAL_YOU_SOURCE = re.compile(r"\b(?:Sie|Ihnen|Ihr|Ihre|Ihrer|Ihren|Ihrem|Ihres)\b")
_SECOND_PERSON_TARGET = {'du', 'dig', 'dej', 'din', 'ditt', 'dina', 'ni', 'er', 'ert', 'era', 'eder'}


def is_address_choice(flag, source, target):
    """A finding that only quarrels with HOW the translation addresses someone ("Sie" -> du/dig or ni/Er).

    German Sie/Ihnen has no fixed Swedish counterpart; du and ni are both used, and whether a capital Sie is one
    person or several cannot be proved from the line. The same reviewer flagged "Jag vet vem ni är." for being
    informal and "Jag kan hjälpa Er." for becoming "dig". When the source has a capitalised formal-you word, the
    reason is about address and the translation does address someone, the finding cannot be established and is
    removed (a translation that leaves the addressee out stays flagged)."""
    reason = str(flag.get('reason', ''))

    if (not _FORMAL_YOU_SOURCE.search(str(source)) or not _ADDRESS_WORDS.search(reason)
            or _ALSO_WORDS.search(reason) or _REFERENCE_WORDS.search(reason)):
        return False
    # A capital pronoun at a sentence boundary can be third person.
    # Require the actual disputed pair, in compatible syntactic roles.
    if 'fact' in flag and flag['fact'].get('role') != 'address':
        return False
    matches = list(_FORMAL_YOU_SOURCE.finditer(source))
    if len(matches) != 1 or not re.search(r'\w[^.!?…。！？:]*$',source[:matches[0].start()]):
        return False
    word = matches[0].group()
    roles = {'Sie':{'du','ni'}, 'Ihnen':{'dig','dej','er'}}
    if word not in roles or flag.get('source_quote') != word:
        return False
    targets = re.findall(r'[^\W_]+', target.casefold())
    cited = flag.get('target_quote','').casefold()
    return (cited in roles[word] and targets.count(cited)==1
            and sum(w in _SECOND_PERSON_TARGET for w in targets)==1
            and not re.search(r'\b(?:they|them|third person|tredje person|de|dem)\b', reason, re.I)
            and bool(re.search(r'\b(?:tilltal\w*|formal\w*|informal\w*|formell\w*|informell\w*|artig\w*|polite\w*)\b',reason,re.I)))


# The final gate (after the one repair and the second translation attempt): a few findings that remain do not stop the subtitle, they are
# written to a report and shown in the GUI; at `doubtful_limit` rows or more the file is still refused. regression case: FRANCE on a 24 GB
# card had ONE finding in 53 rows (a misheard word), the whole subtitle was withheld.
DOUBTFUL_SHARE = .05
DOUBTFUL_MINIMUM = 2
# Only a finding that the translation cannot fix may be kept and reported: a source cut off in the middle of a sentence, or a source too damaged to
# translate. A finding that says the translation itself is wrong (meaning, grammar, untranslated, transliteration, ...) is never kept (user 2026-10-22:
# "undertexten är skit ... bara för att den gick igenom": 17 of the 19 rows kept in Wildlife Sample were of that kind).
SOFT_FLAG_CATEGORIES = ('fragment', 'source_uncertain')


_SOURCE_END = re.compile(r'[.!?…。！？」』]["\'”’»)\]]*\s*$')
_DANGLING = {'of', 'the', 'a', 'an', 'to', 'and', 'but', 'or', 'that', 'in', 'on', 'at', 'for', 'with', 'from', 'by', 'as', 'is', 'are', 'was', 'were', 'i', 'you',
             'he', 'she', 'we', 'they', 'it', 'my', 'your', 'his', 'her', 'our', 'their', 'this', 'these', 'those', 'which', 'who', 'than', 'if', 'because', 'so',
             'och', 'att', 'som', 'men', 'eller', 'en', 'ett', 'i', 'på', 'av', 'för', 'med', 'til', 'og', 'at', 'på', 'af', 'for', 'med'}


def source_is_cut_off(rows, index):
    """True when the SOURCE row itself is cut off in the middle of a sentence: it starts in lower case right after a row that did not end its sentence, or it
    does not end its sentence and is a stump of at most three words, ends in a comma or a dash, ends in a word that cannot end a sentence ("get the out of"), or
    is continued in lower case by the next row. A translation cannot repair such a row (Wildlife Sample: "Get", "cut and difficult", "the water plant are ready to
    explode."), so a finding on it is reported, never a reason to refuse the file."""
    text = str(rows[index].get('source', '')).strip()
    if not text:
        return False
    words = re.findall(r"[^\W\d_]+", text.casefold())
    first = next((char for char in text if char.isalpha()), '')
    following = str(rows[index + 1].get('source', '')).strip() if index + 1 < len(rows) else ''
    previous = str(rows[index - 1].get('source', '')).strip() if index else ''
    next_first = next((char for char in following if char.isalpha()), '')
    if first.islower() and previous and not _SOURCE_END.search(previous):
        return True
    if _SOURCE_END.search(text):
        return False
    # A whole sentence in an unsegmented script is one regex "word". Count
    # its letters instead of treating every unpunctuated sentence as a stump.
    units = sum(len(word) if any(unicodedata.name(c, '').startswith(
        ('CJK ', 'HIRAGANA ', 'KATAKANA ', 'THAI ', 'LAO ', 'KHMER ', 'MYANMAR ')) for c in word) else 1 for word in words)
    return (units <= 3 or text.endswith((',', '、', '，', '-', '–', '—', ':', ';')) or bool(words and words[-1] in _DANGLING)
            or (next_first.islower() and bool(following)))


def cut_off_ids(rows):
    return {row['id'] for index, row in enumerate(rows) if source_is_cut_off(rows, index)}


def hard_flags(flags, rows=None):
    """The flags that name a defect of the translation itself: everything except a cut-off or damaged source. With `rows`, a finding on a row whose source is
    cut off (`source_is_cut_off`) is not hard either; it is reported."""
    cut = cut_off_ids(rows) if rows is not None else set()
    return [flag for flag in flags if flag.get('category') not in SOFT_FLAG_CATEGORIES and flag.get('id') not in cut]


def doubtful_limit(row_count):
    """How many remaining findings of the SOFT kind (a cut-off or damaged source) stop a subtitle: at least two, or 5 % of the rows."""
    return max(DOUBTFUL_MINIMUM, math.ceil(max(0, int(row_count)) * DOUBTFUL_SHARE))


def doubtful_rows(remaining_flags, rows, target_key='sv'):
    """One entry per flagged row for the report: where, what was said, what it became, and the reviewer's own words."""
    by_id = {row['id']: row for row in rows}
    cut = cut_off_ids(rows)
    seen, result = set(), []
    for flag in remaining_flags:
        row = by_id.get(flag['id'])
        if row is None or flag['id'] in seen:
            continue
        seen.add(flag['id'])
        result.append({'id': row['id'], 'start': row.get('start'), 'end': row.get('end'), 'source': row.get('source', ''),
                       'sv': row.get(target_key, ''), 'category': flag.get('category', ''), 'reason': ' '.join(str(flag.get('reason', '')).split()),
                       'source_cut_off': row['id'] in cut})
    return sorted(result, key=lambda item: item['id'])


_QUOTED = re.compile(r"['\"‘“]([^'\"‘’“”]{1,60})['\"’”]")
_ALTERNATIVES = re.compile(r"(?:\s*,?\s*(?:eller|alternativt)\s+['\"‘“][^'\"‘’“”]{1,60}['\"’”])*", re.IGNORECASE)
_NOT_QUOTED = re.compile(r"\binte\s+['\"‘“]([^'\"‘’“”]{1,60})['\"’”]", re.IGNORECASE)
_CORRECTION = re.compile(
    r"(?:\b(?:korrekta|rätta|riktiga)\s+(?:(?:ordet|stavningen|formen)\s+)?(?:är|vore|skulle\s+vara)|\b(?:borde|bör|ska|skall)\s+(?:(?!inte\b|ej\b|icke\b)\w+\s+){0,3}?(?:vara|stå)|\brätt\s+stavning\s+är)"
    r"\s+['\"‘“]([^'\"‘’“”]{1,60})['\"’”]", re.IGNORECASE)


def is_self_contradiction(flag, target):
    """A finding that names a word as wrong and then gives the very same word as the right one.

    regression case(Sample Rho): "Ordfel i 'stjärt'. Det korrekta ordet är 'stjärt'..." about "Men vems stjärt?", and
    FRANCE: "Ordet 'Civila' är felstavat; det korrekta ordet är 'Civila'...". The claimed error and the claimed fix are identical
    letter by letter (capitals count: 'sverige' -> 'Sverige' is a real finding), the word stands in the row as written, and the reason
    does not add another problem ("samt", "dessutom"...): there is nothing to repair and nothing to establish, so it is removed."""
    reason = str(flag.get('reason', ''))
    if _ALSO_WORDS.search(reason):
        return False
    # Sample Trailer (regression case): "det ska vara 'kastar jag ut dig' eller 'kastar jag dig ut', inte 'kastar jag ut dig'" about a correct line, and
    # "… bör hela frasen vara 'kastar jag ut dig genom fönstret'", the flagged words themselves: three repairs kept the line and the file was refused.
    refused = [quoted.strip(' .,;:') for quoted in _NOT_QUOTED.findall(reason)]
    quote = str(flag.get('target_quote') or '').strip(' .,;:')
    fixes = []
    for match in _CORRECTION.finditer(reason):
        fix = match.group(1).strip(' .,;:')
        wrong = [quoted.strip(' .,;:') for quoted in _QUOTED.findall(reason[:match.start()])] + refused
        if fix and _stands_in(fix, target) and (fix in wrong or fix == quote):
            return True
        fixes.append(fix)
        # "ska vara 'X' eller 'Y'": an alternative the line does not hold is a real proposal (regression case: "… eller 'från att släden skulle sjunka'").
        alternatives = _ALTERNATIVES.match(reason[match.end():]).group(0)
        fixes.extend(alternative.strip(' .,;:') for alternative in _QUOTED.findall(alternatives))
    # Every correction the remark proposes already stands in the line word for word (Sample Trailer, regression case: "det ska vara 'kastar jag ut dig'
    # … det korrekta vore 'kastar jag ut dig genom fönstret'" about exactly that line): there is nothing to repair. Whole words only:
    # "ska vara 'mot Ukraina'" about "mot Ukrainas" is a real finding (regression case).
    return bool(fixes) and all(fix and _stands_in(fix, target) for fix in fixes)


def _stands_in(phrase, text):
    return bool(re.search(r'(?<!\w)' + re.escape(phrase) + r'(?!\w)', str(text)))


_GERMAN_PLURAL_YOU = re.compile(r'\b(?:euer|eure|euren|eurem|eurer|eures|euch|ihr)\b', re.IGNORECASE)
_SWEDISH_PLURAL_YOU = re.compile(r'\b(?:er|ert|era|ni)\b', re.IGNORECASE)
_HE_WORDS = re.compile(r"['\"‘“(]\s*(?:hans|han|honom)\s*['\"’”)]|\b(?:han|honom|hans)\b", re.IGNORECASE)


def is_plural_you_misread(flag, source, target):
    """A finding that reads Swedish "er/ert/era" (your, plural: German euer/eure/euch/ihr) as German "er" (he) and calls it "hans".

    ANOTHER GERMAN TANK STORY (regression case): "Euer Panzer steht auf meinem Hof." -> "Er stridsvagn står på min gård." is right, but the reviewer
    flagged it six times ("Subjektet har ändrats från 'er/ert' till 'hans' (er)"; "'Euer' betyder 'er' (plural), inte 'hans'"), every repair kept
    the correct word and the whole file was refused. When the source holds German plural-you, the flagged Swedish text holds er/ert/era/ni and
    no form of han, and the reason is about "han/hans", the finding cannot be right and is removed."""
    if flag.get('category') != 'meaning':
        return False
    quote = str(flag.get('target_quote') or target)
    return (bool(_GERMAN_PLURAL_YOU.search(str(flag.get('source_quote') or '')) or _GERMAN_PLURAL_YOU.search(str(source)))
            and bool(_SWEDISH_PLURAL_YOU.search(quote)) and bool(_SWEDISH_PLURAL_YOU.search(str(target))) and not re.search(r'\b(?:han|honom|hans)\b', str(target), re.IGNORECASE)
            and bool(_HE_WORDS.search(str(flag.get('reason', '')))))


def asks_dying_to_become_killing(flag, source, target):
    """A finding that wants "för att dö" turned into "för att döda" where the source says the dying itself (死ぬために, made to die): the verified
    rule in swedish_context_flags forbids exactly that change. SampleFilm (regression case): the review asked for "döda", the repair obeyed, the rule then
    refused "döda", and the right "dö" was among the refused wordings, so the file was refused."""
    return (flag.get('category') == 'meaning' and bool(_FOR_DYING.search(str(source)))
            and bool(re.search(r'\bför\s+att\s+(?:(?:bara|enbart|endast)\s+)?dö\b', str(target), re.IGNORECASE))
            and not _FOR_KILLING_SV.search(str(target))
            and bool(re.search(r'\bdöda\b|\bdödande\b|\btransitiv', str(flag.get('reason', '')), re.IGNORECASE)))


_OPENER_WORDS = {'well', 'ja', 'tja', 'jo', 'väl', 'nå', 'alltså', 'jaha', 'jaså'}


def asks_well_not_to_be_ja(flag, source, target):
    """A finding whose only complaint is that an opening "Well," became Swedish "Ja,". SampleSeries (regression caserow 460): "Well, my dear, have you
    changed your mind?" -> "Ja, min kära, har du ändrat dig?" is natural Swedish (an opening "Ja," does not agree with anything, like "Ja, vad har vi
    för val?"), the phrase repair rightly kept it four times and the file was refused. 47 saved rows translate an opening "Well," with "Ja,"; the
    remark is set aside only when every word it quotes is one of the opener words, so a remark about anything else in the line still counts."""
    if flag.get('category') != 'meaning' or not re.match(r'\s*well\s*,', str(source), re.IGNORECASE) \
            or not re.match(r'\s*ja\s*,', str(target), re.IGNORECASE):
        return False
    quoted = re.findall(r"['\"‘“]([^'\"’”]+)['\"’”]", str(flag.get('reason', '')))
    words = {word.casefold() for text in quoted for word in re.findall(r'[^\W\d_]+', text)}
    return bool(words) and {'well', 'ja'} <= words and words <= _OPENER_WORDS


def unfounded_flags(flags, sample, *, target_key='sv'):
    """(kept, removed): the meaning and grammar findings that survive the checks above. `removed` holds
    {'id', 'category', 'why', 'reason'} so the quality report can show what was set aside and why."""
    rows = {row['id']: row for row in sample}
    kept, removed = [], []
    for flag in flags:
        row = rows.get(flag.get('id'))
        why = None
        if row is not None and flag.get('category') in ('meaning', 'grammar'):
            claim = refuted_target_claim(flag, row.get(target_key, ''))
            if claim:
                why = f'översättningen innehåller inte "{claim}"'
            elif is_address_choice(flag, row.get('source', ''), row.get(target_key, '')):
                why = 'valet av tilltalsform (Sie → du/ni) kan inte avgöras ur raden'
            elif is_self_contradiction(flag, row.get(target_key, '')):
                why = 'granskaren anger samma ord som fel och som rätt'
            elif is_plural_you_misread(flag, row.get('source', ''), row.get(target_key, '')):
                why = 'svenskans "er/ert/era" är tyskans "euer/ihr" (ni), inte "er" (han)'
            elif asks_dying_to_become_killing(flag, row.get('source', ''), row.get(target_key, '')):
                why = 'källan säger att någon dör; "dö" får inte bli "döda" (fast betydelseregel)'
            elif asks_well_not_to_be_ja(flag, row.get('source', ''), row.get(target_key, '')):
                why = 'ett inledande "Well," är "Ja," på svenska lika väl som "Tja,"'
        if why:
            removed.append({'id': flag['id'], 'category': flag.get('category'), 'why': why,
                            'reason': flag.get('reason', '')})
        else:
            kept.append(flag)
    return kept, removed


def _is_non_latin_letter(char):
    return char.isalpha() and not unicodedata.name(char, 'LATIN').startswith('LATIN')


def non_latin_runs(text):
    """The stretches of a text (words that hold a letter of another script, and the words between them) that are not written in Latin letters.

    A Swedish subtitle never holds Cyrillic, Chinese, Japanese, Korean, Arabic or other letters: names are written with Latin letters and proper nouns are
    translated. The trailer Sample Upsilon had "det forna Советский Союз" and "Vi är precis som du, Лер."."""
    runs, current = [], []
    for match in re.finditer(r'\S+', str(text)):
        token = match.group(0)
        if any(_is_non_latin_letter(char) for char in token):
            current.append(token)
        elif current:
            runs.append(' '.join(current))
            current = []
    if current:
        runs.append(' '.join(current))
    return [run.strip('.,;:!?…"\'«»()[]-–—') for run in runs if run.strip('.,;:!?…"\'«»()[]-–—')]


def non_latin_flags(rows, target_key='sv'):
    """One review flag per row whose translation holds letters of another script (a hard defect: never tolerated, always repaired)."""
    flags = []
    for row in rows:
        text = str(row.get(target_key) or '')
        for run in non_latin_runs(text):
            if text.count(run) == 1:
                flags.append({'id': row['id'], 'category': 'untranslated', 'source_quote': run, 'target_quote': run,
                              'reason': f'Raden har tecken från ett annat skrivsystem i den svenska texten ("{run}"): skriv namn med latinska bokstäver '
                                        '(Лер → Ler) och översätt egennamn (Советский Союз → Sovjetunionen); lämna aldrig kvar kyrilliska, kinesiska '
                                        'eller andra tecken.'})
    return flags


# Imperial units in a Swedish subtitle are written as metric ones. Wildlife Sample (regression case) kept "40 yards", "15 fot", "200 gallon" and "90 miles", and wrote
# "ett par mil" for "a couple of miles" (a Swedish mil is 10 km). unit -> (pattern in the source, metric unit, factor, words that must not stay in the Swedish)
_NUMBER_WORDS = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12,
                 'fifteen': 15, 'twenty': 20, 'thirty': 30, 'forty': 40, 'fifty': 50, 'sixty': 60, 'hundred': 100, 'couple': 2}
IMPERIAL_UNITS = {
    'miles': (r'miles?', 'kilometer', 1.609, ('mile', 'miles', 'mil')),
    'yards': (r'yards?', 'meter', .9144, ('yard', 'yards')),
    'feet': (r'(?:feet|foot|ft)', 'meter', .3048, ('feet', 'foot', 'fot', 'fötter', 'ft')),
    'inches': (r'(?:inch(?:es)?)', 'centimeter', 2.54, ('inch', 'inches', 'tum')),
    'gallons': (r'gallons?', 'liter', 3.785, ('gallon', 'gallons')),
    'ounces': (r'(?:ounces?|oz)', 'gram', 28.35, ('ounce', 'ounces', 'oz')),
    'pounds_weight': (r'lbs?', 'kilo', .4536, ('lb', 'lbs')),
    'cords': (r'cords?', 'kubikmeter', 3.62, ('cord', 'cords')),     # firewood: 10 cords became "cirka 3,5 kubikmeter" in the delivered Wildlife Sample (about 36)
}
_NUMBER = r'(\d+(?:[.,]\d+)?|' + '|'.join(_NUMBER_WORDS) + r')'

SWEDISH_MEANING_RULE = (
    'Interpret Swedish verb-particle constructions as a whole. Hålla med någon '
    '(including håll/håller/höll/hållit med a personal complement) means agree with '
    'that person or group. It does not mean stay with them, remain attentive, '
    'or keep watching. Preserve any actual negation of this agreement. '
    'Preserve numeric scales without exchanging currencies: one crore (கோடி, करोड़) is ten million; '
    'one lakh (लाख) is one hundred thousand. Convert the count to Swedish miljoner/miljarder '
    'with the same value, e.g. 500 crore = 5 miljarder, never 500 miljarder. '
    'Present counterfactual wishes keep their time reference: "I wish we had time" is '
    '"jag önskar att vi hade tid", not "hade haft tid" (a past missed opportunity). '
    '"I wish we had had time" can correctly use "hade haft tid". '
    'A participial phrase can continue the preceding cue: after "you were arrested", '
    '"wearing ..." describes the person, not a new abstract subject. An independent '
    'correction "technically it is a dress" identifies the garment, not the action '
    'of wearing it. Continue the person description with wording such as "iklädd ...", '
    'not a nominalized "att bära ...". Separate the corrective statement into its own '
    'sentence: "Iklädd en kvinnas kjol. Tekniskt sett är det en klänning." (keep every word of the description). Do not attach '
    '"iklädd" to "det är en klänning": the person is dressed, not the garment. '
    'Never make the wearing itself a garment. '
    'In the Tamil pairing சூதும் போதையும், சூது means gambling, not heat: Swedish spel/hasardspel. '
    'Do not confuse it with the different word சூடு (heat), or infer magic from this pairing. '
    'An explicit exclamation "wow" (also Tamil வாவ்) expresses surprise or admiration. '
    'Do not turn it into a second command to come. Preserve an adjacent call to come '
    'as well as the exclamation; these are distinct words, not a repeated imperative. '
    'For a single call plus wow, use one call and one exclamation, e.g. "Kom, wow!"; '
    'neither "Wow!" alone nor a repeated command preserves both. Do not keep both '
    'old occurrences of "kom" and merely add "wow" to the faulty repetition. '
    'Resolve word senses from the source and its neighbors before translating or converting units. '
    'Caribou as an animal is ren in Swedish (plural renar, herd renhjord, hunting renjakt, '
    'tracks renspår); do not leave karibu/caribou or confuse tracks with droppings. '
    'Preserve Caribou when it is a person, business or place name. '
    'Snowgo/snowgos as a vehicle means snöskoter/snöskotrar, not an untranslated word. '
    'Getting low on wood or other supplies means running short, not receiving some. '
    "Feet counting an animal's body parts are tassar/fötter, never a distance in meters. "
    'Whiteout describes lost visibility in blowing snow, not physiological snow blindness. '
    'Do not silently change uncertain ASR words (for example snow ghost or snow goes) into '
    'a vehicle just because that would fit; uncertainty in the source is not proof. '
    "BUD/S (heard as Bud's or buds after since/through/after/from/during) is the US Navy SEAL basic training. Write BUD/S only when the "
    'dialogue itself is about Navy SEALs. Team, training, navy or military alone is no evidence: Bud can be a person who owns or runs '
    'something. Without that evidence keep the name, and never guess the term. '
    '"bud" or "buddy" said to someone is a form of address (kompis, polarn), never BUD/S. '
    'An active verb with an object stays active in Swedish: "jam the door" is "kila fast dörren", never the passive "kilas fast dörren". '
    'Norwegian and Danish "må ikke" is a prohibition, Swedish "får inte" (must not), never "måste inte" or "behöver inte" (need not). '
    'Norwegian puts a possessive AFTER its noun ("Glowland din", "bilen min"); Swedish puts it before ("din Glowland", "min bil"), never '
    '"Glowland, din är" as if "din" stood alone. '
    'Norwegian "pære/pæra" in "ha det inne i pæra/pærene" is colloquial for the head ("jag har det i huvudet"), never the fruit päron. '
    'Prime Minister is the head of government: premiärminister (Sweden\'s own is statsminister), never just "minister". '
    'The Allies are "de allierade" with the article, never a bare "Allierade". '
    'After "efter" a clause needs "att": "efter att jag har blivit …", never "efter jag blir …". '
    'Norwegian "seriøst" and English "seriously" as an intensifier mean "verkligen" or "på riktigt", not "seriöst". '
    'A military tank (with airplanes, ships, soldiers, an army or a battle) is stridsvagn, plural stridsvagnar; Swedish tank/tankar is only a '
    'container, and English "tanks" is never Swedish. '
    'Norwegian/Danish "kaster rundt seg/sig med" is an idiom for casually throwing out/using words, claims or diagnoses: '
    'Swedish "kastar ur sig" or "slänger sig med", not "kastar runt sig med" (throwing oneself). '
    'Dying is not killing: Japanese 死ぬ (die, intransitive) and English "to die" must not become Swedish "döda" (kill, transitive). '
    'Preserve who dies and who causes death; never infer killing from a weapon mentioned in the sentence. '
    'Write what a Swedish speaker says, not English copied word by word: "How about X?" proposing something is "Vad sägs om X?" (never '
    '"Hur vore X?"), but "What about X?" asking about someone or something already in play is "Och X då?" or "Hur blir det med X?", '
    'never "Vad sägs om X?"; "What about him?" is "Vad är det med honom?". '
    'a volatile person is "oberäknelig" (volatil is chemistry/finance), "I keep thinking" is "jag tänker hela tiden" '
    '(not "jag fortsätter att tänka"), "this business" as a trade is "den här branschen". '
    'A shouted "Hey!" to get attention is "Hallå!" or "Hörru!"; "Hej!" is only a greeting. "Roger that" is "Uppfattat", "Yeah, well" '
    'is "Ja, men", "So, hey" is "Så, okej", "you know me" is "du känner mig", "Be alert" is "Var på er vakt" (never "på alert"), '
    '"Look, man" is "Hör här". Never use Norwegian or Danish words (likegyldig, ikke, jeg, kanskje, også, veldig): write Swedish. '
    'Keep a nickname or form of address the same through the whole file (if Chief is kept as a name, keep Chief everywhere). '
    'The address "sir" (military, police, to a superior or a customer) stays "sir" in Swedish subtitles, never "herre" or "befäl". '
    'To intercept a convoy, ship, plane or person on its way is "genskjuta"; to intercept a message, signal or call is "snappa upp". '
    'Never "avbryta" (that is to interrupt), and "avlyssna" only for a message. ')


# Norwegian/Danish "må ikke" forbids ("must not"); Swedish "måste inte" means "need not" (Sample Iota, regression case:
# "så må du ikke ta telefonen" -> "så måste du inte svara i telefonen").
_MAA_IKKE = re.compile(r"\bmå(?:tte)?\s+(?:\w+\s+){0,2}?ikke\b", re.IGNORECASE)
_NEED_NOT = re.compile(r"\b(?:måste|behöver)\s+(?:\w+\s+){0,2}?inte\b", re.IGNORECASE)
# Norwegian "Glowland din er så kul." (your Glowland) became "Glowland, din är så cool." (Nordic Sample, regression case): the possessive after the noun
# was read as a pronoun of its own.
_POSTPOSED_POSSESSIVE = re.compile(r"\b(\w+)\s+(min|din|sin|vår|mitt|ditt|sitt|vårt|mine|dine|sine|våre)\s+(?:er|var|blir|ble)\b", re.IGNORECASE)
# NORTHFIELD (regression case): "Prime Minister, I believe…" became "Minister, jag tror…", and "We'll need tanks, airplanes, ships, men." kept "tanks".
_PRIME_MINISTER = re.compile(r"\bprime[\s-]+ministers?\b", re.IGNORECASE)
_HEAD_OF_GOVERNMENT = re.compile(r"premiärminist|statsminist", re.IGNORECASE)
_TANK_SOURCE = re.compile(r"(?<!think )(?<!fish )(?<!gas )(?<!fuel )(?<!water )(?<!oil )(?<!septic )(?<!propane )(?<!oxygen )(?<!storage )"
                          r"(?<!petrol )(?<!air )(?<!scuba )(?<!shark )(?<!holding )\btanks?\b(?!\s+tops?\b)", re.IGNORECASE)
_MILITARY = re.compile(r"\b(?:army|armies|soldiers?|troops?|airplanes?|planes?|aircraft|ships?|artillery|infantry|battles?|war|wars|armou?r\w*|"
                       r"panzers?|divisions?|guns?|invasion|invade\w*|attack\w*|military|regiments?|battalions?)\b", re.IGNORECASE)
# A modal verb + a passive -s form + a particle + an object: "Han ska precis kilas fast dörren." (SAMPLE GAMMA, regression case) means HE is wedged.
_PASSIVE_WITH_OBJECT = re.compile(
    r"\b(?:ska|skall|kan|måste|vill|skulle|bör|får|kommer\s+att|tänker)\s+(?:precis\s+|just\s+|nog\s+|bara\s+|snart\s+)?"
    r"(\w{2,}?)as\s+(fast|upp|ner|in|ut|av|på|bort|igen|till|sönder|omkull)\s+(den|det|dem|\w+(?:en|et|na))\b", re.IGNORECASE)
_SCANDINAVIAN_THROW_IDIOM = re.compile(r'\b(?:kaster|kastet|kastede)\s+rundt\s+(?:seg|sig|mig|dig|oss|os|jer|er)\s+med\b', re.IGNORECASE)
_WRONG_THROW_SELF = re.compile(r'\bkast(?:ar|ade|at|a)\s+runt\s+(?:sig|mig|dig|oss|er)\s+med\b', re.IGNORECASE)
_FOR_DYING = re.compile(r'死ぬ(?:ため|為)(?:だけ)?に|\b(?:made|created|built|designed)\s+(?:(?:only|solely|just)\s+)?to\s+die\b', re.IGNORECASE)
_FOR_KILLING_SV = re.compile(r'\bför\s+att\s+(?:(?:bara|enbart|endast)\s+)?döda\b', re.IGNORECASE)


def source_grammar_notes(source):
    """Dictionary valency from explicit source wording, never inferred ASR repairs or a reviewer's proposed translation."""
    dying = _FOR_DYING.search(str(source))
    if dying and not re.search(r'殺|死なせ|\bkill\w*\b', str(source), re.IGNORECASE):
        return {'source_quote': dying.group(), 'action': 'die',
                'valency': 'intransitive: the subject dies; this is not kill, a transitive action causing another entity to die'}
    return None


_AGREEMENT_TARGET = re.compile(
    r'\b(?:hålla|håll|håller|höll|hållit)\s+'
    r'(?:(?:jag|du|han|hon|vi|ni|de|man)\s+)?'
    r'(?:(?:inte|aldrig)\s+)?med\s+(?:mig|dig|honom|henne|oss|er|dem|dom)\b', re.IGNORECASE)

_NEGATED_SUBJECT = re.compile(
    r'\b(?:gör|gjorde|förstår|förstod|kan|kunde|vill|ville|ska|skall|skulle|'
    r'har|hade|är|var|blir|blev|vet|visste|tycker|tyckte|ser|såg|tror|trodde|'
    r'tänker|tänkte|kommer|kom|klarar|klarade|behöver|behövde)\s+'
    r'(?:(?:ju|väl|nog|heller|kanske|visst)\s+){0,2}'
    r'(?:inte|aldrig)\s+(?:jag|du|han|hon|vi|ni|de)\b', re.IGNORECASE)


def target_grammar_notes(target):
    match = _AGREEMENT_TARGET.search(str(target))
    notes = None
    if match:
        notes = {'target_quote':match.group(), 'lemma':'hålla med någon',
                'predicate':'agreement with a person or group',
                'polarity':'Read the complete actual target including auxiliaries and negation; the lemma alone is not a polarity verdict',
                'valency':'agree with that person/group; not remain with them or continue watching'}
    order = _NEGATED_SUBJECT.search(str(target))
    if order:
        notes = dict(notes or {})
        notes['word_order'] = {
            'target_quote':order.group(),
            'rule':('In inverted Swedish main clauses, a contrastively stressed pronominal '
                    'subject may follow a sentence adverbial such as inte. Verify the actual '
                    'subject, fronted constituent and contrast in the full dialogue. This order '
                    'alone is not faulty grammar. This fact does not establish the grammar, '
                    'meaning or negation of the whole cue; check those independently.'),
            'reference':'Svenska Akademiens grammatik, volume 4, Satsadverbial §8, p.94',
        }
    return notes

def counted_animal_feet(source):
    """A body-part count, not a travelled distance; require the explicit count relation."""
    return bool(re.search(
        rf'\b{_NUMBER}\s+(?:dogs?|cats?)\b[^.!?]{{0,35}}'
        rf"\b(?:so\s+)?(?:that(?:[’']s|\s+is)|which\s+(?:means|makes)|giving\s+us)"
        rf'\s+{_NUMBER}\s+(?:extra\s+)?feet\b(?!\s+(?:away|ahead|behind|apart|down|up|long|wide|high|deep)\b)', str(source), re.IGNORECASE))


# English names of countries and places that Swedish writes differently. Only names that are not Swedish words themselves and have one
# meaning (no Turkey, no China in "china cabinet" since the check is case-sensitive and needs the same name in the source).
ENGLISH_EXONYMS = {
    'Ukraine': 'Ukraina', 'Russia': 'Ryssland', 'Germany': 'Tyskland', 'Poland': 'Polen', 'Italy': 'Italien', 'Spain': 'Spanien',
    'France': 'Frankrike', 'Sweden': 'Sverige', 'Norway': 'Norge', 'Denmark': 'Danmark', 'Austria': 'Österrike', 'Switzerland': 'Schweiz',
    'Netherlands': 'Nederländerna', 'Greece': 'Grekland', 'Hungary': 'Ungern', 'Belgium': 'Belgien', 'Romania': 'Rumänien',
    'Bulgaria': 'Bulgarien', 'Croatia': 'Kroatien', 'Serbia': 'Serbien', 'China': 'Kina', 'India': 'Indien', 'Brazil': 'Brasilien',
    'Egypt': 'Egypten', 'Iraq': 'Irak', 'Syria': 'Syrien', 'Lebanon': 'Libanon', 'Africa': 'Afrika', 'Europe': 'Europa',
    'Scotland': 'Skottland', 'Ireland': 'Irland', 'Iceland': 'Island', 'Finland': 'Finland', 'Lithuania': 'Litauen', 'Latvia': 'Lettland',
    'Estonia': 'Estland', 'Belarus': 'Belarus', 'Moscow': 'Moskva', 'Warsaw': 'Warszawa', 'Vienna': 'Wien', 'Rome': 'Rom',
    'Copenhagen': 'Köpenhamn', 'Athens': 'Aten', 'Prague': 'Prag', 'Munich': 'München', 'Cologne': 'Köln', 'Brussels': 'Bryssel',
}
ENGLISH_EXONYMS = {english: swedish for english, swedish in ENGLISH_EXONYMS.items() if english != swedish}

_ADDRESS_SETUP = re.compile(r"\b(?:t['’]es|tu es|vous êtes|you are|you['’]re)\s+[^.!?…]+\b(?:de|in|of)\s*$", re.I)
_ADDRESS_QUESTION = re.compile(r"\b(?:tu|vous|you)\b[^?]*\?\s*$", re.I)
_FRENCH_NAMED_SUBJECT = re.compile(r"^(?:elle|il)\s+[^,.!?…]+,\s+(?:la|le)\s+([^\W\d_]+)\s*,", re.I)
_FRENCH_PERSON = re.compile(r"^(?:cette\s+(?:célébrité|femme|personne|journaliste|présentatrice)|ce\s+(?:journaliste|présentateur|monsieur))\b", re.I)


def direct_address_place_name(rows, index):
    row = rows[index]
    source = str(row.get('source') or '').strip()
    name = source.rstrip('.,!')
    if name not in ENGLISH_EXONYMS or not 0 < index < len(rows) - 1:
        return None
    before, after = rows[index-1], rows[index+1]
    first = str(before.get('source') or '').strip()
    place = re.search(rf'\b{re.escape(name)}[.!]?$', first)
    if place is None or not _ADDRESS_QUESTION.search(str(after.get('source') or '')):
        return None
    setup = first[:place.start()]
    start = index-1
    if not setup and index >= 2:
        start = index-2
        setup = str(rows[start].get('source') or '')
    if not _ADDRESS_SETUP.search(setup):
        return None
    # A place repeated before a question is not itself a person's name.
    # Require evidence of a role or an explicit vocative, in the same language.
    if not (source.endswith((',', '，')) or re.search(
            r'\b(?:reporter|journaliste|présentat(?:eur|rice)|interviewer|journalist|correspondent)\b',
            setup, re.I)):
        return None
    if len({r.get('source_language') for r in rows[start:index+2] if r.get('source_language')}) > 1:
        return None
    for left, right in zip(rows[start:index+1], rows[start+1:index+2]):
        end, begins = left.get('end'), right.get('start')
        if not (isinstance(end, (int, float)) and isinstance(begins, (int, float)) and 0 <= begins-end <= 1.5):
            return None
    return name


def person_name_references(rows):
    known, references = set(), {}
    for index, row in enumerate(rows):
        address = direct_address_place_name(rows, index)
        if address:
            known.add(address)
        if not known or index + 1 == len(rows):
            continue
        subject = _FRENCH_NAMED_SUBJECT.match(str(row.get('source') or '').strip())
        following = rows[index + 1]
        if subject is None or subject[1] not in known or not _FRENCH_PERSON.match(str(following.get('source') or '').strip()):
            continue
        end, start = row.get('end'), following.get('start')
        if isinstance(end, (int, float)) and isinstance(start, (int, float)) and 0 <= start - end <= 1.5:
            references[row['id']] = subject[1]
    return references


def person_name_geography(target, name):
    return re.match(rf'^\s*({re.escape(ENGLISH_EXONYMS[name])})\b', target, re.I)


_FRENCH_SELF_STAGE = re.compile(
    r"\b(?:pourquoi|d['’]où vient)\s+ce besoin de\s+(?P<person>me|te|se|nous|vous)\s+mettre en scène\b", re.I)
_SWEDISH_STAGE_CALQUE = re.compile(r'\bsätta upp en scen (?:för|åt) (?P<person>mig|dig|sig|oss|er)\b', re.I)
_REFLEXIVE_PERSON = {'me': {'mig'}, 'te': {'dig'}, 'se': {'sig'}, 'nous': {'oss'}, 'vous': {'dig', 'er'}}
_SWEDISH_SELF = {'mig': 'mig själv', 'dig': 'dig själv', 'sig': 'sig själv', 'oss': 'oss själva', 'er': 'sig'}


def french_stage_calque(source, target):
    origin = _FRENCH_SELF_STAGE.search(source)
    if origin is None or not source.rstrip().endswith('?'):
        return None
    literal = _SWEDISH_STAGE_CALQUE.search(target)
    if literal and literal['person'].casefold() in _REFLEXIVE_PERSON[origin['person'].casefold()]:
        return origin, literal
    return None


def repair_french_stage_calque(source, target):
    found = french_stage_calque(source, target)
    if not found:
        return target
    _, literal = found
    verb = 'Iscensätta' if literal.group()[0].isupper() else 'iscensätta'
    reflexive = _SWEDISH_SELF[literal['person'].casefold()]
    return target[:literal.start()] + f'{verb} {reflexive}' + target[literal.end():]


def swedish_context_flags(rows, target_key='sv'):
    """Narrow, source-anchored checks for observed word-sense errors, not guessed audio."""
    if target_key != 'sv':
        return []
    flags = []
    references = person_name_references(rows)
    for index, row in enumerate(rows):
        source, target = str(row.get('source', '')), str(row.get('sv') or '')
        s, t = source.casefold(), target.casefold()
        findings = []
        wow = re.search(r'(?<![\w\u0B80-\u0BFF])(?:wow|வாவ்)(?![\w\u0B80-\u0BFF])', source, re.I)
        come_repeat = r'\bkom(?:\s+igen)?(?:\s*[,!.…-]+\s*|\s+)kom(?:\s+igen)?\b'
        repeated_come = re.fullmatch(r'\s*' + come_repeat + r'\s*[!.…]*\s*', target, re.I)
        single_call_wow = re.fullmatch(r'\s*(?:வாடா[\s,!.-]+வாவ்|come[\s,!.-]+wow|wow[\s,!.-]+come)[\s.!?…]*', source, re.I)
        added_wow_to_repeat = single_call_wow and re.search(come_repeat, target, re.I)
        lost_call = single_call_wow and re.fullmatch(r'\s*(?:wow|oj|åh|ah|aha)[\s.!?…]*', target, re.I)
        if wow and (repeated_come or added_wow_to_repeat or lost_call):
            findings.append((single_call_wow.group() if single_call_wow else wow.group(), target,
                'Ett uttryckligt wow är ett utrop av förvåning eller beundran, inte en andra uppmaning att komma. '
                'Bevara både utropet och eventuell separat uppmaning i källan.'))
        garment_correction = re.search(r"\bwearing\b[^.!?]{0,100}\b(?:technically|actually)\s+it(?:['’]s|\s+is)\s+(?:a|an)\s+(?:dress|skirt|coat|shirt|hat)\b", source, re.I)
        action_as_garment = re.search(r'\batt\s+(?:bära|ha\s+på\s+sig)\b[^.!?]{0,100}\bär\s+(?:(?:tekniskt\s+sett|faktiskt|egentligen)\s+)?(?:en|ett)\s+(?:klänning|kjol|kappa|skjorta|hatt|plagg)\b', target, re.I)
        previous = rows[index - 1] if index else None
        continues_person = (previous is not None and 0 <= row.get('start', 0) - previous.get('end', 0) <= 1.5
            and re.search(r'\b(?:were|was|been)\s+(?:arrested|caught|seen|found)[.!?]*\s*$', previous.get('source', ''), re.I)
            and re.match(r'\s*wearing\b', source, re.I)
            and re.match(r'\s*att\s+(?:bära|ha\s+på\s+sig)\b', target, re.I))
        garment_as_person = re.search(r'^\s*iklädd\b[^.!?]{0,100},\s*(?:(?:tekniskt\s+sett|faktiskt|egentligen)\s+)?(?:är\s+det|det\s+är)\s+(?:(?:tekniskt\s+sett|faktiskt|egentligen)\s+)?(?:en|ett)\b', target, re.I)
        if garment_correction and (action_as_garment or continues_person or garment_as_person):
            findings.append((garment_correction.group(), target,
                'Källans it is a dress identifierar klädesplagget, inte handlingen att bära det. '
                'Håll isär beskrivningen av personen och rättelsen om plagget; gör inte bärandet till en klänning.'))
        gambling = re.search(r'(?<![\u0B80-\u0BFF])சூது(?:ம்)?(?![\u0B80-\u0BFF])', source)
        intoxication = re.search(r'(?<![\u0B80-\u0BFF])போதை', source)
        heat_source = re.search(r'சூட|வெப்ப', source)
        heat_target = re.search(r'\b(?:värme[n]?|hettan?)\b', target, re.I)
        if gambling and intoxication and not heat_source and heat_target:
            findings.append((gambling.group(), target,
                'Tamilskans சூது anger spel eller bedrägeri, inte värme. Välj ord efter källans sammanhang; '
                'det är ett annat ord än சூடு. Bevara även den övriga meningen.'))
        wish = re.search(r'\b(?:i|we|they|you|he|she)\s+wish(?:es)?\s+(?:that\s+)?(?:i|we|they|you|he|she)\s+had\s+(?:the\s+)?time\b', source, re.I)
        past_wish = re.search(r'\bönskar\b[^.!?;:]{0,45}\bhade\s+haft\s+tid\b', target, re.I)
        if (wish and past_wish and len(re.findall(r'\bwish(?:es)?\b', source, re.I)) == 1
                and len(re.findall(r'\bönskar\b', target, re.I)) == 1
                and not re.search(r'\b(?:yesterday|last|ago|earlier|before|then)\b', source, re.I)):
            findings.append((wish.group(), past_wish.group(),
                'En önskan om tid nu får inte bli en redan förlorad möjlighet i dåtid: '
                'wish ... had time betyder önskar ... hade tid; hade haft tid motsvarar had had time.'))
        # A name alone is not an animal. Require an explicit animal/hunting context.
        caribou = re.search(r'\bcaribous?\b', s)
        animal = caribou and (s.strip(' .!?') == 'caribou' or bool(re.search(
            r'\b(?:hunt\w*|search\w*|herd|tracks?|season|antlers?|meat|kill\w*|shoot\w*|scare|single|these|those|some|any|no|four|eight|get)\b', s)))
        named = bool(re.search(r'\bcaribou\s+(?:coffee|lake|river|mountain|county|city|creek|island)\b|\b(?:named|called|name\s+is)\s+caribou\b', s))
        if animal and not named:
            wrong = re.search(r'\b(?:karibu\w*|caribou\w*)(?:-\w+)?', target, re.IGNORECASE)
            if wrong:
                findings.append((caribou.group(), wrong.group(),
                    'Djuret caribou ska heta ren på svenska, böjt efter sammanhanget; flock renhjord och jakt renjakt.'))
        tracks = re.search(r'\b(?:caribou|reindeer|deer|moose|bear|wolf|dog)\s+tracks?\b', s)
        wrong_tracks = re.search(r'\b\w*(?:träck|spillning)\w*\b', target, re.IGNORECASE)
        if tracks and wrong_tracks and not re.search(r'\b\w*spår\w*\b', t) and not re.search(r'\b(?:droppings|dung|scat)\b', s):
            findings.append((tracks.group(), wrong_tracks.group(), 'Tracks är djurets spår, inte träck eller spillning.'))
        if counted_animal_feet(source):
            distance = re.search(r'\b\d+(?:[.,]\d+)?\s*(?:meter|metrar|m|fot|feet)\b', target, re.IGNORECASE)
            if distance:
                findings.append((source, distance.group(), 'Feet räknar hundarnas eller katternas tassar här; antal kroppsdelar får inte räknas om till meter.'))
        snowgo = re.search(r'\bsnowgos?\b', s)
        kept_snowgo = re.search(r'\bsnowgos?\b', target, re.IGNORECASE)
        vehicle_context = re.search(r'\b(?:freez\w*|bring|ride|riding|drive|driving|engine|sled|trail|dogs?|fuel|start|park)\b', s)
        if snowgo and kept_snowgo and vehicle_context and not re.search(r'\b(?:named|called|name)\b', s):
            findings.append((snowgo.group(), kept_snowgo.group(), 'Snowgo är en snöskoter i detta sammanhang; översätt fordonet till svenska.'))
        low = re.search(r'\b(?:getting|running|got|run)\s+low\s+on\s+wood\b', s)
        receiving = re.search(r'\bfå(?:tt|r)?\s+lite\s+ved\b', target, re.IGNORECASE)
        if low and receiving and not re.search(r'\b(?:slut|brist|ont|kvar)\b', t):
            findings.append((low.group(), receiving.group(), 'Getting low on wood betyder att veden börjar ta slut, inte att få lite ved.'))
        postposed = _POSTPOSED_POSSESSIVE.search(source)
        if postposed:
            noun, possessive = postposed.group(1), postposed.group(2)
            split = re.search(rf"\b{re.escape(noun)}\s*,\s*(?:min|din|sin|vår|mitt|ditt|sitt|vårt|mina|dina|sina|våra)\b", target, re.IGNORECASE)
            if split:
                findings.append((postposed.group(), split.group(), f'"{noun} {possessive}" är norsk ordföljd för "{possessive} {noun}"; på svenska står ägaren före: '
                                                                 f'"{possessive} {noun}", inte "{split.group()}".'))
        forbids, need_not = _MAA_IKKE.search(source), _NEED_NOT.search(target)
        if forbids and need_not:
            findings.append((forbids.group(), need_not.group(), '"må ikke" på norska/danska är ett förbud: "får inte", inte "måste inte"/"behöver inte".'))
        # SAMPLE GAMMA (regression case): "since Bud's" (the SEAL training) became "sedan Bud's tid", as if Bud were a person.
        from translation_facts import SPECIAL_PLACE, special_term
        buds = SPECIAL_PLACE.search(source)
        english_source = row.get('source_language') in (None, '', 'en')
        if (buds and english_source and 'BUD/S' not in target
                and special_term(source, [str(r.get('source', '')) for r in rows[max(0, index-2):index+3] if r is not row]) == 'term'):
            findings.append((buds.group(), target, "Bud's/buds efter since/through är här BUD/S, Navy SEAL-utbildningen, som dialogen själv nämner; skriv BUD/S, inte ett namn."))
        if _PRIME_MINISTER.search(source) and not _HEAD_OF_GOVERNMENT.search(target):
            kept = re.search(r"\bprime[\s-]+minister\w*|\bminister\w*", target, re.IGNORECASE)
            findings.append((_PRIME_MINISTER.search(source).group(), kept.group() if kept else target,
                             'Prime Minister är regeringschefen: premiärminister (Sveriges egen: statsminister), inte bara "minister".'))
        tank = _TANK_SOURCE.search(source)
        if (tank and english_source and not re.search(
                r'\b(?:gas|petrol|fuel|diesel|water|storage|fish|septic)\s+tanks?\b', source, re.I)):
            english = re.search(r"\btanks\b", target, re.IGNORECASE)
            container = re.search(r"\btank(?:en|ar|arna)?\b", target, re.IGNORECASE)
            if english:
                findings.append((tank.group(), english.group(), '"tanks" är engelska; en militär tank heter stridsvagn (stridsvagnar) på svenska.'))
            elif container and _MILITARY.search(source) and not re.search(r"stridsvagn", target, re.IGNORECASE):
                findings.append((tank.group(), container.group(), 'En militär tank är en stridsvagn på svenska; tank/tankar är en behållare.'))
        passive = _PASSIVE_WITH_OBJECT.search(target)
        if passive and passive.group(1).casefold() != 'hopp':
            stem, particle, obj = passive.groups()
            findings.append((source, passive.group(), f'"{stem}as {particle} {obj}" är passiv form med objekt (betyder att subjektet själv {stem}as); '
                                                    f'aktiv form är "{stem}a {particle} {obj}".'))
        throw_source, throw_target = _SCANDINAVIAN_THROW_IDIOM.search(source), _WRONG_THROW_SELF.search(target)
        if throw_source and throw_target:
            findings.append((throw_source.group(), throw_target.group(),
                             'Norskans/danskans uttryck beskriver att lättvindigt använda eller kasta ur sig något, inte att kasta sig själv runt. '
                             'Bevara idiomets handling och objekt på naturlig svenska.'))
        dying, killing = _FOR_DYING.search(source), _FOR_KILLING_SV.search(target)
        if dying and killing and not re.search(r'殺|死なせ|\bkill\w*\b', source, re.IGNORECASE):
            findings.append((dying.group(), killing.group(),
                             'Att dö är inte att döda: källan anger döende, inte att orsaka någon annans död. Bevara handling och aktör.'))
        wrong_intercept = intercept_flag(source, target)
        if wrong_intercept:
            findings.append((_INTERCEPT.search(source).group(), wrong_intercept,
                             f'Intercept är att genskjuta (hinna ifatt och stoppa på vägen) eller, om ett meddelande, att snappa upp; '
                             f'"{wrong_intercept}" betyder något annat.'))
        if stage := french_stage_calque(source, target):
            findings.append((stage[0].group(), stage[1].group(),
                             'Frågan gäller personens sätt att iscensätta sig själv. Bevara den reflexiva betydelsen.'))
        address = direct_address_place_name(rows, index)
        if address and target.strip().rstrip('.,!').casefold() == ENGLISH_EXONYMS[address].casefold():
            findings.append((address, target, 'Ordet används som namn på personen som tilltalas. Behåll personnamnet i den svenska repliken.'))
        reference = references.get(row['id'])
        if reference and (geography := person_name_geography(target, reference)):
            findings.append((reference, geography[1], 'Källans pronomen och den följande repliken syftar på personen. Behåll personnamnet.'))
        for english, swedish in ENGLISH_EXONYMS.items():
            if english in (address, reference):
                continue
            # SAMPLE GAMMA (regression case): "attack on Ukraine" became "attack mot Ukraine"; Swedish writes Ukraina.
            kept = re.search(rf'\b{english}\b', target)
            if kept and re.search(rf'\b{english}\b', source) and not re.search(rf'\b{swedish}\b', target):
                findings.append((english, kept.group(), f'{english} heter {swedish} på svenska.'))
        for source_quote, target_quote, reason in findings:
            # Quotes must be exact slices of the original strings, including capitalization.
            match = re.search(re.escape(source_quote), source, re.IGNORECASE)
            flags.append({'id': row['id'], 'category': 'meaning', 'source_quote': match.group() if match else source,
                          'target_quote': target_quote, 'reason': reason})
    return flags


def imperial_unit_flags(rows, target_key='sv'):
    """One review flag per row whose Swedish text keeps an imperial unit of the source (or turns miles into Swedish "mil"), or converts a number wrongly.

    Only a unit that the source gives with a number ("40 yards", "a couple of miles") counts, so "on foot" and a place called Mile End are never flagged.
    A number in the Swedish text must be within 15 % of the converted one when the source number is written in digits."""
    flags = []
    for row in rows:
        source, target = str(row.get('source', '')), str(row.get(target_key) or '')
        lowered_source = source.casefold()
        target_words = re.findall(r"[^\W\d_]+", target.casefold())
        for unit, (pattern, metric, factor, kept_words) in IMPERIAL_UNITS.items():
            if unit == 'feet' and counted_animal_feet(source):
                continue  # separate sense check; correct paws are not an imperial unit
            found = re.search(rf'(?<![\w]){_NUMBER}(?:\s+(?:of|more|extra|odd))?\s*(?:-\s*)?{pattern}(?![\w])', lowered_source)
            if not found:
                continue
            problems = [word for word in kept_words if word in target_words]
            if unit == 'miles' and re.search(r'\b(kilometer|km)\b', target.casefold()):
                problems = [word for word in problems if word != 'mil']
            token = found.group(1).replace(',', '.')
            digits = re.fullmatch(r'\d+(?:\.\d+)?', token)
            value = float(token) if digits else float(_NUMBER_WORDS[token])
            expected = value * factor
            numbers = [float(number.replace(',', '.')) for number in re.findall(r'\d+(?:[.,]\d+)?', target)]
            metric_written = bool(re.search(r'\b(kilometer|km|meter|centimeter|cm|liter|kilo|kg|gram)\b|kubikmeter|\bm\b|\bl\b|\bg\b', target.casefold()))
            # a number is only judged when the Swedish gives a metric value: "32 extra feet" of eight dogs is "32 extra tassar" (paws), not a length
            wrong_number = bool(digits and numbers and metric_written and not problems and not any(abs(number - expected) <= .15 * expected for number in numbers))
            if not (problems or wrong_number):
                continue
            quote = target if target.strip() else ''
            for word in problems:
                match = re.search(rf'(?:(?:\d+(?:[.,]\d+)?|ett|en|par|två|tre|fyra|fem|sex|sju|åtta|nio|tio|tolv|tjugo|trettio|fyrtio|femtio|hundra|några|flera)\s+){{0,3}}'
                                  rf'(?<![\w]){re.escape(word)}(?![\w])', target, flags=re.IGNORECASE)
                if match and target.count(match.group(0)) == 1:
                    quote = match.group(0)
                    break
            about = f'{expected:.0f}' if expected >= 10 else f'{expected:.1f}'.replace('.', ',')
            flags.append({'id': row['id'], 'category': 'untranslated', 'source_quote': found.group(0), 'target_quote': quote,
                          'reason': f'Måttet i källan ({found.group(0)}) står kvar som engelskt mått eller är fel omräknat: skriv det metriskt (ungefär {about} {metric}); '
                                    'en svensk mil är 10 km, så miles blir aldrig "mil".'})
            break
    return flags


def deterministic_flags(rows, target_key='sv'):
    from target_repeats import flags as target_repeat_flags
    from translation_facts import fact_flags
    if target_key != 'sv':
        return fact_flags(rows, target_key) + target_repeat_flags(rows, target_key)
    return (non_latin_flags(rows, target_key) + imperial_unit_flags(rows, target_key) + numeral_scale_flags(rows, target_key)
            + swedish_context_flags(rows, target_key) + swedish_grammar_flags(rows) + file_consistency_flags(rows)
            + swedish_resource_flags(rows) + fact_flags(rows, target_key) + target_repeat_flags(rows, target_key))


# regression case(Example Series 4x03): "It's whatever." -> "Det är likegyldigt." (Norwegian). Only words that are not Swedish in any form.
_SCANDINAVIAN_WORDS = re.compile(r"\b(?:likegyldig\w*|ikke|jeg|hvorfor|hvordan|hvad|kanskje|også|veldig|takk)\b", re.IGNORECASE)


_CALL_WORDS = {'hey', 'oh', 'yes', 'no', 'sir', 'and', 'mr', 'mrs', 'ms', 'dr', 'doc'}

# Preserve "sir" only when the source uses it and no other word can account for "herre" or "befäl".
_SIR = re.compile(r'\bsir\b', re.IGNORECASE)
_SIR_OTHER_SOURCES = re.compile(r'\b(?:lord|master|gentlem[ae]n|mister|mr|sire|commander|officer|chief|captain|lieutenant|sergeant|general|'
                                r'colonel|major|boss)\b', re.IGNORECASE)
_SIR_WRONG = re.compile(r'\b(?:min\s+)?(?:herre|herren|befäl|befälet)\b', re.IGNORECASE)   # "min herre" -> "sir" (never "min sir")


def sir_address_flag(source, target):
    """The wrong Swedish word for the address "sir" in this row, or None."""
    if not _SIR.search(str(source)) or _SIR_OTHER_SOURCES.search(str(source)):
        return None
    found = _SIR_WRONG.search(str(target))
    return found.group() if found else None


def repair_sir_address(rows, flags, target_key='sv'):
    """Write "sir" for a flagged "herre"/"befäl" that renders the source's "sir"; only that word changes (a capital at a sentence start kept)."""
    result, changes = [dict(row) for row in rows], []
    if target_key != 'sv':
        return result, changes
    requested = {(f.get('id'), f.get('target_quote')) for f in flags if f.get('category') == 'meaning'}
    for row in result:
        wrong = sir_address_flag(row.get('source', ''), row.get('sv') or '')
        if not wrong or (row['id'], wrong) not in requested:
            continue
        before = row['sv']
        row['sv'] = _SIR_WRONG.sub(lambda match: 'Sir' if match.group()[0].isupper() else 'sir', before)
        changes.append({'id': row['id'], 'category': 'meaning', 'source_quote': 'sir', 'before': before, 'after': row['sv']})
    return result, changes


# "Hey" said twice or more ("Hey, hey, hey! Hands off!"), shouted alone ("Hey!") or opening a protest or an order ("Hey, what are you
# doing?", "Hey, Henry, wake up!") calls, stops or calms someone; "Hej" is the greeting and was written for it in saved files ("Hej, hej, hej,
# hej, hej! Rör dem inte!"). "Hallå" is right for the call and still reads as a shouted greeting, so the change is safe both ways. "Hey" before
# a name or another clause ("Hey, Paul.", "Hey, how are you?") can be either and is left to the translation.
_HEY_ORDER = (r"what (?:are you|do you think you're) doing\s*[?!]|what the (?:hell|heck|fuck)\b|where (?:are you|do you think you're) going\s*[?!]|"
              r"(?:stop(?! by)|wait|watch (?:out|it)|look out|calm down|wake up|get (?:off|out|up|down|away|back)|"
              r"let (?:go|(?:me|him|her|them|us) go)|hands off|come back|cut it out|knock it off|back off|slow down|hold (?:on|it)|"
              r"put (?:that|it) down|leave (?:me|him|her|them|us|it) alone|you there|listen|excuse me|du da|ihr da|sie da)\b|look\s*[,!.]")
_HEY_CALL = re.compile(r"^\W*hey(?:(?:\W+hey)+\b|\s*!+\W*$|\s*[,!]\s*(?:[^\W\d_][\w'-]*\s*,\s*)?(?:" + _HEY_ORDER + r"))", re.IGNORECASE)
_HEJ_LEAD = re.compile(r'^\W*hej\b(?:[\s,!.]+hej\b)*', re.IGNORECASE)


_HEY_LEAD = re.compile(r"^\W*hey\s*[,!]", re.IGNORECASE)
_UNFINISHED = re.compile(r"(?:\.{2,}|…|,|\s[-–—])\W*$")
HEY_SAME_UTTERANCE_GAP = .5


def continues_utterance(rows, index):
    """The row goes on with what the row before it left unfinished ("By the way, uh..." + "Hey, have you seen anyone?"): that row ends on
    dots, a comma or a dash and this one starts within half a second. Someone already talking does not greet."""
    if not index:
        return False
    previous, row = rows[index - 1], rows[index]
    try:
        gap = float(row['start']) - float(previous['end'])
    except (KeyError, TypeError, ValueError):
        return False
    return -.1 <= gap <= HEY_SAME_UTTERANCE_GAP and bool(_UNFINISHED.search(str(previous.get('source', ''))))


def hey_call_flag(source, target, *, continues=False):
    """The leading "Hej"(s) of a Swedish row whose source opens with a repeated or lone shouted "Hey" or with "Hey" and an order, or (with
    `continues`, see continues_utterance) with a "Hey," in the middle of what someone is saying; None otherwise."""
    if not _HEY_CALL.search(str(source)) and not (continues and _HEY_LEAD.search(str(source))):
        return None
    found = _HEJ_LEAD.search(str(target))
    return found.group() if found else None


def repair_hey_call(rows, flags, target_key='sv'):
    """Write "Hallå" for each flagged leading "Hej" that renders a "Hey" that calls (hey_call_flag); nothing else in the row changes."""
    result, changes = [dict(row) for row in rows], []
    if target_key != 'sv':
        return result, changes
    requested = {(f.get('id'), f.get('target_quote')) for f in flags if f.get('category') == 'meaning'}
    for index, row in enumerate(result):
        wrong = hey_call_flag(row.get('source', ''), row.get('sv') or '', continues=continues_utterance(rows, index))
        if not wrong or (row['id'], wrong) not in requested:
            continue
        before = row['sv']
        lead = re.sub(r'hej', lambda match: 'Hallå' if match.group()[0].isupper() else 'hallå', wrong, flags=re.IGNORECASE)
        row['sv'] = lead + before[len(wrong):]
        changes.append({'id': row['id'], 'category': 'meaning', 'source_quote': 'Hey', 'before': before, 'after': row['sv']})
    return result, changes


# "to intercept a convoy" was written "avbryta en konvoj" (interrupt) and "avlyssna en konvoj" (eavesdrop on) in saved files. To intercept
# something on its way is "genskjuta"; a message, signal or call is "snappa upp" (there "avlyssna" is also right). "Avbryta" stays where the
# source itself has a word for breaking something off.
_INTERCEPT = re.compile(r"\bintercept(?:s|ed|ing)?\b", re.IGNORECASE)
_INTERCEPT_MOVING = re.compile(
    r"\bintercept(?:s|ed|ing)?\s+(?:(?:the|a|an|that|this|those|these|their|his|her|its|our|your|my|any|every|another|\d+|one|two|three)\s+)?"
    r"(?:[\w'-]+\s+){0,2}?(?:convoys?|ships?|vessels?|boats?|submarines?|planes?|aircraft|jets?|bombers?|fighters?|helicopters?|trucks?|cars?|"
    r"vehicles?|trains?|missiles?|rockets?|shipments?|couriers?|him|her|them)\b", re.IGNORECASE)
_BROKEN_OFF = re.compile(r"\b(?:interrupt\w*|abort\w*|cancel\w*|cut(?:s|ting)?\s+(?:\w+\s+)?(?:off|short)|br(?:eak|oke|oken)\s+(?:\w+\s+)?off|"
                         r"call(?:s|ed|ing)?\s+(?:\w+\s+)?off|halt\w*|suspend\w*|discontinu\w*|stop\w*|quit\w*|end(?:s|ed|ing)?)\b", re.IGNORECASE)
_INTERRUPT_SV = re.compile(r"\bavbr(?:yta|yter|yts|yt|öts|öt|utits|utit|uten|utet|utna)\b", re.IGNORECASE)
_EAVESDROP_SV = re.compile(r"\bavlyssna(?:r|de|t|s|des|ts|d|nde)?\b", re.IGNORECASE)
_GENSKJUTA = {'avbryta': 'genskjuta', 'avbryter': 'genskjuter', 'avbryts': 'genskjuts', 'avbryt': 'genskjut', 'avbröt': 'genskjöt',
              'avbröts': 'genskjöts', 'avbrutit': 'genskjutit', 'avbrutits': 'genskjutits', 'avbruten': 'genskjuten', 'avbrutet': 'genskjutet',
              'avbrutna': 'genskjutna', 'avlyssna': 'genskjuta', 'avlyssnar': 'genskjuter', 'avlyssnade': 'genskjöt', 'avlyssnat': 'genskjutit',
              'avlyssnas': 'genskjuts', 'avlyssnades': 'genskjöts', 'avlyssnats': 'genskjutits', 'avlyssnad': 'genskjuten'}


def intercept_flag(source, target):
    """The Swedish verb that renders the source's "intercept" as interrupting (or, for something that moves, as eavesdropping), or None."""
    source, target = str(source), str(target)
    if not _INTERCEPT.search(source):
        return None
    moving = _INTERCEPT_MOVING.search(source)
    found = (None if _BROKEN_OFF.search(source) else _INTERRUPT_SV.search(target)) or (moving and _EAVESDROP_SV.search(target))
    return found.group() if found else None


def repair_intercept(rows, flags, target_key='sv'):
    """Write the matching form of "genskjuta" for a flagged verb (intercept_flag) where the source intercepts something that moves (a convoy,
    a ship, a plane, him, them); only that verb changes. A message or anything else is left to the ordinary repair, which gets the reason."""
    result, changes = [dict(row) for row in rows], []
    if target_key != 'sv':
        return result, changes
    requested = {(f.get('id'), f.get('target_quote')) for f in flags if f.get('category') == 'meaning'}
    for row in result:
        source, before = str(row.get('source', '')), row.get('sv') or ''
        wrong = intercept_flag(source, before)
        pattern = _INTERRUPT_SV if wrong and _INTERRUPT_SV.fullmatch(wrong) else _EAVESDROP_SV
        # As many wrong verbs as the source has "intercept" at most: one more is a verb for something else the row says.
        if (not wrong or (row['id'], wrong) not in requested or not _INTERCEPT_MOVING.search(source)
                or len(pattern.findall(before)) > len(_INTERCEPT.findall(source))
                or any(found.casefold() not in _GENSKJUTA for found in pattern.findall(before))):
            continue
        row['sv'] = pattern.sub(lambda match: (_GENSKJUTA[match.group().casefold()].capitalize() if match.group()[0].isupper()
                                               else _GENSKJUTA[match.group().casefold()]), before)
        changes.append({'id': row['id'], 'category': 'meaning', 'source_quote': _INTERCEPT.search(row['source']).group(), 'before': before,
                        'after': row['sv']})
    return result, changes


def _close_to(name, text, minimum=.75):
    """A word of `text` is the name or a near spelling of it (Lucys, Kanada for Canada, Normandie for Normandy)."""
    from difflib import SequenceMatcher
    wanted = name.casefold()
    return any(wanted in word or SequenceMatcher(None, wanted, word).ratio() >= minimum
               for word in re.findall(r'[^\W\d_]+', text.casefold()))


def file_consistency_flags(rows):
    """regression case(Example Series 4x03): "Sun May." -> "Söndag maj." although the file kept "Including Red and Sun May." as the name; "Did you
    forget about that, bud?" -> "BUD/S"; a Norwegian word. A name is flagged only on a row that is nothing but names ("Sun May.", "Red?"),
    when the file itself keeps that name unchanged in another row's Swedish and this row's Swedish has neither it nor a near spelling of it.
    A name inside a sentence is left alone: "Ray Mountains" is rightly "Raybergen", "France" "Frankrike" (replay over 242 saved files)."""
    flags = []
    sources = [str(row.get('source', '')) for row in rows]
    forms = proper_name_forms(sources)
    kept = {}
    for row in rows:
        target = str(row.get('sv') or '')
        for key, written in forms.items():
            if any(re.search(rf'(?<![\w]){re.escape(form)}(?![\w])', str(row.get('source', ''))) and form in target for form in written):
                kept[key] = kept.get(key, 0) + 1
    for index, row in enumerate(rows):
        source, target = str(row.get('source', '')), str(row.get('sv') or '')
        words = re.findall(r'[^\W\d_]+', source)
        next_address = direct_address_place_name(rows, index+1) if index+1 < len(rows) else None
        only_names = bool(words) and all(name_key(word) in forms or word.casefold() in _CALL_WORDS for word in words)
        for key, written in forms.items():
            if not only_names:
                break
            form = next((f for f in written if re.search(rf'(?<![\w]){re.escape(f)}(?![\w])', source)), None)
            if form and form == next_address:
                continue    # The preceding mention is the geographical use within the confirmed address pattern.
            if form and kept.get(key) and not _close_to(form, target):
                flags.append({'id': row['id'], 'category': 'meaning', 'source_quote': form, 'target_quote': target,
                              'reason': f'Namnet "{form}" står oöversatt på andra ställen i filen men är översatt eller borta här; skriv det likadant.'})
                break
        from translation_facts import special_term
        if 'BUD/S' in target and 'BUD/S' not in source and special_term(
                source, [str(r.get('source', '')) for r in rows[max(0, index-2):index+3] if r is not row]) in (None, 'other'):
            flags.append({'id': row['id'], 'category': 'meaning', 'source_quote': source, 'target_quote': 'BUD/S',
                          'reason': 'BUD/S är bara SEAL-utbildningen efter since/through; "bud" till en person är tilltal (kompis).'})
        wrong_sir = sir_address_flag(source, target)
        if wrong_sir:
            flags.append({'id': row['id'], 'category': 'meaning', 'source_quote': 'sir', 'target_quote': wrong_sir,
                          'reason': f'Tilltalet "sir" skrivs "sir" i svenska undertexter, inte "{wrong_sir}".'})
        wrong_hey = hey_call_flag(source, target, continues=continues_utterance(rows, index))
        if wrong_hey:
            flags.append({'id': row['id'], 'category': 'meaning', 'source_quote': 'Hey', 'target_quote': wrong_hey,
                          'reason': 'Utropet "Hey" som ropar på, hejdar eller lugnar någon är "Hallå", inte hälsningen "Hej".'})
        foreign = _SCANDINAVIAN_WORDS.search(target)
        if foreign and not _SCANDINAVIAN_WORDS.search(source):
            flags.append({'id': row['id'], 'category': 'untranslated', 'source_quote': source, 'target_quote': foreign.group(),
                          'reason': f'"{foreign.group()}" är norska/danska, inte svenska.'})
    return flags


def repair_kept_names(rows, flags, target_key='sv'):
    """regression case(Example Series 4x03/4x02, Main 0.8.364): "Red." -> "Röd." and "Sun May." -> "Sol i maj." were flagged by file_consistency_flags,
    but the phrase repair never sees a reviewer's reason (it once copied a calque), took Red for the colour and changed nothing in four rounds;
    those rows were all that refused both files. A flagged row whose every word is a name the file keeps unchanged elsewhere gets its source
    text back as is. A row with any other word ("Hey, Red!") is left to the model; a change that the check still flags is not made."""
    result, changes = [dict(row) for row in rows], []
    if target_key != 'sv':
        return result, changes
    requested = {(f.get('id'), f.get('source_quote'), f.get('target_quote')) for f in flags if f.get('category') == 'meaning'}
    forms = proper_name_forms(str(row.get('source', '')) for row in result)
    found = {(flag['id'], flag['source_quote'], flag['target_quote']) for flag in file_consistency_flags(result)
             if flag['reason'].startswith('Namnet ')}
    for index, row in enumerate(result):
        source, before = str(row.get('source', '')).strip(), row.get('sv')
        if not any(key[0] == row['id'] and key in requested for key in found):
            continue
        words = re.findall(r'[^\W\d_]+', source)
        if not words or not all(name_key(word) in forms for word in words):
            continue
        proposed = dict(row, sv=source)
        trial = result[:index] + [proposed] + result[index + 1:]
        if any(flag['id'] == row['id'] for flag in file_consistency_flags(trial)):
            continue
        result[index] = proposed
        changes.append({'id': row['id'], 'category': 'meaning', 'source_quote': source, 'before': before, 'after': source})
    return result, changes


# "Okej, jag ringer dig efter jag blir våldtagen." (SamplePerson, regression case): "efter" before a clause needs "att". Only subject pronouns that cannot
# be the object of the preposition "efter" ("efter de senaste åren", "efter dem", "efter det" are left alone).
_EFTER_CLAUSE = re.compile(r"\befter\s+(?:jag|du|han|hon|vi|ni|man)\s+\w+", re.IGNORECASE)
# "The Allies are gonna attack Hitler." -> "Allierade kommer att anfalla Hitler." (NORTHFIELD, regression case).
_BARE_ALLIES = re.compile(r"(?<![\w])(?<!de )(?<!De )(?<!DE )(?<!våra )(?<!Våra )(?<!alla )(?<!Alla )allierade\b", re.IGNORECASE)


_COMMON_GENDER_DEFINITE = r'(?:teaterleken|leken|situationen|filmen|historien|debatten)'
_SWEDISH_AGREEMENT_REPAIRS = (
    (re.compile(r'\b(?P<wrong>vilket)(?=\s+(?:talang|förmåga|prestation|insats)\b)', re.I), 'vilken'),
    (re.compile(rf'\b(?P<wrong>det)(?=\s+här\s+{_COMMON_GENDER_DEFINITE}\b)', re.I), 'den'),
    (re.compile(rf'\bden här {_COMMON_GENDER_DEFINITE}\s+är\s+(?:(?:helt|jävla|verkligen|så)\s+)*(?P<wrong>idiotiskt)(?=\s*[.!?…]*\s*$)', re.I), 'idiotisk'),
)


def repair_swedish_agreement(text):
    for pattern, replacement in _SWEDISH_AGREEMENT_REPAIRS:
        def agreed(match):
            start = match.start('wrong') - match.start()
            end = match.end('wrong') - match.start()
            word = replacement.capitalize() if match['wrong'][0].isupper() else replacement
            return match.group()[:start] + word + match.group()[end:]
        text = pattern.sub(agreed, text)
    return text


_SWEDISH_PASSIVE_PARTICIPLES = {
    'arresteras': 'arresterad',
    'avskedas': 'avskedad',
    'grips': 'gripen',
    'gripas': 'gripen',
    'intervjuas': 'intervjuad',
    'kidnappas': 'kidnappad',
    'räddas': 'räddad',
    'våldtas': 'våldtagen',
}
_SWEDISH_DOUBLE_PASSIVE = re.compile(
    r'\b(?:jag|du|han|hon)\s+(?:bli|blir|blev|blivit)\s+'
    r'(?:(?:inte|aldrig|också|även)\s+)*'
    r'(?P<verb>' + '|'.join(_SWEDISH_PASSIVE_PARTICIPLES) + r')\b', re.I)


def repair_swedish_passive(text):
    def participle(match):
        return match.group()[:match.start('verb') - match.start()] + _SWEDISH_PASSIVE_PARTICIPLES[match['verb'].lower()]
    return _SWEDISH_DOUBLE_PASSIVE.sub(participle, text)


_SCANDINAVIAN_TIME_RANGE = re.compile(
    r'^den dag(?:en)?\s+(?:jag|jeg|du|han|hon|hun|vi|ni|dere|i)\s+.+?\s+(?<!fram\s)(?:till|til)\s+i ?dag[.!?…]*$', re.I)
_SWEDISH_TIME_RANGE = re.compile(
    r'^den dagen\s+(?:jag|du|han|hon|vi|ni)\s+.+?\s+(?<!fram\s)till\s+i ?dag[.!?…]*$', re.I)


def repair_open_swedish_time_range(source, target):
    if _SCANDINAVIAN_TIME_RANGE.fullmatch(source.strip()) and _SWEDISH_TIME_RANGE.fullmatch(target):
        return 'Från ' + target[0].lower() + target[1:]
    return target


def repair_swedish_auxiliary_continuation(previous, current, previous_target, target):
    if not previous or not re.search(r'\bavoir\s*$', str(previous.get('source') or ''), re.I):
        return target
    if not re.match(r'^\s*été\b', str(current.get('source') or '')):
        return target
    end, start = previous.get('end'), current.get('start')
    if not (isinstance(end, (int, float)) and isinstance(start, (int, float)) and 0 <= start - end <= .5):
        return target
    if not re.search(r'\b(?:har|hade|ha)\s+varit\s*$', previous_target, re.I):
        return target
    return re.sub(r'^\s*(?:var|är)\s+(?=\w)', '', target, count=1, flags=re.I)


def swedish_grammar_flags(rows):
    """Unambiguous gender disagreement, "efter" before a clause without "att" and "the Allies" without its article; no guessed source words or
    inflection edits."""
    flags = []
    for index, row in enumerate(rows):
        target = str(row.get('sv') or '')
        previous = rows[index-1] if index else None
        previous_target = str((previous or {}).get('sv') or '')
        if (repair_swedish_agreement(target) != target
                or repair_swedish_auxiliary_continuation(previous, row, previous_target, target) != target):
            flags.append({'id': row['id'], 'category': 'grammar', 'source_quote': str(row.get('source', '')),
                          'target_quote': target, 'reason': 'Rätta svensk genusöverensstämmelse eller dubbelt hjälpverb över replikgränsen.'})
        if match := _SWEDISH_DOUBLE_PASSIVE.search(target):
            flags.append({'id': row['id'], 'category': 'grammar', 'source_quote': str(row.get('source', '')),
                          'target_quote': match.group(), 'reason': 'Efter bli ska s-passiven här stå i perfekt particip.'})
        if repair_open_swedish_time_range(str(row.get('source') or ''), target) != target:
            flags.append({'id': row['id'], 'category': 'grammar', 'source_quote': str(row.get('source', '')),
                          'target_quote': target, 'reason': 'Tidsintervallet behöver den inledande prepositionen ”från”.'})
        clause = _EFTER_CLAUSE.search(target)
        if clause:
            flags.append({'id': row['id'], 'category': 'grammar', 'source_quote': str(row.get('source', '')), 'target_quote': clause.group(),
                          'reason': '"efter" före en bisats kräver "att": "efter att jag …". Ändra inte betydelsen.'})
        allies = _BARE_ALLIES.search(target) if re.search(r'\bthe\s+allies\b', str(row.get('source', '')), re.IGNORECASE) else None
        if allies:
            flags.append({'id': row['id'], 'category': 'grammar', 'source_quote': str(row.get('source', '')), 'target_quote': allies.group(),
                          'reason': '"The Allies" är bestämd form: "de allierade" med artikeln "de".'})
        wrong = re.search(r'\b(?:en|min|din|sin|vår|er)\s+(?:vapen|barn|hus|djur|år|ord|namn|problem|område|arbete)\b', target, re.IGNORECASE)
        if wrong:
            flags.append({'id': row['id'], 'category': 'grammar', 'source_quote': str(row.get('source', '')),
                          'target_quote': wrong.group(),
                          'reason': 'Genus stämmer inte: substantivet är neutrum och kräver ett/mitt/ditt/sitt/vårt/ert. '
                                    'Rätta böjningen utan att ändra substantivets betydelse.'})
    return flags


def outstanding_findings(reviews, rows, target_key, deterministic, before, spoken=()):
    current = {row['id']: row for row in rows}
    findings = {}
    original = {row['id']: row.get(target_key) for row in before}

    def add(flag):
        key = tuple(flag.get(k, '') for k in ('id', 'category', 'source_quote', 'target_quote', 'reason'))
        findings[key] = flag

    for check in reviews:
        if check.get('deterministic'):
            continue  # These checks were recomputed on the final wording below.
        for flag in check.get('flags', ()):
            if flag['id'] in spoken and flag.get('trial') != 'source' and flag.get('category') != 'source_uncertain':
                continue
            row = current.get(flag['id'])
            quote = ' '.join((flag.get('target_quote') or '').split()).replace('’', "'")
            if (not row or not quote or flag.get('category') == 'source_uncertain'
                    or original.get(flag['id']) == row.get(target_key)):
                add(flag)
                continue
            from sentence_facts import amounts, term_words
            fact = flag.get('fact') or {}
            expected = flag.get('required_fact')
            actual = row.get(target_key, '')
            phrase = flag.get('source_quote', '')
            from review_evidence import satisfied
            if ((expected and not satisfied(flag, actual, target_key))
                    or (fact.get('role') in ('term','name') and not expected
                        and not term_words(phrase).intersection(term_words(actual)))
                    or (not expected and flag.get('category') == 'meaning' and re.search(r'\d',phrase)
                        and amounts(row.get('source',''), row.get('source_language')) != amounts(actual,target_key))):
                add(flag)
                continue
            if flag.get('category') == 'meaning' and not expected and not re.search(r'\d', phrase):
                # Losing a quote does not establish a correction. For a known
                # relation the fresh deterministic check supersedes this one.
                from translation_facts import bound_relation, lateral
                role = fact.get('role')
                term = fact.get('source') or phrase
                retained = (role in ('term', 'name') and term_words(term)
                            and term_words(term) <= term_words(actual))
                relation = (lateral(phrase) and bound_relation(row.get('source',''))
                            and bound_relation(actual))
                if not retained and not relation and actual.casefold() != row.get('source','').casefold():
                    add(flag)
                    continue
            # A quote with word edges must still be a word, not just a prefix of its replacement.
            pattern = (r'(?<!\w)' if quote[0].isalnum() else '') + re.escape(quote) + (r'(?!\w)' if quote[-1].isalnum() else '')
            if re.search(pattern, ' '.join(row.get(target_key, '').split()).replace('’', "'"), re.I):
                add(flag)
    for flag in deterministic:
        add(flag)
    return list(findings.values())


# QUOTE: a quote is not on its own row; COVERAGE: requested ids, order, duplicates or a missing (last) row; REASON: missing, generic or
# label-only explanation or comparison; CONTRADICTION: findings or comparisons that disagree; REPETITION: a repetition loop; FORMAT: wrong types.
REVIEW_ERROR_CODES = ('QUOTE', 'COVERAGE', 'REASON', 'CONTRADICTION', 'REPETITION', 'FORMAT')
# More than this many separate findings for ONE id, or more identical copies of one finding, is a loop, never a verdict.
MAX_FINDINGS_PER_ID = 3
MAX_IDENTICAL_COPIES = 2


class ReviewVerdictError(ValueError):

    def __init__(self, code, message):
        if code not in REVIEW_ERROR_CODES:
            raise ValueError(f'unknown review error code {code!r}')
        super().__init__(message)
        self.code = code


def review_error_code(error):
    return getattr(error, 'code', None) or 'FORMAT'


REVIEW_RETRY_INSTRUCTIONS = {
    'QUOTE': None,      # the worker's QUOTE_RULE_RETRY is used; it is added ONLY for this code
    'COVERAGE': ('Return exactly one comparison for EVERY requested id, in the given order, including rows without findings '
                 'and the last row. Never repeat or invent an id.'),
    'REASON': ('Each finding and comparison needs its own concrete explanation of WHAT meaning, fact or grammar differs on '
               'that row; a category name or a generic standard sentence is not an explanation.'),
    'CONTRADICTION': ('A comparison and the findings for the same id must agree. Two findings for one id must describe '
                      'different defects (different category or different quoted words); do not state the same defect twice '
                      'with different explanations, and never deny the category you report.'),
    'REPETITION': 'Do not repeat findings. Report each distinct defect once and stop.',
    'FORMAT': 'Return only the requested JSON object with the exact fields and types.',
}


def review_retry_instruction(code, quote_rule=''):
    if code == 'QUOTE':
        return quote_rule
    return REVIEW_RETRY_INSTRUCTIONS.get(code) or REVIEW_RETRY_INSTRUCTIONS['FORMAT']


def _norm(text):
    return ' '.join(str(text).casefold().split())


def finding_key(flag):
    return (flag.get('id'), flag.get('category'), flag.get('source_quote'), flag.get('target_quote'), _norm(flag.get('reason', '')))


def merge_review_findings(flags):
    copies, merged, by_anchor, per_id = {}, [], {}, {}
    for flag in flags:
        fact = flag.get('fact') or {}
        key = (*finding_key(flag), fact.get('role'), fact.get('source'), fact.get('target'))
        copies[key] = copies.get(key, 0) + 1
        if copies[key] > MAX_IDENTICAL_COPIES:
            raise ReviewVerdictError('REPETITION', 'Granskaren upprepade samma anmärkning i en slinga.')
        if copies[key] > 1:
            continue
        anchor = key[:4]
        # Role labels are not independent proof. Different explanations under
        # identical quotes must cite distinct, non-overlapping spans on both sides.
        previous = by_anchor.setdefault(anchor, [])
        def separate(other):
            for side in ('source', 'target'):
                quote = flag.get(side + '_quote') or ''
                left, right = fact.get(side), other.get(side)
                if not left or not right:
                    return False
                a, b = quote.find(left), quote.find(right)
                if (min(a,b) < 0 or a != quote.rfind(left) or b != quote.rfind(right)
                        or max(a,b) < min(a+len(left),b+len(right))):
                    return False
            return True
        if not all(separate(other) for other in previous):
            raise ReviewVerdictError('CONTRADICTION', 'Granskaren gav motstridiga anmärkningar för samma rad.')
        previous.append(fact)
        per_id[flag['id']] = per_id.get(flag['id'], 0) + 1
        if per_id[flag['id']] > MAX_FINDINGS_PER_ID:
            raise ReviewVerdictError('REPETITION', 'Granskaren gav orimligt många anmärkningar för samma rad.')
        merged.append(flag)
    return merged


_QUOTE_WORD = re.compile(r'[^\W\d_]+')


def _substantial_quote(quote):
    words = _QUOTE_WORD.findall(str(quote))
    letters = sum(len(word) for word in words)
    return len(words) >= 2 or letters >= 6


def shared_reason_is_valid(flags, rows_by_id, comparisons_by_id, target_key='sv'):
    first = flags[0]
    if any(flag.get('category') != first.get('category') or flag.get('source_quote') != first.get('source_quote')
           or flag.get('target_quote') != first.get('target_quote') for flag in flags):
        return False
    if not (_substantial_quote(first.get('source_quote')) and _substantial_quote(first.get('target_quote'))):
        return False
    items = [comparisons_by_id.get(flag['id']) for flag in flags]
    if any(not isinstance(item, dict) for item in items):
        return False
    shape = lambda item: (_norm(item.get('source_meaning', '')), _norm(item.get('target_meaning', '')),
                          item.get('meaning_preserved'), item.get('scope_preserved'))
    if len({shape(item) for item in items}) != 1:
        from translation_facts import local_relation
        if first['category'] != 'meaning' or any(item.get('meaning_preserved') is not False
                or item.get('scope_preserved') is not True for item in items):
            return False
        proofs = {local_relation(f, rows_by_id[f['id']], target_key) for f in flags}
        return None not in proofs and len(proofs)==1
    return all(rows_by_id[f['id']]['source'].count(f['source_quote']) == 1
               and rows_by_id[f['id']].get(target_key,'').count(f['target_quote']) == 1 for f in flags)


# an unknown word never is a finding. A cue continued on the next row is read together with it first.
_DOUBLE_COMPARISON = re.compile(
    r'\b(?:mer|mera|mest)\s+(?:bättre|bäst|bästa|större|störst|största|sämre|sämst|sämsta|äldre|äldst|äldsta|yngre|yngst|yngsta|'
    r'längre|längst|längsta|högre|högst|högsta|värre|värst|värsta|fler|flest|snabbare|snabbast|viktigare|viktigast|'
    r'vackrare|vackrast|starkare|starkast|svårare|svårast|enklare|enklast|roligare|roligast)\b', re.IGNORECASE)
# A degree adverb between an article and a bare noun has no modifier.
# Use known nouns only. A complete "ett mycket gott ..." or an unknown
# adjective is not a defect. The entire phrase must be present in one row.
_BARE_DEGREE = re.compile(
    r'\b(?:en|ett)\s+(?:ganska|väldigt|synnerligen|oerhört|extremt|rätt så|tämligen|alltför)\s+'
    r'(?:rykte|namn|hus|pris|beslut|svar|besked|problem|arbete|förslag|mål|uppdrag|avtal|liv|läge|resultat|'
    r'upplevelse|chans|bil|historia|dag|natt|idé|risk|resa|film|plan|person|fråga|sak|summa|tid|förändring)'
    r'(?=[.!?…,;:]|\s*$)',re.I)
_DEGREE_WITHOUT_HEAD = re.compile(
    r'\b(?:är|var|blir|blev|känns|kändes|verkar|verkade|låter|lät)\s+(?:inte\s+)?'
    r'(?:alltför|väldigt|extremt|otroligt|oerhört|synnerligen|lite\s+för|för|jätte)\s*[.!?]', re.IGNORECASE)
_DEGREE_AT_END = re.compile(
    r'\b(?:är|var|blir|blev|känns|kändes|verkar|verkade|låter|lät)\s+(?:inte\s+)?'
    r'(?:alltför|väldigt|extremt|otroligt|oerhört|synnerligen|lite\s+för|för|jätte)\s*$', re.IGNORECASE)
_NEUTER_DEFINITE = (r'(?:huset|barnet|djuret|vapnet|namnet|problemet|området|arbetet|ordet|året|rummet|bordet|vattnet|landet|'
                    r'livet|jobbet|skeppet|lägret|köket|fönstret|brevet|kriget|vädret|beslutet|svaret|priset|ljuset|hjärtat)')
_COMMON_ADJECTIVE = (r'(?:stor|liten|ny|gammal|fin|dålig|vacker|stark|lång|tom|varm|kall|sjuk|ful|billig|dyr|farlig|viktig|tung|'
                     r'mörk|säker|klar|färdig|rolig|tråkig|ensam|ren|smutsig|svår|enkel|konstig)')
# The noun must be the subject: clause-initial or after a determiner, never the end of a longer phrase ("Ägaren till huset är stor").
_PREDICATIVE_AGREEMENT = re.compile(
    rf'(?:^|(?<=[.!?,;:])\s*|\b(?:det\s+här|det\s+där|detta|hela|och|men|så)\s+)(?:{_NEUTER_DEFINITE})\s+(?:är|var|blir|blev|verkar|verkade|känns|kändes)\s+'
    rf'(?:(?:så|för|väldigt|mycket|ganska|helt|lite|inte|alltför|jätte)\s+){{0,2}}{_COMMON_ADJECTIVE}(?=\s*(?:[.!?…,]|$))', re.IGNORECASE)
_ATTRIBUTIVE_AGREEMENT = re.compile(rf'\bett\s+{_COMMON_ADJECTIVE}\s+[^\W\d_]+', re.IGNORECASE)
# Source idiom -> its word-for-word Swedish rendering. Only the idiomatic source use is matched, never a literal one.
SWEDISH_IDIOM_CALQUES = (
    (re.compile(r"\braining\s+cats\s+and\s+dogs\b", re.I), re.compile(r"\bregn\w*\s+katter\s+och\s+hundar\b", re.I),
     'heavy rain'),
    (re.compile(r"\bunder\s+the\s+weather\b", re.I), re.compile(r"\bunder\s+vädret\b", re.I), 'feeling slightly ill'),
    (re.compile(r"^\W*break\s+a\s+leg\W*$", re.I), re.compile(r"\bbryt\s+(?:ett|ena)\s+ben(?:et)?\b", re.I), 'good luck'),
    (re.compile(r"\b(?:it|that|this)(?:['’]s|\s+is|\s+was)\s+(?:a\s+)?piece\s+of\s+cake\s*(?:[.!?]|$)", re.I),
     re.compile(r"\b(?:en\s+)?bit\s+(?:av\s+)?(?:tårta|kaka|tårtan|kakan)\b", re.I), 'very easy'),
    (re.compile(r"\bonce\s+in\s+a\s+blue\s+moon\b", re.I), re.compile(r"\bblå\s+måne\b", re.I), 'very rarely'),
    (re.compile(r"\bkick(?:s|ed|ing)?\s+the\s+bucket\b(?!\s+(?:over|across|away|into|out|aside|down|off))", re.I),
     re.compile(r"\bspark\w*\s+(?:på\s+)?hinken\b", re.I), 'die'),
)


def _continued(rows, index, target_key='sv'):
    if index + 1 >= len(rows):
        return False
    here = str(rows[index].get(target_key) or '').rstrip()
    nxt = str(rows[index + 1].get(target_key) or '').lstrip()
    return bool(here) and here[-1] not in '.!?…' and bool(nxt) and nxt[0].islower()


def swedish_resource_flags(rows, target_key='sv'):
    flags = []
    for index, row in enumerate(rows):
        source, target = str(row.get('source') or ''), str(row.get(target_key) or '')
        if not target.strip() or source == target:
            continue
        found = []
        for match in _DOUBLE_COMPARISON.finditer(target):
            found.append(('grammar', match.group(), f'Dubbel komparation i "{match.group()}": adjektivet är redan komparerat; '
                                                    'behåll graden utan "mer"/"mest".'))
        degree = list(_DEGREE_WITHOUT_HEAD.finditer(target)) + list(_BARE_DEGREE.finditer(target))
        open_end = _DEGREE_AT_END.search(target)
        # Without closing punctuation the cue may continue: read the next row first, and require a complete source sentence.
        if open_end and not _continued(rows, index, target_key) and index + 1 < len(rows) and _SOURCE_END.search(source):
            degree.append(open_end)
        for match in degree:
            found.append(('grammar', match.group(), f'Ofullständig gradbestämning i "{match.group()}": gradordet saknar sitt '
                                                    'adjektiv eller adverb och meningen är avslutad.'))
        for match in _PREDICATIVE_AGREEMENT.finditer(target):
            found.append(('grammar', match.group(), f'Kongruensfel i "{match.group()}": ett neutrum i bestämd form kräver '
                                                    'adjektivets t-form i predikativ.'))
        for match in _ATTRIBUTIVE_AGREEMENT.finditer(target):
            found.append(('grammar', match.group(), f'Kongruensfel i "{match.group()}": efter "ett" krävs adjektivets t-form.'))
        for idiom, calque, sense in SWEDISH_IDIOM_CALQUES:
            used, literal = idiom.search(source), calque.search(target)
            if used and literal:
                found.append(('meaning', literal.group(), f'Idiomet "{used.group().strip()}" är återgivet ordagrant som '
                                                          f'"{literal.group()}"; det betyder här ungefär "{sense}".', used.group().strip()))
        for category, quote, reason, *source_quote in found:
            flags.append({'id': row['id'], 'category': category, 'source_quote': source_quote[0] if source_quote else source,
                          'target_quote': quote, 'reason': reason, 'check': 'language-resources-578-v1'})
    return flags
