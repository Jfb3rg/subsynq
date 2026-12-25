import re

VERSION = 'language-registry-v1'


_TABLE = '''
af|Afrikaans|Germanic|Latn
am|Amharic|Semitic|Ethi
ar|Arabic|Semitic|Arab
as|Assamese|Indo-Aryan|Beng
az|Azerbaijani|Turkic|Latn Cyrl Arab
ba|Bashkir|Turkic|Cyrl
be|Belarusian|Slavic|Cyrl
bg|Bulgarian|Slavic|Cyrl
bn|Bengali|Indo-Aryan|Beng
bo|Tibetan|Tibeto-Burman|Tibt
br|Breton|Celtic|Latn
bs|Bosnian|Slavic|Latn Cyrl
ca|Catalan|Romance|Latn
cs|Czech|Slavic|Latn
cy|Welsh|Celtic|Latn
da|Danish|Germanic|Latn
de|German|Germanic|Latn
el|Greek|Hellenic|Grek
en|English|Germanic|Latn
es|Spanish|Romance|Latn
et|Estonian|Uralic|Latn
eu|Basque|Isolate|Latn
fa|Persian|Iranian|Arab
fi|Finnish|Uralic|Latn
fo|Faroese|Germanic|Latn
fr|French|Romance|Latn
gl|Galician|Romance|Latn
gu|Gujarati|Indo-Aryan|Gujr
ha|Hausa|Chadic|Latn Arab
haw|Hawaiian|Austronesian|Latn
he|Hebrew|Semitic|Hebr
hi|Hindi|Indo-Aryan|Deva
hr|Croatian|Slavic|Latn
ht|Haitian Creole|Creole|Latn
hu|Hungarian|Uralic|Latn
hy|Armenian|Armenian|Armn
id|Indonesian|Austronesian|Latn
is|Icelandic|Germanic|Latn
it|Italian|Romance|Latn
ja|Japanese|Japonic|Jpan
jw|Javanese|Austronesian|Latn Java
ka|Georgian|Kartvelian|Geor
kk|Kazakh|Turkic|Cyrl Latn Arab
km|Khmer|Austroasiatic|Khmr
kn|Kannada|Dravidian|Knda
ko|Korean|Koreanic|Kore
la|Latin|Italic|Latn
lb|Luxembourgish|Germanic|Latn
ln|Lingala|Bantu|Latn
lo|Lao|Tai|Laoo
lt|Lithuanian|Baltic|Latn
lv|Latvian|Baltic|Latn
mg|Malagasy|Austronesian|Latn
mi|Maori|Austronesian|Latn
mk|Macedonian|Slavic|Cyrl
ml|Malayalam|Dravidian|Mlym
mn|Mongolian|Mongolic|Cyrl Mong
mr|Marathi|Indo-Aryan|Deva
ms|Malay|Austronesian|Latn Arab
mt|Maltese|Semitic|Latn
my|Burmese|Tibeto-Burman|Mymr
ne|Nepali|Indo-Aryan|Deva
nl|Dutch|Germanic|Latn
nn|Norwegian Nynorsk|Germanic|Latn
no|Norwegian|Germanic|Latn
oc|Occitan|Romance|Latn
pa|Punjabi|Indo-Aryan|Guru Arab
pl|Polish|Slavic|Latn
ps|Pashto|Iranian|Arab
pt|Portuguese|Romance|Latn
ro|Romanian|Romance|Latn
ru|Russian|Slavic|Cyrl
sa|Sanskrit|Indo-Aryan|Deva
sd|Sindhi|Indo-Aryan|Arab Deva
si|Sinhala|Indo-Aryan|Sinh
sk|Slovak|Slavic|Latn
sl|Slovenian|Slavic|Latn
sn|Shona|Bantu|Latn
so|Somali|Cushitic|Latn
sq|Albanian|Albanian|Latn
sr|Serbian|Slavic|Cyrl Latn
su|Sundanese|Austronesian|Latn Sund
sv|Swedish|Germanic|Latn
sw|Swahili|Bantu|Latn
ta|Tamil|Dravidian|Taml
te|Telugu|Dravidian|Telu
tg|Tajik|Iranian|Cyrl
th|Thai|Tai|Thai
tk|Turkmen|Turkic|Latn
tl|Tagalog|Austronesian|Latn
tr|Turkish|Turkic|Latn
tt|Tatar|Turkic|Cyrl
uk|Ukrainian|Slavic|Cyrl
ur|Urdu|Indo-Aryan|Arab
uz|Uzbek|Turkic|Latn Cyrl
vi|Vietnamese|Austroasiatic|Latn
yi|Yiddish|Germanic|Hebr
yo|Yoruba|Volta-Niger|Latn
yue|Cantonese|Sinitic|Hant Hans
zh|Chinese|Sinitic|Hans Hant
'''
LANGUAGES = {code: {'code': code, 'name': name, 'family': family, 'scripts': tuple(scripts.split())}
             for code, name, family, scripts in (line.split('|') for line in _TABLE.split('\n') if line)}
CODES = frozenset(LANGUAGES)

# Other names of a map code. Explicit only: a code that is not here and not in the table stays unknown.
ALIASES = {'nb': 'no', 'nob': 'no', 'nor': 'no', 'nno': 'nn', 'jv': 'jw', 'jav': 'jw', 'cmn': 'zh'}
_VARIANTS = {'nb': 'nb', 'nob': 'nb', 'nn': 'nn', 'nno': 'nn'}
_MACRO = {'nn': 'no'}               # one language with two written forms; nothing else is joined, whatever reader they share
_ISO = {'jw': 'jv'}                 # Whisper's own code against the ISO one
_PRIMARY = re.compile(r'[a-z]{2,3}')
_SUBTAG = re.compile(r'[a-z0-9]{2,8}')


def parse(value):
    raw = value if isinstance(value, str) else None
    result = {'raw': raw, 'code': None, 'known': False, 'variant': None, 'script': None, 'region': None}
    first, *rest = re.split(r'[-_]', (raw or '').strip().lower())
    if not _PRIMARY.fullmatch(first) or not all(_SUBTAG.fullmatch(part) for part in rest):
        return result
    if first == 'zh' and rest and rest[0] in ('yue', 'cmn'):
        first = rest.pop(0)                             # zh-yue is the older spelling of yue
    code = ALIASES.get(first, first)
    if code not in CODES:
        return result
    result.update(code=code, known=True, variant=_VARIANTS.get(first), name=LANGUAGES[code]['name'],
                  family=LANGUAGES[code]['family'], scripts=LANGUAGES[code]['scripts'])
    for part in rest:
        if len(part) == 4 and part.isalpha():
            result['script'] = part.title()
        elif (len(part) == 2 and part.isalpha()) or (len(part) == 3 and part.isdigit()):
            result['region'] = part.upper()
        else:
            result['variant'] = part
    return result


def canonical(value):
    return parse(value)['code']


def macro(value):
    code = canonical(value)
    return _MACRO.get(code, code)


def same_language(left, right):
    code = macro(left)
    return code is not None and code == macro(right)


def iso_code(value):
    code = canonical(value)
    return _ISO.get(code, code)


def raw_evidence(value):
    return {'raw_language': value} if isinstance(value, str) and value.strip() and value != canonical(value) else {}


# ---- translation: an own answer per model, source and target ----
# The 24 map codes (and nb) that had a call path before this register. The names are part of the prompts.
TRANSLATION_ROUTES = {
    'en': 'English', 'sv': 'Swedish', 'de': 'German', 'fr': 'French',
    'es': 'Spanish', 'it': 'Italian', 'pt': 'Portuguese', 'nl': 'Dutch',
    'da': 'Danish', 'no': 'Norwegian', 'nb': 'Norwegian', 'nn': 'Norwegian',
    'fi': 'Finnish', 'pl': 'Polish', 'cs': 'Czech', 'ru': 'Russian',
    'uk': 'Ukrainian', 'tr': 'Turkish', 'ar': 'Arabic', 'hi': 'Hindi',
    'ta': 'Tamil', 'ja': 'Japanese', 'ko': 'Korean', 'zh': 'Chinese',
    'yue': 'Cantonese',
}
# (model name as called, source code, target code) -> {'revision': ..., 'evidence': ...}. Empty: no pair has a recorded quality trial.
# An entry opens a pair without any other code. TRANSLATION_REFUSED closes one: (model, source, target) -> reason.
TRANSLATION_VERIFIED = {}
TRANSLATION_REFUSED = {}


def translation_support(model, source, target):
    origin, goal = parse(source), macro(target)
    code = _MACRO.get(origin['code'], origin['code'])
    result = {'registry': VERSION, 'model': str(model), 'source': code, 'source_raw': origin['raw'], 'target': goal,
              'allowed': False, 'proven': False}
    if code is None or goal is None:
        return {**result, 'status': 'unknown_language', 'reason': 'source_language_unknown' if code is None else 'target_language_unknown'}
    if code == goal:
        return {**result, 'status': 'not_applicable', 'reason': 'same_language', 'allowed': True}
    key = (str(model).strip().lower(), code, goal)
    if key in TRANSLATION_REFUSED:
        return {**result, 'status': 'unsupported', 'reason': str(TRANSLATION_REFUSED[key])}
    entry = TRANSLATION_VERIFIED.get(key)
    if isinstance(entry, dict) and entry.get('revision') and entry.get('evidence'):
        return {**result, 'status': 'verified', 'reason': 'recorded_trial', 'allowed': True, 'proven': True,
                'revision': entry['revision'], 'evidence': entry['evidence']}
    if code in TRANSLATION_ROUTES and goal in TRANSLATION_ROUTES:
        return {**result, 'status': 'registered', 'reason': 'existing_route_without_recorded_trial', 'allowed': True}
    return {**result, 'status': 'unknown', 'reason': 'no_evidence_for_pair'}


def translation_coverage(model, target):
    return {code: translation_support(model, code, target) for code in sorted(CODES)}


def check_support(check, language, supported):
    code = macro(language)
    if code is None:
        status = 'unknown_language'
    else:
        status = 'supported' if any(same_language(code, item) for item in supported) else 'insufficient_support'
    return {'check': check, 'language': code, 'language_raw': language if isinstance(language, str) else None,
            'status': status, 'registry': VERSION}
