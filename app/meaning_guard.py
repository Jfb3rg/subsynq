import re
import unicodedata
from collections import Counter
from contextvars import ContextVar
from difflib import SequenceMatcher
from decimal import Decimal, InvalidOperation

from number_words import english, french, german, spanish

# Negations and negative quantifiers. Lower case, compared on the word core.
NEGATIONS = frozenset((
    # Swedish, Norwegian (bokmål/nynorsk), Danish
    'inte', 'icke', 'ej', 'aldrig', 'ingen', 'inget', 'inga', 'ingenting', 'nej', 'ikke', 'ikkje', 'inkje',
    'aldri', 'ingenting', 'intet', 'nei', 'ei', 'eit',
    # English
    'not', 'no', 'never', 'none', 'nothing', 'nobody', 'nowhere', 'neither', 'nor', 'cannot', 'without',
    # German, Dutch
    'nicht', 'kein', 'keine', 'keinen', 'keinem', 'keiner', 'keines', 'nie', 'niemals', 'nein', 'nichts', 'niemand',
    'niet', 'geen', 'nooit', 'nee', 'niets',
    # French, Italian, Spanish, Portuguese
    'ne', "n'", 'pas', 'jamais', 'rien', 'personne', 'aucun', 'aucune', 'non', 'mai', 'niente', 'nessuno', 'nulla',
    'nunca', 'nada', 'nadie', 'ninguno', 'ninguna', 'tampoco', 'não', 'nao', 'nem', 'nenhum', 'nenhuma',
    # Russian (transliteration-free)
    'не', 'нет', 'никогда', 'ничего', 'никто',
))
_APOSTROPHES = str.maketrans({'’': "'", '‘': "'", 'ʼ': "'"})
_DASHES = str.maketrans({'−': '-', '–': '-', '—': '-', '‒': '-'})
_NUMBER = re.compile(r'[-+]?\d+(?:[.,:]\d+)*(?:\s?(?:%|‰|°[CF]?|€|\$|£|(?:kr|km|kg|m|g|s)(?![^\W\d_])))?(?:-\d+(?:[.,]\d+)*)?')


def core(token):
    return re.sub(r"[^\w']", '', str(token).translate(_APOSTROPHES).casefold())


def is_negation(token):
    word = core(token)
    if not word:
        return False
    if word in NEGATIONS or word.endswith("n't") or word.startswith("n'"):
        return True
    return bool(re.match(r"^(?:ne|n)'", word))


def numbers(text):
    text = str(text).translate(_DASHES)
    found = []
    for match in _NUMBER.finditer(text):
        value = re.sub(r'\s', '', match.group())
        start = match.start()

        if start and text[start - 1] in '€$£':
            value = text[start - 1] + value
        found.append(value)
    return Counter(found)


# ---------------------------------------------------------------------------------------------------------
# Quantities: number words, digits, currencies, units, ranges and the order of numbers.
# ---------------------------------------------------------------------------------------------------------

def _plain(text):
    return ''.join(c for c in unicodedata.normalize('NFD', text) if not unicodedata.combining(c))


def _swedish(n):
    ones = 'noll ett två tre fyra fem sex sju åtta nio tio elva tolv tretton fjorton femton sexton sjutton arton nitton'.split()
    tens = '- - tjugo trettio fyrtio femtio sextio sjuttio åttio nittio'.split()
    if n < 20:
        return ones[n]
    if n < 100:
        return tens[n // 10] + (ones[n % 10] if n % 10 else '')
    head, rest = divmod(n, 100)
    return ('' if head == 1 else ones[head]) + 'hundra' + (_swedish(rest) if rest else '')


def _norwegian(n):
    ones = 'null en to tre fire fem seks sju åtte ni ti elleve tolv tretten fjorten femten seksten sytten atten nitten'.split()
    tens = '- - tjue tretti førti femti seksti sytti åtti nitti'.split()
    if n < 20:
        return ones[n]
    if n < 100:
        return tens[n // 10] + (ones[n % 10] if n % 10 else '')
    head, rest = divmod(n, 100)
    return ('hundre' if head == 1 else f'{ones[head]} hundre') + (f' og {_norwegian(rest)}' if rest else '')


def _danish(n):
    ones = 'nul en to tre fire fem seks syv otte ni ti elleve tolv tretten fjorten femten seksten sytten atten nitten'.split()
    tens = '- - tyve tredive fyrre halvtreds tres halvfjerds firs halvfems'.split()
    if n < 20:
        return ones[n]
    if n < 100:
        return (f'{ones[n % 10]}og' if n % 10 else '') + tens[n // 10]
    head, rest = divmod(n, 100)
    return ('hundrede' if head == 1 else f'{ones[head]} hundrede') + (f' og {_danish(rest)}' if rest else '')


def _dutch(n):
    ones = 'nul een twee drie vier vijf zes zeven acht negen tien elf twaalf dertien veertien vijftien zestien zeventien achttien negentien'.split()
    tens = '- - twintig dertig veertig vijftig zestig zeventig tachtig negentig'.split()
    if n < 20:
        return ones[n]
    if n < 100:
        unit = n % 10
        return ((ones[unit] + ('ën' if ones[unit].endswith('e') else 'en')) if unit else '') + tens[n // 10]
    head, rest = divmod(n, 100)
    return ('' if head == 1 else ones[head]) + 'honderd' + (_dutch(rest) if rest else '')


def _italian(n):
    ones = ('zero uno due tre quattro cinque sei sette otto nove dieci undici dodici tredici quattordici quindici '
            'sedici diciassette diciotto diciannove').split()
    tens = '- - venti trenta quaranta cinquanta sessanta settanta ottanta novanta'.split()
    if n < 20:
        return ones[n]
    if n < 100:
        ten, unit = tens[n // 10], n % 10
        if unit in (1, 8):
            return ten[:-1] + ones[unit]
        return ten + ('tré' if unit == 3 else ones[unit] if unit else '')
    head, rest = divmod(n, 100)
    return ('' if head == 1 else ones[head]) + 'cento' + (_italian(rest) if rest else '')


def _portuguese(n):
    ones = ('zero um dois três quatro cinco seis sete oito nove dez onze doze treze catorze quinze dezesseis '
            'dezessete dezoito dezenove').split()
    tens = '- - vinte trinta quarenta cinquenta sessenta setenta oitenta noventa'.split()
    hundreds = '- cento duzentos trezentos quatrocentos quinhentos seiscentos setecentos oitocentos novecentos'.split()
    if n < 20:
        return ones[n]
    if n < 100:
        return tens[n // 10] + (f' e {ones[n % 10]}' if n % 10 else '')
    if n == 100:
        return 'cem'
    head, rest = divmod(n, 100)
    return hundreds[head] + (f' e {_portuguese(rest)}' if rest else '')


def _variants(language, n, text):
    out = {text}
    if language == 'en':
        out.add(text.replace('hundred ', 'hundred and '))
        if n >= 100 and n < 200:
            out.add('a ' + text[len('one '):])
            out.add(text[len('one '):])
    elif language == 'es':
        if text.endswith('uno'):
            out |= {text[:-1], text[:-1] + 'a'}           # un, una; veintiún; ciento un
        if text == 'veintiuno':
            out.add('veintiún')
        out |= {t.replace('ientos', 'ientas') for t in list(out)}   # doscientas, quinientas
    elif language == 'pt':
        out |= {re.sub(r'\bum$', 'uma', text), re.sub(r'\bdois$', 'duas', text),
                text.replace('dezesseis', 'dezasseis').replace('dezessete', 'dezassete').replace('dezenove', 'dezanove'),
                text.replace('catorze', 'quatorze'), text.replace('entos', 'entas')}
    elif language == 'it':
        if text.endswith('uno'):
            out |= {text[:-1], text[:-1] + 'a'}
        if 'centoo' in text:
            out.add(text.replace('centoo', 'cento'))      # centotto, centottanta
    elif language == 'de':
        if text.startswith('einhundert'):
            out.add(text[len('ein'):])
    elif language == 'sv':
        if n == 1 or (n > 20 and n < 100 and n % 10 == 1):
            out.add(text[:-3] + 'en')                       # en, tjugoen
        if n >= 100:
            out.add(text.replace('hundra', ' hundra ').strip())     # två hundra femtio
            if n < 200:
                out.add('ett' + text)
    elif language == 'no':
        if n % 10 == 1 and n > 20 and n < 100:
            out.add(text[:-2] + 'ett')
        if 20 < n < 100 and n % 10:
            out.add(f'{_norwegian(n % 10)}og{text[:-len(_norwegian(n % 10))]}')     # femogtjue (older form)
        out |= {t.replace(' og ', ' ') for t in list(out)}
        out |= {t.replace('sju', 'syv').replace('tretti', 'tredve') for t in list(out)}
        if 100 <= n < 200:
            out |= {'ett ' + t for t in list(out)}
    elif language == 'da':
        out |= {t.replace(' og ', ' ') for t in list(out)}
        if 100 <= n < 200:
            out |= {'et ' + t for t in list(out)}
    elif language == 'nl':
        out |= {t.replace('ën', 'en') for t in list(out)}
        if text == 'een':
            out.add('één')
    elif language == 'fr':
        if n >= 17 and n % 10 == 1 and n < 70:
            out.add(text.replace(' et un', ' un'))
        if 70 <= n < 100:                                # Belgian/Swiss septante, huitante/octante, nonante
            unit = n % 10
            for word in {70: ('septante',), 80: ('huitante', 'octante'), 90: ('nonante',)}[n - unit]:
                out.add(word + ('' if not unit else ' et un' if unit == 1 else ' ' + french(unit)))
    out |= {_plain(t) for t in list(out)}
    return out


_GENERATORS = (('en', english), ('es', spanish), ('fr', french), ('de', german), ('it', _italian),
               ('pt', _portuguese), ('sv', _swedish), ('no', _norwegian), ('da', _danish), ('nl', _dutch))
_EXTRA_WORDS = {
    # One as an article or pronoun in many languages: counted only next to a unit (see _WEAK).
    'en': 1, 'ett': 1, 'et': 1, 'un': 1, 'une': 1, 'uno': 1, 'una': 1, 'um': 1, 'uma': 1, 'ein': 1, 'eine': 1,
    'einen': 1, 'einem': 1, 'einer': 1, 'eines': 1, 'een': 1, 'one': 1,
    'half': Decimal('0.5'), 'halv': Decimal('0.5'), 'halva': Decimal('0.5'), 'halvt': Decimal('0.5'),
    'halb': Decimal('0.5'), 'halbe': Decimal('0.5'), 'halben': Decimal('0.5'), 'halber': Decimal('0.5'),
    'halbes': Decimal('0.5'), 'halve': Decimal('0.5'), 'demi': Decimal('0.5'), 'demie': Decimal('0.5'),
    'medio': Decimal('0.5'), 'media': Decimal('0.5'), 'mezzo': Decimal('0.5'), 'mezza': Decimal('0.5'),
    'meio': Decimal('0.5'), 'meia': Decimal('0.5'),
    'dozen': 12, 'dussin': 12, 'dutzend': 12, 'docena': 12, 'douzaine': 12, 'dozzina': 12, 'dúzia': 12, 'duzia': 12,
}
# Number words that are also ordinary words in some language (article, pronoun, preposition, noun).
_WEAK = frozenset((
    'en', 'ett', 'et', 'to', 'ni', 'ti', 'un', 'une', 'uno', 'una', 'um', 'uma', 'ein', 'eine', 'einen', 'einem',
    'einer', 'eines', 'een', 'één', 'one', 'sei', 'sex', 'elf', 'otto', 'cent', 'dos', 'due', 'once', 'tio', 'null',
    'nul', 'onze', 'tien', 'neuf', 'sept', 'fire', 'medio', 'media', 'mezzo', 'mezza', 'meio', 'meia', 'demi',
))
# Weak number words that also count in a spoken series ("one, two, three", "uno, dos, tres"). Articles and
# prepositions ("en", "et", "to", "un", "ein") are left out: "en trois jours" and "up to five" are not series.
_SERIES_WEAK = frozenset('one uno ett dos due sei sex elf otto once tio null nul onze tien neuf sept fire'.split())
# With a known source language, a weak word that is only a number in that language counts like any number word
# ("tengo dos perros" -> "tengo tres perros"), and "mil" is a thousand (es, pt) or a Scandinavian mile (sv, no, da).
_NUMBER_IN = {'es': {'dos', 'once'}, 'it': {'due', 'sei', 'otto'}, 'sv': {'sex', 'tio'},
              'no': {'to', 'ni', 'ti', 'fire'}, 'da': {'to', 'ni', 'ti', 'fire'}, 'de': {'elf'},
              'nl': {'elf', 'tien'}, 'fr': {'sept', 'onze'}, 'pt': {'onze'}}
_MIL_IN = {'es': Decimal(1000), 'pt': Decimal(1000), 'sv': None, 'no': None, 'da': None}
_LANGUAGE_NAMES = {'english': 'en', 'spanish': 'es', 'french': 'fr', 'german': 'de', 'italian': 'it',
                   'portuguese': 'pt', 'swedish': 'sv', 'norwegian': 'no', 'danish': 'da', 'dutch': 'nl',
                   'nb': 'no', 'nn': 'no'}
_LANGUAGE = ContextVar('meaning_guard_language', default=None)


def _language_code(language):
    from language_registry import macro
    raw = str(language or '').strip().casefold()
    return macro(raw) or _LANGUAGE_NAMES.get(raw, raw) or None
_BIG = {
    Decimal(1000): 'thousand thousands tusen tusind tausend duizend mille mila',
    Decimal(10) ** 6: ('million millions miljon miljoner millioner millionen miljoen miljoenen millón millon millones '
                       'milione milioni milhão milhao milhões milhoes'),
    Decimal(10) ** 9: ('billion billions miljard miljarder milliard milliarder milliards milliarde milliarden '
                       'miliardo miliardi bilhão bilhao bilhões bilhoes'),
}
_MULTIPLIERS = {word: value for value, words in _BIG.items() for word in words.split()}
_THOUSAND_ROOTS = ('tausend', 'tusen', 'tusind', 'duizend', 'mila', 'mille')
_JOINERS = frozenset(('and', 'och', 'og', 'und', 'en', 'e', 'et', 'y'))


def _build_phrases():
    phrases, conflicts = {}, set()
    for language, speller in _GENERATORS:
        for n in range(1000):
            for text in _variants(language, n, speller(n).casefold()):
                key = tuple(text.split())
                if key in phrases and phrases[key] != n:
                    conflicts.add(key)                   # keep the first language's value (es "tres" 3, not da 60)
                    continue
                phrases.setdefault(key, Decimal(n))
    for word, value in _EXTRA_WORDS.items():
        phrases.setdefault((word,), Decimal(value))
    return phrases, frozenset(conflicts)


_PHRASES, PHRASE_CONFLICTS = _build_phrases()
_MAX_PHRASE = max(len(key) for key in _PHRASES)
_NUMBER_WORDS = frozenset(key[0] for key in _PHRASES if len(key) == 1) | frozenset(_MULTIPLIERS) | {'mil'}

# Units: (canonical, strong). A strong unit (currency, percent) counts wherever it stands; a weak one (measure,
# time, a currency word that is also an ordinary word) only when it is written with a number.
_STRONG_UNITS = {
    'dollar': '$ usd dollar dollars dollarn dollarna dollaren dólar dólares dolar dolares dollaro dollari',
    'euro': '€ eur euro euros euron eurona euroen euroene',
    'pound': '£ gbp pund punden pfund sterling',
    'krona': 'kr krona kronor kronan kronorna krone kroner kronen kronerne kronene',
    'sek': 'sek', 'nok': 'nok', 'dkk': 'dkk', 'cad': 'cad', 'aud': 'aud', 'nzd': 'nzd',
    'cent': '¢ cents centavo centavos céntimo céntimos centimo centimos centime centimes centesimo centesimi',
    'ore': 'öre öret øre', 'penny': 'pence penny pennies',
    'yen': '¥ jpy yen', 'yuan': 'cny rmb yuan renminbi',
    'rupee': '₹ inr rupee rupees rupie rupien rupia rupias roupie roupies',
    'ruble': '₽ rub ruble rubles rouble roubles rubel rubeln rublo rublos', 'franc': 'chf franc francs franken',
    'lira': '₺', 'won': '₩ krw',
    'percent': '% percent procent prozent prosent pct porcentaje', 'permille': '‰ promille',
}
_WEAK_UNITS = {
    'dollar': 'buck bucks', 'pound': 'pound pounds quid libra libras livre livres', 'cent': 'cent',
    'peso': 'peso pesos', 'franc': 'franco francos franchi', 'lira': 'lira lire try',
    'meter': 'm meter meters metre metres metro metros mètre mètres metri metern metrar meteren',
    'km': ('km kilometer kilometers kilometre kilometres kilómetro kilómetros kilometro kilometros kilomètre '
           'kilomètres chilometro chilometri quilômetro quilômetros quilometro quilometros kilometern kilometrar'),
    'cm': 'cm centimeter centimeters centimetre centimetres centímetro centímetros centimètre centimètres centimetro centimetri',
    'mm': 'mm millimeter millimeters millimetre millimetres milímetro milímetros millimètre millimètres millimetro millimetri',
    'mile': 'mile miles milla millas meile meilen mijl mijlen miglio miglia', 'mil': 'mil',
    'foot': 'ft foot feet fot fuss pie pies pied pieds piede piedi pé pés',
    'inch': 'inch inches tum zoll pulgada pulgadas pouce pouces pollice pollici polegada polegadas',
    'yard': 'yd yard yards',
    'kg': ('kg kilo kilos kilogram kilograms kilogramme kilogrammes kilogramm kilogramo kilogramos chilo '
           'chilogrammo chilogrammi quilo quilos'),
    'g': 'g gram grams gramm gramme grammes gramo gramos grammo grammi grama gramas',
    'ton': 'ton tons tonne tonnes tonn tonnen tonelada toneladas tonnellata tonnellate', 'lb': 'lb lbs',
    'oz': 'oz ounce ounces unze unzen onza onzas',
    'liter': 'l liter liters litre litres litro litros litri litern', 'ml': 'ml milliliter milliliters millilitre',
    'dl': 'dl deciliter', 'cl': 'cl', 'gallon': 'gallon gallons gallone gallonen galón galones',
    'degree': '° degree degrees grad grader graden grados grado gradi degré degrés graus grau',
    'degree_c': 'celsius', 'degree_f': 'fahrenheit', 'kelvin': 'kelvin',
    'km/h': 'km/h kmh kph', 'mph': 'mph mi/h', 'm/s': 'm/s',
    'second': ('s sec secs second seconds sekund sekunder sekunden sekunde sekundet sekunderna sekundene segundo '
               'segundos seconde secondes secondo secondi'),
    'minute': 'min mins minute minutes minut minuter minuten minuterna minutter minutt minuttene minuto minutos minuti',
    'hour': ('h hr hrs hour hours timme timmar timmen timmarna time timer timen timene stunde stunden hora horas '
             'heure heures ora ore uur'),
    'day': 'day days dag dagar dagen dagarna dage dager dagene tag tage tagen día días dia dias jour jours giorno giorni',
    'week': ('week weeks vecka veckor veckan veckorna uke uker uka uken uge uger ugen woche wochen semana semanas '
             'semaine semaines settimana settimane weken'),
    'month': ('month months månad månader månaden måned måneder måneden monat monate monaten mes meses mois mese '
              'mesi maand maanden'),
    'year': 'year years år året åren jahr jahre jahren año años ano anos ans année années anno anni jaar jaren',
}
_UNIT_PHRASES = {('per', 'cent'): ('percent', True), ('pour', 'cent'): ('percent', True),
                 ('por', 'ciento'): ('percent', True), ('per', 'cento'): ('percent', True),
                 ('por', 'cento'): ('percent', True), ('°', 'c'): ('degree_c', False), ('°', 'f'): ('degree_f', False)}
for _strong, _table in ((True, _STRONG_UNITS), (False, _WEAK_UNITS)):
    for _canonical, _words in _table.items():
        for _word in _words.split():
            _UNIT_PHRASES.setdefault((_word,), (_canonical, _strong))
_MAX_UNIT = max(len(key) for key in _UNIT_PHRASES)

_PREFIXES = frozenset('$ € £ ¥ ₹ ₽ ₩ ₺ usd eur gbp sek nok dkk cad aud nzd try jpy chf inr rub cny krw kr'.split())
# Only directly after a number: letters and words that are common words on their own.
_ATTACHED_ONLY = frozenset('m s g h l hr ft yd lb oz dl cl ml cm mm km kg min mes time timer ore ora tag dia ano '
                           'pie pies fot grad ton mil cent'.split())
_ORDINALS = frozenset('st nd rd th e er re ème eme º ª te ste de do da o a'.split())
_RANGE_WORDS = frozenset('to till bis tot til à a al au hasta until through thru até'.split())
_MINUS_WORDS = frozenset('minus menos moins meno'.split())
_WINDOW = 3                     # a weak unit within three words after a number: "15 km per hour"

_TOKEN = re.compile(r"(?P<num>\d+(?:[.,:   ]\d+)*)"
                    r"|(?P<sym>[%‰°€$£¥₹₽₩₺¢])"
                    r"|(?P<word>[^\W\d_]{1,3}/[^\W\d_]{1,2}(?![^\W\d_])|[^\W\d_]+(?:'[^\W\d_]+)*)"
                    r"|(?P<dash>[-+])")


class _Token:
    __slots__ = ('kind', 'text', 'gap')

    def __init__(self, kind, text, gap):
        self.kind, self.text, self.gap = kind, text, gap

    @property
    def spaced(self):           # only white space between this token and the previous one
        return not self.gap.strip()


def _tokens(text):
    text = unicodedata.normalize('NFC', str(text)).translate(_APOSTROPHES).translate(_DASHES)
    text = re.sub(r'(?<=[^\W\d_])-(?=[^\W\d_])', ' ', text)        # vingt-cinq, twenty-five
    text = text.casefold()
    tokens, end = [], 0
    for match in _TOKEN.finditer(text):
        tokens.append(_Token(match.lastgroup, match.group(), text[end:match.start()]))
        end = match.end()
    return tokens


def _digits(text):
    text = ''.join(str(unicodedata.decimal(c)) if c.isdigit() else c for c in text)
    if ':' in text:
        return 'time:' + text
    groups = re.split(r'[   ]', text)
    if len(groups) > 1:
        if not all(re.fullmatch(r'\d{3}', g) for g in groups[1:]) or not re.fullmatch(r'\d{1,3}', groups[0]):
            return 'raw:' + text
        text = ''.join(groups)
    marks = [c for c in text if c in '.,']
    parts = re.split(r'[.,]', text)
    if len(set(marks)) == 2:
        last = max(text.rfind('.'), text.rfind(','))
        text = re.sub(r'[.,]', '', text[:last]) + '.' + text[last + 1:]
    elif marks:
        if all(len(p) == 3 for p in parts[1:]) and 1 <= len(parts[0]) <= 3 and parts[0] != '0':
            text = ''.join(parts)
        elif len(parts) == 2:
            text = parts[0] + '.' + parts[1]             # 3,5 / 3.5 / 1,50
        else:
            return 'raw:' + text
    if len(text) > 1 and text.startswith('0') and not text.startswith('0.'):
        return 'raw:' + text
    try:
        return Decimal(text)
    except InvalidOperation:
        return 'raw:' + text


def _show(value):
    return format(value.normalize(), 'f') if isinstance(value, Decimal) else value


def _word_value(word):
    value = _PHRASES.get((word,))
    if value is not None:
        return value
    for root in _THOUSAND_ROOTS:
        if root in word and word != root:
            head, tail = word.split(root, 1)
            tail = re.sub(r'^(?:und|en|og|e)(?=.)', '', tail) if tail and _PHRASES.get((tail,)) is None else tail
            head_value = Decimal(1) if not head else _PHRASES.get((head,))
            tail_value = Decimal(0) if not tail else _PHRASES.get((tail,))
            if head_value is not None and tail_value is not None and tail_value < 1000 and head_value < 1000:
                return head_value * 1000 + tail_value
    return None


def _unit_at(tokens, i):
    for length in range(min(_MAX_UNIT, len(tokens) - i), 0, -1):
        part = tokens[i:i + length]
        if any(not t.spaced and t.gap for t in part[1:]):
            continue
        found = _UNIT_PHRASES.get(tuple(t.text for t in part))
        if found:
            return found[0], found[1], length
    return None


def _strong_currency_at(tokens, i):
    found = i < len(tokens) and tokens[i].spaced and _unit_at(tokens, i)
    return bool(found) and found[1]


def _phrase_at(tokens, i):
    if i >= len(tokens) or tokens[i].kind != 'word':
        return None
    for length in range(min(_MAX_PHRASE, len(tokens) - i), 0, -1):
        part = tokens[i:i + length]
        if any(t.kind != 'word' or not t.spaced for t in part[1:]):
            continue
        if length == 1:
            value = _word_value(part[0].text)
        else:
            value = _PHRASES.get(tuple(t.text for t in part))
        if value is not None:
            word = part[0].text
            return value, i + length, length == 1 and word in _WEAK and word not in _NUMBER_IN.get(_LANGUAGE.get(), ())
    return None


def _multiplier_at(tokens, i, first=False):
    if i >= len(tokens) or tokens[i].kind != 'word' or not (first or tokens[i].spaced):
        return None
    word = tokens[i].text
    if word == 'mil':
        # Spanish/Portuguese thousand ("dos mil euros", "mil quinientos") or a Swedish/Norwegian mile ("två mil").
        if _LANGUAGE.get() in _MIL_IN:
            return _MIL_IN[_LANGUAGE.get()]
        if _strong_currency_at(tokens, i + 1) or _number_starts(tokens, i + 1) or (
                i + 1 < len(tokens) and tokens[i + 1].spaced and tokens[i + 1].text in _MULTIPLIERS):
            return Decimal(1000)
        return None
    return _MULTIPLIERS.get(word)


def _number_starts(tokens, i):
    if i >= len(tokens) or not tokens[i].spaced:
        return False
    if tokens[i].kind == 'num':
        return True
    found = _phrase_at(tokens, i)
    return bool(found) and not found[2]


def _series_gap(token):
    return token.gap.strip() in ('', ',')


def _in_series(tokens, i, depth=0):
    if depth > 8 or tokens[i].text not in _SERIES_WEAK or i + 1 >= len(tokens) or not _series_gap(tokens[i + 1]):
        return False
    following = _phrase_at(tokens, i + 1)
    return bool(following) and (not following[2] or _in_series(tokens, i + 1, depth + 1))


def _number_at(tokens, i, allow_weak=False):
    token = tokens[i]
    weak = False
    if token.kind == 'num':
        value, end = _digits(token.text), i + 1
    elif _multiplier_at(tokens, i, first=True) is not None:
        value, end = None, i                               # "thousand dollars", "mil euros", "mille"
    else:
        found = _phrase_at(tokens, i)
        if not found:
            return None
        value, end, weak = found
    if value is None or isinstance(value, Decimal):
        total, current, last = Decimal(0), value, None
        while True:
            multiplier = _multiplier_at(tokens, end, first=end == i)
            if multiplier is None or (last is not None and multiplier >= last):
                break
            total += (current if current is not None else Decimal(1)) * multiplier
            current, last, end, weak = None, multiplier, end + 1, False
            k = end + 1 if end < len(tokens) and tokens[end].text in _JOINERS and tokens[end].spaced else end
            following = None
            if k < len(tokens) and tokens[k].spaced:
                if tokens[k].kind == 'num' and isinstance(_digits(tokens[k].text), Decimal):
                    following = (_digits(tokens[k].text), k + 1)
                else:
                    phrase = _phrase_at(tokens, k)
                    following = phrase[:2] if phrase else None
            if following and following[0] < multiplier:
                current, end = following
        value = total + (current if current is not None else Decimal(0))
    if weak and not allow_weak:
        # "en", "one", "un", "ein" ... count as a number only when a unit follows: "en krona", "one dollar".
        if not (end < len(tokens) and tokens[end].spaced and _unit_at(tokens, end)) and not _in_series(tokens, i):
            return None
    return value, end


def quantities(text, language=None):
    reset = _LANGUAGE.set(_language_code(language))
    try:
        return _quantities(_tokens(text))
    finally:
        _LANGUAGE.reset(reset)


def _quantities(tokens):
    items, i, after_number, prefix, dash_range = [], 0, None, None, False
    while i < len(tokens):
        token = tokens[i]
        previous_number = after_number == i and items and items[-1][0] == 'n'
        # A range between two numbers: 15-20, 15 - 20, 15 to 20, quince a veinte, 15 bis 20.
        if previous_number and token.spaced and (token.text == '-' or token.text in _RANGE_WORDS) \
                and i + 1 < len(tokens) and (tokens[i + 1].spaced or token.text == '-') \
                and (tokens[i + 1].kind == 'num' or (tokens[i + 1].kind == 'word' and _number_at(tokens, i + 1, True))
                     or (tokens[i + 1].text in _PREFIXES and i + 2 < len(tokens) and tokens[i + 2].kind == 'num')):
            items.append(('-',))
            dash_range = token.text == '-'
            i += 1
            continue
        sign = ''
        if (token.kind == 'dash' and i + 2 < len(tokens)
                and tokens[i+1].text in _PREFIXES and tokens[i+1].spaced
                and tokens[i+2].kind == 'num' and tokens[i+2].spaced):
            # A sign before a currency belongs to the value too. Ranges were handled above.
            prefix = _unit_at(tokens, i+1)[0]
            sign, start = token.text, i + 2
        elif token.kind == 'dash' and i + 1 < len(tokens) and tokens[i + 1].kind == 'num' and not tokens[i + 1].gap:
            sign, start = ('-' if token.text == '-' else '+'), i + 1
        elif token.text in _MINUS_WORDS and i + 1 < len(tokens) and _number_starts(tokens, i + 1):
            sign, start = '-', i + 1
        else:
            start = i
        series = (after_number == start and items and items[-1][0] == 'n' and _series_gap(tokens[start])
                  and tokens[start].text in _SERIES_WEAK)          # "three, two, one"
        found = _number_at(tokens, start, allow_weak=bool(items) and items[-1] == ('-',) or series)
        if found:
            value, end = found
            unit, ordinal = prefix, False
            prefix = None
            if end < len(tokens) and tokens[end].kind == 'word' and not tokens[end].gap and tokens[start].kind == 'num':
                suffix = tokens[end].text           # letters written onto the digits: 15th, 3d, 15km
                if suffix in _ORDINALS:
                    ordinal, end = True, end + 1
                elif not _unit_at(tokens, end):
                    unit, end = unit or 'x:' + suffix, end + 1
            if end < len(tokens) and tokens[end].spaced:
                attached = _unit_at(tokens, end)
                if attached and (unit is None or unit == attached[0]):
                    unit, end = attached[0], end + attached[2]
            value = _show(value)
            if sign and value != '0':
                value = sign + value                 # -15 != 15; +15 is kept as written
            if len(items) >= 2 and items[-1] == ('-',) and items[-2][0] == 'n':
                left = items[-2]                     # 15-20 kg == 15 kg - 20 kg; $15-20 == $15-$20
                if left[2] is None and unit is not None:
                    items[-2] = (left[0], left[1], unit, left[3])
                elif unit is None and left[2] is not None and dash_range:
                    unit = left[2]                   # not "15 dollars to 20 people"
            items.append(('n', value, unit, ordinal))
            i = after_number = end
            continue
        unit = _unit_at(tokens, i) if token.kind in ('word', 'sym') else None
        if unit:
            canonical, strong, length = unit
            written = ' '.join(t.text for t in tokens[i:i + length])
            if written in _PREFIXES and i + length < len(tokens) and tokens[i + length].kind == 'num' \
                    and tokens[i + length].spaced:
                prefix = canonical
            elif strong:
                items.append(('u', canonical))
            elif (after_number is not None and i - after_number < _WINDOW and written not in _ATTACHED_ONLY
                  and len(written) > 2):
                items.append(('u', canonical))
            i += length
            continue
        i += 1
    return items


def quantity_words(text):
    return [t.text for t in _tokens(text) if t.kind != 'dash' and (
        t.text in _NUMBER_WORDS or _word_value(t.text) is not None or (t.text,) in _UNIT_PHRASES)]


def _swapped_number_words(before, after, language=None):
    words = [[t.text for t in _tokens(text) if t.kind == 'word'] for text in (before, after)]
    reset = _LANGUAGE.set(_language_code(language))
    try:
        return _swapped(words)
    finally:
        _LANGUAGE.reset(reset)


def _swapped(words):
    for tag, a, b, c, d in SequenceMatcher(None, *words, autojunk=False).get_opcodes():
        if tag != 'replace':
            continue
        # Words that can also be a unit ("cent" in "per cent", "mil") are left to quantities().
        left = [_word_value(w) for w in words[0][a:b] if (w,) not in _UNIT_PHRASES and _word_value(w) is not None]
        right = [_word_value(w) for w in words[1][c:d] if (w,) not in _UNIT_PHRASES and _word_value(w) is not None]
        if left and right and left != right:
            return True
    return False


def _canonical_negation(token):
    word = core(token)
    return "can't" if word in ('cannot', "can't", 'cant') else word



# Only a positively recognised construction frees such a word. Everything else keeps counting as a negation.
_QUOTES = re.compile(r'["“”„«»]')
_FEMININE = frozenset(('bok jente jenta dame kvinne kone søster syster mor datter dotter geit ku høne katte hytte hytta stue stove seng dør '
                       'klokke flaske kasse kiste veske veske øks bygd grend gate vei bru øy elv strand uke veke natt helg stund tid side '
                       'rekning regning avis vise historie historia lue skjorte bukse jakke pære kake suppe krone mark lampe hylle '
                       'pakke mappe nål pute dyne sag skål gryte panne pumpe kule kiste løgn gave gåve reise ferje ferge').split())
_NO_ADJECTIVES = frozenset(('stor lita liten ny gammal gammel god fin ung lang heil hel halv anna annan rik fattig raud rød blå grøn grønn '
                            'svart kvit hvit dyr billig vakker pen sterk tung einaste eneste').split())
_NO_PREPOSITIONS = frozenset('i på med til av frå fra'.split())
_NO_AFTER_NEGATION = frozenset(('er var har hadde kan kunne vil ville skal skulle må måtte får fikk fekk blir ble vart gjer gjør veit vet '
                                'heller lenger lenge meir mer bare berre jeg eg du han hun ho vi de dei dere det den dette meg deg ham henne '
                                'oss dem at om som når hva kva her der nå no så i på med til av for frå fra og eller').split())
_FR_DETERMINERS = frozenset(('un une le la les ce cet cette ces chaque quelque quelques toute telle quelle quel mon ma mes ton ta tes son sa '
                             'ses notre votre nos vos leur leurs au aux du seule seul autre première premier dernière dernier jeune même '
                             'grande petit petite faux deux trois quatre cinq six sept huit neuf dix').split())
_FR_BEFORE_STEP = frozenset(('un le les ce ces chaque quelques quel mon mes ton tes son ses notre nos votre vos leur leurs au aux du '
                             'premier dernier petit petits grand grands faux').split())
_FR_NUMBERS = frozenset(french(n) for n in range(2, 100)) | {'cent', 'mille'}
_MONTH_BEFORE = {
    'no': frozenset('i til frå fra før etter siden sidan innan innen medio primo ultimo'.split()),
    'de': frozenset('im am ab bis seit ende anfang mitte vom zum'.split()),
    'fr': frozenset('en de début fin mi depuis premier 1er'.split()),
}
_AMBIGUOUS_NEGATIONS = {'no': frozenset(('ei', 'eit', 'mai')), 'de': frozenset(('mai',)),
                        'fr': frozenset(('personne', 'pas', 'mai'))}


def _ambiguous_negation(tokens, i, code):
    word = core(tokens[i])
    joined = lambda left, right: bool(re.search(r"[\w'’]$", left) and re.match(r'\w', right))
    before = core(tokens[i - 1]).split("'")[-1] if i and joined(tokens[i - 1], tokens[i]) else ''
    after = [core(t) for t in tokens[i + 1:i + 3]]
    if not after or not joined(tokens[i], tokens[i + 1]):
        after = []
    elif len(after) > 1 and not joined(tokens[i + 1], tokens[i + 2]):
        after = after[:1]
    following = after[0] if after else ''
    if word == 'mai':
        dated = i and re.fullmatch(r'\d{1,2}\.?', tokens[i - 1])
        return False if (dated or before in _MONTH_BEFORE[code] or re.fullmatch(r'\d{4}', following)
                         or following in ('måned', 'månad')) else None
    if code == 'no':
        if word == 'eit':
            return False                                 # the neuter article; Norwegian never denies with it
        if not following:
            return True
        noun = after[1] if following in _NO_ADJECTIVES and len(after) > 1 else following
        if noun in _FEMININE or len(noun) > 5 and noun.endswith(('ing', 'het', 'heit', 'inne')) and not noun.endswith('ting'):
            return False                                 # feminine agreement
        if before == 'eller' or following in _NO_AFTER_NEGATION:
            return True
        return False if before in _NO_PREPOSITIONS and len(following) > 2 else None
    # French. Without punctuation "un pas deux" may be "one, not two".
    if following and (following[0].isdigit() or following in _FR_NUMBERS):
        return None
    if word == 'personne':
        if before in _FR_DETERMINERS:
            return False
        denied = any(re.match(r"(?:ne$|n')", core(t).split("qu'")[-1]) for t in tokens)
        if before in ('par', 'en') and not denied:
            return False                                 # "15 euros par personne", "en personne"
        return True if denied or len(tokens) == 1 else None
    if before in ('le', 'les', 'leur') and i > 1 or before[:1].isdigit() or before in _FR_NUMBERS:
        return None                                      # "touche les pas", "j'en veux deux pas plus"
    if before in _FR_BEFORE_STEP:
        return None if following in ('mal', 'plus', 'très', 'trop', 'si', 'encore') else False
    return True


def ambiguous_negations(text, language=None):
    code = _language_code(language)
    words = _AMBIGUOUS_NEGATIONS.get(code, ())
    if not words:
        return []
    text = unicodedata.normalize('NFC', str(text))
    tokens, quoted = text.split(), bool(_QUOTES.search(text))
    found = [(core(t), _ambiguous_negation(tokens, i, code)) for i, t in enumerate(tokens) if core(t) in words]
    # A quotation may be in another language: there a word is never freed.
    return [(word, None if quoted and verdict is False else verdict) for word, verdict in found]


def negation_state(text, language=None):
    counts = negations(text, language)
    unclear = Counter(word for word, verdict in ambiguous_negations(text, language) if verdict is None)
    return 'present' if counts - unclear else 'unclear' if counts else 'absent'


def negations(text, language=None):
    counts = Counter(_canonical_negation(token) for token in str(text).split() if is_negation(token))
    counts -= Counter(word for word, verdict in ambiguous_negations(text, language) if verdict is False)
    # These negators can occur inside an unspaced expression.
    counts.update(re.findall(r'没有|沒有|不|没|沒|無|无|非|未|别|別|不要|ない|ません|ぬ|なかった', str(text)))
    return counts


def _edit_negations(text, language):
    return negations(text) - Counter(w for w, verdict in ambiguous_negations(text, language)
                                     if verdict is False and w in ('ei', 'eit'))


def names(text):
    tokens = str(text).split()
    result = Counter()
    for i, token in enumerate(tokens):
        body = re.sub(r'^\W+', '', token)
        if i and body[:1].isupper() and not re.search(r'[.!?…]["\'”’»)\]]*$', tokens[i - 1]) and core(token) != 'i':
            result[core(token)] += 1
    return result


def _number_context(text, language):
    # Spanish and Danish share a spelling with different values. Resolve it
    # only in the comparison copy, never in the transcript or its word times.
    if language == 'da':
        return re.sub(r'\btres\b', '60', str(text), flags=re.I)
    return text


def _numeric_symbols(text):
    # Numeric characters outside Unicode decimal digits include Han numerals,
    # fractions and Roman numeral symbols. Preserve them in source order.
    return tuple(c for c in str(text) if not c.isdecimal() and c.isnumeric())


def meaning_change(before, after, language=None):
    kinds = []
    code = _language_code(language)
    if negations(before, code) != negations(after, code) or _edit_negations(before, code) != _edit_negations(after, code):
        kinds.append('negation')
    left, right = (_number_context(text, code) for text in (before, after))
    if (quantities(left, code) != quantities(right, code) or _swapped_number_words(left, right, code)
            or _numeric_symbols(before) != _numeric_symbols(after)):
        kinds.append('number')
    if names(before) != names(after):
        kinds.append('name')
    return kinds


def protected_word(token):
    if any(c in str(token) for c in '%‰€$£¥₹₽₩₺¢'):
        return True                                  # a currency or percent sign, also on its own
    body = re.sub(r'^\W+|\W+$', '', str(token))
    return bool(body) and (is_negation(body) or any(c.isnumeric() for c in body) or body[:1].isupper()
                           or bool(quantity_words(body)))
