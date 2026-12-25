import re

_EN_ONES = ('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen').split()
_EN_TENS = {2: 'twenty', 3: 'thirty', 4: 'forty', 5: 'fifty', 6: 'sixty', 7: 'seventy', 8: 'eighty', 9: 'ninety'}
_FR_ONES = 'zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize'.split()
_FR_TENS = {20: 'vingt', 30: 'trente', 40: 'quarante', 50: 'cinquante', 60: 'soixante'}
_TOKEN = re.compile(r'^(\W*)(\d{1,3})(\W*)$')


def english(number):
    if number < 20:
        return _EN_ONES[number]
    if number < 100:
        tens, unit = _EN_TENS[number // 10], number % 10
        return tens if not unit else f'{tens} {_EN_ONES[unit]}'
    head, rest = f'{_EN_ONES[number // 100]} hundred', number % 100
    return head if not rest else f'{head} {english(rest)}'


def french(number):
    if number < 17:
        return _FR_ONES[number]
    if number < 20:
        return f'dix {_FR_ONES[number - 10]}'
    if number < 70:
        tens, unit = _FR_TENS[number // 10 * 10], number % 10
        return tens if not unit else f'{tens} et un' if unit == 1 else f'{tens} {_FR_ONES[unit]}'
    if number < 80:
        return 'soixante et onze' if number == 71 else f'soixante {french(number - 60)}'
    if number < 100:
        return 'quatre vingts' if number == 80 else f'quatre vingt {french(number - 80)}'
    hundreds, rest = number // 100, number % 100
    head = 'cent' if hundreds == 1 else f'{_FR_ONES[hundreds]} cent' + ('s' if not rest else '')
    return head if not rest else f'{head} {french(rest)}'


def spell(text, language):
    speller = {'en': english, 'fr': french}.get(language)
    if speller is None:
        return text
    words = []
    for token in str(text or '').split():
        match = _TOKEN.match(token)
        words.append(f'{match.group(1)}{speller(int(match.group(2)))}{match.group(3)}' if match else token)
    return ' '.join(words)


_DE_UNITS = 'null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn siebzehn achtzehn neunzehn'.split()
_DE_TENS = '- - zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig'.split()
_ES_UNITS = ('cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince '
             'dieciséis diecisiete dieciocho diecinueve veinte veintiuno veintidós veintitrés veinticuatro '
             'veinticinco veintiséis veintisiete veintiocho veintinueve').split()
_ES_TENS = '- - - treinta cuarenta cincuenta sesenta setenta ochenta noventa'.split()
_ES_HUNDREDS = '- ciento doscientos trescientos cuatrocientos quinientos seiscientos setecientos ochocientos novecientos'.split()


def german(number):
    if number < 20:
        return _DE_UNITS[number]
    if number < 100:
        tens, unit = divmod(number, 10)
        before = ('ein' if unit == 1 else _DE_UNITS[unit]) + 'und' if unit else ''
        return before + _DE_TENS[tens]
    hundreds, rest = divmod(number, 100)
    return ('ein' if hundreds == 1 else _DE_UNITS[hundreds]) + 'hundert' + (german(rest) if rest else '')


def spanish(number):
    if number < 30:
        return _ES_UNITS[number]
    if number < 100:
        tens, unit = divmod(number, 10)
        return _ES_TENS[tens] + (' y ' + _ES_UNITS[unit] if unit else '')
    if number == 100:
        return 'cien'
    hundreds, rest = divmod(number, 100)
    return _ES_HUNDREDS[hundreds] + (' ' + spanish(rest) if rest else '')


def confirmation_numbers(text, language):
    speller = {'en': english, 'fr': french, 'de': german, 'es': spanish}.get(language)
    if not speller:
        return text
    def expand(token):
        match = _TOKEN.fullmatch(token)
        if not match or (len(match[2]) > 1 and match[2].startswith('0')):
            return token
        return match[1] + speller(int(match[2])) + match[3]
    return ' '.join(map(expand, text.split()))
