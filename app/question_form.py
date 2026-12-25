import re

# Check each proposed question separately. Never let a question elsewhere
# in the same recognition row turn a statement into a question.
_START = {
    'en': r'how|why|when|who|where|what|which|can (?:we|you|i)|do you|are you|is it',
    'sv': r'vad|vem|hur|varför|när|vart|vilk(?:a|en|et)|(?:kan|ska|är|har) (?:du|ni|vi)',
    'no': r'hvorfor|hvordan|hva|hvem|korleis|kva|kven|når|kan (?:du|vi)',
    'da': r'hvorfor|hvordan|hvad|hvem|hvornår|kan (?:du|vi)',
    'de': r'warum|wer|was|wo|wohin|woher|wie|wann|wieso|weshalb|(?:bist|hast|kannst|kommst|willst) du|ist das',
    'fr': r'qui|pourquoi|comment|quand|où|quel(?:le)?s?|est-ce que',
    'es': r'qué|quién(?:es)?|por qué|cómo|dónde|adónde|cuándo|cuál(?:es)?|cuánt[oa]s?',
    'it': r'perché|chi|che cosa|cosa|come|quando|dove',
    'pt': r'por que|quem|como|quando|onde|o que|qual',
    'nl': r'waarom|wie|wat|hoe|waar|wanneer',
    'fi': r'miksi|miten|mikä|kuka|missä|mitä|milloin|onko',
    'pl': r'dlaczego|kiedy|gdzie|jak|kto|co|czy',
    'cs': r'proč|kdy|kde|jak|kdo|co',
    'ru': r'почему|зачем|кто|что|где|куда|когда|как|откуда|сколько',
    'uk': r'чому|хто|що|де|куди|коли|як|скільки',
    'tr': r'neden|niçin|kim|ne|nerede|nasıl',
    'ar': r'هل|لماذا|ماذا|أين|متى|كيف',
    'hi': r'क्या|क्यों|कहाँ|कैसे|कब|कौन',
    'ta': r'என்ன|எங்கே|ஏன்|யார்',
}
_END = {'zh': '吗|嗎', 'yue': '嗎|咩|嘛', 'ja': 'ですか|ますか|なのか', 'ko': '니까|나요|가요'}


def supported(text, language):
    lang = re.split(r'[-_]', str(language or '').strip().casefold())[0]
    if lang in ('nb', 'nn'):
        lang = 'no'
    clause = text.strip().lstrip('¿').casefold()
    if not clause:
        return False
    if lang in _END:
        return bool(re.search('(?:' + _END[lang] + ')$', clause))
    if lang == 'de' and re.match(r'wie (?:gesagt|erwähnt|üblich|immer)\b', clause):
        return False
    # Without a language tag require a question construction. Isolated
    # question words collide with ordinary words in other languages.
    fallback = r'can (?:we|you|i)|do you|are you|is it|how (?:old|far|long|many|much) (?:is|are|do|does)'
    patterns = [_START.get(lang, '(?!)') if lang else fallback]
    return any(re.match('(?:' + pattern + r')(?=\s|[,\'’]|$)', clause) for pattern in patterns)
