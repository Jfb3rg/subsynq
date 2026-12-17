from language_map import LANGUAGE_CODES, MIN_LANGUAGE_PROBABILITY, number

METHOD = 'whole-track-language-inventory-v2'


def add_language(languages, language, probability):
    language = {'nb':'no','nob':'no','nno':'nn'}.get(language, language)
    probability = number(probability)
    if (language in LANGUAGE_CODES and probability is not None
            and MIN_LANGUAGE_PROBABILITY <= probability <= 1 and language not in languages):
        languages.append(language)
        languages.sort()


def readers(inventory):
    from language_readers import READERS, SPANISH_MEXICAN, reader_for
    if (inventory.get('status') != 'complete' or inventory.get('method') != METHOD
            or inventory.get('generator_exhausted') is not True
            or inventory.get('transcribe_calls') != 1):
        raise ValueError('Specialistval kräver hela v3-lyssningen till EOF.')
    languages = inventory.get('languages') or []
    if not languages:
        raise ValueError('Whisper v3 identifierade inget språk i ljudspåret.')
    if any(language not in READERS for language in languages):
        raise ValueError('Språkspecialist saknas för: '+', '.join(l for l in languages if l not in READERS))
    selected = [dict(reader_for(l)) for l in sorted(set(languages))]
    if 'es' in languages:
        selected.append({**SPANISH_MEXICAN, 'alternative_only':True})
    return list({reader['id']:reader for reader in selected}.values())
