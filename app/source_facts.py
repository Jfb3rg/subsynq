from collections import Counter, namedtuple
from functools import lru_cache
import re
import unicodedata

from meaning_guard import ambiguous_negations

LANGUAGES = ('en', 'sv', 'no', 'da', 'de', 'fr', 'es', 'it')
_ALIASES = {'nb': 'no', 'nn': 'no', 'english': 'en', 'swedish': 'sv', 'norwegian': 'no', 'danish': 'da', 'german': 'de',
            'french': 'fr', 'spanish': 'es', 'italian': 'it'}
_PRO_DROP = ('es', 'it')


def _w(text):
    return frozenset(text.split())


def _table(**groups):
    return {word: value for value, words in groups.items() for word in words.split()}


# ---- pronouns: person codes 1s 2 3m 3f 3x (gender open) 3n 1p 3p; case S, O or A (either) ----
_PRONOUNS = {
    'en': dict(S=_table(**{'1s': 'i', '3m': 'he', '3f': 'she', '1p': 'we', '3p': 'they'}),
               O=_table(**{'1s': 'me', '3m': 'him', '3f': 'her', '1p': 'us', '3p': 'them'}),
               A=_table(**{'2': 'you ya', '3n': 'it'}),
               P=_table(**{'1s': 'my mine', '2': 'your yours', '3m': 'his', '3f': 'hers', '1p': 'our ours', '3p': 'their theirs'})),
    'sv': dict(S=_table(**{'1s': 'jag', '2': 'du ni', '3m': 'han', '3f': 'hon', '1p': 'vi', '3p': 'de'}),
               O=_table(**{'1s': 'mig mej', '2': 'dig dej er eder', '3m': 'honom', '3f': 'henne', '1p': 'oss', '3p': 'dem'}),
               A=_table(**{'3x': 'hen', '3p': 'dom', '3n': 'den det'}),
               P=_table(**{'1s': 'min mitt mina', '2': 'din ditt dina ert era', '3m': 'hans', '3f': 'hennes',
                           '1p': 'vår vårt våra', '3p': 'deras', 'own': 'sin sitt sina'})),
    'no': dict(S=_table(**{'1s': 'jeg eg', '2': 'du', '3f': 'hun ho', '1p': 'vi', '3p': 'de'}),
               O=_table(**{'1s': 'meg', '2': 'deg', '3m': 'ham', '3f': 'henne', '1p': 'oss', '3p': 'dem'}),
               A=_table(**{'2': 'dere', '3m': 'han', '3n': 'den det'}),
               P=_table(**{'1s': 'min mitt mine', '2': 'din ditt dine deres', '3m': 'hans', '3f': 'hennes',
                           '1p': 'vår vårt våre', 'own': 'sin sitt sine'})),
    'da': dict(S=_table(**{'1s': 'jeg', '2': 'du', '3m': 'han', '3f': 'hun', '1p': 'vi', '3p': 'de'}),
               O=_table(**{'1s': 'mig', '2': 'dig jer', '3m': 'ham', '3f': 'hende', '1p': 'os', '3p': 'dem'}),
               A=_table(**{'3n': 'den det'}),
               P=_table(**{'1s': 'min mit mine', '2': 'din dit dine jeres', '3m': 'hans', '3f': 'hendes',
                           '1p': 'vores', '3p': 'deres', 'own': 'sin sit sine'})),
    'de': dict(S=_table(**{'1s': 'ich', '2': 'du', '3m': 'er', '1p': 'wir'}),
               O=_table(**{'1s': 'mich mir', '2': 'dich dir euch', '3m': 'ihn ihm', '1p': 'uns'}),
               A=_table(**{'3s': 'sie', '3n': 'es'}),
               P=_table(**{'1s': 'mein meine meinen meinem meiner meines', '2': 'dein deine deinen deinem deiner deines euer eure euren',
                           '3m': 'sein seine seinen seinem seiner seines', '1p': 'unser unsere unseren unserem unserer'})),
    'fr': dict(S=_table(**{'1s': "je j'", '2': 'tu', '3m': 'il', '1p': 'on', '3p': 'ils'}),
               O=_table(**{'1s': "me m' moi", '2': "te t' toi", '3p': 'leur eux'}),
               A=_table(**{'3f': 'elle', '1p': 'nous', '2': 'vous', '3p': 'elles', '3n': "ça cela c' ce"}),
               P=_table(**{'1s': 'mon ma mes', '2': 'ton ta tes votre vos', '1p': 'notre nos', '3p': 'leurs', '3s': 'son sa ses'})),
    'es': dict(S=_table(**{'1s': 'yo', '2': 'tú tu', '1p': 'nosotros nosotras'}),
               O=_table(**{'1s': 'me mí conmigo', '2': 'te ti contigo os', '1p': 'nos'}),
               A=_table(**{'2': 'usted ustedes vosotros', '3m': 'él', '3f': 'ella', '3p': 'ellos ellas', '3n': 'eso esto'}),
               P=_table(**{'1s': 'mi mis', '2': 'tus vuestro vuestra', '1p': 'nuestro nuestra nuestros nuestras', '3s': 'su sus'})),
    'it': dict(S=_table(**{'1s': 'io', '2': 'tu voi', '3m': 'egli', '3f': 'ella'}),
               O=_table(**{'1s': "mi m' me", '2': "ti t' te vi", '1p': 'ci'}),
               A=_table(**{'3m': 'lui', '3f': 'lei', '1p': 'noi', '3p': 'loro', '3n': 'ciò'}),
               P=_table(**{'1s': 'mio mia miei mie', '2': 'tuo tua tuoi tue vostro vostra', '1p': 'nostro nostra nostri nostre',
                           '3s': 'suo sua suoi sue'})),
}
# Clitics that are articles elsewhere: an object only directly before a verb, which a list of auxiliaries and the absence
# of a following noun cannot prove. They count when a clear subject stands directly before them.
_CLITICS = {'fr': _table(**{'3m': 'le', '3f': 'la', '3s': "l' lui", '3p': 'les'}),
            'es': _table(**{'3m': 'lo', '3f': 'la', '3s': 'le', '3p': 'los las les'}),
            'it': _table(**{'3m': 'lo gli', '3f': 'la le', '3s': "l'", '3p': 'li'})}
_REFLEXIVE = _w('sig själv själva själv sej seg selv selve sich selbst se si myself yourself himself herself itself ourselves '
                "yourselves themselves même sí s'")

# ---- prepositions by the role they give the person after them ----
_PREPOSITIONS = {
    'en': _table(to='to', by='by', of='from', w='with', f='for', without='without', x='about of on at against behind beside near like than '
                 'after before over under around in into through toward towards between'),
    'sv': _table(to='till åt', by='av', of='från', w='med', f='för', without='utan', x='om på hos mot bakom bredvid nära som än efter före '
                 'framför över under runt i mellan kring'),
    'no': _table(to='til', by='av', of='fra', w='med', f='for', without='uten', x='om på hos mot bak ved som enn etter før foran over under rundt i mellom'),
    'da': _table(to='til', by='af', of='fra', w='med', f='for', without='uden', x='om på hos mod bag ved som end efter før foran over under omkring i mellem'),
    'de': _table(to='zu an', by='von', w='mit', without='ohne', f='für', x='über auf bei gegen hinter neben wie als nach vor unter um in zwischen'),
    'fr': _table(to="à", by='par', of="de d'", w='avec', without='sans', f='pour', x='sur chez contre derrière comme que après avant devant sous entre vers'),
    'es': _table(to='a', by='por', of='de', w='con', without='sin', f='para', x='sobre contra detrás como que después antes ante bajo entre hacia en'),
    'it': _table(to='a', by='da', of='di', w='con', without='senza', f='per', x='su contro dietro come che dopo prima davanti sotto tra fra verso in'),
}
_AND = _w('and och og und et y e ed & samt')

# ---- clause openers. The first matching value is the clause type ----
_OPENERS = {
    'en': _table(IF='if unless provided', CAUSE='because cause since', THAT='that', WHEN='when while until once', REL='who whom which', BUT='but'),
    'sv': _table(IF='om ifall såvida', CAUSE='eftersom därför ty emedan', THAT='att', WHEN='när medan tills då', REL='som vilken', BUT='men utan'),
    'no': _table(IF='hvis dersom', CAUSE='fordi', THAT='at', WHEN='når mens da', REL='som', BUT='men'),
    'da': _table(IF='hvis', CAUSE='fordi', THAT='at', WHEN='når mens da', REL='som der', BUT='men'),
    'de': _table(IF='wenn falls sofern', CAUSE='weil denn', THAT='dass daß', WHEN='während bis', REL='', BUT='aber sondern'),
    'fr': _table(IF="si s'", CAUSE='car', THAT="que qu'", WHEN='quand lorsque', REL='qui', BUT='mais'),
    'es': _table(IF='si', CAUSE='porque', THAT='que', WHEN='cuando mientras', REL='quien', BUT='pero sino'),
    'it': _table(IF='se', CAUSE='perché perche', THAT='che', WHEN='quando mentre', REL='chi', BUT='ma'),
}
# Verbs of saying and thinking after which "that" is often left out.
_SAYING = {
    'en': _w('say says said think thinks thought know knows knew believe believes believed hope hopes hoped guess mean means meant wish '
             'told tell tells suppose bet sure afraid'),
    'sv': _w('säger sa sade tror trodde vet visste hoppas hoppades tycker tyckte menar menade önskar antar påstår'),
    'no': _w('sier sa tror trodde vet visste håper håpet synes mener mente'),
    'da': _w('siger sagde tror troede ved vidste håber synes mener mente'),
    'de': _w('sage sagt sagte glaube glaubt glaubte denke denkt dachte weiß hoffe hofft meine meint'),
}

# ---- negation ----
_NEGATION = {
    'en': _w('not never no nobody nothing none nowhere neither nor cannot cant dont wont isnt arent didnt doesnt aint without'),
    'sv': _w('inte ej icke aldrig ingen inget inga ingenting ingenstans varken utan'),
    'no': _w('ikke aldri ingen ingenting intet verken uten ikkje'),
    'da': _w('ikke aldrig ingen intet ingenting hverken uden'),
    'de': _w('nicht nie niemals kein keine keinen keinem keiner keines nichts niemand weder ohne'),
    'fr': _w("pas jamais rien personne aucun aucune ni sans ne n'"),
    'es': _w('no nunca jamás nada nadie ninguno ninguna ningún tampoco ni sin'),
    'it': _w('non mai niente nulla nessuno nessuna né senza'),
}
# Several of these in one clause are one negation.
_CONCORD = ('fr', 'es', 'it')
_YES = _w('yes yeah yep ja jo jepp jup oui si sí sì jaha doch')
_NO = _w('no nope nah nej nei nein non nä nix')
# Words that deny without a negation. With one of these the absence of a negation proves nothing.
_IMPLICIT = {
    'en': _w('hardly barely scarcely fail fails failed refuse refuses refused lack lacks lacking deny denies denied doubt doubts avoid '
             'avoided stop stopped quit miss missed missing rarely seldom few little unable impossible least less rather instead forget '
             'forgot forbid forbidden except but only far too nah hell'),
    'sv': _w('knappt knappast vägrar vägrade saknar saknade nekar nekade tvivlar undviker sluta slutade slutar missade sällan få lite '
             'omöjligt oförmögen glömde glöm förbjuden utom föga nätt'),
    'no': _w('knapt neppe nekter nektet mangler tviler unngå slutt sluttet sjelden få lite umulig glemte glem forbudt unntatt'),
    'da': _w('knap næppe nægter nægtede mangler tvivler undgå stop holdt sjældent få lidt umulig glemte glem forbudt undtagen'),
    'de': _w('kaum weigert weigerte fehlt fehlen leugnet zweifle zweifelt vermeiden aufhören hör selten wenig unmöglich vergaß vergessen verboten außer'),
    'fr': _w('peine guère refuse refusé manque doute évite éviter arrête arrêter rarement peu impossible oublié interdit sauf que'),
    'es': _w('apenas niega negó falta faltan duda evita evitar deja dejar raramente poco imposible olvidé olvidó prohibido salvo excepto'),
    'it': _w('appena rifiuta rifiutato manca dubita evita evitare smetti smettere raramente poco impossibile dimenticato vietato tranne'),
}
_ALL = _w('all everyone everybody everything every always alla allt allting alltid varje samtliga alle alt altid alltid hver tout tous toutes '
          'toujours todo todos todas siempre tutto tutti tutte sempre immer jeder jede jedes alles')

# ---- closed classes with a value. A phrase is matched before its parts; longest first ----
_CUES = {
    'modality': {
        'en': {'FREE': r"(?:do|does|did)(?: not|n't) (?:have|need) to|(?:do|does|did)(?: not|n't) need|need not|needn't|no need(?: to)?|not have to",
               'FORBID': r"must(?: not|n't| never)|may not|not allowed to|not supposed to", 'CANNOT': r"can't|cannot|can not",
               'MUST': "must|have to|has to|had to|having to|got to|gotta|need to|needs to|needed to|need|needs|needed",
               'MAYBE': 'maybe|perhaps|possibly|might|probably', 'SHOULD': 'should|ought to|had better|supposed to',
               'CAN': 'can|could|able to|may|allowed to'},
        'sv': {'FREE': r'behöv\w+ (?:\w+ )?inte|inte behöv\w+|slipper', 'FORBID': r'får (?:\w+ )?(?:inte|ej|aldrig)|inte får|förbjudet att',
               'DENIED_MUST': r'måste (?:\w+ )?inte|inte måste', 'CANNOT': r'kan (?:\w+ )?inte|inte kan',
               'MUST': 'måste|behöver|behövde|behöva|(?:är|var|blir|blev) tvungen att|(?:är|var|blir|blev) tvungna att|tvungen att|tvungna att|tvingas',
               'MAYBE': 'kanske|möjligen|möjligtvis|eventuellt|kanhända|troligen|förmodligen', 'SHOULD': 'bör|borde',
               'CAN': 'kan|kunde|får|fick lov att'},
        'no': {'FREE': r'(?:behøver|trenger) (?:\w+ )?ikke', 'FORBID': r'får (?:\w+ )?ikke|må (?:\w+ )?ikke', 'CANNOT': r'kan (?:\w+ )?ikke',
               'MUST': 'må|måtte|behøver|trenger|nødt til å', 'MAYBE': 'kanskje|muligens|antakelig|sannsynligvis', 'SHOULD': 'bør|burde',
               'CAN': 'kan|kunne|får'},
        'da': {'FREE': r'behøver (?:\w+ )?ikke', 'FORBID': r'må (?:\w+ )?ikke|får (?:\w+ )?ikke', 'CANNOT': r'kan (?:\w+ )?ikke',
               'MUST': 'må|måtte|behøver|nødt til at|er nødt til at', 'MAYBE': 'måske|muligvis|sandsynligvis', 'SHOULD': 'bør|burde',
               'CAN': 'kan|kunne|får'},
        'de': {'FREE': r'(?:muss|musst|müssen|müsst|brauch\w+) (?:\w+ ){0,2}nicht', 'FORBID': r'(?:darf|darfst|dürfen|dürft) (?:\w+ ){0,2}(?:nicht|kein\w*)',
               'CANNOT': r'(?:kann|kannst|können|könnt) (?:\w+ ){0,2}nicht',
               'MUST': 'muss|muß|musst|müssen|müsst|musste|mussten|brauche|brauchst|braucht|brauchen',
               'MAYBE': 'vielleicht|möglicherweise|eventuell|wahrscheinlich', 'SHOULD': 'soll|sollte|solltest|sollten|sollst|sollen',
               'CAN': 'kann|kannst|können|könnt|könnte|konnte|darf|darfst|dürfen'},
        'fr': {'FREE': r"pas besoin de|pas obligée? de", 'FORBID': r"(?:dois|doit|devez|devons|doivent|faut) (?:pas|jamais)", 'CANNOT': r'(?:peux|peut|pouvez|pouvons) pas',
               'MUST': "dois|doit|devons|devez|doivent|devait|faut|fallait|obligé de|obligée de|besoin de",
               'MAYBE': 'peut-être|peut être|possiblement|probablement', 'SHOULD': 'devrais|devrait|devriez|devrions|faudrait',
               'CAN': 'peux|peut|pouvez|pouvons|peuvent|pouvait|pourrait|pourrais'},
        'es': {'FREE': r'no (?:tienes|tiene|tengo|tenemos|tienen) que|no hace falta|no necesit\w+', 'FORBID': r'no (?:debes|debe|deben|debemos)', 'CANNOT': r'no (?:puedo|puedes|puede|podemos|pueden)',
               'MUST': '(?:tengo|tienes|tiene|tenemos|tienen|tuve|tenía) que|debo|debes|debe|debemos|deben|hay que|necesito|necesitas|necesita|necesitamos',
               'MAYBE': 'quizás|quizá|tal vez|a lo mejor|posiblemente|probablemente', 'SHOULD': 'debería|deberías|deberíamos|deberían',
               'CAN': 'puedo|puedes|puede|podemos|pueden|podía|podría|podrías'},
        'it': {'FREE': r'non (?:c\W ?è|hai|ha|ho) bisogno di|non occorre|non serve', 'FORBID': r'non (?:devi|deve|dovete|devono|dobbiamo)', 'CANNOT': r'non (?:posso|puoi|può|possiamo|potete)',
               'MUST': 'devo|devi|deve|dobbiamo|dovete|devono|dovevo|doveva|bisogna|bisogno di',
               'MAYBE': 'forse|magari|probabilmente|può darsi', 'SHOULD': 'dovrei|dovresti|dovrebbe|dovremmo',
               'CAN': 'posso|puoi|può|possiamo|potete|possono|poteva|potrebbe|potrei'},
    },
    'condition': {
        'en': {'ONLY_IF': 'only if|only when|if and only if', 'AS_IF': 'as if|as though|even if|if only', 'IF': 'what if|if|provided that|provided|in case'},
        'sv': {'ONLY_IF': '(?:bara|endast|enbart|blott) (?:om|ifall|när)', 'AS_IF': 'som om|även om|om bara',
               'IF': r'ifall|tänk om|om(?= (?:jag|du|han|hon|hen|vi|ni|de|dom|man|den|det|någon|nån|inte|alla|ingen|min|din|hans|hennes|vår|så|bara|'
                     r'[^\W\d_]+ (?:är|var|har|hade|kan|vill|ska|inte|kommer|kom|går|gick)))'},
        'no': {'ONLY_IF': '(?:bare|kun) (?:hvis|dersom|når)', 'AS_IF': 'som om|selv om', 'IF': 'hva om|hvis|dersom'},
        'da': {'ONLY_IF': '(?:kun|bare) (?:hvis|når)', 'AS_IF': 'som om|selv om', 'IF': 'hvad hvis|hvis|såfremt'},
        'de': {'ONLY_IF': 'nur wenn|nur falls|nur dann', 'AS_IF': 'als ob|auch wenn|selbst wenn', 'IF': 'wenn|falls|sofern'},
        'fr': {'ONLY_IF': "seulement si|uniquement si|que si|que s'", 'AS_IF': "comme si|comme s'|même si|et si", 'IF': "si|s'il|s'ils"},
        'es': {'ONLY_IF': 'sólo si|solo si|solamente si|únicamente si', 'AS_IF': 'como si|aunque|y si', 'IF': 'si'},
        'it': {'ONLY_IF': 'solo se|soltanto se|solamente se', 'AS_IF': 'come se|anche se|e se', 'IF': 'se'},
    },
    'cause': {
        'en': {'CAUSE': 'because of|because', 'RESULT': 'therefore|that\'s why|that is why|consequently'},
        'sv': {'CAUSE': 'därför att|eftersom|emedan|på grund av', 'RESULT': 'därför|följaktligen|således'},
        'no': {'CAUSE': 'fordi|på grunn av|ettersom', 'RESULT': 'derfor|følgelig'},
        'da': {'CAUSE': 'fordi|på grund af|eftersom', 'RESULT': 'derfor|følgelig'},
        'de': {'CAUSE': 'weil|denn|wegen', 'RESULT': 'deshalb|deswegen|daher|darum'},
        'fr': {'CAUSE': "parce que|parce qu'|car|à cause de|puisque", 'RESULT': "donc|c'est pourquoi|par conséquent"},
        'es': {'CAUSE': 'porque|debido a|ya que', 'RESULT': 'por eso|por lo tanto|por tanto|así que'},
        'it': {'CAUSE': 'perché|perche|poiché|siccome|a causa di', 'RESULT': 'perciò|quindi|dunque'},
    },
    'order': {
        'en': {'BEFORE': 'before', 'AFTER': 'after'}, 'sv': {'BEFORE': 'före|innan', 'AFTER': 'efter|efteråt'},
        'no': {'BEFORE': 'før', 'AFTER': 'etter|etterpå'}, 'da': {'BEFORE': 'før|inden', 'AFTER': 'efter|bagefter'},
        'de': {'BEFORE': 'bevor|vorher', 'AFTER': 'nachdem|nachher|danach'}, 'fr': {'BEFORE': 'avant', 'AFTER': 'après'},
        'es': {'BEFORE': 'antes', 'AFTER': 'después'}, 'it': {'BEFORE': 'prima', 'AFTER': 'dopo'},
    },
    'time': {
        'en': {'TOMORROW': 'tomorrow', 'YESTERDAY': 'yesterday', 'TODAY': 'today', 'TONIGHT': 'tonight', 'LAST_NIGHT': 'last night',
               'D1': 'mondays?', 'D2': 'tuesdays?', 'D3': 'wednesdays?', 'D4': 'thursdays?', 'D5': 'fridays?', 'D6': 'saturdays?', 'D7': 'sundays?'},
        'sv': {'TOMORROW': 'imorgon|i morgon|imorn', 'YESTERDAY': 'igår|i går', 'TODAY': 'idag|i dag', 'TONIGHT': 'ikväll|i kväll|inatt|i natt',
               'LAST_NIGHT': 'igår kväll|i går kväll', 'D1': 'måndag(?:en|ar|s)?', 'D2': 'tisdag(?:en|ar|s)?', 'D3': 'onsdag(?:en|ar|s)?',
               'D4': 'torsdag(?:en|ar|s)?', 'D5': 'fredag(?:en|ar|s)?', 'D6': 'lördag(?:en|ar|s)?', 'D7': 'söndag(?:en|ar|s)?'},
        'no': {'TOMORROW': 'i morgen|imorgen', 'YESTERDAY': 'i går|igår', 'TODAY': 'i dag|idag', 'TONIGHT': 'i kveld|i natt',
               'D1': 'mandag', 'D2': 'tirsdag', 'D3': 'onsdag', 'D4': 'torsdag', 'D5': 'fredag', 'D6': 'lørdag', 'D7': 'søndag'},
        'da': {'TOMORROW': 'i morgen', 'YESTERDAY': 'i går', 'TODAY': 'i dag', 'TONIGHT': 'i aften|i nat',
               'D1': 'mandag', 'D2': 'tirsdag', 'D3': 'onsdag', 'D4': 'torsdag', 'D5': 'fredag', 'D6': 'lørdag', 'D7': 'søndag'},
        'de': {'TOMORROW': '(?<!am )(?<!guten )morgen', 'YESTERDAY': 'gestern', 'TODAY': 'heute', 'TONIGHT': 'heute abend|heute nacht',
               'LAST_NIGHT': 'gestern abend|gestern nacht',
               'D1': 'montag', 'D2': 'dienstag', 'D3': 'mittwoch', 'D4': 'donnerstag', 'D5': 'freitag', 'D6': 'samstag|sonnabend', 'D7': 'sonntag'},
        'fr': {'TOMORROW': 'demain', 'YESTERDAY': 'hier', 'TODAY': "aujourd'hui", 'TONIGHT': 'ce soir|cette nuit', 'LAST_NIGHT': 'hier soir',
               'D1': 'lundi', 'D2': 'mardi', 'D3': 'mercredi', 'D4': 'jeudi', 'D5': 'vendredi', 'D6': 'samedi', 'D7': 'dimanche'},
        'es': {'TOMORROW': '(?<!la )(?<!esta )(?<!una )mañana', 'YESTERDAY': 'ayer', 'TODAY': 'hoy', 'TONIGHT': 'esta noche', 'LAST_NIGHT': 'anoche',
               'D1': 'lunes', 'D2': 'martes', 'D3': 'miércoles', 'D4': 'jueves', 'D5': 'viernes', 'D6': 'sábado', 'D7': 'domingo'},
        'it': {'TOMORROW': 'domani', 'YESTERDAY': 'ieri', 'TODAY': 'oggi', 'TONIGHT': 'stasera|stanotte', 'LAST_NIGHT': 'ieri sera',
               'D1': 'lunedì', 'D2': 'martedì', 'D3': 'mercoledì', 'D4': 'giovedì', 'D5': 'venerdì', 'D6': 'sabato', 'D7': 'domenica'},
    },
    'direction': {
        'en': {'LEFT': r'(?:(?:to|on|the|your|my|his|her|our|their|turn|go|keep|look|far|hard|bear|move|step|and|or|then|from) )+left(?: (?:side|hand|turn|arm|leg|'
                       r'foot|eye|ear|door|wall|lane))?|left (?:side|hand|turn|arm|leg|foot|eye|ear|door|wall|lane)|leftward|left[,;] (?=.*\bright\b)|^left(?=[.!?]*$)',
               'RIGHT': r'(?:(?:to|on) the|on (?:my|your|his|her|our|their)|your|my|his|her|our|their|turn|go|keep|bear|far|hard|left or|left and|left then|left[,;]) '
                        r'right(?! (?:now|away|back|here|there|to|thing|answer|about|time|way|person|one|man|woman|guy|choice|moment))'
                        r'(?: (?:side|hand|turn|arm|leg|foot|eye|ear|door|wall|lane))?|'
                        r'right (?:side|hand|turn|arm|leg|foot|eye|ear|door|wall|lane)|rightward',
               'UPSTAIRS': 'upstairs', 'DOWNSTAIRS': 'downstairs'},
        'sv': {'LEFT': 'vänster|vänstra', 'RIGHT': 'höger|högra', 'UPSTAIRS': 'uppför trappan|på övervåningen|övervåningen|däruppe|där uppe|uppe',
               'DOWNSTAIRS': 'nedför trappan|nerför trappan|på nedervåningen|på bottenvåningen|nedervåningen|därnere|där nere|nere'},
        'no': {'LEFT': 'venstre', 'RIGHT': 'høyre', 'UPSTAIRS': 'ovenpå|oppe', 'DOWNSTAIRS': 'nede|nedenunder'},
        'da': {'LEFT': 'venstre', 'RIGHT': 'højre', 'UPSTAIRS': 'ovenpå|oppe', 'DOWNSTAIRS': 'nede|nedenunder'},
        'de': {'LEFT': 'links|linke|linken|linker|linkes', 'RIGHT': 'rechts|rechte|rechten|rechter|rechtes', 'UPSTAIRS': 'oben', 'DOWNSTAIRS': 'unten'},
        'fr': {'LEFT': 'gauche', 'RIGHT': '(?<!tout )droite', 'UPSTAIRS': 'en haut', 'DOWNSTAIRS': 'en bas'},
        'es': {'LEFT': 'izquierda|izquierdo', 'RIGHT': 'derecha', 'UPSTAIRS': 'arriba', 'DOWNSTAIRS': 'abajo'},
        'it': {'LEFT': 'sinistra|sinistro', 'RIGHT': 'destra|destro', 'UPSTAIRS': 'di sopra', 'DOWNSTAIRS': 'di sotto'},
    },
    'degree': {
        'en': {'AT_LEAST': 'at least|no less than|no fewer than|not less than', 'AT_MOST': 'at most|no more than|not more than', 'MORE': 'more than', 'LESS': 'less than|fewer than'},
        'sv': {'AT_LEAST': 'minst|åtminstone|inte mindre än|inte färre än', 'AT_MOST': 'högst|inte mer än|inte fler än|max', 'MORE': 'mer än|fler än|mera än', 'LESS': 'mindre än|färre än'},
        'no': {'AT_LEAST': 'minst|i det minste|ikke mindre enn', 'AT_MOST': 'høyst|maks|ikke mer enn', 'MORE': 'mer enn|flere enn', 'LESS': 'mindre enn|færre enn'},
        'da': {'AT_LEAST': 'mindst|i det mindste|ikke mindre end', 'AT_MOST': 'højst|ikke mere end', 'MORE': 'mere end|flere end', 'LESS': 'mindre end|færre end'},
        'de': {'AT_LEAST': 'mindestens|wenigstens|nicht weniger als', 'AT_MOST': 'höchstens|nicht mehr als', 'MORE': 'mehr als', 'LESS': 'weniger als'},
        'fr': {'AT_LEAST': 'au moins|pas moins de', 'AT_MOST': 'au plus|tout au plus|pas plus de', 'MORE': 'plus de|plus que', 'LESS': 'moins de|moins que'},
        'es': {'AT_LEAST': 'al menos|por lo menos|no menos de', 'AT_MOST': 'como mucho|como máximo|no más de', 'MORE': 'más de|más que', 'LESS': 'menos de|menos que'},
        'it': {'AT_LEAST': 'almeno|non meno di', 'AT_MOST': 'al massimo|non più di', 'MORE': 'più di', 'LESS': 'meno di'},
    },
    'tense': {
        'en': {'PAST': "was|were|did|didn't|had|went|came|saw|said|took|gave|got|left|knew|thought|told|found|made|ran|ate|wasn't|weren't|hadn't",
               'FUTURE': "will|won't|shall|i'll|you'll|he'll|she'll|it'll|we'll|they'll|going to|gonna", 'WOULD': r"(?:would|wouldn't)(?! you\b| like\b)|(?:'d)(?= (?:be|go|have|never|say|do))"},
        'sv': {'PAST': 'var|vore|hade|gjorde|gick|kom|såg|sa|sade|tog|gav|fick|blev|visste|trodde|åt|sprang|höll|stod|låg|satt|skrev|drack|hittade|berättade',
               'FUTURE': 'kommer att|kommer inte att|ska|skall|tänker', 'WOULD': r'skulle(?! (?:\w+ )?(?:kunna|vilja))'},
        'no': {'PAST': 'var|hadde|gjorde|gikk|kom|så|sa|tok|ga|fikk|ble|visste|trodde', 'FUTURE': 'kommer til å|skal|vil', 'WOULD': 'skulle|ville'},
        'da': {'PAST': 'var|havde|gjorde|gik|kom|så|sagde|tog|gav|fik|blev|vidste|troede', 'FUTURE': 'kommer til at|vil', 'WOULD': 'skulle|ville'},
        'de': {'PAST': 'war|waren|warst|hatte|hatten|ging|kam|sah|sagte|nahm|gab|wurde|wusste|dachte', 'FUTURE': 'werde|wirst|wird|werden|werdet', 'WOULD': 'würde|würden|würdest|hätte|wäre'},
        'fr': {'PAST': "était|étais|étaient|avait|avais", 'FUTURE': "vais|vas|va|allons|allez|sera|serai|aura|aurai", 'WOULD': 'serait|aurait|voudrais'},
        'es': {'PAST': 'era|estaba|fue|fui|había|tenía|dijo|hizo|vino', 'FUTURE': 'voy a|vas a|va a|vamos a|van a|será|estará', 'WOULD': 'sería|habría'},
        'it': {'PAST': 'era|ero|erano|aveva|fu', 'FUTURE': 'sarà|sarò|avrà|andrò|verrà|farò', 'WOULD': 'sarebbe|avrebbe|vorrei'},
    },
}
DIMENSIONS = tuple(_CUES)
# Words that may carry the same kind of fact without being listed. With one of them, silence proves nothing.
_FUZZY = {
    'modality': _w('must have need should ought got gotta better shall supposed bound required forced ska skall skal tvungen tvungna krävs '
                   'may might could would nog väl nok vel visst lär wohl doit devoir tener dover sure'),
    'condition': _w("if unless whether om hvis wenn si se provided long case otherwise annars unless så falls had should s'"),
    'cause': _w('because since as so for cause då för ty for denn da puisque comme como since car then alltså så'),
    'order': _w('before after since until earlier later first then prior following past innan efter sedan sen först tidigare senare nach vor '
                'før avant après antes después luego prima dopo poi puis ago'),
    'time': _w('day days night nights morning evening afternoon noon week weekend month year ago next last now later soon dag dagar natt kväll '
               'morgon morse vecka helg nästa förra sista nu senare snart tag nacht abend woche nächste letzte jour nuit matin soir semaine '
               'prochain dernier día noche tarde semana próximo giorno notte sera mattina settimana prossimo date kveld aften uge uke mañana morgen'),
    'direction': _w('left right side vänster höger rätt links rechts droit droite gauche derecho izquierda destra sinistra stairs up down upp ner '
                    'uppe nere opp ned oben unten haut bas arriba abajo sopra sotto'),
    'degree': _w('least most more less than fewer over under above minst mest mer mindre än över maximum minimum max mehr weniger als plus moins '
                 'más menos più meno mere mindst enn end'),
    'tense': _w(''),
}
_TIME_SUBSET = {('TONIGHT', 'TODAY')}


def _compile(table):
    return [(value, re.compile(r"(?<![\w'])(?:" + part + r")(?!\w)" if part[:1] != '^' else part))
            for value, pattern in table.items() for part in _alternatives(pattern)]


def _alternatives(pattern):
    parts, depth, start = [], 0, 0
    for i, char in enumerate(pattern):
        depth += (char == '(') - (char == ')')
        if char == '|' and depth == 0:
            parts.append(pattern[start:i])
            start = i + 1
    return [p for p in (*parts, pattern[start:]) if p]


_COMPILED = {dim: {lang: _compile(table) for lang, table in by_lang.items()} for dim, by_lang in _CUES.items()}

Clause = namedtuple('Clause', 'kind agents objects slots verbs negated owners complete')
Facts = namedtuple('Facts', 'language clauses cues negations answers questions owners persons complete vague words')

_EDGE = re.compile(r"[^\W_]+(?:['-][^\W_]+)*'?|[.!?;:,…]|[-]")
_ELISION = re.compile(r"\b(j|m|t|l|d|n|s|c|qu)'(?=\w)")


def normal(text):
    text = unicodedata.normalize('NFC', str(text)).translate({0x2019: "'", 0x2018: "'", 0x02bc: "'", 0x2013: '-', 0x2014: '-', 0xff1f: '?'})
    return ' '.join(text.split())


def _tokens(text, language):
    text = re.sub(r"(?<=\s)-(?=\s)|^-\s*", ' , ', normal(text))
    if language in ('fr', 'it'):
        text = _ELISION.sub(lambda m: m.group(0) + ' ', re.sub(r"\b[A-Z]'", lambda m: m.group(0).lower(), text))
        text = re.sub(r"-(?=(?:je|tu|il|elle|on|nous|vous|ils|elles|moi|toi|le|la|les|lui|leur|ce|t)\b)", ' ', text)
    if language == 'en':
        text = re.sub(r"\b(I|[Yy]ou|[Hh]e|[Ss]he|[Ii]t|[Ww]e|[Tt]hey|[Tt]hat|[Ww]ho)'(m|re|s|ve|ll|d)\b", r"\1 '\2", text)
        text = re.sub(r"\b([Cc])an(?:no|')t\b", r'\1an not', text)
        text = re.sub(r"\b([Ww])on't\b", r'\1ill not', text)
        text = re.sub(r"(?<=[a-z])n't\b", ' not', text)
        text = re.sub(r"\b([Ll]et)'s\b", r'\1 us', text)
    return re.findall(r"'?[^\W_]+(?:['-][^\W_]+)*'?|[.!?;:,…]", text)


# ---- language of the source when the caller does not give it ----
_MARKERS = {
    'en': _w("the i he she we they him you your is are was were do does did don't not this that and to of it my me her us them have has what will if go come "
             'only at least left right must maybe with for on in be can who his our their never no yes before after because an a tomorrow yesterday today please turn by been there here all some when where how but or so just like know think want get got see say said tell told '
             'could would should had about from out up down now'),
    'sv': _w('jag han hon vi ni de dem mig dig honom henne oss är och inte att det den som på av med för om ett en har hade ska till från var vad aldrig '
             'bara måste kanske min din hans hennes du kom gå eller men så'),
    'no': _w('jeg han hun vi dere de meg deg ham henne oss er og ikke at det den som på av med for om et en har hadde skal til fra var hva aldri bare må '
             'kanskje min din hans hennes du hvis men etter før'),
    'da': _w('jeg han hun vi i de mig dig ham hende os er og ikke at det den som på af med for om et en har havde skal til fra var hvad aldrig kun må '
             'måske min din hans hendes du hvis men efter før'),
    'de': _w('ich er sie wir ihr mich dich ihn ihm uns ist und nicht dass das der die den dem ein eine zu von mit für auf hat hatte war was nie nur muss '
             'vielleicht mein dein sein du wenn aber sind haben links rechts'),
    'fr': _w("je j' tu il elle nous vous ils me m' te lui est et pas ne n' que qu' le la les un une de d' à dans pour avec a ai suis sont ce c' ça si mais "
             'mon ton son des du au jamais peut-être dois doit on'),
    'es': _w('yo tú él ella nosotros me te lo la le es y no que el los las un una de a en por para con ha está son si pero mi tu su nunca quizás '
             'debe tengo del al se sólo solo'),
    'it': _w("io tu lui lei noi voi mi ti lo la è e non che il i gli le un una di a in per con ha ho sono se ma mio tuo suo mai forse deve devo del al si "
             "l' solo"),
}


_CUE_WORDS = {lang: frozenset(w for dim in DIMENSIONS for v in _CUES[dim][lang].values()
                             for w in re.findall(r"(?<![\\\w])[^\W\d_]{3,}(?![\w*+?\[])", v)) for lang in LANGUAGES}


def language_code(language):
    from language_registry import macro
    raw = str(language or '').strip().casefold()
    return macro(raw) or _ALIASES.get(raw, raw)


def languages(text, language=None):
    if language:
        code = language_code(language)
        return (code,) if code in LANGUAGES else ()
    scores = {}
    low = normal(text).casefold()
    if '¿' in low or '¡' in low:
        return ('es',)
    for lang in LANGUAGES:
        tokens = [t.casefold() for t in _tokens(low, lang) if t[0].isalpha()]
        if tokens:
            scores[lang] = sum(t in _MARKERS[lang] or t in _CUE_WORDS[lang] for t in tokens) / len(tokens)
    best = max(scores.values(), default=0)
    if best < .3:
        return ()
    return tuple(lang for lang in LANGUAGES if scores.get(lang, 0) >= best - 1e-9)


# ---- names ----
_NOT_NAMES = _w('i god gud ok okay mr mrs ms dr') | frozenset().union(*_FUZZY.values()) | _YES | _NO


def _ordinary(language):
    return (_MARKERS[language] | {w for table in _PRONOUNS[language].values() for w in table} | _NEGATION[language]
            | {w for w in re.findall(r'\w+', ' '.join(_CUES['time'][language].values()))})


def find_names(*texts, known=LANGUAGES):
    seen, inner, lower, spoken = set(), set(), set(), set()
    for position, text in enumerate(texts):
        text, here = normal(text), set()
        for match in re.finditer(r"[^\W\d_]+(?:-[^\W\d_]+)*", text):
            word = match.group()
            key = _name_key(word)
            if not word[0].isupper() or len(word) < 2:
                lower.add(word.casefold())
                continue
            here.add(key)
            before = text[:match.start()].rstrip(' "\'¿¡([«»”“-')
            if position and before and before[-1] not in '.!?…:':
                inner.add(key)
        spoken = here if not position else spoken
        seen |= here if position else set()
    return frozenset(w for w in seen if (w in inner or w in spoken) and w not in _NOT_NAMES
                     and not any(w in _ordinary(lang) for lang in known)
                     and w not in lower and not w.endswith(('dag', 'days', 'day')))


def _name_key(word):
    return word.casefold()


def _name(token, names, language):
    low = token.casefold()
    if low in names:
        return low, False
    if low.endswith("'s") and low[:-2] in names:
        return low[:-2], True
    if low.endswith("'") and low[:-1] in names:
        return low[:-1], True
    if low.endswith('s') and low[:-1] in names and language in ('sv', 'no', 'da', 'de'):
        return low[:-1], True
    return None


# ---- roles ----
_COPULA = _w("is are was were be am 's 're 'm been är var vara blir er være ist sind war bin bist est sont était es son era fue è sono suis sei")
_DO = _w('do does did can could will would shall should may might must have has had is are was were')
_PASSIVE = {
    'en': (r"(?:was|were|is|are|am|been|being|be|got|get|gets|'s|'re|'m)", r'(?:\w+ed|\w+en|\w+wn|\w+ght|hit|hurt|shot|told|left|made|held|led|sent|paid|found|won|done|beaten|kept|fed|met|cut|put|set|read|lost|stung|struck)', 'by'),
    'sv': (r'(?:blev|blir|bli|blivit|är|var|varit|vart)', r'\w+(?:ad|ade|at|dd|dda|tt|t|d|da|ta|en|et|na)', 'av'),
    'no': (r'(?:ble|blir|bli|blitt|er|var|vært)', r'\w+(?:et|t|dd|d|te|de|en)', 'av'),
    'da': (r'(?:blev|bliver|blive|blevet|er|var|været)', r'\w+(?:et|t|te|ede|en)', 'af'),
    'de': (r'(?:wurde|wurden|wurdest|wird|wirst|werden|worden|werde)', r'\w+(?:t|en)', 'von'),
    'fr': (r'(?:été|est|fut|était|es|suis|sera|étais)', r'\w+(?:é|ée|és|ées|i|ie|is|it|ite|u|ue|us)', 'par'),
    'es': (r'(?:sido|fue|fui|fuiste|es|era|será)', r'\w+(?:ado|ada|ados|adas|ido|ida|idos|idas|to|ta)', 'por'),
    'it': (r'(?:stato|stata|fu|venne|viene|è|era|sarà)', r'\w+(?:ato|ata|ati|uto|uta|ito|ita|sso|ssa|tto|tta|so|sa)', 'da'),
}
_SKIP = _w("not inte aldrig ikke nicht pas also också bara just really verkligen always alltid never ever nog kanske maybe have has had har hade 've "
           "'d 'll will would can could kan kunde skulle ska vill did does do is are was were 'm 's 're är var ha ai as a avons avez ont he ho hat habe "
           "hast haben må må skal vil n' ne no non must måste even still ännu already redan then sedan så")
# "I got it from him" and "he gave it to me" are the same event.
_RECEIVE = _w('got get gets gotten received receive borrowed borrow bought buy inherited learned heard fick får fått få köpte köpt köper lånade lånat '
              'lånar ärvde lärde hörde fikk fått får fik købte kjøpte lånte bekam bekommen bekomme kaufte gekauft reçu reçois acheté recibí recibió '
              'recibo compró compré ricevuto comprato')
# The subject of these is what the other person feels about: the roles do not read off the word order.
_INVERTED = _w('manque manques manquent manqué plaît plaisent plaît-il gusta gustan gustas gustó gusto encanta encantan falta faltan faltas duele piace piaci '
               'piacciono manca manchi mancano gefällt gefallen gefiel gefällst fehlt fehlst fehlen fehlte schmeckt passt gehört gehören appartient pertenece')
_FEARING = _w('afraid scared frightened rädd rädda skraj redd bange')
_STATES = _w("det it that this ce c' es detta")
_PARENTHETIC = re.compile(r'(?:^|, |\. )(?:jag (?:tror|antar|menar|tycker|vet)|(?:du|ni) (?:vet|förstår|ser)|i (?:think|guess|mean|suppose|believe|know)|you (?:know|see))\b')


def _split(tokens, language):
    openers, pronouns = _OPENERS[language], _PRONOUNS[language]
    subjects = set(pronouns['S']) | ({'you', 'it'} if language == 'en' else set()) | ({'det', 'den'} if language in ('sv', 'no', 'da') else set())
    clauses, kind, current = [], 'MAIN', []

    def close(next_kind):
        nonlocal kind, current
        if current:
            clauses.append((kind, current))
        kind, current = next_kind, []
    for i, token in enumerate(tokens):
        low = token.casefold()
        following = tokens[i + 1].casefold() if i + 1 < len(tokens) else ''
        if not token[-1].isalnum() and token[0] in '.!?;:,…':
            # "Come, if you can": the comma does not open a clause of its own; an opener will.
            close('MAIN')
            continue
        opener = openers.get(low)
        if low == 'om' and (not following or following in _w('mig dig honom henne oss er dem det sig en ett två tre vem vad')
                            and not (following == 'det' and i + 2 < len(tokens) and tokens[i + 2].casefold() not in pronouns['S'])):
            opener = None
        if low in ('that', 'since') and (not following or not following[0].isalpha() or low == 'since' and following not in subjects):
            opener = None
        if low == 'that' and (not current or tokens[i - 1].casefold() in _w('do did does is was all like about of for with to at on see saw want take')
                              or following in _w("is was 's one way 'd 'll will")):
            opener = None
        if low == 'utan' and following not in _w('att jag han hon vi de du'):
            opener = None
        if low in ('att', 'at') and following in _w('gå göra ha vara få se'):
            opener = None
        if low == 'då' and not current or low in ('da', 'der', 'bis', 'once', 'while') and following not in subjects:
            opener = None
        if low in ('que', "qu'", 'che') and current and tokens[i - 1].casefold() in _w('tengo tienes tiene tenemos hay ne plus più más parce'):
            opener = 'CAUSE' if tokens[i - 1].casefold() == 'parce' else None
        if low == 'därför' and following != 'att':
            opener = None
        if low == 'att' and i and tokens[i - 1].casefold() in _w('därför för tvungen tvungna kommer genom utan'):
            opener = None
        if opener:
            close(opener)
            current.append(token)
            continue
        if low in _AND | _w('or eller oder ou o eller så so') and following in subjects and any(t.casefold() in subjects for t in current):
            # "Jag och han kom" is one subject; "jag gick och han kom" is two clauses.
            if len(current) > 1 and current[-1].casefold() not in subjects:
                close('MAIN')
                continue
        if (low in _SAYING.get(language, ()) and following in subjects and any(t.casefold() in subjects for t in current)):
            current.append(token)
            close('THAT')
            continue
        if (language in ('sv', 'no', 'da', 'de') and kind in ('IF', 'CAUSE', 'WHEN') and low in pronouns['S'] and len(current) > 3
                and any(t.casefold() in subjects for t in current[:-1]) and current[-1].casefold() not in _AND | subjects):
            # "Om du inte kommer går jag": the main clause starts with its verb, with or without a comma.
            verb = current.pop()
            close('MAIN')
            current.append(verb)
        current.append(token)
    close('MAIN')
    return clauses


def _read_clause(kind, tokens, language, names, antecedent=None, question=False):
    pronouns, clitics = _PRONOUNS[language], _CLITICS.get(language, {})
    prepositions = _PREPOSITIONS[language]
    low = [t.casefold() for t in tokens]
    joined = ' '.join(low)
    items, owners, complete = [], [], True          # items: [index, person, case, preposition]
    for i, word in enumerate(low):
        after = low[i + 1] if i + 1 < len(low) else ''
        before = low[i - 1] if i else ''
        if word in _REFLEXIVE:
            continue
        name = _name(tokens[i], names, language)
        if name:
            if name[1]:
                owners.append(name[0])
            else:
                items.append([i, name[0], 'A', prepositions.get(before)])
            continue
        if language == 'en' and word == 'her':
            # Object or owner: decided only by what follows.
            open_verbs = _w('give gave told tell show showed bring brought buy bought send sent offer offered made make let help helped saw see watch heard')
            if not after or after in prepositions or after in _AND or after in _AFTER_OBJECT or after.endswith('ly'):
                items.append([i, '3f', 'O', prepositions.get(before)])
            elif before in open_verbs:
                items.append([i, '3f', 'O', prepositions.get(before)])
                complete = False
            else:
                owners.append('3f')
            continue
        if language == 'de' and word == 'ihr' and before in prepositions and not (after and tokens[i + 1][0].isupper()):
            items.append([i, '3f', 'O', prepositions[before]])
            continue
        if language == 'de' and word in ('ihr', 'ihre', 'ihren', 'ihrem', 'ihrer', 'ihnen'):
            complete = False                                    # her, their, you or your
            continue
        if language == 'da' and tokens[i] == 'I' or language == 'fr' and word == 'on':
            complete = False
        if word in pronouns['P'] and not (language in ('no', 'da') and word in ('deres',)):
            owners.append(pronouns['P'][word])
            continue
        found = next(((pronouns[case][word], case) for case in 'SOA' if word in pronouns[case]), None)
        if language == 'sv' and word == 'er' and after and after not in prepositions and after not in _AFTER_OBJECT and not before:
            owners.append('2')
            continue
        if language in ('sv', 'no', 'da') and word in ('den', 'det', 'de') and after and _article_use(low, i, language):
            continue
        if word in clitics and not found:
            subject = before in pronouns['S'] or before in _w('elle elles él ella ellos ellas usted ustedes lui lei loro nous vous noi') or before in ('ne', "n'", 'no', 'non')
            if not subject or not after:
                if word in ('lui', 'lo', 'gli', 'li'):
                    complete = False
                continue
            person = clitics[word]
            items.append([i, person, 'O', None])
            continue
        if found:
            person, case = found
            if language == 'sv' and word == 'hen':
                person = '3x'
            place = prepositions.get(before)
            if case == 'S' and place:
                # "längre än jag" compares with the person; "som jag räddade" opens a clause with its subject.
                case, place = ('O', place) if before in _w('än enn end als than') else ('S', None)
            items.append([i, person, case, place])
    # "Give it to me": a preposition always gives the object form, whatever the word.
    for item in items:
        if item[3] and item[2] == 'A':
            item[2] = 'O'
    # Coordination: "jag och Anna", "dem och Robin" share one role.
    for left, right in zip(items, items[1:]):
        if right[0] == left[0] + 2 and low[left[0] + 1] in _AND:
            case = next((c for c in (left[2], right[2]) if c != 'A'), 'A')
            left[2] = right[2] = case
            right.append('joined')
            if left[3] and not right[3]:
                right[3] = left[3]
    agents = [x for x in items if x[2] == 'S' and not x[3]]
    open_items = [x for x in items if x[2] == 'A']
    objects = [x for x in items if x[2] == 'O']
    relative = kind == 'REL' and antecedent is not None
    if open_items and not agents and not relative:
        first = open_items[0]
        group = [x for x in open_items if x is first or (len(x) > 4 and x[0] <= first[0] + 2)]
        rest = [x for x in open_items if x not in group]
        lead = low[:first[0]]
        initial = all(w in _LEADING or w in _OPENERS[language] or w in _AND for w in lead)
        verb_first = language != 'en' and first[0] == 1 and not initial
        between = bool(rest) and rest[0][0] - group[-1][0] > 1
        fronted = bool(objects) and objects[0][0] == 0
        if initial or fronted or verb_first and (question or rest or lead[0] in _FRONT):
            agents, open_items = group, rest
        elif language == 'en' and lead and lead[-1] in _DO:
            agents, open_items = group, rest
        elif first[1] == '3n' and not rest:
            open_items = []
            objects = sorted(objects + [first], key=lambda x: x[0])
        elif lead and not objects and len(group) == len(open_items) == 1 and language in ('sv', 'no', 'da', 'de') and lead[0] in _FRONT:
            agents, open_items = group, []
        else:
            complete = complete and first[1] == '3n' or bool(lead) and not between
    objects = sorted(objects + open_items, key=lambda x: x[0])
    if relative:
        if agents:
            objects = [[-1, antecedent, 'O', None], *objects]
        else:
            agents = [[-1, antecedent, 'S', None]]
    # Passive and "receive ... from" turn the roles round.
    marker, participle, by = _PASSIVE[language]
    passive = re.search(rf"(?<![\w']){marker}(?: \w+){{0,2}} {participle}(?!\w)", joined)
    s_passive = language in ('sv', 'no', 'da') and re.search(r'(?<!\w)\w{3,}(?:ades|des|tes|ts|as|es) av (?!\w*sig)|(?<!\w)\w{3,}(?:edes|tes|es) af ', joined + ' ')
    by_items = [x for x in objects if x[3] == 'by']
    if by_items and (passive and joined.find(f' {by} ', passive.start()) >= 0 or s_passive):
        patients = [[x[0], x[1], 'O', None] for x in agents]
        agents = by_items
        objects = patients + [x for x in objects if x not in by_items]
    elif agents and not by_items and (s_passive or passive and (f' {by} ' in joined[passive.end():] + ' '
                                                               or _true_passive(passive.group(), language))):
        objects = [[x[0], x[1], 'O', None] for x in agents] + objects
        agents = []
    else:
        givers = [x for x in objects if x[3] in ('by', 'of')]
        if givers and agents and any(w in _RECEIVE for w in low):
            objects = [[x[0], x[1], 'O', 'to'] for x in agents] + [x for x in objects if x not in givers]
            agents = givers
    if agents and objects and any(w in _FEARING for w in low) and all(x[3] in ('f', 'x', 'of') for x in objects):
        agents, objects = objects, [[x[0], x[1], 'O', None] for x in agents]      # the one feared is the one who frightens
    if any(w in _INVERTED for w in low):
        complete = False
    who = tuple(dict.fromkeys(x[1] for x in agents))
    # Reflexive objects and idle "it" are no participants.
    others = [(x[1], x[3] or 'obj') for x in objects if not (x[1] in who and x[1] in ('1s', '2', '1p') and not x[3])]
    verbs = _verbs(low, items, language)
    return Clause(kind, who, tuple(p for p, _ in others), tuple(others), verbs, 0, tuple(owners), complete)


_AFTER_OBJECT = _w('now yesterday today tomorrow tonight again back away home out up down off in here there then too alone and or but that if when because '
                   'before after not never please yet once twice first later soon anyway so nu igår idag imorgon ikväll igen tillbaka bort hem ut upp ner hit '
                   'dit då också ensam inte aldrig sedan sen när om att från till as go leave cry')
_LEADING = _w("and but so then well oh now yes no och men så då nu ja nej att that if when because om när eftersom why how what where varför hur vad var "
              "does did do has have is are was were can could will would should ne pas quand si et mais y pero e ma und aber der dass weil wenn at hvis når "
              "fordi og men porque cuando perché quando se che que por per pourquoi warum hvorfor only bara kanske maybe perhaps today idag igår yesterday")
_FRONT = _w("nu då så sedan idag igår imorgon kanske därför här där sen nå har hade kan ska vill var är kommer måste vad när hur varför hvorfor hva når "
            "nå i heute gestern morgen vielleicht dann jetzt hier dort hat ist kann will muss warum wann wie was honom henne mig dig oss dem ham hende mich "
            "dich ihn ihm uns")


def _article_use(low, i, language):
    after = low[i + 1]
    if low[i] == 'de' and language != 'sv':
        return bool(re.search(r'(?:e|ne|r)$', after)) and after not in _w('ikke er var har') and not re.search(r'(?:er|te|de|ede)$', after)
    return (after in _w('här där andra andre nya stora lilla gamla första sista samme samma enda två tre fyra') or
            low[i] in ('den', 'det') and bool(re.search(r'(?:en|et)$', after)) and len(after) > 4)


def _true_passive(phrase, language):
    if language in ('sv', 'no', 'da'):
        return phrase.split()[0] in _w('blev blir bli blivit ble blitt bliver blevet') and bool(re.search(r'(?:ad|ade|dd|dda|et|ede)$', phrase))
    return language == 'de' and phrase.split()[0].startswith('wurde')


def _verbs(low, items, language):
    taken = {x[0] for x in items}
    out = []
    for index, person, case, preposition, *_ in items:
        if preposition:
            continue
        for step in (1, -1):
            j = index + step
            while 0 <= j < len(low) and (low[j] in _SKIP and step == 1):
                j += step
            if 0 <= j < len(low) and j not in taken and low[j][0].isalpha() and low[j] not in _AND and low[j] not in _COPULA:
                out.append((person, case, step, low[j]))
    return tuple(out)


# ---- negation per clause ----
def _negations(tokens, language, ordinary=()):
    low = [t.casefold() for t in tokens]
    lexicon = _NEGATION[language]
    places = [i for i, w in enumerate(low) if w in lexicon and not (w in ('utan', 'without', 'uten', 'uden', 'ohne', 'sans', 'sin', 'senza'))
              and i not in ordinary]
    if language == 'fr':
        # 'ne' alone is a left-out 'pas' or no negation at all; with one it is the same negation.
        strong = [i for i in places if low[i] not in ('ne', "n'")]
        places = strong or places
        if 'personne' in low and not any(w in ("ne", "n'") for w in low) and len(low) > 2:
            places = [i for i in places if low[i] != 'personne']
    count = len(places)
    if language in _CONCORD:
        count = min(count, 1)
    heads = tuple(next((w for w in low[i + 1:] if w not in ('så', 'really', 'att', 'to')), '') for i in places)
    not_all = any(i + 1 < len(low) and low[i + 1] in _ALL for i in places)
    return count, heads, not_all


def _find_cues(text, language):
    low = normal(text).casefold()
    if language == 'fr':
        low = re.sub(r"\bn' ?(?=\w)", '', low)
    out = {}
    for dim in DIMENSIONS:
        taken, found = [], []


        evidence = low
        if dim == 'direction' and language == 'en':
            evidence = re.sub(r',\s*right\s*\?+[”"’]*\s*$', '', low)
        matches = [(m.span(), value) for value, regex in _COMPILED[dim].get(language, ()) for m in regex.finditer(evidence)]
        for (start, end), value in sorted(matches, key=lambda item: (item[0][0] - item[0][1], item[0][0])):
            if any(start < b and a < end for a, b in taken):
                continue
            taken.append((start, end))
            found.append((start, value))
        out[dim] = tuple(sorted(found))
    return low, out


_UNLESS = {'en': r'\bunless\b', 'sv': r'\bsåvida inte\b|\bsåvida\b(?=.*\binte\b)', 'no': r'\bmed mindre\b', 'da': r'\bmedmindre\b',
           'de': r'\bes sei denn\b', 'fr': r"\bà moins qu(?:e|')\b", 'es': r'\ba menos que\b', 'it': r'\ba meno che\b'}
_IF_NOT = {'en': 'if not', 'sv': 'om inte', 'no': 'hvis ikke', 'da': 'hvis ikke', 'de': 'wenn nicht', 'fr': 'si pas', 'es': 'si no', 'it': 'se non'}
# "Det är ingen som vet" is "ingen vet".
_EXISTENTIAL = {'sv': r'\bdet (?:är|var|finns|fanns) (ingen|inget|inga|någon|nån|något|många|alla) som\b',
                'en': r"\bthere(?:'s| is| was) (nobody|no one|nothing|someone|somebody|something) (?:who|that)\b|\b(is|was) it (?=(?:you|he|she|we|they|i)\b)"}
_PHRASAL = {
    # The preposition belongs to the verb, not to an order in time.
    'en': r'\b(?:look|looks|looked|looking|run|runs|ran|name|named|ask|asked|take|takes) after\b|\bafter all\b',
    'sv': r'\b(?:leta\w*|let\w*|längta\w*|fråga\w*|se|ser|såg|sök\w*|ring\w*|spring\w*|följ\w*|jaga\w*|heter|uppkallad) efter\b',
    'no': r'\b(?:let\w*|lengt\w*|spør|spurte|se|ser|så) etter\b', 'da': r'\b(?:led\w*|længe\w*|spørg\w*|se|ser|så) efter\b',
}


@lru_cache(maxsize=2048)
def read(text, language, names=frozenset()):
    text = normal(text)
    text = re.sub(_UNLESS[language], _IF_NOT[language], text, flags=re.I)
    if language in _EXISTENTIAL:
        text = re.sub(_EXISTENTIAL[language], lambda m: m.group(1) or m.group(m.lastindex) + ' ', text, flags=re.I)
    if language in _PHRASAL:
        text = re.sub(_PHRASAL[language], lambda m: m.group().rsplit(' ', 1)[0] + ' ', text, flags=re.I)
    low, cues = _find_cues(text, language)
    # A negation inside a degree phrase ("inte mer än") is part of that phrase.
    plain = text
    for value, regex in _COMPILED['degree'].get(language, ()):
        if value in ('AT_LEAST', 'AT_MOST'):
            plain = regex.sub(lambda m: ' '.join('-' for _ in m.group().split()), plain.casefold()) if regex.search(plain.casefold()) else plain
    tokens = _tokens(plain, language)
    # Yes and no as whole answers are no negation of a clause.
    answers, body = [], []
    for i, token in enumerate(tokens):
        word = token.casefold()
        alone = ((i == 0 or tokens[i - 1][0] in '.!?;,…:') and (i + 1 == len(tokens) or tokens[i + 1][0] in '.!?;,…:'))
        if alone and word in _YES | _NO:
            answers.append('NO' if word in _NO else 'YES')
        else:
            body.append(token)
    question = '?' in text
    # "Une personne", "un pas": nouns here, denials elsewhere. The verdicts follow the words in text order.
    doubtful = [(w, v) for w, v in ambiguous_negations(plain, language) if w in ('ei', 'personne', 'pas')]
    aligned = [w for w, _ in doubtful] == [t.casefold() for t in body if t.casefold() in {w for w, _ in doubtful}]
    verdicts = iter(v for _, v in doubtful) if aligned else None
    clauses, negations, previous, split_low = [], [], None, []
    for kind, part in _split(body, language):
        clause = _read_clause(kind, part, language, names, antecedent=previous if kind == 'REL' else None, question=question)
        ordinary = {i for i, t in enumerate(part) if verdicts and t.casefold() in {w for w, _ in doubtful}
                    and next(verdicts, None) is False}
        count, heads, not_all = _negations(part, language, ordinary)
        if kind == 'REL' and clauses and previous is not None and _cleft(clauses[-1], split_low):
            clauses[-1] = clauses[-1]._replace(agents=(), objects=(), slots=(), verbs=())
        clause = clause._replace(negated=count)
        clauses.append(clause)
        negations.append((kind, count, heads, not_all, tuple(w.casefold() for w in part)))
        split_low = [w.casefold() for w in part]
        previous = _last_person(part, language, names)
    owners = tuple(o for c in clauses for o in _owned(c))
    persons = Counter(p for c in clauses for p in (*c.agents, *c.objects) if p != '3n')
    kinds = tuple(k for k, _ in _sentences(text))
    words = tuple(t.casefold() for t in tokens if t[-1].isalnum() or t[0].isalnum())
    vague = {dim for dim in DIMENSIONS if set(re.findall(r"[^\W\d_]+'?", low)) & _FUZZY[dim]}
    if set(words) & _IMPLICIT[language] or any(re.fullmatch(r"(?:un|im|in|o|dis)[a-zåäö]{4,}", w) for w in words):
        vague.add('negation')
    if not aligned or any(v is None or w == 'ei' and v for w, v in doubtful):
        vague.add('negation')                            # "Eg veit ei": the lexicon has no such denial
    return Facts(language, tuple(clauses), cues, tuple(negations), tuple(answers), kinds, owners, persons,
                 all(c.complete for c in clauses), frozenset(vague), words)


def _owned(clause):
    third = [a for a in clause.agents if a not in ('1s', '2', '1p', '3n')]
    for owner in clause.owners:
        yield (third[0] + '*' if third else 'own') if owner == 'own' else owner


def _last_person(part, language, names):
    if not part:
        return None
    word = part[-1].casefold()
    name = _name(part[-1], names, language)
    if name and not name[1]:
        return name[0]
    for case in 'SOA':
        if word in _PRONOUNS[language][case]:
            person = _PRONOUNS[language][case][word]
            return None if person == '3n' else person
    return None


def _cleft(clause, low):
    return len(low) <= 4 and low[0] in _STATES and any(w in _COPULA for w in low[1:3])


def _sentences(text):
    out = []
    for part in re.findall(r'[^.!?…]+[.!?…]*', text):
        if not re.search(r'\w', part):
            continue
        end = re.search(r'[.!?…]*\s*$', part).group()
        kind = 'Q' if '?' in end else 'S' if re.search(r'[.!]', end) else '-'
        if not out or out[-1][0] != kind:
            out.append((kind, part))
    return out


# ---- comparing two readings ----
def _alike(a, b):
    if a == b:
        return True
    third = {'3x': {'3m', '3f', '3x', '3s'}, '3s': {'3m', '3f', '3x', '3s'}}
    return b in third.get(a, ()) or a in third.get(b, ())


def _values(facts, dim):
    values = [v for _, v in facts.cues[dim]]
    return [v for i, v in enumerate(values) if not i or v != values[i - 1]]


def _bound(facts, dim):
    if dim != 'modality' or len(facts.clauses) < 2:
        return None
    out = []
    for clause, (_kind, _count, _heads, _all, words) in zip(facts.clauses, facts.negations):
        _low, cues = _find_cues(' '.join(words), facts.language)
        values = [v for _, v in cues[dim] if v not in ('CAN', 'CANNOT')]
        if values and len(clause.agents) != 1:
            return None
        out += [(v, clause.agents[0]) for v in values]
    return Counter(out)


def same_cues(a, b, dim):
    left, right = _values(a, dim), _values(b, dim)
    if dim == 'modality':
        # Ability is a rewording as often as a fact. A ban counts against another modal word only: "får inte" is also "does not get".
        left, right = ([v for v in side if v not in ('CAN', 'CANNOT')] for side in (left, right))
        if not left or not right:
            left, right = ([v for v in side if v != 'FORBID'] for side in (left, right))
    x, y = _bound(a, dim), _bound(b, dim)
    if left == right:
        # "Du kan gå, men han måste stanna": the same words with the obligation on the other person.
        return x is None or y is None or x == y or set(a.persons) != set(b.persons)
    return x is not None and x == y


# Regular verb pairs in the targets: the same stem in the past in one wording and in the present in the other.
_PAST_FORM = {'sv': re.compile(r'(\w{2,}?)(?:ade|dde|de|te)'), 'en': re.compile(r'(\w{2,}?)(?:ied|ed)')}
_PRESENT_FORM = {'sv': re.compile(r'(\w{2,}?)(?:ar|er|r)'), 'en': re.compile(r'(\w{2,}?)(?:ies|es|s|e|y)?')}
_IRREGULAR = {
    'sv': dict(går='gick', kommer='kom', ser='såg', säger='sa', tar='tog', ger='gav', får='fick', blir='blev', vet='visste', är='var', har='hade',
               gör='gjorde', äter='åt', springer='sprang', håller='höll', står='stod', ligger='låg', sitter='satt', skriver='skrev', dricker='drack',
               finns='fanns', försvinner='försvann', faller='föll', vinner='vann', bär='bar', dör='dog', slår='slog', sover='sov', ljuger='ljög',
               stjäl='stal', skjuter='sköt', hinner='hann', sjunger='sjöng', vill='ville', kan='kunde'),
    'en': dict(go='went', goes='went', come='came', comes='came', see='saw', sees='saw', say='said', says='said', take='took', takes='took',
               give='gave', gives='gave', leave='left', leaves='left', know='knew', knows='knew', think='thought', thinks='thought', tell='told',
               tells='told', find='found', finds='found', make='made', makes='made', run='ran', runs='ran', eat='ate', eats='ate', win='won',
               wins='won', lose='lost', loses='lost', fall='fell', falls='fell', stand='stood', stands='stood', sit='sat', sits='sat', hold='held',
               holds='held', write='wrote', writes='wrote', drink='drank', drinks='drank', speak='spoke', speaks='spoke', sleep='slept',
               sleeps='slept', **{'is': 'was', 'are': 'were', 'am': 'was', 'have': 'had', 'has': 'had', 'do': 'did', 'does': 'did'}),
}


def tense_shift(before, after):
    language = before.language
    if language not in _IRREGULAR:
        return None
    old, new = set(before.words) - set(after.words), set(after.words) - set(before.words)
    pairs = _IRREGULAR[language]
    if set(before.words) & set(after.words) & set(pairs.values()):
        return None                                      # another verb keeps the past: "det var det jag ville", "det är vad jag ville"
    for x, y, facts, result in ((old, new, before, 'PAST'), (new, old, after, 'PRESENT')):          # x present, y past
        if 'did' in facts.words:
            continue                                     # "did not say" and "said"
        for present in x:
            if pairs.get(present) in y:
                return result
            stem = _PRESENT_FORM[language].fullmatch(present)
            for past in y:
                match = _PAST_FORM[language].fullmatch(past)
                if stem and match and len(stem.group(1)) >= 2 and _same_stem(stem.group(1), match.group(1)):
                    return result
    return None


def _same_stem(a, b):
    return a == b or a + 'e' == b or b + 'e' == a or (len(a) > 3 and a[:-1] == b and a[-1] == a[-2]) or (len(b) > 3 and b[:-1] == a and b[-1] == b[-2])


_SOURCE_PRESENT = {
    'en': _w("is are am 's 're 'm go goes come comes see sees say says take takes give gives know knows think thinks tell tells make makes run runs eat "
             'eats have has do does love loves want wants work works live lives need needs like likes hate hates'),
    'sv': frozenset(_IRREGULAR['sv']), 'no': _w('er har går kommer ser sier tar gir får blir vet gjør'), 'da': _w('er har går kommer ser siger tager giver får bliver ved gør'),
    'de': _w('ist sind bin bist geht gehe gehst kommt komme kommst sieht sagt nimmt gibt weiß macht'),
    'fr': _w('va viens vient vois voit dis dit prend donne sais sait fais fait aime'), 'es': _w('voy va viene veo ve dice toma da sé sabe hace'),
    'it': _w('vado va viene vedo vede dice prende dà so sa fa'),
}


# "har sagt", "has been", "hat gesagt": one finished event, the same time as the simple past.
_PERFECT = {
    'en': r"(?:have|has|'ve|'s) (?:(?:not|never|just|already|always|ever|been|he|she|you|we|they|i) )*(?:been|\w{2,}ed|\w+en|got|had|made|said|told|found|left|lost|"
          r'come|done|gone|seen|known|kept|heard|met|sent|won|run|become|brought|bought|thought|caught|taught|slept|felt|held|read|put|cut|hit)\b',
    'sv': r'(?:har|ha) (?:\w+ ){0,3}?\w+(?:it|at|tt|rt|gt|st|dt|kt|ut|pt)\b', 'no': r'(?:har|er|ha) (?:\w+ ){0,3}?\w+(?:et|t|dd)\b',
    'da': r'(?:har|er|ha) (?:\w+ ){0,3}?\w+(?:et|t)\b', 'de': r'(?:hat|habe|hast|haben|habt|ist|bin|bist|sind) (?:\w+ )*?\w*ge\w+(?:t|en)\b',
    'fr': r"(?:ai|as|a|avons|avez|ont) (?:\w+ ){0,2}?\w+(?:é|ée|és|ées|i|it|is|u|ue)\b", 'es': r'(?:he|has|ha|hemos|han) \w+(?:ado|ido|cho|sto|rto)\b',
    'it': r'(?:ho|hai|ha|abbiamo|avete|hanno) (?:\w+ )?\w+(?:ato|uto|ito|tto|so|sto)\b',
}


def tense_change(before, after):
    def flags(facts):
        values = {v for _, v in facts.cues['tense']}
        if len(facts.clauses) > 1 and 'PAST' in values:
            values.discard('WOULD')                      # reported speech: "sa att du skulle stanna"
        return values & ({'WOULD', 'FUTURE'} if facts.language == 'en' else {'WOULD'})
    if flags(before) != flags(after):
        return True                                      # Swedish says the future with the present as well
    old, new = tense(before), tense(after)
    if old and old == new:
        return False
    if 'PERFECT' in (old, new):
        return False                                     # "har kommit" is as close to "är här" as to "kom"
    return bool(tense_shift(before, after) or old and new and old != new)


def tense_supported(source, candidate):
    would = lambda facts: 'WOULD' in {v for _, v in facts.cues['tense']}
    future = lambda facts: 'FUTURE' in {v for _, v in facts.cues['tense']}
    if would(source) or would(candidate):
        return would(source) and would(candidate)
    if future(source) and tense(source) is None:
        return future(candidate) or candidate.language != 'en' and tense(candidate) == 'PRESENT'
    x, y = tense(source), tense(candidate)
    if future(candidate) and source.language != 'en' and x != 'PAST' and 'TOMORROW' in _values(source, 'time'):
        return True                                      # "ringer hon imorgon": the present with a future time
    return bool(x and y) and not future(candidate) and (x == y or {x, y} == {'PAST', 'PERFECT'})


def tense(facts):
    if len(facts.clauses) != 1:
        return None
    values = {v for _, v in facts.cues['tense']}
    words = set(facts.words)
    if facts.language in ('sv', 'no', 'da') and facts.words[:1] == ('var',) and 'Q' in facts.questions:
        words.discard('var')                             # "Var bor du?"
        values = values if words & _w('hade gjorde gick kom') else values - {'PAST'}
    if facts.language == 'en' and 'left' in words and facts.cues['direction']:
        words.discard('left')
        values = values if words & _w('was were did had went came saw') else values - {'PAST'}
    if re.search(r'(?<![\w\'])' + _PERFECT[facts.language], ' '.join(facts.words)):
        return None if values & {'FUTURE', 'WOULD'} else 'PAST' if facts.language in ('de', 'fr', 'it') else 'PERFECT'
    past = 'PAST' in values
    if facts.language == 'en':
        past = past or any(w.endswith('ed') and len(w) > 4 for w in words) or bool(words & set(_IRREGULAR['en'].values()))
        if words & {'did', 'does', 'do'} and not values & {'FUTURE', 'WOULD'}:
            return 'PAST' if 'did' in words else 'PRESENT'
        perfect = words & {'have', 'has', "'ve"} and past
        present = bool(words & _SOURCE_PRESENT['en']) and not perfect and not (words & {'do', 'does', 'have', 'has'} and past)
    else:
        if facts.language == 'sv':
            past = past or any(re.fullmatch(r'\w{3,}(?:ade|dde)', w) for w in words) or bool(words & set(_IRREGULAR['sv'].values()))
        perfect = False
        present = bool(words & _SOURCE_PRESENT[facts.language])
        if facts.language in ('de', 'fr', 'es', 'it', 'no', 'da') and words & _w('hat habe hast haben a ai as avez ont ha he han ho hanno har'):
            return None if not past else 'PAST' if not present else None
    if 'FUTURE' in values or 'WOULD' in values:
        return None
    if past and present:
        return None
    return 'PAST' if past else 'PRESENT' if present else None


def _polarity(facts):
    return [(kind, count) for kind, count, *_ in facts.negations]


def _positive(facts):
    return not any(count for _, count, *_ in facts.negations)


def negation_change(before, after):
    a, b = [n for n in before.negations if n[1]], [n for n in after.negations if n[1]]
    if not a and not b:
        return None
    if a and not b:
        return 'negation_lost'
    if b and not a:
        return 'negation_added'
    if sum(n[1] for n in a) != sum(n[1] for n in b):
        return 'negation_scope_changed'
    if any(n[3] for n in a) != any(n[3] for n in b):
        return 'negation_scope_changed'
    if len(before.negations) > 1 or len(after.negations) > 1:
        # Each negated clause must still be the clause with the same content.
        for old in a:
            content = _content(old[4], before)
            best = max(after.negations, key=lambda n: len(content & _content(n[4], after)))
            shared = len(content & _content(best[4], after))
            if shared and not best[1]:
                return 'negation_scope_changed'
            if not shared and Counter(_polarity(before)) != Counter(_polarity(after)) and len(before.negations) == len(after.negations):
                return 'negation_scope_changed'
    if Counter(before.words) == Counter(after.words):
        heads = lambda facts: sorted(h for n in facts.negations for h in n[2])
        if heads(before) != heads(after) and before.words != after.words and not _fronted(before, after):
            return 'negation_scope_changed'
    return None


def _fronted(a, b):
    if len(a.clauses) != 1 or len(b.clauses) != 1 or a.clauses[0].agents != b.clauses[0].agents or not a.clauses[0].agents:
        return False
    moving = set(w for t in _PRONOUNS.values() for c in 'SOA' for w in t[c]) | {
        w for w in a.words if any(rx.fullmatch(w) for _v, rx in _COMPILED['time'][a.language])} | _NEGATION[a.language]
    return [w for w in a.words if w not in moving] == [w for w in b.words if w not in moving]


def _content(words, facts):
    function = _MARKERS[facts.language] | _NEGATION[facts.language] | _SKIP | set(_OPENERS[facts.language])
    return {w for w in words if w[0].isalpha() and w not in function} or {w for w in words if w[0].isalpha() and w not in _NEGATION[facts.language]}


def negation_supported(source, candidate):
    if _positive(candidate):
        return _positive(source) and 'negation' not in source.vague and 'NO' not in source.answers
    left, right = _polarity(source), _polarity(candidate)
    if any(n[3] for n in source.negations) != any(n[3] for n in candidate.negations):
        return False
    if len(left) == len(right) == 1:
        return left[0][1] == right[0][1]
    # Clause types tell a main clause from "that ..." or "if ..." when the word order differs.
    return left == right or len({k for k, _ in left}) == len(left) == len(right) and Counter(left) == Counter(right)


def _relations(facts):
    out = []
    for clause in facts.clauses:
        for agent in clause.agents:
            out += [(agent, person, slot) for person, slot in clause.slots]
    return out


def _persons(facts):
    return [p for p in facts.persons]


def _missing(have, wanted):
    return [p for p in wanted if not any(_alike(p, q) for q in have)]


def role_change(before, after):
    lost, gained = _missing(_persons(after), _persons(before)), _missing(_persons(before), _persons(after))
    if {'varandra', 'hverandre', 'hinanden'} & set(after.words) or {'each', 'other'} <= set(after.words):
        lost = []
    if lost and gained:
        return 'participant_changed'
    if gained and any(p not in ('1s', '2', '1p') for p in gained):
        return 'participant_changed'
    old, new = _relations(before), _relations(after)
    for agent, person, _slot_name in new:
        if person == agent:
            continue
        reverse = any(_alike(a, person) and _alike(p, agent) for a, p, _ in old if a != p)
        same = any(_alike(a, agent) and _alike(p, person) for a, p, _ in old)
        if reverse and not same and '3n' not in (agent, person):
            return 'roles_changed'
        if reverse and not same and _shared_verb(before, after):
            return 'roles_changed'
    if lost:
        # A third person, or the object of a relation that is otherwise kept, may not vanish as style.
        for a, p, _ in old:
            if (a in lost and a not in ('1s', '2', '1p') and p not in lost or p in lost and a not in lost) and a != p:
                return 'participant_lost'
        if any(p not in ('1s', '2', '1p') and p[0] not in '123' for p in lost):
            return 'participant_lost'
    # The same agent with the order or the preposition of two others exchanged: "henne för honom".
    if len(before.clauses) == len(after.clauses):
        for x, y in zip(before.clauses, after.clauses):
            a, b = [s for s in x.slots if s[0] != '3n'], [s for s in y.slots if s[0] != '3n']
            if len(a) > 1 and Counter(p for p, _ in a) == Counter(p for p, _ in b) and a != b:
                if [s for _, s in a] == [s for _, s in b] or Counter(s for _, s in a) == Counter(s for _, s in b) and dict(a) != dict(b):
                    return 'roles_changed'
            kinds = {s for _, s in a} | {s for _, s in b}
            if (kinds >= {'to', 'of'} or kinds >= {'w', 'without'}) and [s for _, s in a] != [s for _, s in b] and [p for p, _ in a] == [p for p, _ in b] and x.agents == y.agents:
                return 'roles_changed'
        # Two clauses whose subjects changed places: "jag går och han stannar".
        x, y = [c.agents for c in before.clauses if c.agents], [c.agents for c in after.clauses if c.agents]
        if len(x) > 1 and len(x) == len(y) and x != y and Counter(x) == Counter(y) and not _moved_clauses(before, after):
            return 'roles_changed'
        # The same for their objects: "säg till henne att jag räddade honom".
        x, y = _objects(before), _objects(after)
        if len(x) > 1 and len(x) == len(y) and x != y and sorted(x) == sorted(y) and not _moved_clauses(before, after):
            return 'roles_changed'
    if _nouns_exchanged(before, after):
        return 'roles_changed'
    # One known participant and the same verb: "Hjälpte mig" / "Jag hjälpte".
    if not lost and not gained:
        for person, case, step, verb in before.clauses and [v for c in before.clauses for v in c.verbs]:
            if _acts(before, person) == _acts(after, person):
                continue
            if any(p == person and _same_word(verb, w) for c in after.clauses for p, _c, _s, w in c.verbs) and person != '3n':
                if _acts(before, person) and _acts(after, person):
                    return 'roles_changed'
    return None


def _objects(facts):
    return [o for o in (tuple(p for p in c.objects if p != '3n') for c in facts.clauses) if o]


def _slots(facts):
    return [o for o in (tuple((p, _slot_class(k, facts.language)) for p, k in c.slots if p != '3n') for c in facts.clauses) if o]


_NOMINAL = {'sv': re.compile(r'(?:en|et|an|on|na|ne|rn|ln)s?$'), 'en': re.compile(r'(?!)')}
_DETERMINER = _w('the a an my your his her our their this that these those en ett den det de min mitt mina din ditt dina hans hennes vår vårt våra deras')


def _nouns_exchanged(before, after):
    a, b = before.words, after.words
    if len(a) != len(b) or a == b or Counter(a) != Counter(b) or len(a) < 3:
        return False
    nominal = lambda part: bool(part) and (part[0] in _DETERMINER and len(part) > 1 or len(part) == 1 and len(part[0]) > 3
                                           and part[0] not in _FRONT | _LEADING and bool(_NOMINAL.get(before.language, _NOMINAL['en']).search(part[0])))
    for i in range(1, len(a) - 1):
        if a[i] in _COPULA:
            continue
        left, right = a[:i], a[i + 1:]
        if b == right + (a[i],) + left and nominal(left) and nominal(right):
            return True
    return False


def _acts(facts, person):
    agent = any(person in c.agents for c in facts.clauses)
    other = any(person in c.objects for c in facts.clauses)
    return None if agent == other else 'agent' if agent else 'object'


def _same_word(a, b):
    n = min(len(a), len(b))
    return a == b or n >= 4 and a[:max(4, n - 2)] == b[:max(4, n - 2)]


def _shared_verb(a, b):
    return any(_same_word(x[3], y[3]) for c in a.clauses for x in c.verbs for d in b.clauses for y in d.verbs)


def _moved_clauses(a, b):
    return sorted(tuple(sorted(n[4])) for n in a.negations) == sorted(tuple(sorted(n[4])) for n in b.negations) or all(
        any(x.agents == y.agents and x.objects == y.objects and _content(m[4], a) & _content(n[4], b)
            for y, n in zip(b.clauses, b.negations)) for x, m in zip(a.clauses, a.negations))


def owner_change(before, after):
    old, new = list(before.owners), list(after.owners)
    if not old or not new or len(old) != len(new):
        return None
    for a, b in zip(old, new):
        if a == b or _alike(a, b):
            continue
        base = b.rstrip('*')
        if b.endswith('*') and (a == base or a == '3s'):
            continue                                     # "hans" -> "sin" under the same subject is the grammatical form
        return 'owner_changed'
    return None


def owners_supported(source, candidate):
    if len(source.owners) != len(candidate.owners):
        return False
    for a, b in zip(source.owners, candidate.owners):
        if b == 'own' or b != a and not (b.endswith('*') and a == b[:-1]):
            return False
    # "his" under "he" can be his own or another man's: "hans" is then a choice the source does not make.
    third = {a for c in source.clauses for a in c.agents}
    return not any(b == a and a in third and source.language in ('en', 'de') for a, b in zip(source.owners, candidate.owners) if a in ('3m', '3f', '3p'))


def roles_supported(source, candidate):
    if not source.complete or not candidate.complete or not source.persons:
        return False
    if set(source.persons) != set(candidate.persons):
        return False
    pick = lambda facts: Counter((a, p, _slot_class(s, facts.language)) for a, p, s in _relations(facts) if '3n' not in (a, p))
    if pick(source) != pick(candidate):
        return False
    subjects = lambda facts: [tuple(a for a in c.agents if a != '3n') for c in facts.clauses if any(a != '3n' for a in c.agents)]
    x, y = subjects(source), subjects(candidate)
    order = lambda facts: [[p for p, _ in c.slots if p != '3n'] for c in facts.clauses if len([p for p, _ in c.slots if p != '3n']) > 1]
    if order(source) != order(candidate) and any(len(set(s for _, s in c.slots)) == 1 for c in candidate.clauses if len(c.slots) > 1):
        return False
    return x == y and _slots(source) == _slots(candidate) and _acts_map(source) == _acts_map(candidate)


def _acts_map(facts):
    return {p: _acts(facts, p) for p in facts.persons}


def _slot_class(slot, language):
    if slot in ('of', 'by') and language in ('de', 'fr', 'es', 'it'):
        return '?' + language                            # von, de, da: "from", "by" or "about"
    return slot if slot in ('of', 'without') else 'obj'


def cues_supported(source, candidate, dim):
    left, right = _values(source, dim), _values(candidate, dim)
    if not left and not right:
        # Something added earlier is taken away: only when the source cannot be saying it in other words.
        return dim not in source.vague
    if not left or not right:
        return False
    if dim == 'modality':
        if 'DENIED_MUST' in right:
            return False                                 # "måste inte" is read as a ban and as no need
        left, right = ([v for v in side if v != 'CAN'] for side in (left, right))
        left = [w if v == 'CANNOT' and w == 'FORBID' else v for v, w in zip(left, right)] if len(left) == len(right) else left
        x, y = _bound(source, dim), _bound(candidate, dim)
        if x is not None and y is not None:
            return x == y
        return left == right
    return left == right


def question_supported(source, candidate):
    if '-' in source.questions:
        # No closing mark in the source: a missing question mark is no evidence of a statement.
        return False
    kinds = lambda facts: tuple('S' if k == '-' else k for k in facts.questions)
    return kinds(source) == kinds(candidate) or set(kinds(source)) == set(kinds(candidate)) and len(kinds(source)) == 1
