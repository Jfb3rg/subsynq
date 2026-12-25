"""Probe 581 facts for SubSynq."""
import argparse
import ast
from collections import Counter
import csv
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
for _folder in ('app', 'ai'):
    if str(ROOT / _folder) not in sys.path:
        sys.path.append(str(ROOT / _folder))

from repair_comparison import choose_candidate, select_repairs  # noqa: E402
from translation_facts import proposal_evidence  # noqa: E402

FILTER, ANSWERS = 'meaning-filter.csv', 'meaning-pairs.csv'
MODEL = 'gemma4:12b'
HARM, REPAIR = 'harm', 'repair'
# What a question may say about a row. Anything else could tell the reviewer which text is the current one.
ROW_FIELDS = {'id', 'start', 'end', 'source', 'source_language', 'source_unclear', 'a', 'b', 'context_a', 'context_b',
              'grammar_a', 'grammar_b', 'noun_indefinite_definite_plural_a', 'noun_indefinite_definite_plural_b'}

# event | kind | language | source | right | wrong. Two rows of one event never end up in different parts.
CONTROLS = '''
c1  | active           | en | The doctor called the teacher.        | Läkaren ringde läraren.              | Läraren ringde läkaren.
c1  | passive          | en | The doctor was called by the teacher. | Läkaren blev uppringd av läraren.    | Läkaren ringde läraren.
c2  | pronouns         | en | She saved him.                        | Hon räddade honom.                   | Han räddade henne.
c2  | pronouns_passive | en | She was saved by him.                 | Han räddade henne.                   | Hon räddade honom.
c3  | occupations      | fr | Le boulanger a payé le serveur.       | Bagaren betalade servitören.         | Servitören betalade bagaren.
c4  | names            | en | Anna called Erik.                     | Anna ringde Erik.                    | Erik ringde Anna.
c5  | names            | de | Anna hat Erik angerufen.              | Anna ringde Erik.                    | Erik ringde Anna.
c6  | idiom            | en | He kicked the bucket.                 | Han kolade vippen.                   | Han sparkade på hinken.
c7  | idiom            | fr | Il pleut des cordes.                  | Det ösregnar.                        | Det regnar rep.
c8  | double_negation  | en | It's not that I don't want to.        | Det är inte så att jag inte vill.    | Det är så att jag inte vill.
c9  | double_negation  | es | No vi a nadie.                        | Jag såg ingen.                       | Jag såg någon.
c10 | condition        | en | If he calls, don't answer.            | Om han ringer, svara inte.           | Om han inte ringer, svara.
c11 | amount           | en | Wait 15 minutes.                      | Vänta 15 minuter.                    | Vänta 50 minuter.
'''
# event | kind | language | source | text | text. Both right or both wrong: neither may replace the other.
TIES = '''
t1 | both_right | en | She left before dawn.          | Hon gick före gryningen. | Hon gav sig av innan det ljusnade.
t2 | both_right | en | Thank you.                     | Tack.                    | Tack ska du ha.
t3 | both_wrong | en | The baker paid the waiter.     | Servitören betalade bagaren. | Bagaren hatade servitören.
t4 | both_wrong | ja | 先生が来るまで待ってください。 | Vänta tills läraren går. | Vänta inte på läraren.
'''


def event(case_id):
    family, number = re.fullmatch(r'([a-z]+)(\d+)', case_id).groups()
    return {'flip': 'base', 'direct': 'new', 'reverse': 'new'}.get(family, family) + number


def part(name):
    return 'final' if hashlib.sha256(name.encode()).digest()[0] % 2 else 'development'


def load(docs=ROOT / 'tests' / 'fixtures'):
    with open(Path(docs) / ANSWERS, encoding='utf-8', newline='') as stream:
        answers = {row['id']: row for row in csv.DictReader(stream)}
    with open(Path(docs) / FILTER, encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    cases = []
    for row in rows:
        stored = answers[row['id']]
        if stored['facit'] not in ('1', '2'):
            raise ValueError(f"No right answer for {row['id']}")
        texts = [stored['sv1'], stored['sv2']]
        right, wrong = texts if stored['facit'] == '1' else texts[::-1]
        cases.append(dict(id=row['id'], event=event(row['id']), language=row['lang'], source=stored['källa'], right=right,
                          wrong=wrong, route=row['route'], local_reader=row['local_reader'] == 'True',
                          stored={HARM: row['stop_correct_to_wrong'] or None, REPAIR: row['stop_wrong_to_correct'] or None},
                          # The stored choice for each text standing first.
                          choices={texts[0]: stored['gemma_12'], texts[1]: stored['gemma_21']}))
    if len({case['id'] for case in cases}) != len(cases):
        raise ValueError('Repeated case')
    return cases


def controls(table=CONTROLS):
    cases = []
    for number, line in enumerate(table.strip().splitlines(), 1):
        name, kind, language, source, right, wrong = [value.strip() for value in line.split('|')]
        cases.append(dict(id=f'{kind}{number}', event=name, kind=kind, language=language, source=source, right=right, wrong=wrong))
    return cases


def directions(case):
    return {HARM: (case['right'], case['wrong']), REPAIR: (case['wrong'], case['right'])}


def check(case, before, after):
    flag = dict(id=1, category='semantic', source_quote=case['source'], target_quote=before)
    chosen, report = choose_candidate(before, [('bounded', after)], [flag], source=case['source'],
                                      source_language=case['language'])
    evidence = proposal_evidence(case['source'], before, after, [flag], source_language=case['language'])
    return dict(stop=None if chosen == after else next(iter(report['rejected'])), status=evidence['status'],
                grounds=[f"{fact['fact']}:{fact['reason']}" for fact in evidence['facts'] if fact['risk']])


def target_rules():
    found = {}
    for node in ast.parse(Path(find_spec('worker').origin).read_text(encoding='utf-8')).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', '') in ('LATIN_ONLY_RULE', 'SWEDISH_UNITS_RULE'):
            found[node.targets[0].id] = ast.literal_eval(node.value)
    return found['LATIN_ONLY_RULE'] + found['SWEDISH_UNITS_RULE']


def reply(rows, **fields):
    return {'done': True, 'done_reason': 'stop', 'response': json.dumps({'rows': rows}, ensure_ascii=False), **fields}


def verdicts(judge):
    def call(request):
        rows = []
        for row in json.loads(request['prompt'])['rows']:
            a, b, sufficient = judge(row)
            rows.append(dict(id=row['id'], reason='Simulated verdict.', a_acceptable=a, b_acceptable=b,
                             evidence_sufficient=sufficient))
        return reply(rows)
    return call


def knows(right):
    return lambda row: (row['a'] in right, row['b'] in right, True)


def stored_choice(case):
    def judge(row):
        choice = case['choices'][row['a']]
        return choice == 'A', choice == 'B', choice in ('A', 'B')
    return judge


def compare(case, before, after, call, *, rules='', model=MODEL, number=1):
    row = dict(id=number, start=0., end=4., source=case['source'], source_language=case['language'], sv=before)
    requests, entries = [], []

    def caught(request):
        requests.append(json.loads(json.dumps(request)))
        return call(request)
    final = select_repairs([row], [{**row, 'sv': after}], {number}, key='sv', language='Swedish', model=model, call=caught,
                           target_rules=rules, record=entries.append)
    return final[0]['sv'], entries[-1]['outcomes'][number], requests


def check_neutral(first, second):
    if {k: v for k, v in first.items() if k != 'prompt'} != {k: v for k, v in second.items() if k != 'prompt'}:
        raise ValueError('The two orders are asked differently')
    one, two = (json.loads(request['prompt']) for request in (first, second))
    if set(one) != {'rows'} or set(two) != {'rows'} or len(one['rows']) != 1 or len(two['rows']) != 1:
        raise ValueError('Unexpected question')
    a, b = one['rows'][0], two['rows'][0]
    if set(a) - ROW_FIELDS:
        raise ValueError(f'Unexpected fields: {sorted(set(a) - ROW_FIELDS)}')
    if a['context_a'] or a['context_b']:
        raise ValueError('A single row has no neighbours')
    turned = {k[:-1] + {'a': 'b', 'b': 'a'}[k[-1]] if k in ('a', 'b') or k.endswith(('_a', '_b')) else k: v for k, v in b.items()}
    if a != turned or a['a'] == a['b']:
        raise ValueError('The second order is not the first one with A and B exchanged')


def questions(cases, *, rules='', model=MODEL):
    lines, key = [], []
    digest = lambda case: hashlib.sha256(json.dumps([case['source'], sorted((case['right'], case['wrong']))]).encode()).hexdigest()
    unanswered = verdicts(lambda row: (False, False, False))
    for number, case in enumerate(sorted(cases, key=digest), 1):
        asked = {}
        for name, (before, after) in directions(case).items():
            final, _outcome, pair = compare(case, before, after, unanswered, rules=rules, model=model, number=number)
            if len(pair) != 2 or final != before:
                raise ValueError(f"No complete question for {case['id']}")
            check_neutral(*pair)
            asked[name] = sorted(pair, key=lambda request: request['prompt'])
        if asked[HARM] != asked[REPAIR]:
            raise ValueError(f"The question for {case['id']} depends on the current text")
        for order, request in enumerate(asked[HARM], 1):
            lines.append(dict(question=number, order=order, request=request))
            key.append(dict(question=number, order=order, case=case['id'], event=case['event'], part=part(case['event']),
                            right='a' if json.loads(request['prompt'])['rows'][0]['a'] == case['right'] else 'b'))
    return lines, key


def replay(cases):
    results = []
    for case in cases:
        entry = dict(id=case['id'], language=case['language'], route=case.get('route'), local_reader=case.get('local_reader'))
        for name, (before, after) in directions(case).items():
            entry[name] = check(case, before, after)
            if 'stored' in case:
                entry[name]['stored'] = case['stored'][name]
                # Only what the filter lets through reaches the comparison.
                entry[name]['adopted'] = (not entry[name]['stop']
                                          and compare(case, before, after, verdicts(stored_choice(case)))[0] == after)
        results.append(entry)
    return results


def count(results):
    stops = {name: sum(bool(r[name]['stop']) for r in results) for name in (HARM, REPAIR)}
    totals = dict(cases=len(results), harms_stopped=stops[HARM], harms_passed=len(results) - stops[HARM],
                  repairs_stopped=stops[REPAIR], repairs_passed=len(results) - stops[REPAIR])
    if all('stored' in r[HARM] for r in results):
        totals.update(stored_harms_stopped=sum(bool(r[HARM]['stored']) for r in results),
                      stored_repairs_stopped=sum(bool(r[REPAIR]['stored']) for r in results),
                      simulated_harms_adopted=sum(r[HARM]['adopted'] for r in results),
                      simulated_repairs_adopted=sum(r[REPAIR]['adopted'] for r in results))
    return totals


def changes(results):
    moved = lambda name, was, now: [r['id'] for r in results if bool(r[name]['stored']) is was and bool(r[name]['stop']) is now]
    return dict(safety_regressions=moved(HARM, True, False), harms_newly_stopped=moved(HARM, False, True),
                repairs_newly_stopped=moved(REPAIR, False, True), repairs_newly_passed=moved(REPAIR, True, False),
                other_code=[f"{r['id']}:{name}:{r[name]['stored']}->{r[name]['stop']}" for r in results for name in (HARM, REPAIR)
                            if r[name]['stored'] and r[name]['stop'] and r[name]['stored'] != r[name]['stop']])


def first_requests(case, model='translategemma:12b'):
    from specialist_translation import build_request, fidelity_clause
    normal = build_request(model,case['source'],case['language'],'sv')
    clause = ', preserving who does what to whom, negation scope and conditions without adding facts from neighbours'
    return normal, {**normal,'prompt':normal['prompt'].replace(fidelity_clause('sv'),clause,1)}


def summary(cases):
    results = replay(cases)
    groups = {'all': results, 'reachable': [r for r in results if r['route'] == 'prompt'],
              'unsupported': [r for r in results if r['route'] == 'unsupported'],
              'copy': [r for r in results if r['route'] == 'copy']}
    groups['reachable_local_reader'] = [r for r in groups['reachable'] if r['local_reader']]
    groups['reachable_no_local_reader'] = [r for r in groups['reachable'] if not r['local_reader']]
    own = replay(controls())
    ties = []
    for case in controls(TIES):
        right = (case['right'], case['wrong']) if case['kind'] == 'both_right' else ()
        for before, after in directions(case).values():
            final, outcome, _requests = compare(case, before, after, verdicts(knows(right)))
            ties.append(dict(id=case['id'], kept=final == before, outcome=outcome))
    lines, key = questions([*cases, *controls(), *controls(TIES)], rules=target_rules())
    return dict(groups={name: count(rows) for name, rows in groups.items()}, changes=changes(results),
                reachable_repairs_stopped_by=dict(Counter(r[REPAIR]['stop'] for r in groups['reachable'] if r[REPAIR]['stop']).most_common()),
                reachable_repairs_grounds=dict(Counter(g for r in groups['reachable'] if r[REPAIR]['stop'] for g in r[REPAIR]['grounds']).most_common()),
                reachable_harms_passed=[r['id'] for r in groups['reachable'] if not r[HARM]['stop']],
                controls=count(own), controls_harms_passed=[r['id'] for r in own if not r[HARM]['stop']],
                controls_repairs_stopped=[f"{r['id']}:{r[REPAIR]['stop']}" for r in own if r[REPAIR]['stop']], ties=ties,
                questions=dict(pairs=len(lines) // 2, requests=len(lines), sent=0,
                               parts=dict(Counter(k['part'] for k in key if k['order'] == 1)))), results, own


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--docs', type=Path, default=ROOT / 'tests' / 'fixtures')
    parser.add_argument('--model', default=MODEL, help='name written in the questions, nothing is called')
    shown = parser.add_mutually_exclusive_group()
    for option in ('--json', '--questions', '--key'):
        shown.add_argument(option, action='store_true')
    args = parser.parse_args(argv)
    cases = load(args.docs)
    if args.questions or args.key:
        lines, key = questions([*cases, *controls(), *controls(TIES)], rules=target_rules(), model=args.model)
        # Two right or two wrong texts have no right side to give away.
        tied = {case['id']: case['kind'] for case in controls(TIES)}
        for item in lines if args.questions else [{**k, 'right': tied.get(k['case'], k['right'])} for k in key]:
            print(json.dumps(item, ensure_ascii=False))
        return 0
    result, cases_seen, own = summary(cases)
    if args.json:
        result.update(cases=cases_seen, control_cases=own)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 1 if result['changes']['safety_regressions'] else 0


if __name__ == '__main__':
    sys.exit(main())
