from collections import Counter
from contextlib import closing
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
from unittest.mock import patch

MODEL = 'review'

CASES = (
    ('We leave at dawn.', 'Vi åker i skymningen.', 'Vi åker i gryningen.', 'meaning', 'skymningen'),
    ('The door is locked.', 'Dörren är öppen.', 'Dörren är låst.', 'meaning', 'öppen'),
    ('She sold the boat.', 'Hon köpte båten.', 'Hon sålde båten.', 'meaning', 'köpte'),
    ('Bring the red box.', 'Ta med den blå lådan.', 'Ta med den röda lådan.', 'meaning', 'blå'),
    ('I wish we had time.', 'Jag önskar att vi hade haft tid.', 'Jag önskar att vi hade tid.', 'grammar', 'hade haft'),
    ('The house is big.', 'Huset är stor.', 'Huset är stort.', 'grammar', 'stor'),
    ('Two ships arrived.', 'Två skepp anlänt.', 'Två skepp har anlänt.', 'grammar', 'anlänt'),
    ('He forgot the keys.', 'Han glömde.', 'Han glömde nycklarna.', 'fragment', 'glömde'),
    ('Close the window.', 'Stäng.', 'Stäng fönstret.', 'fragment', 'Stäng'),
    ('They are at the weekend market.', 'De är på weekend.', 'De är på helgmarknaden.', 'untranslated', 'weekend'),
    ('The train is late.', 'Tåget är tidigt.', 'Tåget är försenat.', 'meaning', 'tidigt'),
    ('Turn off the light.', 'Tänd lampan.', 'Släck lampan.', 'meaning', 'Tänd'))
FAULTS = ('missing', 'duplicate', 'reordered', 'cut_off', 'wrong_version', 'foreign_quote', 'foreign_row', 'lost')


def material(cases=CASES, *, run=1):
    rows, flags = [], []

    def add(source, target):
        i = len(rows)
        rows.append(dict(id=i, start=i * 4., end=i * 4. + 3., source=source, sv=target, source_language='en'))
        return i
    add('Hello.', 'Hej.')
    for source, wrong, _right, category, quote in cases:
        i = add(source, wrong)
        flags.append(dict(id=i, category=category, source_quote='weekend' if category == 'untranslated' else source,
                          target_quote=quote, reason=f'Orden ”{quote}” stämmer inte med källans ”{source}”.'))
        if len(flags) % run == 0:
            add('Good.', 'Bra.')
    return rows, flags


class Engine:

    def __init__(self, cases=CASES, *, fault=None, at=(1,), judge=None, aspects=None, review=None):
        self.right = {case[0]: case[2] for case in cases}
        self.fault, self.at, self.judge, self.aspects = fault, at, judge, aspects
        self.review = review
        self.log = []
        self.requests = []
        self.repairs = 0

    @staticmethod
    def kind(request):
        shape = request['format']['properties']
        if 'flags' in shape:
            return 'review'
        fields = shape['rows']['items']['properties']
        for name, kind in (('a_acceptable', 'comparison'), ('a_grammatical', 'targeted'), ('context_version', 'batch'),
                           ('intended_meaning', 'phrase'), ('after', 'render')):
            if name in fields:
                return kind
        return 'grammar' if 'source_context' in json.loads(request['prompt']) else 'line'

    def rows(self, kind, data):
        if kind in ('comparison', 'targeted'):
            out = []
            for r in data['rows']:
                good = {side: r[side] == self.right.get(r['source']) for side in 'ab'}
                if kind == 'comparison':
                    a, b = self.judge(r, good) if self.judge else (good['a'], good['b'])
                    out.append(dict(id=r['id'], reason='Konkret skillnad mot källan.', a_acceptable=a, b_acceptable=b, evidence_sufficient=True))
                else:
                    values = self.aspects(r, good) if self.aspects else (good['a'], good['b'], good['a'], good['b'])
                    out.append(dict(id=r['id'], reason='Konkret skillnad mot källan.', evidence_sufficient=True,
                                    **dict(zip(('a_grammatical', 'b_grammatical', 'a_supported', 'b_supported'), values))))
            return out
        if kind == 'batch':
            return [dict(id=r['id'], language=r['language'], context_version=r['context_version'], source_quote=r['source'].split()[0],
                         meaning=r['source'], text=self.right[r['source']]) for r in data['rows']]
        if kind == 'phrase':
            by_id = {r['id']: r for r in data['context']}
            out = []
            for r in data['editable_targets']:
                quote, current = r['allowed_before'][0], r['current_target']
                head, _, tail = current.partition(quote)
                right = self.right[by_id[r['id']]['source']]
                out.append(dict(id=r['id'], intended_meaning=by_id[r['id']]['source'],
                                edits=[dict(before=quote, after=right[len(head):len(right) - len(tail)])]))
            return out
        if kind == 'render':
            return [dict(id=r['id'], after=self.right[r['source']]) for r in data['rows']]
        source = {r['id']: r['source'] for r in data['source_context' if kind == 'grammar' else 'context']}
        return [dict(id=i, sv=self.right[source[i]]) for i in data['requested_ids']]

    def __call__(self, http, timeout=None):
        request = json.loads(http.data)
        kind = self.kind(request)
        self.requests.append((kind, request))
        if kind == 'review':
            ids = request['format']['properties']['comparisons']['items']['properties']['id']['enum']
            self.log.append((kind, ids))
            return io.BytesIO(json.dumps(dict(model=MODEL, done=True, done_reason='stop', response=json.dumps(self.review(ids)))).encode())
        rows = self.rows(kind, json.loads(request['prompt']))
        self.log.append((kind, [r['id'] for r in rows]))
        reply = dict(model=MODEL, done=True, done_reason='stop')
        if kind not in ('comparison', 'targeted'):
            self.repairs += 1
            if self.fault and self.repairs in self.at:
                if self.fault == 'lost':
                    raise ConnectionResetError('reset')
                rows = damage(self.fault, rows, reply)
        return io.BytesIO(json.dumps(dict(reply, response=json.dumps(dict(rows=rows), ensure_ascii=False))).encode())

    def count(self, *kinds):
        return sum(kind in kinds for kind, _ids in self.log)


def damage(fault, rows, reply):
    rows = [dict(r) for r in rows]
    if fault == 'missing':
        return rows[:-1]
    if fault == 'duplicate':
        return [*rows, dict(rows[0])]
    if fault == 'reordered':
        return [rows[1], rows[0], *rows[2:]] if len(rows) > 1 else rows
    if fault == 'cut_off':
        reply['done_reason'] = 'length'
    if fault == 'foreign_row':
        rows[0]['id'] = 99999
    for name, field, value in (('wrong_version', 'context_version', '0' * 10), ('foreign_quote', 'source_quote', 'Not in this row')):
        if fault == name and field in rows[0]:
            rows[0][field] = value
    return rows


REPAIR = ('phrase', 'render', 'grammar', 'line', 'batch')


def environment(worker, folder, engine, *, batch):
    state = threading.local()
    state.__dict__.update(job_id=7, device='', active_model=None)
    values = dict(DATABASE=Path(folder) / 'jobs.db', QUALITY_REPORTS=Path(folder), STANDARD_PIPELINE=True, SV_GUARD=False,
                  REVIEW_MODEL_NAME=MODEL, MODEL_NAME=MODEL, MODEL_JOB=state, CONTEXT_MODE='off', CPU_GEMMA_CTX=0, FINAL_CONTEXT=False,
                  TRANSLATION_CONTEXT=False, BATCH_TRIAL='0', load_glossary=lambda path: [], check_cancelled=lambda job_id: None,
                  require_text_model=lambda name: None, require_standard_device=lambda device: None, cloud_base_url=lambda: '',
                  log_model_timing=lambda *a, **k: None, shown_model_name=lambda name: name)
    return [*(patch.object(worker, name, value) for name, value in values.items()), patch.object(worker.time, 'sleep'),
            patch.object(worker.urllib.request, 'urlopen', engine), patch.object(worker, '_UNSETTLED', {}),
            patch.dict(os.environ, SUBSYNQ_REPAIR_BATCH='1' if batch else '0')]


def spent(database):
    if not Path(database).exists():
        return {}, 0
    with closing(sqlite3.connect(database)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='comparison_calls_v1'").fetchone():
            return {}, 0
        calls = {(target, i): n for target, i, n in db.execute('SELECT target,row_id,calls FROM comparison_calls_v1')}
        return calls, db.execute('SELECT COALESCE(SUM(places),0) FROM comparison_reserved_v1').fetchone()[0]


def run(rows, flags, *, batch, engine=None, job=None, prepare=None):
    import repair_decisions
    import worker
    engine = engine or Engine()
    job = job if job is not None else dict(id=7, _budgeted_comparisons=True)
    steps, error = [], None
    with tempfile.TemporaryDirectory(prefix='subsynq590-') as folder:
        patches = environment(worker, folder, engine, batch=batch)
        for p in patches:
            p.start()
        try:
            if prepare:
                prepare(worker.DATABASE)
            try:
                result = worker.checked_translation_repair(job, rows, flags, record=steps.append)
            except RuntimeError as failure:
                result, error = [dict(r) for r in rows], f'{type(failure).__name__}: {failure}'
            calls, reserved = spent(worker.DATABASE)
        finally:
            for p in reversed(patches):
                p.stop()
    right = {r['id']: engine.right.get(r['source']) for r in rows}
    flagged = {f['id'] for f in flags}
    ledger = repair_decisions.settle_review(job, 'sv', result)
    return dict(result=result, steps=steps, job=job, engine=engine, error=error, calls=calls, ledger=ledger,
                summary=dict(repair_requests=engine.count(*REPAIR), comparison_requests=engine.count('comparison', 'targeted'),
                             kinds=dict(Counter(kind for kind, _ in engine.log)), flagged=len(flagged),
                             corrected=sum(r['sv'] == right[r['id']] for r in result if r['id'] in flagged),
                             kept=sum(a['sv'] == b['sv'] for a, b in zip(rows, result) if a['id'] in flagged),
                             other_rows_changed=sum(a != b for a, b in zip(rows, result) if a['id'] not in flagged),
                             highest_row_budget=max((n for (target, _i), n in calls.items() if target != '*'), default=0),
                             extra_budget=calls.get(('*', -1), 0), left_reserved=reserved, stopped=error))


def compare():
    report = dict(model_quality='not_measured', scenarios={})
    for name, copies, length, fault in (('one_group_of_12', 1, 1, None), ('spread', 2, 1, None), ('pairs', 2, 2, None),
                                        *((f, 2, 1, f) for f in FAULTS)):
        rows, flags = material(CASES * copies, run=length)
        report['scenarios'][name] = {route: run(rows, flags, batch=route == 'batch', engine=Engine(fault=fault))['summary']
                                     for route in ('ordinary', 'batch')}
    report['request_ratio'] = {name: round(s['batch']['repair_requests'] / s['ordinary']['repair_requests'], 3)
                               for name, s in report['scenarios'].items() if name not in FAULTS}
    return report


if __name__ == '__main__':
    print(json.dumps(compare(), ensure_ascii=False, indent=2))
