"""E4 vote probe for SubSynq."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from e0_harness import pristine_tree, ROUTES

BASELINE = 'f33820ffb73074bc91d23de80014558ee200ca63'


def probe(root):
    sys.path[:0] = [str(root / 'ai'), str(root / 'app')]
    import specialist_reread
    import language_readers
    if Path(specialist_reread.__file__).parent != root / 'ai':
        raise RuntimeError('Fel källträd för omröstningen.')
    def times(row):
        return [(w.get('start'), w.get('end')) for w in row.get('asr_words', [])]

    old, new = 'I will recieve it today.', 'I will receive it today.'
    result = {}
    for route, device in ROUTES.items():
        worker = SimpleNamespace(SOURCE_VOTE_ENABLED=True, SECOND_READER_ENABLED=True,
                                 MODEL_JOB=SimpleNamespace(device=device))
        identity = dict(schema='model-response-v1', device='cpu' if device == 'cpu' else 'cuda',
                        status='valid', audio_sha256='1'*64, reasons=[])
        for reader in [*language_readers.READERS.values(), language_readers.SPANISH_MEXICAN, language_readers.GENERALIST]:
            language = reader['language'] or 'en'
            item = dict(id=1, source=old, source_reader=reader['id'], source_language=language,
                        asr_words=[dict(text=w, start=i, end=i+.8) for i,w in enumerate(old.split())])
            record = dict(second_reader=dict(name='whisper-large-v2', text=new,
                                             validation=dict(identity, model='large-v2', role='clip')),
                          qwen_reader=dict(name='qwen3-asr', text=new,
                                           validation=dict(identity, model='qwen3-asr', role='qwen-identify')))
            original_times = times(item)
            rows = [item]
            changed = specialist_reread.apply_vote(worker, {}, rows, item, record)
            key = '/'.join((route, reader['id'], language))
            result[key] = dict(changed=changed, independently_supported=reader['kind'] in ('parakeet', 'sensevoice', 'ctc'),
                               gap=len(rows) != 1 or not rows[0]['source'] or times(rows[0]) != original_times,
                               unexpected=item['source'] not in (old, new),
                               rejected=record['vote'].get('verified_support', {}).get('rejected', {}))
    return result


def compare():
    def run(root):
        return json.loads(subprocess.check_output([sys.executable, '-B', __file__, '--probe', str(root)], timeout=60))

    with tempfile.TemporaryDirectory() as work:
        before = run(pristine_tree(BASELINE, dest=work))
    after = run(Path(__file__).resolve().parents[1])
    withheld = [k for k in before.keys() & after.keys() if before[k]['changed'] and not after[k]['changed']]
    report = dict(cases=len(after), baseline_applied=sum(r['changed'] for r in before.values()),
                  current_applied=sum(r['changed'] for r in after.values()),
                  withheld={k: after[k]['rejected'] for k in sorted(withheld)},
                  lost_independent=[k for k in withheld if before[k]['independently_supported']],
                  missing_cases=sorted(before.keys() - after.keys()),
                  baseline_gaps=sorted(k for k,r in before.items() if r['gap']),
                  new_gaps=sorted(k for k,r in after.items() if r['gap'] and not before.get(k, {}).get('gap')),
                  unexpected=[k for k,r in after.items() if r['unexpected']])
    print(json.dumps(report, indent=2))
    return int(any(report[key] for key in ('lost_independent', 'new_gaps', 'missing_cases', 'unexpected')))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--probe':
        print(json.dumps(probe(Path(sys.argv[2]))))
    else:
        sys.exit(compare())
