from itertools import combinations
from pathlib import Path

from asr_consensus import normalized
from dev1_gap_words import read_window
from dev1_readers import timed_rows


def candidates(routing, rows, regions, total):
    seen = set()
    for unit in routing.get('units', []):
        for obs in unit.get('native_observations', []):
            a, b, lang = obs.get('start'), obs.get('end'), obs.get('language')
            if not isinstance(a, (int, float)) or not isinstance(b, (int, float)) or not lang or not 0 <= a < b <= total:
                continue
            if not any(s['start'] < b and a < s['end'] for s in routing.get('strict_speech', [])):
                continue
            if any(row['start'] < b and a < row['end'] for row in rows):
                continue
            prior = max((row for row in rows if row['end'] <= a), key=lambda row: row['end'], default=None)
            if prior is None or a - prior['end'] > 1 or prior.get('source_language') != lang:
                continue
            region = next((r for r in regions if r['reader']['id'] == prior.get('source_reader')
                           and r['language'] == lang and not r.get('generalist') and not r.get('alternative_only')
                           and r['owner_start'] <= a and b <= r['owner_end']), None)
            if region is None:
                continue
            end = min([total, region['owner_end'], b + 1] + [r['start'] for r in rows if r['start'] >= b])
            start = prior['end']
            key = (start, a, b, lang)
            if key not in seen and start + .1 < end:
                seen.add(key)
                yield region, start, end, a, b


def supported_sequence(reads):
    # Compare complete candidate phrases. Never assemble votes from different phrases.
    for left, right in combinations(reads, 2):
        if left and len(left) == len(right) and all(
            normalized(x['text']) == normalized(y['text']) and abs(x['end'] - y['end']) <= .150001
            for x, y in zip(left, right)
        ):
            return left
    return []


def compare(worker, job, media, models, device, audio, routing, rows, plan, folder, total):
    report = plan['timing_comparison'] = {'mode': 'recover_supported', 'device': device, 'checks': []}
    for region, start, end, a, b in candidates(routing, rows, plan.get('regions', []), total):
        record = {'language': region['language'], 'reader': region['reader']['id'], 'observation': [a, b],
                  'gap': [start, end], 'reads': [], 'would_add': []}
        report['checks'].append(record)
        try:
            for delta in (0., -.1, .1):
                worker.check_cancelled(job['id'])
                left = round(max(0., start + delta) * 16000) / 16000
                window = {**region, 'start': left, 'end': round(end * 16000) / 16000,
                          'owner_start': left, 'owner_end': round(end * 16000) / 16000,
                          'allow_empty_specialist': True}
                diagnostic = {**job, 'language_reader_plan': {}}
                result = read_window(worker, diagnostic, media, models, device, audio, window,
                                     Path(folder) / 'timing-comparison.wav')
                decoded = timed_rows(result, window)
                words = [w for row in decoded for w in row['asr_words']]
                observed = [w for w in words if normalized(w['text']) and w['end'] > start
                            and w['start'] < b and a < w['end']]
                record['reads'].append({'window': [left, window['end']], 'text': result.get('text', ''),
                                        'words': words, 'observed_words': observed,
                                        'cue': decoded[0] if len(decoded) == 1 else None})
            record['would_add'] = supported_sequence([r['observed_words'] for r in record['reads']])
            record['status'] = 'supported' if record['would_add'] else 'unconfirmed'
        except worker.JobCancelled:
            raise
        except Exception as error:
            record.update(status='diagnostic_error', error_type=type(error).__name__, detail=str(error)[:350])

    for record in report['checks']:
        supported = record['would_add']
        if not supported:
            continue
        start, end = record['gap']
        # Retain the native cue's wording, word times, language and source hash.
        for read in record['reads']:
            cue = read['cue']
            if not cue or [w for w in cue['asr_words'] if normalized(w['text'])] != supported:
                continue
            if (cue['source_language'] != record['language'] or cue['start'] < start or cue['end'] > end
                    or any(row['start'] < cue['end'] and cue['start'] < row['end'] for row in rows)):
                continue
            rows.append(cue)
            record['status'] = 'added'
            break
    rows.sort(key=lambda row: (row['start'], row['end']))
