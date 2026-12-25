import hashlib
from asr_consensus import normalized
from source_judge import EngineUnavailable, choose_readings


def attach_alternatives(rows, plan):
    candidates = plan.get('spanish_alternative_rows', [])
    words = sorted((word for row in candidates for word in row['asr_words']),key=lambda w:(w['start'],w['end']))
    # Each measured word belongs to at most one primary cue. Gaps and unmatched
    # words stay in the saved plan; never invent positions or cross language.
    for index,row in enumerate(rows):
        if row.get('source_reader') != 'whisper-spanish':
            continue
        heard = [w for w in words if row['start'] <= (w['start']+w['end'])/2 < row['end']]
        if not heard or any(left['end']>right['start'] for left,right in zip(heard,heard[1:])):
            continue
        text = ' '.join(w['text'] for w in heard)
        if normalized(text)==normalized(row['source']):
            continue  # Agreement is not a new uncertainty flag or word approval.
        start,end = heard[0]['start'],heard[-1]['end']
        if ((index and start < rows[index-1]['end'])
                or (index+1<len(rows) and end > rows[index+1]['start'])):
            continue
        candidate = {'source':text,'start':round(start,3),'end':round(end,3),
            'source_reader':'ctc-spanish-mx','source_language':'es',
            'source_alignment':next((r['source_alignment'] for r in candidates if r.get('source_alignment')
                                     and any(w is heard[0] for w in r['asr_words'])), 'ctc:ctc-spanish-mx'),'asr_words':heard,
            'asr_source_sha256':hashlib.sha256(text.encode()).hexdigest()}
        row['alternatives']=[{'text':text,'support':1,'current_support':1}]
        row['_spanish_candidate']=candidate
    return rows


def choose(worker,job,rows):
    # Never use generic completion logic that could change only the text while
    # retaining another specialist's source_reader or measured word times.
    candidates = {row['id']:row['_spanish_candidate'] for row in rows if row.get('_spanish_candidate')}
    if candidates:
        worker.update_job(job['id'],'verifying',59,'Väljer mellan de spanska specialisternas avskrifter',
                          model='Automatiskt spanskt källval')
        worker.MODEL_JOB.phase='source_review'
    def call(request):
        try:return worker.call_ollama(request)
        except worker.JobCancelled:raise
        except (RuntimeError,OSError) as error:raise EngineUnavailable(str(error)) from error
    # Retain the existing 24-cue budget, similarity/word/family/neighbour guards.
    chosen,decisions=choose_readings(rows,call,worker.MODEL_NAME,require_error_flag=True)
    worker.check_cancelled(job['id'])
    originals={row['id']:row for row in rows}
    for decision in decisions:
        if not decision['applied']:
            continue
        candidate=candidates.get(decision['id'])
        row=next(r for r in chosen if r['id']==decision['id'])
        if candidate is None or decision['to']!=candidate['source']:
            raise ValueError('Det automatiska spanska källvalet saknar sin uppmätta avskrift.')
        row.update(candidate)
        decision['source_reader']='ctc-spanish-mx'
    # Two alternatives can individually fit the old neighbouring boundaries yet
    # intrude on one another in a shared gap. Revert both, never trim their times.
    conflicts={row['id'] for left,right in zip(chosen,chosen[1:]) if left['end']>right['start']
               for row in (left,right) if row['id'] in candidates}
    for decision in decisions:
        if decision['applied'] and decision['id'] in conflicts:
            index=next(i for i,r in enumerate(chosen) if r['id']==decision['id'])
            chosen[index]=dict(originals[decision['id']])
            decision.update(applied=False,reason='specialist_timing_overlap')
    clean=[{key:value for key,value in row.items() if key not in ('alternatives','word_families','_spanish_candidate')} for row in chosen]
    worker.validate_episode_segments(clean)
    job['source_choices']=decisions
    return clean,decisions


def _speech_maps(routing):
    from music_check import MUSIC_MINIMUM
    from speech_intervals import Index
    def records(items):
        return [r for r in items or () if isinstance(r, dict)]
    strict = records(routing.get('strict_speech'))
    speech = strict + records(routing.get('speech'))
    music = [u for u in records(routing.get('units')) if u.get('music_evidence') or u.get('singing_only')]
    evidence = routing.get('music_evidence') or {}
    music.extend(item for item in records(evidence.get('checked'))
                 if any((w.get('music') or 0.) >= MUSIC_MINIMUM for w in records(item.get('windows'))))
    return Index(strict), Index(speech), Index(music)


def _speech_support(words, maps, who):
    from speech_intervals import bounds, speaker
    strict, speech, music = maps
    for word in words:
        a, b = bounds(word)
        musical = any(music.overlapping(a, b))
        if not any(who is None or speaker(s) in (None, who)
                   for s in (strict if musical else speech).overlapping(a, b)):
            return 'music_without_strict_speech' if musical else 'no_speech_support'
    return None


def _shared(own, heard):
    size = len(own)
    if any(heard[i:i+size] == own for i in range(len(heard)-size+1)):
        return own
    for k in range(min(size, len(heard)), 1, -1):
        if heard[-k:] == own[:k] or heard[:k] == own[-k:]:
            return own[:k] if heard[-k:] == own[:k] else own[-k:]
    return None


def _shifted_duplicate(row, neighbours, alternatives):
    from language_evidence import normalized as folded
    from speech_intervals import speaker
    def tokens(words):
        return folded(' '.join(w['text'] for w in words)).split()
    own = tokens(row['asr_words'])
    if not own:
        return None
    for near in neighbours:
        if (near.get('source_language') not in (None, 'es')
                or (speaker(row) is not None and speaker(near) not in (None, speaker(row)))):
            continue
        distance = max(row['start'] - near['end'], near['start'] - row['end'])
        # Use the measured utterances' extent, not a fixed silence cutoff.
        if distance > max(row['end']-row['start'], near['end']-near['start']):
            continue
        heard = tokens(near.get('asr_words') or [dict(text=near['source'])])
        seq = _shared(own, heard)
        if not seq:
            continue
        other = [w for alt in alternatives.overlapping(near['start'], near['end'])
                 if alt is not row and alt.get('source_reader') == 'ctc-spanish-mx'
                 and (speaker(near) is None or speaker(alt) in (None, speaker(near)))
                 for w in alt.get('asr_words') or ()
                 if w['start'] < near['end'] and near['start'] < w['end']]
        words = tokens(other)
        if not any(words[i:i+len(seq)] == seq for i in range(len(words)-len(seq)+1)):
            return [near['start'], near['end']]
    return None


def complete_uncovered(records, rows, alternatives, plan, *, routing=None, confirm=None):
    from bisect import bisect_left
    from language_evidence import usable
    from speech_intervals import bounds, Index, speaker
    if not alternatives:
        return
    maps = _speech_maps(routing) if routing is not None else None
    ctc = Index(alternatives)
    ordered = sorted(rows, key=lambda r: r['start'])
    checks = plan.setdefault('complement_checks', [])
    primary = [r for r in records if r.get('language') == 'es' and not r.get('alternative_only')
               and r.get('status') == 'timed' and not r.get('generalist')]
    for row in ctc.items:
        a, b = bounds(row)
        if not any(r['owner_start'] <= a < b <= r['owner_end'] for r in primary):
            continue
        words = row.get('asr_words', [])
        check = dict(start=a, end=b, language='es', reader=row.get('source_reader'), speaker=speaker(row), status='rejected')
        checks.append(check)
        if (row.get('source_reader') != 'ctc-spanish-mx' or row.get('source_language') != 'es'
                or not usable(row.get('source'), 2) or not words
                or not all(bounds(w) and a-.001 <= w['start'] < w['end'] <= b+.001 for w in words)
                or any(x['end'] > y['start'] for x,y in zip(words, words[1:]))
                or normalized(' '.join(w['text'] for w in words)) != normalized(row['source'])):
            check.update(reason='invalid_evidence')
            continue
        pos = bisect_left(ordered, row['start'], key=lambda r: r['start'])
        neighbours = ordered[max(0, pos-1):pos+1]
        if any(r['start'] < row['end'] and row['start'] < r['end'] for r in neighbours):
            check.update(status='covered', reason='overlap')
            continue
        if maps is not None:
            missing = _speech_support(words, maps, speaker(row))
            if missing:
                check.update(reason=missing)
                continue
            check.update(speech_support='timed')
        duplicate = _shifted_duplicate(row, neighbours, ctc)
        if duplicate:
            check.update(reason='shifted_duplicate', neighbour=duplicate)
            continue
        if confirm is not None:
            owner = next(r for r in primary if r['owner_start'] <= a < b <= r['owner_end'])
            reason = confirm(row, owner)
            check.update(independent_support=reason or 'verified')
            if reason:
                check.update(reason=reason)
                continue
        ordered.insert(pos, row)
        rows.append(row)
        check.update(status='recovered')
