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
            'source_alignment':'qwen3-forced-aligner','asr_words':heard,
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
