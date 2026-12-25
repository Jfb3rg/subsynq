import base64
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import wave
import cpu_performance as performance
import sensevoice


def request(worker,clip,device,spans):
    worker.require_active_model(model_id='sensevoice-chinese')
    if device.startswith('cloud-'):
        import cloud_runtime
        cloud_runtime.prepare_reader(worker.cloud_base_url(),'sensevoice-chinese')
    audio=clip.read_bytes()
    data=json.dumps({'specialist_operation':'sensevoice-chinese','audio':base64.b64encode(audio).decode(),
                     'spans':spans}).encode()
    answer=worker.qwen_request_json(urllib.request.Request(worker.QWEN_ASR_URL+'/align',data=data,
                                      headers={'Content-Type':'application/json'}))
    locked=sensevoice.spec();expected='cpu' if device=='cpu' else 'cuda'
    if (answer.get('status')!='ok' or answer.get('device')!=expected or answer.get('reader')!='sensevoice-chinese'
            or answer.get('model')!=locked['repo'] or answer.get('revision')!=locked['revision']
            or answer.get('source_sha256')!=hashlib.sha256(audio).hexdigest()):
        raise ValueError('SenseVoice-svaret matchar inte ljudet, modellen eller vald enhet.')
    segments=answer.get('segments')
    if not isinstance(segments,list) or len(segments)!=len(spans):raise ValueError('SenseVoice saknar svar för talintervall.')
    for span,result in zip(spans,segments):
        text=result.get('text')
        if (any(type(result.get(k)) is not int or result[k]!=span[k] for k in ('start','end'))
                or result.get('language') not in sensevoice.LANGUAGES or not isinstance(text,str)
                or result.get('text_sha256')!=hashlib.sha256(text.encode()).hexdigest()
                or (result['language']=='nospeech' and text.strip())):
            raise ValueError('SenseVoice gav ogiltigt språk-, text- eller tidsunderlag.')
    return answer


def read(worker,job,models,device,region,clip):
    import numpy as np
    from aligned_source import source_items
    from language_readers import timed_rows
    with wave.open(str(clip)) as wav:
        if (wav.getnchannels(),wav.getsampwidth(),wav.getframerate())!=(1,2,16000):
            raise ValueError('Kinesiska specialisten kräver originalljud i PCM16/16000 Hz.')
        count=wav.getnframes();pcm=wav.readframes(count)
    if len(pcm)!=count*2:raise ValueError('Kinesiska specialistens originalljud är avbrutet.')
    models.release_whisper();models.release_qwen();worker.release_cloud_gpu_memory()
    # Silero acts only inside this already-selected specialist. Its native
    # utterance spans are independent of generic v3 text/times.
    spans=worker.get_speech_timestamps(np.frombuffer(pcm,dtype='<i2').astype(np.float32)/32768,
          worker.VadOptions(min_silence_duration_ms=500,speech_pad_ms=200))
    previous=0
    for span in spans:
        if (type(span.get('start')) is not int or type(span.get('end')) is not int
                or not previous<=span['start']<span['end']<=count or span['end']-span['start']<400):
            raise ValueError('Kinesiska specialisten fick ogiltiga native talintervall.')
        previous=span['end']
    if not spans:return {'text':'','items':[],'language_observations':[]}
    # One SenseVoice request reads exactly these native speech spans.
    with performance.operation('asr',model='sensevoice-chinese',
                               audio=[{'start':region['start']+s['start']/16000,'end':region['start']+s['end']/16000}
                                      for s in spans]):
        answer=models.qwen(request,worker,clip,device,spans)
    plan=job.setdefault('language_reader_plan',{})
    record={'start':region['start'],'end':region['end'],'reader':'sensevoice-chinese',
            'native_reading':answer,'alignments':[]}
    plan.setdefault('sensevoice_readings',[]).append(record)
    items,texts,observations=[],[],[]
    from pair_client import sequence
    with sequence(worker, 'align', device) as advance:
        for index,part in enumerate(answer['segments']):
            a,b=part['start']/16000,part['end']/16000;language=part['language'];text=part['text']
            observations.append({'start':a,'end':b,'language':None if language=='nospeech' else language})
            if language not in ('zh','yue') or not text.strip():continue
            subclip=Path(str(clip)+f'.chinese-{index}.wav')
            try:
                with wave.open(str(subclip),'wb') as wav:
                    wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(16000)
                    wav.writeframes(pcm[part['start']*2:part['end']*2])
                following = answer['segments'][index+1:index+2]
                target = following[0]['language'] if following and following[0]['text'].strip() else None
                if not advance(language, target):
                    models.release_qwen();worker.release_cloud_gpu_memory()
                worker.check_cancelled(job['id'])
                entry={'language':language,'text':text,'start':a,'end':b,'status':'pending'}
                record['alignments'].append(entry)
                # Each aligner call times only its own sub-clip.
                with performance.operation('align',model='Qwen/Qwen3-ForcedAligner-0.6B',
                                           audio={'start':region['start']+a,'end':region['start']+b}):
                    aligned=models.qwen(worker.qwen_forced_align,subclip,text,device,language)
                entry['raw_alignment']=aligned
                timed={'text':text,'items':source_items(text,aligned['items']),
                       'alignment':'qwen3-forced-aligner','preserve_word_boundaries':True}
                timed_rows(timed,{'start':0.,'end':b-a,'language':language,'reader':region['reader']})
                entry['status']='aligned'
                items.extend({**word,'start':word['start']+a,'end':word['end']+a,'language':language} for word in timed['items'])
                texts.append(text)
            finally:subclip.unlink(missing_ok=True)
    return {'text':' '.join(texts),'items':items,'alignment':'qwen3-forced-aligner',
            'preserve_word_boundaries':True,'native_language_items':True,'language_observations':observations}


def observed_switches(records):
    from speech_intervals import speaker
    seen = set()
    for r in records:
        if (r.get('reader') or {}).get('id') != 'sensevoice-chinese':
            continue
        for obs in (r.get('reading') or {}).get('language_observations') or []:
            lang = obs.get('language')
            if not lang or lang in ('zh', 'yue', 'nospeech'):
                continue
            a, b = (round((r['start']+obs[k])*16000)/16000 for k in ('start', 'end'))
            who = speaker(r)
            if not r['owner_start'] <= a < b <= r['owner_end'] or (a,b,lang,who) in seen:
                continue
            seen.add((a,b,lang,who))
            yield dict(start=a, end=b, language=lang, previous_language=r['language'], origin='sensevoice-chinese',
                       **({'speaker': who} if who is not None else {}))
