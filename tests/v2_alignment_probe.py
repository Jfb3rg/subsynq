import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
import wave

from aligned_source import source_items, kept
from language_readers import timed_rows

MODEL = 'large-v2'


def chunks(text, hints, duration, encode, language=None):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Invalid audio duration')
    if not hints:
        if duration > 30 or len(encode(text)) > 380:
            raise ValueError('Long source lacks specialist audio/text boundaries')
        return [{'text':text,'start':0.,'end':duration}]
    lexical_hints=[w for w in hints if any(kept(c,True) for c in str(w.get('text') or ''))]
    mapped = source_items(text, lexical_hints, include_marks=True)
    previous = 0.
    for item in mapped:
        start,end = item['start'],item['end']
        if (isinstance(start,bool) or isinstance(end,bool)
                or not isinstance(start,(float,int)) or not isinstance(end,(float,int))
                or not math.isfinite(start) or not math.isfinite(end)
                or start < previous-.00001 or end < start or end > duration+.00001):
            raise ValueError('Invalid specialist crop hints')
        previous = end
    groups, group = [], []
    cursor=0
    for item in mapped:
        while cursor < len(text) and text[cursor].isspace():cursor+=1
        assert text.startswith(item['text'],cursor)
        item={**item,'source_start':cursor,'source_end':cursor+len(item['text'])}
        cursor=item['source_end']
        candidate=group+[item]
        source=text[candidate[0]['source_start']:candidate[-1]['source_end']]
        left=(group[-1]['source_start']+max(i for i,c in enumerate(group[-1]['text']) if kept(c,True))+1) if group else 0
        right=item['source_start']+next(i for i,c in enumerate(item['text']) if kept(c,True))
        separated = not group or language in ('ja','zh','yue') or any(c.isspace() for c in text[left:right])
        if group and separated and (item['end']-group[0]['start'] > 26 or len(encode(source))>380):
            groups.append(group);group=[]
        group.append(item)
    if group:groups.append(group)
    result=[];cursor=0
    for index,group in enumerate(groups):
        end=groups[index+1][0]['source_start'] if index+1<len(groups) else len(text)
        source=text[cursor:end];cursor=end
        start=max(0.,group[0]['start']-.75)
        stop=min(duration,group[-1]['end']+.75)
        if stop <= start or stop-start>30 or len(encode(source))>380:
            raise ValueError('Specialist boundary cannot fit a Whisper alignment input')
        result.append({'text':source,'start':start,'end':stop})
    for index,(left,right) in enumerate(zip(result,result[1:])):
        if left['end']>right['start']:
            cut=(groups[index][-1]['end']+groups[index+1][0]['start'])/2
            left['end']=min(left['end'],cut)
            right['start']=max(right['start'],cut)
    if any(c['end']<=c['start'] for c in result):
        raise ValueError('Specialist hints cannot separate adjacent text blocks')
    assert ''.join(c['text'] for c in result)==text
    return result


def align(active, tokenizer, audio, chunk):
    from faster_whisper.audio import pad_or_trim
    start=round(chunk['start']*16000);end=round(chunk['end']*16000)
    samples=audio[start:end]
    features=active.feature_extractor(samples)
    frames=min(features.shape[-1]-1,3000)
    encoded=active.encode(pad_or_trim(features))
    tokens=tokenizer.encode(chunk['text'])
    raw=active.find_alignment(tokenizer,[tokens],encoded,frames)[0]
    return [{'text':r['word'],'start':float(r['start'])+start/16000,
             'end':float(r['end'])+start/16000,'probability':float(r['probability'])} for r in raw]


def run(manifest, output):
    import numpy as np
    from faster_whisper import WhisperModel
    from faster_whisper.tokenizer import Tokenizer
    output.mkdir(exist_ok=True,parents=True)
    started=time.monotonic()
    active=WhisperModel(MODEL,device='cpu',compute_type='int8',cpu_threads=6,
                        download_root='/models',local_files_only=True)
    result={'model':MODEL,'device':'cpu','transcribe_calls':0,'language_detection_calls':0,
            'load_seconds':time.monotonic()-started,'cases':[],
            'probe_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for case in manifest['cases']:
        start=time.monotonic()
        evidence={**case,'status':'running','chunks':[],'items':[]}
        result['cases'].append(evidence)
        try:
            payload=Path(case['audio']).read_bytes()
            evidence['audio_sha256']=hashlib.sha256(payload).hexdigest()
            with wave.open(case['audio']) as wav:
                assert (wav.getnchannels(),wav.getsampwidth(),wav.getframerate())==(1,2,16000)
                audio=np.frombuffer(wav.readframes(wav.getnframes()),dtype='<i2').astype(np.float32)/32768
            duration=len(audio)/16000
            assert abs(duration-case['duration'])<=1/16000
            code='zh' if case['language']=='yue' else case['language']
            tokenizer=Tokenizer(active.hf_tokenizer,active.model.is_multilingual,task='transcribe',language=code)
            plan=chunks(case['text'],case['native_items'],duration,tokenizer.encode,case['language'])
            for chunk in plan:
                chunk_started=time.monotonic()
                raw=align(active,tokenizer,audio,chunk)
                evidence['chunks'].append({**chunk,'raw_items':raw,'elapsed_seconds':time.monotonic()-chunk_started})
                lexical=[w for w in raw if any(kept(c,True) for c in w['text'])]
                measured=source_items(chunk['text'],lexical,include_marks=True)
                evidence['items'].extend(measured)
                (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
                print(json.dumps({'id':case['id'],'chunk':len(evidence['chunks']),'chunks_total':len(plan),
                                  'seconds':time.monotonic()-chunk_started}),flush=True)
            reading={'text':case['text'],'items':evidence['items']}
            region={'start':0.,'end':duration,'language':case['language'],
                    'reader':{'id':case['reader']}}
            evidence['validated_rows']=timed_rows(reading,region)
            evidence['status']='valid_timing'
        except Exception as error:
            evidence.update(status='rejected',error=type(error).__name__+': '+str(error))
        evidence['elapsed_seconds']=time.monotonic()-start
        evidence['source_sha256']=hashlib.sha256(case['text'].encode()).hexdigest()
        evidence['zero_duration_words']=sum(w['start']==w['end'] for w in evidence['items'])
        (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print(json.dumps({k:evidence.get(k) for k in ('id','status','error','elapsed_seconds','zero_duration_words')},ensure_ascii=False),flush=True)
    result['elapsed_seconds']=time.monotonic()-started
    (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))


def prepare(manifest_path):
    manifest=json.loads(manifest_path.read_text())
    for case in manifest['cases']:
        stat=Path(case['media']).stat()
        if (stat.st_size,stat.st_mtime_ns)!=(case['media_size'],case['media_mtime_ns']):
            raise ValueError('Media changed since the specialist read it')
        subprocess.run(['ffmpeg','-v','error','-ss',str(case['region_start']),'-i',case['media'],
                        '-t',str(case['region_end']-case['region_start']),'-map',f"0:{case['track']}",
                        '-ac','1','-ar','16000','-c:a','pcm_s16le','-y',case['audio']],check=True,timeout=90)
        with wave.open(case['audio']) as wav:
            case['duration']=wav.getnframes()/wav.getframerate()
        if case.get('silent_control'):
            with wave.open(case['audio']) as wav:
                params=wav.getparams();frames=wav.getnframes()
            with wave.open(case['audio'],'wb') as wav:
                wav.setparams(params);wav.writeframes(b'\x00'*(frames*2))
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    if args.prepare:prepare(args.manifest)
    else:run(json.loads(args.manifest.read_text()),args.output)
