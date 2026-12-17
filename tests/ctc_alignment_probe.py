import argparse
import hashlib
import json
from pathlib import Path
import re
import time
import unicodedata
import wave

from aligned_source import source_items
from language_readers import timed_rows
from asr_windows import validate_episode_segments

LCODES={'en':'eng','sv':'swe','no':'nob','fr':'fra','de':'deu','es':'spa',
        'ja':'jpn','da':'dan','ru':'rus','hi':'hin','zh':'cmn','yue':'yue','ta':'tam'}


def targets(text,vocab,normalize,separator=None):
    ids,words=[],[]
    for match in re.finditer(r'\S+',text):
        original=match.group()
        if not any(unicodedata.category(c)[0] in ('L','M','N') for c in original):continue
        normalized=normalize(original)
        encoded=[];letters=[]
        for c in normalized:
            if unicodedata.category(c)[0] in ('L','M','N') or (c=="'" and c in vocab):
                if c not in vocab:raise ValueError('Model vocabulary cannot encode '+repr(c)+'; source unchanged')
                letters.append(c);encoded.append(vocab[c])
        if not encoded:raise ValueError('A source word has no model targets; source unchanged')
        if ids and separator is not None:ids.append(separator)
        start=len(ids);ids.extend(encoded)
        words.append({'text':original,'source_start':match.start(),'source_end':match.end(),
                      'normalized':''.join(letters),'lo':start,'hi':len(ids)})
    if not ids:raise ValueError('Source contains no encodable speech')
    return ids,words


def load(backend,model_path):
    import torch
    if backend=='spanish':
        from ctc_specialists import load_model
        model,vocab,stride,spec=load_model('ctc-spanish-mx','cpu')
        return model,vocab,stride,spec['blank'],spec
    import torchaudio
    bundle=torchaudio.pipelines.MMS_FA
    state=torch.load(model_path,map_location='cpu',weights_only=True,mmap=True)
    remove=set(bundle._remove_aux_axis)
    for key in ('aux.weight','aux.bias'):
        keep=[i for i in range(state[key].shape[0]) if i not in remove]
        state[key]=state[key][keep]
    model=torchaudio.models.wav2vec2_model(**bundle._params)
    model.load_state_dict(state,strict=True);del state
    model=model.eval().to('cpu')
    vocab={c:i for i,c in enumerate(bundle.get_labels(star=None))}
    stride=1
    for _,_,s in bundle._params['extractor_conv_layer_config']:stride*=s
    return model,vocab,stride,0,{'model':'MMS_FA','url':bundle._path,'star_enabled':False}


def measured(logits,ids,words,blank,stride):
    import torch
    from ctc_specialists import forced_path
    spans=forced_path(logits,ids,blank)
    logp=logits.float().log_softmax(-1)
    selected=torch.full((len(logp),),blank,dtype=torch.long,device=logp.device)
    for label,(a,b) in zip(ids,spans):selected[a:b]=label
    greedy=logp.argmax(-1)
    items=[]
    for w in words:
        scores=[];supported=0
        for index in range(w['lo'],w['hi']):
            a,b=spans[index];scores.extend(logp[a:b,ids[index]].tolist())
            supported+=int((greedy[a:b]==ids[index]).any().item())
        items.append({'text':w['text'],'start':spans[w['lo']][0]*stride/16000,
                      'end':spans[w['hi']-1][1]*stride/16000,
                      'mean_character_posterior':float(torch.tensor(scores).exp().mean()),
                      'argmax_character_coverage':supported/(w['hi']-w['lo']),
                      'normalized':w['normalized']})
    forced=float(logp[torch.arange(len(logp)),selected].mean())
    best=float(logp.max(-1).values.mean())
    return items,{'forced_path_mean_logp':forced,'greedy_path_mean_logp':best,
                  'forced_minus_greedy':forced-best,'frames':len(logp)}


def run(backend,manifest,output,model_path=None):
    import torch
    torch.set_num_threads(6)
    started=time.monotonic();model,vocab,stride,blank,model_info=load(backend,model_path)
    assert all(p.device.type=='cpu' for p in model.parameters())
    roman=None
    if backend=='mms':
        import uroman
        roman=uroman.Uroman()
    result={'backend':backend,'device':'cpu','model_info':model_info,'load_seconds':time.monotonic()-started,
            'probe_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cases':[],'word_approval':False}
    output.mkdir(parents=True,exist_ok=True)
    for case in manifest['cases']:
        if backend=='spanish' and case['language']!='es':continue
        record={**case,'word_approval':False};result['cases'].append(record);begin=time.monotonic()
        try:
            language=case['language']
            if language in ('ja','zh','yue'):
                raise ValueError('CJK source requires separately verified specialist word boundaries')
            normalize=(lambda s:s.casefold()) if roman is None else (
                lambda s:roman.romanize_string(s,lcode=LCODES[language]).lower())
            ids,words=targets(case['text'],vocab,normalize,vocab.get('|'))
            record['normalization']=[{k:w[k] for k in ('text','normalized','source_start','source_end')} for w in words]
            payload=Path(case['audio']).read_bytes();record['audio_sha256']=hashlib.sha256(payload).hexdigest()
            with wave.open(case['audio']) as wav:
                assert (wav.getnchannels(),wav.getsampwidth(),wav.getframerate())==(1,2,16000)
                raw=wav.readframes(wav.getnframes())
            data=torch.frombuffer(bytearray(raw),dtype=torch.int16).float()/32768
            record['duration']=len(data)/16000
            if backend=='mms':data=torch.nn.functional.layer_norm(data,data.shape)
            else:data=(data-data.mean())/torch.sqrt(data.var(unbiased=False)+1e-7)
            with torch.inference_mode():
                response=model(data.unsqueeze(0))
                logits=response[0][0] if backend=='mms' else response.logits[0]
            items,stats=measured(logits,ids,words,blank,stride)
            record.update(raw_items=items,acoustic_scores=stats)
            reading={'text':case['text'],'items':source_items(case['text'],items,include_marks=True),
                     'alignment':backend+'-ctc-probe'}
            record['reading']=reading
            rows=timed_rows(reading,{'start':0.,'end':record['duration'],'language':language,
                                   'reader':{'id':case['reader']}})
            validate_episode_segments(rows)
            record.update(status='numeric_timing_valid',rows=rows)
        except Exception as e:record.update(status='rejected',error=type(e).__name__+': '+str(e))
        record['source_sha256']=hashlib.sha256(case['text'].encode()).hexdigest()
        record['elapsed_seconds']=time.monotonic()-begin
        (output/(backend+'-result.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print(json.dumps({k:record.get(k) for k in ('id','status','error','elapsed_seconds','acoustic_scores')},ensure_ascii=False),flush=True)
    result['elapsed_seconds']=time.monotonic()-started
    (output/(backend+'-result.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('backend',choices=('spanish','mms'));p.add_argument('manifest',type=Path)
    p.add_argument('output',type=Path);p.add_argument('--model-path',type=Path)
    args=p.parse_args();run(args.backend,json.loads(args.manifest.read_text()),args.output,args.model_path)
