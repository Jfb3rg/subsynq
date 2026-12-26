import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata
import wave

OPERATIONS = {'/ctc/align-tamil':('ctc-tamil-aligner','ta'),
              '/ctc/read-spanish-mx':('ctc-spanish-mx','es')}
MAX_BODY = 8*1024*1024


def specs():
    return json.loads(Path(__file__).with_name('ctc_model_files.json').read_text())


def decode(body, operation):
    if operation not in OPERATIONS or not 0 < len(body) <= MAX_BODY:
        raise ValueError('Okänd CTC-operation eller ogiltigt underlag.')
    data = json.loads(body)
    text = data.get('text')
    if operation == '/ctc/align-tamil' and (not isinstance(text,str) or not text.strip() or len(text)>24000):
        raise ValueError('Tamilens tidsättare kräver specialistens oförändrade text.')
    audio = base64.b64decode(data['audio'],validate=True)
    with wave.open(io.BytesIO(audio)) as wav:
        if ((wav.getnchannels(),wav.getsampwidth(),wav.getframerate()) != (1,2,16000)
                or not 0 < wav.getnframes() <= 95*16000):
            raise ValueError('CTC kräver oförändrad mono PCM16/16000 Hz, högst 95 sekunder.')
        samples = wav.readframes(wav.getnframes())
        if len(samples) != wav.getnframes()*2:
            raise ValueError('CTC-ljudet är avbrutet.')
    return audio,samples,text


def load_model(key, device):
    import torch
    from transformers import AutoModelForCTC
    if device not in ('cpu','cuda') or (device=='cuda' and not torch.cuda.is_available()):
        raise RuntimeError('Vald CTC-enhet saknas; ingen CPU-reserv används.')
    spec = specs()[key]
    folder = Path(spec['local_path'])
    if not folder.is_dir():folder = Path('/models/subsynq-readers')/key
    for name,proof in spec['files'].items():
        path = folder/name
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
        if path.stat().st_size != proof['bytes'] or digest.hexdigest()!=proof['sha256']:
            raise RuntimeError('CTC-modellens versionsbundna filer stämmer inte.')
    model,info = AutoModelForCTC.from_pretrained(str(folder),local_files_only=True,
        trust_remote_code=False,use_safetensors=spec['weight'].endswith('.safetensors'),
        torch_dtype=torch.float32 if device=='cpu' else torch.float16,
        attn_implementation='sdpa',output_loading_info=True)
    if info.get('missing_keys') or info.get('unexpected_keys') or info.get('mismatched_keys'):
        raise RuntimeError('CTC-vikterna matchar inte modellarkitekturen: '+str(info))
    model = model.to(device).eval()
    if any(p.device.type!=device for p in model.parameters()) or any(b.device.type!=device for b in model.buffers()):
        raise RuntimeError('CTC-modellen ligger inte helt på vald enhet.')
    vocab = json.loads((folder/'vocab.json').read_text())
    if model.config.vocab_size != len(vocab):raise RuntimeError('CTC-vokabulären matchar inte vikterna.')
    stride = 1
    for value in model.config.conv_stride:stride *= value
    return model,vocab,stride,spec


def text_tokens(text,vocab):
    tokens,words = [],[]
    for word in text.split():
        encoded = []
        for char in word:
            if unicodedata.category(char)[0] not in ('L','M','N'):continue
            if char not in vocab:raise ValueError('Tamilens tidsättare saknar tecknet '+repr(char)+'. Ingen text ändrades.')
            encoded.append(vocab[char])
        if not encoded:continue
        if tokens:tokens.append(vocab['|'])
        start = len(tokens);tokens.extend(encoded)
        words.append((word,start,len(tokens)))
    if not tokens:raise ValueError('Ingen tidsättningsbar tamiltext.')
    return tokens,words


def forced_path(logits,targets,blank):
    import torch
    if logits.ndim!=2 or not targets or blank in targets or len(targets)>logits.shape[0]:
        raise ValueError('CTC-underlaget kan inte tidsätta alla källtecken.')
    logp = torch.log_softmax(logits.float(),dim=-1)
    if not torch.isfinite(logp).all():raise ValueError('CTC gav ogiltiga ljudpoäng.')
    target = torch.tensor(targets,dtype=torch.long,device=logp.device)
    states = torch.full((2*len(targets)+1,),blank,dtype=torch.long,device=logp.device)
    states[1::2] = target
    skip = (states!=blank)&(states!=torch.roll(states,2))
    skip[:2] = False
    previous = torch.full(states.shape,-float('inf'),device=logp.device)
    previous[0] = 0.
    trace = torch.empty((len(logp),len(states)),dtype=torch.uint8,device=logp.device)
    for t,frame in enumerate(logp):
        one = torch.cat((previous.new_full((1,),-float('inf')),previous[:-1]))
        two = torch.cat((previous.new_full((2,),-float('inf')),previous[:-2])).masked_fill(~skip,-float('inf'))
        score,step = torch.stack((previous,one,two)).max(0)
        previous = score+frame[states]
        trace[t] = step.to(torch.uint8)
    if not torch.isfinite(previous[-2:]).any():raise ValueError('CTC saknar en fullständig väg för källtexten.')
    current = previous[-2:].argmax()+len(states)-2
    path = torch.empty(len(logp),dtype=torch.long,device=logp.device)
    for t in range(len(logp)-1,-1,-1):
        path[t] = current
        current = current-trace[t,current].long()
    if current.item()!=0:raise ValueError('CTC-vägen når inte textens början.')
    spans = []
    for i in range(len(targets)):
        frames = torch.nonzero(path==2*i+1).flatten()
        if not frames.numel():raise ValueError('CTC-vägen saknar källtecken.')
        spans.append((int(frames[0].item()),int(frames[-1].item())+1))
    return spans


def greedy_items(logits,vocab,blank,stride):
    import torch
    ids,counts = torch.unique_consecutive(logits.argmax(-1),return_counts=True)
    ends = counts.cumsum(0);starts = ends-counts
    inverse = {v:k for k,v in vocab.items()}
    words,letters,start,end = [],[],None,None
    def flush():
        nonlocal letters,start,end
        if letters:words.append({'text':''.join(letters),'start':start*stride/16000,'end':end*stride/16000})
        letters,start,end = [],None,None
    for index,a,b in zip(ids.cpu().tolist(),starts.cpu().tolist(),ends.cpu().tolist()):
        if index==blank:continue
        token = inverse[index]
        if token=='|':flush();continue
        if token.startswith('<') or token.startswith('['):raise ValueError('Mexikanska CTC-läsaren gav ett okänt ordtecken.')
        letters.append(token);start = a if start is None else start;end=b
    flush()
    return words


def infer(body,operation,device):
    import torch
    audio,samples,text = decode(body,operation)
    key,language = OPERATIONS[operation]
    if device == 'cpu':
        from memory_pressure import cpu_budget
        torch.set_num_threads(cpu_budget(min(6, torch.get_num_threads())))
    else:
        torch.set_num_threads(6)
    model,vocab,stride,spec = load_model(key,device)
    if operation=='/ctc/align-tamil':targets,words = text_tokens(text,vocab)
    data = torch.frombuffer(bytearray(samples),dtype=torch.int16).to(device=device,dtype=torch.float32)/32768
    data = (data-data.mean())/torch.sqrt(data.var(unbiased=False)+1e-7)
    dtype = next(model.parameters()).dtype
    with torch.inference_mode():logits = model(data.to(dtype).unsqueeze(0)).logits[0]
    if logits.device.type!=device:raise RuntimeError('CTC-inferensen lämnade vald enhet.')
    if operation=='/ctc/align-tamil':
        spans = forced_path(logits,targets,spec['blank'])
        items = [{'text':word,'start':spans[a][0]*stride/16000,'end':spans[b-1][1]*stride/16000} for word,a,b in words]
    else:
        items = greedy_items(logits,vocab,spec['blank'],stride)
        text = ' '.join(w['text'] for w in items)
    from word_times import measured
    items = [measured(w) for w in items]
    if any(not 0<=w['start']<w['end']<=len(samples)/32000 for w in items):
        raise ValueError('CTC gav ogiltiga uppmätta ordtider.')
    return {'status':'ok','device':device,'model':spec['repo'],'revision':spec['revision'],
            'model_key':key,'language':language,'text':text,'items':items,
            'source_sha256':hashlib.sha256(audio).hexdigest(),
            'text_sha256':hashlib.sha256(text.encode()).hexdigest()}


def handle(handler,namespace,*,body=None,operation=None):
    try:
        if body is None:
            size = int(handler.headers.get('Content-Length','0'))
            if not 0<size<=MAX_BODY:raise ValueError('Ogiltig CTC-begäran.')
            body = handler.rfile.read(size)
            if len(body)!=size:raise ValueError('CTC-begäran är avbruten.')
        operation = operation or handler.path
        decode(body,operation)
        with tempfile.TemporaryDirectory(prefix='subsynq-ctc-') as folder:
            request,response = Path(folder)/'request.json',Path(folder)/'response.json'
            request.write_bytes(body)
            with namespace['model_lock']:
                namespace['release_model']()
                completed = subprocess.run([sys.executable,'-u',__file__,'--child',operation,
                    namespace['DEVICE'],str(request),str(response)],timeout=namespace['CHILD_TIMEOUT_SECONDS'])
            result = json.loads(response.read_text()) if response.is_file() else {}
            if completed.returncode or result.get('status')!='ok':raise RuntimeError(result.get('error') or 'CTC-processen avslutades utan svar.')
        handler.send_json(200,result)
    except Exception as error:handler.send_json(500,{'status':'error','error':str(error)[:1000]})


if __name__=='__main__':
    if sys.argv[1]=='--load-only':
        model,vocab,stride,spec = load_model(sys.argv[2],sys.argv[3])
        print(json.dumps({'loaded':True,'parameters':sum(p.numel() for p in model.parameters()),
                         'vocabulary':len(vocab),'stride':stride,'device':str(next(model.parameters()).device),'inference':False}))
    else:
        _,operation,device,request,response = sys.argv[1:]
        try:result = infer(Path(request).read_bytes(),operation,device);code=0
        except Exception as error:result={'status':'error','error':str(error)};code=1
        Path(response).write_text(json.dumps(result,ensure_ascii=False));sys.exit(code)
