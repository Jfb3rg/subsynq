import base64
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import wave

MAX_BODY=8*1024*1024
LANGUAGES={'zh','yue','en','ja','ko','nospeech'}


def spec():
    return json.loads(Path(__file__).with_name('sensevoice_files.json').read_text())


def decode(body):
    if not 0<len(body)<=MAX_BODY:raise ValueError('Ogiltigt SenseVoice-underlag.')
    data=json.loads(body);audio=base64.b64decode(data['audio'],validate=True)
    with wave.open(io.BytesIO(audio)) as wav:
        count=wav.getnframes()
        if (wav.getnchannels(),wav.getsampwidth(),wav.getframerate())!=(1,2,16000) or not 0<count<=95*16000:
            raise ValueError('SenseVoice kräver fullständigt mono PCM16/16000 Hz.')
        samples=wav.readframes(count)
        if len(samples)!=2*count:raise ValueError('SenseVoice-ljudet är avbrutet.')
    spans=data.get('spans')
    if not isinstance(spans,list) or len(spans)>500:raise ValueError('SenseVoice saknar specialistens talintervall.')
    previous=0
    for span in spans:
        start,end=span.get('start'),span.get('end')
        if (type(start) is not int or type(end) is not int or not previous<=start<end<=count):
            raise ValueError('Ogiltiga eller överlappande talintervall för SenseVoice.')
        previous=end
    return audio,samples,spans


def transcript(raw):
    # Four official prefix tags: language, emotion, event, text normalization.
    match=re.fullmatch(r'<\|([a-z]+)\|>(?:<\|[^<>|]+\|>){3}(.*)',raw,flags=re.DOTALL)
    if not match or match[1] not in LANGUAGES or '<|' in match[2]:
        raise ValueError('SenseVoice gav okänt språk eller ogiltiga kontrolltaggar.')
    text=match[2].strip()
    if match[1]=='nospeech' and text:raise ValueError('SenseVoice gav text med motsägande talbesked.')
    return match[1],text


def load(device):
    import torch
    import yaml
    from funasr.models.sense_voice.model import SenseVoiceSmall
    from funasr.frontends.wav_frontend import WavFrontend
    from funasr.tokenizer.sentencepiece_tokenizer import SentencepiecesTokenizer
    from funasr.utils import fbank
    if device not in ('cpu','cuda') or (device=='cuda' and not torch.cuda.is_available()):
        raise RuntimeError('SenseVoice saknar vald enhet; ingen CPU-reserv används.')
    if not fbank._HAS_TORCHAUDIO:raise RuntimeError('SenseVoice kräver Torch-frontenden; ingen CPU-fbank-reserv.')
    locked=spec();folder=Path(locked['local_path'])
    if not folder.is_dir():folder=Path('/models/subsynq-readers/sensevoice-chinese')
    for name,proof in locked['files'].items():
        p=folder/name;sha=hashlib.sha256()
        with p.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):sha.update(block)
        if p.stat().st_size!=proof['bytes'] or sha.hexdigest()!=proof['sha256']:
            raise RuntimeError('SenseVoice-modellens versionsbundna filer stämmer inte.')
    config=yaml.safe_load((folder/'config.yaml').read_text())
    tokenizer=SentencepiecesTokenizer(bpemodel=str(folder/'chn_jpn_yue_eng_ko_spectok.bpe.model'),split_with_space=True)
    model=SenseVoiceSmall(input_size=560,vocab_size=tokenizer.get_vocab_size(),encoder=config['encoder'],
                         encoder_conf=config['encoder_conf'],**config['model_conf'])
    state=torch.load(folder/'model.pt',weights_only=True,map_location='cpu',mmap=True)
    model.load_state_dict(state,strict=True,assign=True)
    del state
    model=model.to(device=device,dtype=torch.float32).eval()
    frontend=WavFrontend(**{**config['frontend_conf'],'cmvn_file':str(folder/'am.mvn'),'dither':0.}).to(device)
    if any(t.device.type!=device for t in (*model.parameters(),*model.buffers())):
        raise RuntimeError('SenseVoice ligger inte helt på vald enhet.')
    def check_output(module,args,result):
        if result.device.type!=device:raise RuntimeError('SenseVoice lämnade vald enhet under inferensen.')
    model.ctc.ctc_lo.register_forward_hook(check_output)
    return model,frontend,tokenizer,locked


def infer(body,device):
    import torch
    audio,samples,spans=decode(body)
    if device == 'cpu':
        from memory_pressure import cpu_budget
        torch.set_num_threads(cpu_budget(min(6, torch.get_num_threads())))
    else:
        torch.set_num_threads(6)
    model,frontend,tokenizer,locked=load(device)
    segments=[]
    for span in spans:
        pcm=samples[span['start']*2:span['end']*2]
        tensor=torch.frombuffer(bytearray(pcm),dtype=torch.int16).to(device=device,dtype=torch.float32)/32768
        if tensor.numel()<400:raise ValueError('SenseVoice fick ett talintervall kortare än analysfönstret.')
        with torch.inference_mode():
            features,lengths=frontend(tensor.unsqueeze(0),[len(tensor)])
            if features.device.type!=device:raise RuntimeError('SenseVoice-frontenden lämnade vald enhet.')
            result,_=model.inference(features,data_lengths=lengths.to(device),tokenizer=tokenizer,
                data_type='fbank',device=device,language='auto',use_itn=False,output_timestamp=False)
        if len(result)!=1:raise ValueError('SenseVoice gav fel antal svar.')
        language,text=transcript(result[0]['text'])
        segments.append({**span,'language':language,'text':text,'text_sha256':hashlib.sha256(text.encode()).hexdigest()})
    return {'status':'ok','device':device,'model':locked['repo'],'revision':locked['revision'],
            'reader':'sensevoice-chinese','source_sha256':hashlib.sha256(audio).hexdigest(),'segments':segments}


def handle(handler,namespace,body):
    try:
        decode(body)
        with tempfile.TemporaryDirectory(prefix='subsynq-sensevoice-') as folder:
            request,response=Path(folder)/'request.json',Path(folder)/'response.json';request.write_bytes(body)
            with namespace['model_lock']:
                namespace['release_model']()
                process=subprocess.run([sys.executable,'-u',__file__,'--child',namespace['DEVICE'],str(request),str(response)],
                                       timeout=namespace['CHILD_TIMEOUT_SECONDS'])
            result=json.loads(response.read_text()) if response.is_file() else {}
            if process.returncode or result.get('status')!='ok':raise RuntimeError(result.get('error') or 'SenseVoice avslutades utan svar.')
        handler.send_json(200,result)
    except Exception as error:handler.send_json(500,{'status':'error','error':str(error)[:1000]})


if __name__=='__main__':
    if sys.argv[1]=='--load-only':
        model,frontend,tokenizer,locked=load(sys.argv[2])
        print(json.dumps({'loaded':True,'inference':False,'parameters':sum(p.numel() for p in model.parameters()),
                          'vocabulary':tokenizer.get_vocab_size(),'device':str(next(model.parameters()).device)}))
    else:
        _,device,request,response=sys.argv[1:]
        try:result=infer(Path(request).read_bytes(),device);code=0
        except Exception as error:result={'status':'error','error':str(error)};code=1
        Path(response).write_text(json.dumps(result,ensure_ascii=False));sys.exit(code)
