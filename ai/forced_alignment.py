import base64
import hashlib
import io
import json
import os
import time
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

# Published Qwen3-ForcedAligner languages, not the ASR model's larger list.
LANGUAGES = {'zh':'Chinese','en':'English','yue':'Cantonese','fr':'French',
             'de':'German','it':'Italian','ja':'Japanese','ko':'Korean',
             'pt':'Portuguese','ru':'Russian','es':'Spanish'}
MAX_BODY = 8*1024*1024


def decode_request(body):
    if not 0 < len(body) <= MAX_BODY:
        raise ValueError('Ogiltig storlek för ordtidsunderlaget.')
    data = json.loads(body)
    if (data.get('language') not in LANGUAGES or not isinstance(data.get('text'), str)
            or not data['text'].strip() or len(data['text']) > 24000):
        raise ValueError('Ordtidsmodellen kräver ett stött språk och en fullständig specialistavskrift.')
    audio = base64.b64decode(data['audio'], validate=True)
    if len(audio) > 4*1024*1024:
        raise ValueError('Ljudunderlaget för ordtider är för stort.')
    with wave.open(io.BytesIO(audio)) as wav:
        if ((wav.getnchannels(),wav.getsampwidth(),wav.getframerate()) != (1,2,16000)
                or not 0 < wav.getnframes() <= 95*16000):
            raise ValueError('Ordgranskningen kräver oförändrad mono PCM16/16000 Hz.')
        wav.setpos(wav.getnframes()-1)
        if len(wav.readframes(1)) != 2:
            raise ValueError('Ordgranskningens ljudfil är avbruten.')
    return audio, data['text']


def align(body, device, dtype_name, model_name, *, active=None):
    import torch
    from qwen_asr import Qwen3ForcedAligner
    audio, text = decode_request(body)
    language = json.loads(body)['language']
    if device not in ('cpu','cuda') or (device == 'cuda' and not torch.cuda.is_available()):
        raise RuntimeError('Tidsättarens valda enhet är inte tillgänglig; ingen CPU-reserv används.')
    if dtype_name not in ('float32','float16','bfloat16'):
        raise ValueError('Ogiltig precision för ordtidsmodellen.')
    loaded_here = active is None
    begin = time.monotonic()
    if loaded_here:
        active = Qwen3ForcedAligner.from_pretrained(model_name, dtype=getattr(torch,dtype_name),
                                               device_map=device, local_files_only=True)
    if (str(active.model.device).split(':')[0] != device
            or any(p.device.type != device for p in active.model.parameters())):
        raise RuntimeError('Tidsättaren kör inte på den valda enheten.')
    loaded = time.monotonic()
    with tempfile.NamedTemporaryFile(suffix='.wav') as wav:
        wav.write(audio);wav.flush()
        result = active.align(audio=wav.name, text=text, language=LANGUAGES[language])[0]
    from word_times import seconds  # Validated before JSON can change the type (ai/word_times.py).
    answer = {'status':'ok','device':device,'model':model_name,'language':language,'text':text,
            'source_sha256':hashlib.sha256(audio).hexdigest(),
            'text_sha256':hashlib.sha256(text.encode()).hexdigest(),
            'items':[{'text':item.text,'start':seconds(item.start_time),'end':seconds(item.end_time)} for item in result.items]}
    if loaded_here and os.getenv('SUBSYNQ_QWEN_PERF') == '1':
        load_ms = round((loaded-begin)*1000)
        answer['perf'] = dict(schema='subsynq.service_perf/1',service='qwen-asr', route='/align',
                              device=device,process_start=True,loads={'aligner':True},
                              ms=dict(load=load_ms,read=round((time.monotonic()-loaded)*1000)),
                              models=[dict(model='qwen3_aligner',event='load',load_ms=load_ms,released='process_exit')])
    return answer


def handle(handler, namespace):
    try:
        size = int(handler.headers.get('Content-Length','0'))
        if not 0 < size <= MAX_BODY:
            raise ValueError('Ogiltig storlek för ordtidsunderlaget.')
        body = handler.rfile.read(size)
        if len(body) != size:
            raise ValueError('Ordgranskningens överföring avbröts.')
        from service_pair import selector
        if selector(body).get('specialist_operation')=='sensevoice-chinese':
            return __import__('sensevoice').handle(handler,namespace,body)
        operation = json.loads(body).get('ctc_operation')
        if operation is not None:
            return __import__('ctc_specialists').handle(handler,namespace,body=body,operation=operation)
        decode_request(body)
        with tempfile.TemporaryDirectory(prefix='subsynq-align-') as folder:
            request, response = Path(folder)/'request.json', Path(folder)/'response.json'
            request.write_bytes(body)
            with namespace['model_lock']:
                namespace['release_model']()
                command = [sys.executable,'-u',__file__,namespace['DEVICE'],namespace['DTYPE_NAME'],
                           namespace['ALIGNER_MODEL'],str(request),str(response)]
                started = time.monotonic()
                process = subprocess.run(command,timeout=namespace['CHILD_TIMEOUT_SECONDS'])
            data = json.loads(response.read_text()) if response.is_file() else {}
            if process.returncode or data.get('status') != 'ok':
                raise RuntimeError(data.get('error') or 'Tidsättarens process avslutades utan fullständigt svar.')
            if 'perf' in data:
                data['perf']['ms']['service'] = round((time.monotonic()-started)*1000)
        handler.send_json(200,data)
    except Exception as error:
        handler.send_json(500,{'status':'error','error':str(error)[:1000]})


if __name__ == '__main__':
    device,dtype_name,model_name,request,response = sys.argv[1:]
    try:
        data = align(Path(request).read_bytes(),device,dtype_name,model_name)
        code = 0
    except Exception as error:
        data,code = {'status':'error','error':str(error)[:1000]},1
    Path(response).write_text(json.dumps(data,ensure_ascii=False))
    sys.exit(code)
