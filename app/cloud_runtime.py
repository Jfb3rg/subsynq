import ast
import base64
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import urllib.error
import urllib.request
import wave


class CloudRequestError(RuntimeError):
    pass


LANGUAGE_BATCH_MAX = 16


def source_file(name):
    for root in (Path('/ai'), Path(__file__).resolve().parent/'ai', Path(__file__).resolve().parent.parent/'ai'):
        path = root/name
        if path.is_file():
            return path.read_text(encoding='utf-8')
    raise RuntimeError(f'Molnruntimens kodfil saknas: {name}')


def package(qwen_source=None):
    source = qwen_source if qwen_source is not None else source_file('qwen_asr_service.py')
    tree = ast.parse(source)
    children = [ast.Import(names=[ast.alias(name=name)]) for name in ('json','os','sys','tempfile','subprocess')]
    arguments = {'child_main':['language_model','load_model','result_payload','DEVICE','ASR_MODEL'],
                 'run_child':['CHILD_TIMEOUT_SECONDS','DEVICE','release_model','release_parakeet','service_file'],
                 'result_payload':['item_value']}
    for item in tree.body:
        if isinstance(item, ast.FunctionDef) and item.name in arguments:
            native = copy.deepcopy(item)
            native.args.args.extend(ast.arg(arg=name) for name in arguments[item.name])
            if item.name == 'run_child':
                for node in ast.walk(native):
                    if isinstance(node,ast.Name) and node.id == '__file__':node.id = 'service_file'
            children.append(native)
            passed = ['__file__' if name == 'service_file' else name for name in arguments[item.name]]
            item.body = ast.parse(f'from cloud_children import {item.name} as execute\nreturn execute('+','.join(a.arg for a in item.args.args)+','+','.join(passed)+')').body
    if len(children) != 8:
        raise ValueError('Molnruntimens native barnfunktioner saknas.')
    files = {'cloud_children.py':ast.unparse(ast.fix_missing_locations(ast.Module(body=children,type_ignores=[])))+'\n',
             'cloud_full_track.py':source_file('cloud_full_track.py'),
             'resident_asr.py':source_file('resident_asr.py'),
             'parakeet_process.py':source_file('parakeet_process.py'),
             'cloud_mrx.py':source_file('cloud_mrx.py'),
             'mrx_audio.py':source_file('mrx_audio.py'),
             'full_track_whisper.py':source_file('full_track_whisper.py'),
             'qwen_languages.py':source_file('qwen_languages.py'),
             'requirements-ruamel-clib.txt':source_file('requirements-ruamel-clib.txt'),
             'forced_alignment.py':source_file('forced_alignment.py'),
             'sensevoice.py':source_file('sensevoice.py'),
             'sensevoice_files.json':source_file('sensevoice_files.json'),
             'ctc_specialists.py':source_file('ctc_specialists.py'),
             'ctc_model_files.json':source_file('ctc_model_files.json'),
             'cloud_readers.json':(Path(__file__).resolve().parent/'reader_files.json').read_text()}
    payload = json.dumps(files,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
    return {'payload':payload,'sha256':hashlib.sha256(payload).hexdigest(),
            'qwen_source':ast.unparse(ast.fix_missing_locations(tree))+'\n',
            'gateway_hook':source_file('cloud_runtime_gateway.py')}


def request(base, path, data=None, headers=None):
    req = urllib.request.Request(base+path,data=data,headers=headers or {})
    try:
        with urllib.request.urlopen(req,timeout=900) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        try:reason=json.load(error).get('error',str(error))
        except (ValueError,AttributeError):reason=str(error)
        raise CloudRequestError('Molntjänsten avvisade överföringen: '+str(reason)[:500]) from error
    except (OSError,ValueError) as error:
        raise CloudRequestError(f'Molnanropet {path} misslyckades ({type(error).__name__}); ingen lokal reserv används.') from error
    if result.get('status') != 'ok':
        raise CloudRequestError('Molntjänsten lämnade ett ogiltigt svar.')
    return result


def install(base):
    runtime = package()
    result = request(base,'/runtime',runtime['payload'],{'Content-Type':'application/json'})
    if result.get('runtime_sha256') != runtime['sha256']:
        raise RuntimeError('Molnruntimens installerade version stämmer inte.')
    return runtime['sha256']


def prepare_reader(base, reader):
    records = json.loads((Path(__file__).resolve().parent/'reader_files.json').read_text())
    record = records.get(reader)
    if record is None:
        raise ValueError('Okänd molnspecialist.')
    state = request(base,'/full/models',b'')
    if state.get('readers',{}).get(reader):
        return
    for name,spec in record['files'].items():
        path = Path(record['local_path'])/name
        if not path.is_file() or path.stat().st_size != spec['bytes']:
            raise RuntimeError('Språkspecialistens befintliga lokala modellfil saknas eller har fel storlek.')
        with path.open('rb') as source:
            result = request(base,'/full/model/'+reader+'/'+name,source,
                             {'Content-Type':'application/octet-stream','Content-Length':str(spec['bytes'])})
        if result.get('sha256') != spec['sha256']:
            raise RuntimeError('Molnspecialistens överförda modellfil har fel SHA256.')


def music_measurements(base, windows):
    from mrx_audio import MODEL_ID, MODEL_SHA256, MAX_WINDOWS, MAX_WINDOW_BYTES
    if not 1 <= len(windows) <= MAX_WINDOWS:
        raise ValueError('Ogiltigt antal musikfönster.')
    clips = []
    for data, start, end in windows:
        if (not 0 < len(data) <= MAX_WINDOW_BYTES or len(data) % 2
                or type(start) is not int or type(end) is not int or not 0 <= start < end <= len(data) // 2):
            raise ValueError('Ogiltigt PCM-fönster för molnets musikkontroll.')
        clips.append({'audio': base64.b64encode(data).decode('ascii'),
                      'sha256': hashlib.sha256(data).hexdigest(), 'start': start, 'end': end})
    prepare_reader(base, MODEL_ID)
    result = request(base, '/full/music', json.dumps({'clips': clips}).encode(), {'Content-Type': 'application/json'})
    scores = result.get('scores')
    if (result.get('device') != 'cuda' or result.get('model_sha256') != MODEL_SHA256
            or not isinstance(scores, list) or len(scores) != len(clips)):
        raise CloudRequestError('Musikkontrollen saknar verifierad CUDA-enhet eller komplett svar.')
    output = []
    for clip, score in zip(clips, scores):
        if (not isinstance(score, dict)
                or any(score.get(key) != clip[key] for key in ('sha256', 'start', 'end'))
                or any(type(score.get(key)) not in (int, float) or not math.isfinite(score[key])
                       for key in ('music', 'dialogue_db'))):
            raise CloudRequestError('Molnets musikkontroll gav mätvärden för fel ljudfönster.')
        output.append({'music': score['music'], 'dialogue_db': score['dialogue_db']})
    return output


def transcribe(base, audio, options, reader=None, *, inventory_only=False, native_model=None):
    if native_model is not None and (reader is not None or inventory_only or native_model not in
            ('large-v3', 'large-v2', 'KBLab/kb-whisper-large', 'NbAiLab/nb-whisper-large')):
        raise ValueError('Ogiltig molnmodell för avgränsad avläsning.')
    if reader is not None:
        prepare_reader(base,reader)
    size = Path(audio).stat().st_size
    sha = hashlib.sha256()
    with Path(audio).open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''):sha.update(block)
    digest = sha.hexdigest()
    with Path(audio).open('rb') as source:
        path = ('/full/clip/'+native_model if native_model else
                '/full/transcribe' if reader is None else '/full/reader/'+reader)
        result = request(base,path,source,
            {'Content-Type':'audio/wav','Content-Length':str(size),'X-SubSynq-Options':json.dumps(options),
             'X-SubSynq-Audio-SHA256':digest,
             **({'X-SubSynq-Language-Inventory':'1'} if inventory_only else {})})
    if (result.get('device') != 'cuda' or result.get('source_bytes') != size
            or result.get('source_sha256') != digest or result.get('transcribe_calls') != 1
            or result.get('generator_exhausted') is not True):
        raise RuntimeError('Molnavläsningen saknar verifierad CUDA-enhet eller komplett oförändrat ljud.')
    if inventory_only and (result.get('segments')!=[] or not isinstance(result.get('language_observations'),list)):
        raise RuntimeError('Molnets språkkarta innehåller otillåten avskrift eller saknade språkintervall.')
    return result


def identify_language(base,audio):
    payload=Path(audio).read_bytes()
    with wave.open(io.BytesIO(payload)) as wav:duration=wav.getnframes()/wav.getframerate()
    digest=hashlib.sha256(payload).hexdigest()
    result=request(base,'/full/language',payload,
                   {'Content-Type':'audio/wav','Content-Length':str(len(payload)),
                    'X-SubSynq-Audio-SHA256':digest})
    if (result.get('device')!='cuda' or result.get('model')!='large-v3'
            or result.get('source_sha256')!=digest or result.get('source_bytes')!=len(payload)
            or result.get('duration')!=duration
            or any(key in result for key in ('text','words','segments'))):
        raise RuntimeError('Språkkontrollen saknar rätt CUDA-/ljudunderlag.')
    return {'language':result.get('language'),'probability':result.get('probability')}


def identify_language_batch(base, clips):
    if not 0 < len(clips) <= LANGUAGE_BATCH_MAX:
        raise ValueError('Ogiltig Whisper-språkbatch.')
    sources, encoded = [], []
    for path in clips:
        payload = Path(path).read_bytes()
        if not 0 < len(payload) <= 1024*1024:
            raise ValueError('Ogiltig storlek på Whisper-språkklipp.')
        with wave.open(io.BytesIO(payload)) as wav:
            duration = wav.getnframes()/wav.getframerate()
        digest = hashlib.sha256(payload).hexdigest()
        sources.append((digest, len(payload), duration))
        encoded.append({'audio': base64.b64encode(payload).decode('ascii'), 'sha256': digest})
    result = request(base, '/full/languages', json.dumps({'clips': encoded}).encode(),
                     {'Content-Type': 'application/json'})
    labels = result.get('languages')
    if (set(result) != {'status', 'device', 'model', 'languages'}
            or result['device'] != 'cuda' or result['model'] != 'large-v3'
            or not isinstance(labels, list) or len(labels) != len(sources)):
        raise CloudRequestError('Whispers språkbatch saknar rätt CUDA- eller ljudunderlag.')
    for label, (digest, size, duration) in zip(labels, sources):
        if not isinstance(label, dict) or set(label) != {
                'source_sha256', 'source_bytes', 'duration', 'language', 'probability'}:
            raise CloudRequestError('Ogiltigt språkbesked i Whispers språkbatch.')
        confidence = label['probability']
        if (label['source_sha256'] != digest or label['source_bytes'] != size or label['duration'] != duration
                or not isinstance(label['language'], str) or type(confidence) not in (int, float)
                or not math.isfinite(confidence) or not 0 <= confidence <= 1):
            raise CloudRequestError('Whispers språkbesked matchar inte ljudet.')
    return [{'language': label['language'], 'probability': label['probability']} for label in labels]
