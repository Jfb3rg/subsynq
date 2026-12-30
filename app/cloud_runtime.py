import ast
import base64
import copy
import hashlib
import http.client
import io
import json
import math
from pathlib import Path
import urllib.error
import urllib.request
import wave
import cloud_operation
import model_files
import model_revisions
from cloud_operation import CloudRequestError


LANGUAGE_BATCH_MAX = 16


def source_file(name):
    for root in (Path('/ai'), Path(__file__).resolve().parent/'ai', Path(__file__).resolve().parent.parent/'ai'):
        path = root/name
        if path.is_file():
            return path.read_text(encoding='utf-8')
    raise RuntimeError(f'Molnruntimens kodfil saknas: {name}')


def without_trials(source):
    class Ordinary(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            # The two standalone services have NumPy, but no installed extension.
            # Inline the scalar check only at inference time. Health/VAD stay dependency-free.
            if node.module == 'word_times' and [a.name for a in node.names] == ['seconds']:
                return ast.parse("""
def seconds(x):
    import numpy as np
    if type(x) not in (int,float) and not (isinstance(x,np.generic) and x.dtype.kind in 'fiu' and x.itemsize <= 8):
        raise ValueError()
    if isinstance(x,(int,np.integer)) and abs(int(x)) > 2**53 or not np.isfinite(x):
        raise ValueError()
    return float(x)
""").body[0]
            return node

        def visit_FunctionDef(self,node):
            if node.name in ('pinned_primary','pair_ready'):
                return None
            if node.name in ('child_main','run_child'):
                # The bootstrap pins SEQUENTIAL=0, so only the extension's own routes start a child, and their
                # code never reaches an ordinary installation. Same HTTP 500, without shipping the dead process code.
                node.body = ast.parse("raise RuntimeError('Molnruntimen saknas.')").body
            if node.name == 'do_POST' and any(isinstance(n,ast.Name) and n.id=='pair_ready' for n in ast.walk(node)):
                node.body = ast.parse('return self.ordinary_post()').body
            return self.generic_visit(node)

        def visit_Call(self,node):
            if isinstance(node.func, ast.Name) and node.func.id in ('pinned_primary','pair_ready'):
                return ast.Constant(None)
            return self.generic_visit(node)

        def visit_IfExp(self,node):
            if any(isinstance(n,ast.Name) and n.id=='PRIMARY_SNAPSHOT' for n in ast.walk(node.test)):
                return node.orelse
            if isinstance(node.test,ast.Name) and node.test.id=='pairs':
                return node.orelse
            return self.generic_visit(node)

        def visit_BoolOp(self,node):
            if isinstance(node.values[0],ast.Name) and node.values[0].id=='pairs':
                return ast.Constant(False)
            return self.generic_visit(node)

        def visit_If(self,node):
            if any(isinstance(n,ast.Constant) and n.value=='pair_protocol' for n in ast.walk(node.test)):
                return None
            if isinstance(node.test,ast.Name) and node.test.id=='PRIMARY_SNAPSHOT':
                return None
            return self.generic_visit(node)

    return ast.unparse(ast.fix_missing_locations(Ordinary().visit(ast.parse(source))))+'\n'


def resident_service(source):
    tree = ast.parse(source)
    # The bootstrap always sets SEQUENTIAL=0, including in CPU emulation.
    # Leave the local memory-saving aligner in the local service only. Reject
    # a mismatched launcher explicitly instead of silently changing its profile.
    # The standalone bootstrap starts before memory_pressure is installed.
    # Exclude only the dedicated local CPU block, never the main entry point.
    def local_threads(node):
        return isinstance(node, ast.If) and isinstance(node.body[0], ast.ImportFrom) and (
            node.body[0].module == 'memory_pressure' and node.body[0].names[0].name == 'configure_cpu')

    tree.body = [node for node in tree.body if not (
        local_threads(node) or
        isinstance(node, ast.ClassDef) and node.name == 'LazyAligner'
        or isinstance(node, ast.FunctionDef) and node.name == 'free_memory')]
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == 'load_model':
            for branch in ast.walk(node):
                if isinstance(branch, ast.If) and isinstance(branch.test, ast.Name) and branch.test.id == 'SEQUENTIAL':
                    branch.body = ast.parse("raise RuntimeError('Sequential mode unavailable')").body
    return ast.unparse(ast.fix_missing_locations(tree)) + '\n'


def split_gateway(source):
    """(gateway, module): function bodies the specialist boot script has no room for travel in the checksummed runtime.
    serialize_segments already needed that runtime (word_times). The sampling behind the two reports stays in the
    gateway and runs from the start; until the runtime is installed /pressure answers with version and age only and
    /vram that it has no report."""
    tree = ast.parse(source)
    early = {'pressure_report':"{'version':1,'age_ms':0}", 'report':"{'enabled':False}", 'serialize_segments':None}
    moved = []
    for scope in [tree] + [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'VramMonitor']:
        for item in scope.body:
            if isinstance(item, ast.FunctionDef) and item.name in early:
                moved.append(copy.deepcopy(item))
                load, answer = f'from cloud_pressure import {item.name} as fn\n', early[item.name]
                if answer:
                    load = f'try:\n    {load}except ImportError:\n    return {answer}\n'
                # The function keeps the running service's globals: its file reader and its latest sample.
                item.body = ast.parse(load+'from types import FunctionType\nreturn FunctionType(fn.__code__,globals())('
                                      +','.join(a.arg for a in item.args.args)+')').body
    if sorted(item.name for item in moved) != sorted(early):
        raise ValueError('Molntjänstens flyttbara funktioner saknas.')
    return (ast.unparse(ast.fix_missing_locations(tree))+'\n',
            ast.unparse(ast.Module(body=moved,type_ignores=[]))+'\n')


def package(qwen_source=None):
    source = qwen_source if qwen_source is not None else source_file('qwen_asr_service.py')
    tree = ast.parse(resident_service(source))
    children = [ast.Import(names=[ast.alias(name=name)]) for name in ('json','os','sys','tempfile','subprocess')]
    arguments = {'child_main':['language_model','load_model','result_payload','DEVICE','ASR_MODEL'],
                 'run_child':['CHILD_TIMEOUT_SECONDS','DEVICE','release_model','release_parakeet','service_file'],
                 'answer_identity':['language_model','DEVICE','ASR_MODEL','hashlib'],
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
    if len(children) != 5 + len(arguments):
        raise ValueError('Molnruntimens native barnfunktioner saknas.')
    # Send inference bodies in the checksummed runtime, keeping the initial
    # health endpoint independent of the later installation. FunctionType
    # preserves the original service globals (including its single lock).
    inference = []
    for item in tree.body:
        # configure_vad() sends /vad before the extension can be installed.
        # Only move the branch that already depends on cloud_children.
        if isinstance(item, ast.ClassDef) and item.name == 'Handler':
            method = next(n for n in item.body if getattr(n, 'name', '') == 'ordinary_post')
            if not isinstance(method.body[-1], ast.Try):
                raise ValueError('Okänd struktur för molnets avläsning.')
            read = copy.deepcopy(method)
            read.body = [ast.Global(names=['last_used']), read.body[-1]]
            inference.append(read)
            method.body[-1:] = ast.parse(
                'from cloud_inference import ordinary_post as fn\n'
                'from types import FunctionType\nreturn FunctionType(fn.__code__,globals())(self)').body
        if isinstance(item, ast.FunctionDef) and item.name == 'load_model':
            inference.append(copy.deepcopy(item))
            params = [arg.arg for arg in item.args.args] + [a.arg+'='+a.arg for a in item.args.kwonlyargs]
            item.body = ast.parse(f'from cloud_inference import {item.name} as fn\n'
                                  f'from types import FunctionType\nreturn FunctionType(fn.__code__,globals())('+
                                  ','.join(params)+')').body
    files = {'cloud_inference.py':ast.unparse(ast.Module(body=inference,type_ignores=[]))+'\n',
             'cloud_children.py':ast.unparse(ast.fix_missing_locations(ast.Module(body=children,type_ignores=[])))+'\n',
             'cloud_pressure.py':split_gateway(source_file('cloud_cpu_service.py'))[1],
             'cloud_full_track.py':source_file('cloud_full_track.py'),
             'cloud_operations.py':source_file('cloud_operations.py'),
             'resident_asr.py':source_file('resident_asr.py'),
             'service_pair.py':source_file('service_pair.py'),
             'memory_pressure.py':source_file('memory_pressure.py'),
             'parakeet_process.py':source_file('parakeet_process.py'),
             'cloud_mrx.py':source_file('cloud_mrx.py'),
             'mrx_audio.py':source_file('mrx_audio.py'),
             'full_track_whisper.py':source_file('full_track_whisper.py'),
             'qwen_languages.py':source_file('qwen_languages.py'),
             'requirements-ruamel-clib.txt':source_file('requirements-ruamel-clib.txt'),
             'forced_alignment.py':source_file('forced_alignment.py'),
             'word_times.py':source_file('word_times.py'),
             'sensevoice.py':source_file('sensevoice.py'),
             'sensevoice_files.json':source_file('sensevoice_files.json'),
             'ctc_specialists.py':source_file('ctc_specialists.py'),
             'ctc_model_files.json':source_file('ctc_model_files.json'),
             'cloud_readers.json':(Path(__file__).resolve().parent/'reader_files.json').read_text()}
    names = {'cloud_pressure.py', 'cloud_full_track.py', 'cloud_operations.py', 'resident_asr.py', 'service_pair.py', 'memory_pressure.py', 'parakeet_process.py', 'full_track_whisper.py', 'cloud_children.py', 'cloud_inference.py', 'cloud_readers.json', 'forced_alignment.py', 'word_times.py', 'ctc_specialists.py', 'ctc_model_files.json', 'sensevoice.py', 'sensevoice_files.json', 'qwen_languages.py', 'requirements-ruamel-clib.txt', 'cloud_mrx.py', 'mrx_audio.py'}
    if set(files) != names:
        raise ValueError('Fel filuppsättning för molnet.')
    payload = json.dumps(files,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
    return {'payload':payload,'sha256':hashlib.sha256(payload).hexdigest(),
            'qwen_source':ast.unparse(ast.fix_missing_locations(tree))+'\n',
            'gateway_hook':source_file('cloud_runtime_gateway.py')}


def request(base, path, data=None, headers=None, *, timeout=None, accept='ok', opener=None):
    """`timeout` is per socket operation: the manifest check and file transfer have separate limits."""
    if timeout is None:
        timeout = cloud_operation.STATUS_TIMEOUT if path == '/full/models' else getattr(data,'timeout',900)
    req = urllib.request.Request(base+path,data=data,headers=headers or {})
    try:
        with (opener or urllib.request.urlopen)(req,timeout=timeout) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        try:
            body=json.load(error)
            reason=body.get('error',str(error))
        except (OSError,ValueError,AttributeError,http.client.HTTPException):body,reason={},str(error)
        refused=CloudRequestError('Molntjänsten avvisade överföringen: '+str(reason)[:500])
        refused.code,refused.kind,refused.unusable=error.code,body.get('kind'),body.get('unusable') is True
        raise refused from error
    except (OSError,ValueError,http.client.HTTPException) as error:
        raise CloudRequestError(f'Molnanropet {path} misslyckades ({type(error).__name__}); ingen lokal reserv används.') from error
    if not isinstance(result,dict) or accept is not None and result.get('status') != accept:
        raise CloudRequestError('Molntjänsten lämnade ett ogiltigt svar.')
    return result


def install(base):
    runtime = package()
    result = request(base,'/runtime',runtime['payload'],{'Content-Type':'application/json'})
    if result.get('runtime_sha256') != runtime['sha256']:
        raise RuntimeError('Molnruntimens installerade version stämmer inte.')
    return runtime['sha256']


def reader_records():
    return json.loads((Path(__file__).resolve().parent/'reader_files.json').read_text())


def verified_readers(base):
    readers = request(base,'/full/models',b'').get('readers')
    return {name for name, ready in readers.items() if ready is True} if isinstance(readers,dict) else set()


def text_identity(base, model, *, timeout=10):
    """What the rented server's own text engine says about one model in the active plan. See ai/translation_identity.py."""
    import time
    from functools import partial
    from translation_recovery import open_request
    return request(base,'/full/text-identity',json.dumps({'model':model}).encode(),
                   {'Content-Type':'application/json'},timeout=timeout,
                   opener=partial(open_request, deadline=time.monotonic()+timeout))


def unsent_files(base, reader, record):
    """The files this very server has not verified, by name and SHA256. Asked anew each time, so nothing is carried over to another
    server or another revision. Every file to send is checked here first: a half-downloaded reader never starts a transfer."""
    answer = request(base,'/full/models',b'')
    readers, files = answer.get('readers'), answer.get('files')
    if isinstance(readers,dict) and readers.get(reader) is True:
        return {}
    held = files.get(reader) if isinstance(files,dict) else None
    held = held if isinstance(held,dict) else {}
    # No complete reader but no missing file either is a contradiction: send everything.
    unsent = {name:spec for name,spec in record['files'].items() if held.get(name) != spec['sha256']} or dict(record['files'])
    found = model_files.problems(dict(record,files=unsent), content=True)
    if found:
        labels = {'missing':'saknas','size':'fel storlek','content':'fel innehåll'}
        raise RuntimeError('Språkspecialistens lokala modellfiler är inte klara: '
                           +', '.join(f'{name} ({labels[kind]})' for name,kind in found.items())+'.')
    return unsent


def prepare_reader(base, reader, *, check=None):
    """Send the files the server lacks. `check` raises when the job must stop; without it the one from cloud_operation.watch() is
    used. It is asked before every file and about once a second during a transfer, and its exception reaches the caller unchanged.

    A broken connection is followed by a new question about what arrived, UPLOAD_ATTEMPTS failures in all. A refusal is final."""
    record = reader_records().get(reader)
    if record is None:
        raise ValueError('Okänd molnspecialist.')
    stop = cloud_operation.Stop(check)
    unsent, failures = None, 0
    while unsent is None or unsent:
        stop(force=True)
        try:
            if unsent is None:
                unsent = unsent_files(base,reader,record)
                continue
            name,spec = next(iter(unsent.items()))
            with (Path(record['local_path'])/name).open('rb') as source:
                result = cloud_operation.Upload(source,stop).send(lambda body: request(
                    base,'/full/model/'+reader+'/'+name,body,
                    {'Content-Type':'application/octet-stream','Content-Length':str(spec['bytes'])}),
                    cloud_operation._clock()+cloud_operation.transfer_seconds(spec['bytes']))
        except CloudRequestError as error:
            if stop.raised is not None:
                raise stop.raised
            failures += 1
            # None: no answer arrived. 502 and 504 come from a proxy in front of the server, never from the server itself.
            if error.kind == 'upload_timeout' or error.code not in (None,502,504) or failures >= cloud_operation.UPLOAD_ATTEMPTS:
                raise
            stop.wait(failures)
            unsent = None
            continue
        if result.get('sha256') != spec['sha256']:
            raise RuntimeError('Molnspecialistens överförda modellfil har fel SHA256.')
        del unsent[name]


def music_payload(windows):
    from mrx_audio import MAX_WINDOWS, MAX_WINDOW_BYTES
    if not 1 <= len(windows) <= MAX_WINDOWS:
        raise ValueError('Ogiltigt antal musikfönster.')
    clips = []
    for data, start, end in windows:
        if (not 0 < len(data) <= MAX_WINDOW_BYTES or len(data) % 2
                or type(start) is not int or type(end) is not int or not 0 <= start < end <= len(data) // 2):
            raise ValueError('Ogiltigt PCM-fönster för molnets musikkontroll.')
        clips.append({'audio': base64.b64encode(data).decode('ascii'),
                      'sha256': hashlib.sha256(data).hexdigest(), 'start': start, 'end': end})
    return clips, json.dumps({'clips': clips}).encode()


def music_measurements(base, windows):
    from mrx_audio import MODEL_ID
    clips, body = music_payload(windows)
    prepare_reader(base, MODEL_ID)
    result = request(base, '/full/music', body, {'Content-Type': 'application/json'})
    return music_scores(clips, result)


def music_scores(clips, result):
    from mrx_audio import MODEL_SHA256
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
            raise CloudRequestError('Musikkontrollen gav mätvärden för fel ljudfönster.')
        output.append({'music': score['music'], 'dialogue_db': score['dialogue_db']})
    return output


def full_track(base, audio, size, digest, options, inventory_only=False):
    return cloud_operation.run(request, base, package()['sha256'], audio, size=size, digest=digest,
                               options=options, role='inventory' if inventory_only else 'full')


def transcribe(base, audio, options, reader=None, *, inventory_only=False, native_model=None):
    if native_model is not None and (reader is not None or inventory_only or native_model not in
            ('large-v3', 'large-v2', 'KBLab/kb-whisper-large', 'NbAiLab/nb-whisper-large')):
        raise ValueError('Ogiltig molnmodell för avgränsad avläsning.')
    wanted = native_model or reader or 'large-v3'
    if reader is not None:
        prepare_reader(base,reader)
        revision = reader_records()[reader].get('revision')
    else:
        revision = model_revisions.cloud_expected(wanted)[0]
    size = Path(audio).stat().st_size
    sha = hashlib.sha256()
    with Path(audio).open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''):sha.update(block)
    digest = sha.hexdigest()
    if native_model is None and reader is None:
        result = full_track(base,audio,size,digest,options,inventory_only)
    else:
        with Path(audio).open('rb') as source:
            result = request(base,'/full/clip/'+native_model if native_model else '/full/reader/'+reader,source,
                {'Content-Type':'audio/wav','Content-Length':str(size),'X-SubSynq-Options':json.dumps(options),
                 'X-SubSynq-Audio-SHA256':digest,
                 **({'X-SubSynq-Model-Revision':revision} if revision else {})})
    if (result.get('device') != 'cuda' or result.get('source_bytes') != size
            or result.get('source_sha256') != digest or type(result.get('transcribe_calls')) is not int
            or result['transcribe_calls'] != 1
            or result.get('generator_exhausted') is not True):
        raise RuntimeError('Molnavläsningen saknar verifierad CUDA-enhet eller komplett oförändrat ljud.')
    # A06: one comparison for every reader. A contradiction is refused. A field, format or revision that is missing keeps
    # the answer readable for diagnostics as unknown_identity, which can never vote or support a correction.
    import model_response
    with wave.open(str(audio)) as stream:
        samples, sample_rate = stream.getnframes(), stream.getframerate()
    verdict = model_response.validate(model_response.request(
        wanted, 'inventory' if inventory_only else 'clip' if native_model or reader else 'full', 'cuda',
        revision=revision, require_revision=True, require_schema=True, audio_sha256=digest, audio_bytes=size,
        samples=samples, sample_rate=sample_rate, language=options.get('language'), time_source='whisper'), result)
    if verdict['status'] != model_response.UNKNOWN and not model_response.may_store(verdict):
        raise RuntimeError('Molnavläsningen stämmer inte med begäran ('+', '.join(verdict['reasons'])+'); svaret används inte.')
    result['validation'] = dict(verdict, audio_sha256=digest)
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
    # Keep the same clip-bound verdict as a local Whisper language check.
    return [dict(language=label['language'], probability=label['probability'], source_sha256=label['source_sha256'],
                 validation=dict(schema='model-response-v1', status='valid', reasons=[],
                                 model='large-v3', role='language-label', device='cuda')) for label in labels]
