import base64
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import wave

# Third, independent language check: SpeechBrain VoxLingua107 ECAPA-TDNN (Apache-2.0, 107 languages, 85 MB). It never reads words.
VOXLINGUA_MODEL = 'speechbrain/lang-id-voxlingua107-ecapa'
VOXLINGUA_REVISION = '0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9'
VOXLINGUA_FILES = {
    'classifier.ckpt': (762555, 'a50d9024ff58d317031c9787d4c6c614d454a87a8ef32f9d36338cd3ff57adbc'),
    'embedding_model.ckpt': (84474355, 'ab750d5c06d713477045fa798fab5d33e959dbc0dfe4de510a9a47844c79a19a'),
    'hyperparams.yaml': (1519, '88fec9791a8416a152fb10834327e18d38e5bf7a351e9b714e08cdc4af05de6f'),
    'label_encoder.txt': (2204, '9f566d83c4f19168be4a0bf86c0c7dac7d3264a95105bcbf33a7c32b83ccc17f'),
    'normalizer.ckpt': (1063, 'c369e01dfa2e0d84c6b116f33c7b94f1fe28c061642086538e93cde3d97c26ef')}
VOXLINGUA_PACKAGES = ('speechbrain==1.1.2', 'hyperpyyaml==1.2.3', 'ruamel.yaml==0.17.40')
LOCAL_READER_FOLDER = Path('/models/hf-files')     # exists in the local service container, where models come ONLY from the model manager
LOCAL_VOXLINGUA = LOCAL_READER_FOLDER / 'speechbrain--lang-id-voxlingua107-ecapa'
RENTED_VOXLINGUA = Path('/models/voxlingua107')


def voxlingua_files_valid(folder):
    folder = Path(folder)
    for name, (size, digest) in VOXLINGUA_FILES.items():
        path = folder/name
        if not path.is_file() or path.stat().st_size != size:
            return False
        with path.open('rb') as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != digest:
                return False
    return True


def voxlingua_provision(target, opener=urllib.request.urlopen):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix='voxlingua-', dir=str(target.parent)))
    for name, (size, digest) in VOXLINGUA_FILES.items():
        url = f'https://huggingface.co/{VOXLINGUA_MODEL}/resolve/{VOXLINGUA_REVISION}/{name}'
        data = hashlib.sha256()
        with opener(url, timeout=300) as response, (partial/name).open('wb') as saved:
            while block := response.read(1 << 20):
                data.update(block)
                saved.write(block)
        if (partial/name).stat().st_size != size or data.hexdigest() != digest:
            raise RuntimeError(f'VoxLingua107-filen {name} har fel storlek eller SHA256.')
    if target.exists():
        shutil.rmtree(target)
    os.replace(partial, target)
    return target


def voxlingua_folder(local=LOCAL_VOXLINGUA, local_root=LOCAL_READER_FOLDER, rented=RENTED_VOXLINGUA, provision=voxlingua_provision):
    if voxlingua_files_valid(local):
        return Path(local)
    if Path(local_root).is_dir():
        raise RuntimeError('VoxLingua107-modellen saknas eller är skadad; modellhanteraren hämtar den.')
    folder = Path(rented)/VOXLINGUA_REVISION
    if not voxlingua_files_valid(folder):
        folder = Path(provision(folder))
    if not voxlingua_files_valid(folder):
        raise RuntimeError('VoxLingua107-modellen kunde inte verifieras på servern.')
    return folder


# Match the environment marker on ruamel.yaml 0.17.40.
NEEDS_YAML_CLIB = sys.implementation.name == 'cpython' and sys.version_info[:2] < (3, 13)
YAML_TARGET = Path('/root/voxlingua-yaml-clib')


def ensure_yaml_clib(local_root, run):
    if not NEEDS_YAML_CLIB:
        return
    local = Path(local_root).is_dir()
    target = str(YAML_TARGET)
    if not local and os.path.isdir(target) and target not in sys.path:
        sys.path.insert(0, target)
    # The extension imports ruamel.yaml, which may only be provisioned later.
    if importlib.util.find_spec('_ruamel_yaml') is not None:
        return
    if local:
        raise RuntimeError('ruamel.yaml.clib saknas i språktjänstens avbild.')
    lock = Path(__file__).with_name('requirements-ruamel-clib.txt')
    run([sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '--no-deps', '--only-binary=:all:',
         '--require-hashes', '--target', target, '-r', str(lock)], check=True, timeout=300)
    if target not in sys.path:
        sys.path.insert(0, target)
    importlib.invalidate_caches()


def voxlingua_ready(local_root=LOCAL_READER_FOLDER, run=subprocess.run):
    ensure_yaml_clib(local_root, run)
    ensure_speechbrain(local_root, run)
    if NEEDS_YAML_CLIB:
        import _ruamel_yaml  # noqa: F401


def ensure_speechbrain(local_root, run):
    target = '/root/voxlingua-packages'
    if not Path(local_root).is_dir() and os.path.isdir(target) and target not in sys.path:
        sys.path.insert(0, target)
    try:
        import speechbrain.inference.classifiers  # noqa: F401
        return
    except ImportError:
        if Path(local_root).is_dir():
            raise RuntimeError('SpeechBrain saknas i språktjänstens avbild.')
    import torch
    version = torch.__version__.split('+')[0]
    index = 'cpu' if not torch.version.cuda else 'cu'+torch.version.cuda.replace('.', '')
    run([sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '--no-deps', '--target', target, *VOXLINGUA_PACKAGES], check=True, timeout=900)
    try:
        import torchaudio  # noqa: F401
    except ImportError:
        run([sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '--no-deps', '--target', target,
             f'torchaudio=={version}', '--index-url', f'https://download.pytorch.org/whl/{index}'], check=True, timeout=900)
    if target not in sys.path:
        sys.path.insert(0, target)
    importlib.invalidate_caches()
    import speechbrain.inference.classifiers  # noqa: F401


def voxlingua_label(text):
    return str(text).split(':', 1)[0].strip().lower() or None


def voxlingua_classifier(folder, device):
    from speechbrain.inference.classifiers import EncoderClassifier
    model = EncoderClassifier.from_hparams(source=str(folder), savedir=tempfile.mkdtemp(prefix='voxlingua-run-'),
                                           run_opts={'device': device}, overrides={'pretrained_path': str(folder)})

    def classify(samples):
        import torch
        signal = torch.from_numpy(samples).unsqueeze(0).to(device)
        out_prob, _, _, labels = model.classify_batch(signal)
        probabilities = torch.exp(out_prob.squeeze(0)).float().cpu()
        top = torch.topk(probabilities, 2)
        second = model.hparams.label_encoder.decode_ndim(int(top.indices[1]))
        return labels[0], float(top.values[0]), second, float(top.values[1])
    return classify


def run_voxlingua(clips, output_path, device, make_classifier=voxlingua_classifier, folder_for=voxlingua_folder, ready=voxlingua_ready):
    import numpy as np
    inputs = []
    for clip in clips:
        raw = base64.b64decode(clip['audio'], validate=True)
        digest = hashlib.sha256(raw).hexdigest()
        if digest != clip['sha256']:
            raise ValueError('Språkkontrollens ljudhash stämmer inte.')
        with wave.open(io.BytesIO(raw)) as wav:
            frames = wav.getnframes()
            if ((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000) or not 0 < frames <= 30*16000):
                raise ValueError('Ogiltigt språkfönster.')
            pcm = wav.readframes(frames)
            if len(pcm) != frames*2:
                raise ValueError('Avbrutet språkfönster.')
        inputs.append((np.frombuffer(pcm, dtype='<i2').astype(np.float32)/32768, digest, len(raw), frames))
    ready()
    classify = make_classifier(folder_for(), device)
    labels = []
    for samples, digest, size, frames in inputs:
        label, probability, second, second_probability = classify(samples)
        labels.append({'language': voxlingua_label(label), 'probability': probability, 'second': voxlingua_label(second),
                       'second_probability': second_probability, 'source_sha256': digest, 'source_bytes': size, 'samples': frames})
    Path(output_path).write_text(json.dumps({'status': 'ok', 'device': device, 'model': VOXLINGUA_MODEL, 'languages': labels}))
    return 0


def run(request_path,output_path,language,load_model,device,model_name):
    import numpy as np
    request=json.loads(Path(request_path).read_text())
    clips=request.get('clips')
    if language or not isinstance(clips,list) or not 0<len(clips)<=8:
        raise ValueError('Språkkontrollen kräver högst åtta ohintade ljudfönster.')
    if request.get('mode')=='voxlingua':
        return run_voxlingua(clips,output_path,device)
    inputs=[]
    for clip in clips:
        raw=base64.b64decode(clip['audio'],validate=True)
        digest=hashlib.sha256(raw).hexdigest()
        if digest!=clip['sha256']:raise ValueError('Språkkontrollens ljudhash stämmer inte.')
        with wave.open(io.BytesIO(raw)) as wav:
            frames=wav.getnframes()
            if ((wav.getnchannels(),wav.getsampwidth(),wav.getframerate())!=(1,2,16000)
                    or not 0<frames<=30*16000):raise ValueError('Ogiltigt språkfönster.')
            pcm=wav.readframes(frames)
            if len(pcm)!=frames*2:raise ValueError('Avbrutet språkfönster.')
        inputs.append((np.frombuffer(pcm,dtype='<i2').astype(np.float32)/32768,digest,len(raw),frames))
    active=load_model(with_alignment=False)
    if (str(active.model.device).split(':')[0]!=device
            or any(p.device.type!=device for p in active.model.parameters())):
        raise RuntimeError('Språkmodellen kör på fel enhet; ingen CPU-reserv tillåts.')
    labels=[]
    for samples,digest,size,frames in inputs:
        answer=active.transcribe(audio=(samples,16000),language=None,return_time_stamps=False)[0]
        labels.append({'language':answer.language,'source_sha256':digest,
                       'source_bytes':size,'samples':frames})
        del answer
    Path(output_path).write_text(json.dumps({'status':'ok','device':device,'model':model_name,'languages':labels}))
    return 0
