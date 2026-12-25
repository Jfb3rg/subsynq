import hashlib
import math

class InvalidResponse(RuntimeError):
    pass


SCHEMA = 'model-response-v1'
VALID, EMPTY, CONFLICT = 'valid', 'valid_empty', 'language_conflict'
REJECTED, UNSUPPORTED, UNKNOWN, ERROR = 'rejected', 'unsupported', 'unknown_identity', 'error'
STATUSES = (VALID, EMPTY, CONFLICT, REJECTED, UNSUPPORTED, UNKNOWN, ERROR)

# The validated model catalogue: repository/name → (family, catalogue id). The family is derived from
# the validated model, never from what the answer claims about itself.
CATALOG = {
    'Qwen/Qwen3-ASR-1.7B': ('qwen3-asr', 'qwen3-asr'),
    'qwen3-asr': ('qwen3-asr', 'qwen3-asr'),
    'lemuralabs/tamil-asr-qwen3': ('qwen3-asr', 'qwen3-tamil'),
    'qwen3-tamil': ('qwen3-asr', 'qwen3-tamil'),
    'Qwen/Qwen3-ForcedAligner-0.6B': ('qwen3-aligner', 'qwen3-aligner'),
    'large-v3': ('whisper', 'whisper-large-v3'),
    'large-v2': ('whisper', 'whisper-large-v2'),
    'KBLab/kb-whisper-large': ('whisper', 'kb-whisper-large'),
    'NbAiLab/nb-whisper-large': ('whisper', 'nb-whisper-large'),
    'speechbrain/lang-id-voxlingua107-ecapa': ('voxlingua107', 'voxlingua107-lid'),
    'whisper-french': ('whisper', 'whisper-french'),
    'bofenghuang/whisper-large-v3-french': ('whisper', 'whisper-french'),
    'whisper-italian': ('whisper', 'whisper-italian'),
    'fuzziness/whisper-large-v3-it-cv16-ct2': ('whisper', 'whisper-italian'),
    'whisper-german': ('whisper', 'whisper-german'),
    'primeline/whisper-large-v3-german': ('whisper', 'whisper-german'),
    'whisper-spanish': ('whisper', 'whisper-spanish'),
    'HiTZ/whisper-large-v3-es': ('whisper', 'whisper-spanish'),
    'kotoba-japanese': ('whisper', 'kotoba-japanese'),
    'kotoba-tech/kotoba-whisper-v2.0-faster': ('whisper', 'kotoba-japanese'),
    'whisper-danish': ('whisper', 'whisper-danish'),
    'pluttodk/roest-v3-whisper-1.5b-ct2': ('whisper', 'whisper-danish'),
    'whisper-russian': ('whisper', 'whisper-russian'),
    'Ash8181/whisper-large-v3-russian-ct2': ('whisper', 'whisper-russian'),
    'whisper-hindi': ('whisper', 'whisper-hindi'),
    'vasista22/whisper-hindi-large-v2': ('whisper', 'whisper-hindi'),
}
# KB reads only Swedish and NB only Norwegian. An answer for another requested language is refused.
LANGUAGES = {'KBLab/kb-whisper-large': ('sv',), 'NbAiLab/nb-whisper-large': ('no', 'nn')}
# Reader, service and catalogue names identify the same weights. Never
# infer model identity from a prefix or from the response's family label.
for _model, _family, _id, _aliases in (
    ('nvidia/parakeet-tdt-0.6b-v2', 'parakeet', 'parakeet-en-v2', ('parakeet-english-v2',)),
    ('FunAudioLLM/SenseVoiceSmall', 'sensevoice', 'sensevoice-chinese', ()),
    ('carlosdanielhernandezmena/wav2vec2-large-xlsr-53-spanish-ep5-944h', 'ctc', 'ctc-spanish-mx', ()),
    ('large-v3', 'whisper', 'whisper-large-v3', ('whisper-large-v3-generalist',)),
    ('large-v2', 'whisper', 'whisper-large-v2', ()),
    ('NbAiLab/nb-whisper-large', 'whisper', 'nb-whisper-large', ('nb-norwegian', 'whisper-nb-norwegian')),
    ('KBLab/kb-whisper-large', 'whisper', 'kb-whisper-large', ('kb-swedish', 'whisper-kb-swedish')),
    ('lemuralabs/tamil-asr-qwen3', 'qwen3-asr', 'qwen3-tamil', ('qwen-tamil',)),
):
    for _alias in (_model, _id, *_aliases):
        CATALOG[_alias] = (_family, _id)
        if _model in LANGUAGES:
            LANGUAGES[_alias] = LANGUAGES[_model]
DEVICES = ('cpu', 'cuda')
LANGUAGE_ALIASES = {'english': 'en', 'swedish': 'sv', 'tamil': 'ta', 'spanish': 'es', 'french': 'fr', 'german': 'de',
                    'norwegian': 'no', 'nynorsk': 'nn', 'japanese': 'ja', 'chinese': 'zh', 'italian': 'it'}


def family(model):
    entry = CATALOG.get(model) if isinstance(model, str) else None
    return entry[0] if entry else None


def language_code(value):
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip().lower()
    return LANGUAGE_ALIASES.get(text, text)


def expected_device(device):
    text = str(device or '').lower()
    if text == 'cpu' or text.startswith('cloud-cpu-'):
        return 'cpu'
    if text.startswith('cuda') or text in ('gpu', 'nvidia-cuda') or text.startswith('cloud-'):
        return 'cuda'
    return None


def audio_identity(payload, *, sample_rate=16000, sample_width=2, channels=1):
    import io
    import wave
    with wave.open(io.BytesIO(payload)) as wav:
        frames, rate = wav.getnframes(), wav.getframerate()
    return {'audio_sha256': hashlib.sha256(payload).hexdigest(), 'audio_bytes': len(payload),
            'samples': frames, 'sample_rate': rate}


def request(model, role, device, *, revision=None, audio_sha256=None, audio_bytes=None, track=None,
            sample_rate=None, start_sample=None, end_sample=None, language=None, require_complete=True,
            time_source=None, samples=None, require_schema=False, require_revision=False):
    if start_sample is not None and end_sample is not None and not (
            isinstance(start_sample, int) and isinstance(end_sample, int) and 0 <= start_sample < end_sample):
        raise ValueError('Ogiltigt samplingsintervall i modellbegäran.')
    return {'schema': SCHEMA, 'model': model, 'role': role, 'device': expected_device(device), 'revision': revision,
            'audio_sha256': audio_sha256, 'audio_bytes': audio_bytes, 'track': track, 'sample_rate': sample_rate,
            'start_sample': start_sample, 'end_sample': end_sample, 'language': language_code(language),
            'require_complete': require_complete, 'time_source': time_source,
            'samples': samples, 'require_schema': require_schema, 'require_revision': require_revision}


def _text_empty(answer):
    text = answer.get('text')
    items = answer.get('items') or answer.get('segments') or answer.get('words') or []
    return (text is None or (isinstance(text, str) and not text.strip())) and not items


def validate(req, answer):
    out = {'schema': SCHEMA, 'status': VALID, 'reasons': [], 'family': None, 'model': None, 'device': None,
           'language': None, 'time_source': None, 'role': req.get('role')}

    def fail(status, reason):
        rank = {REJECTED: 0, ERROR: 1, UNSUPPORTED: 2, UNKNOWN: 3, CONFLICT: 4, EMPTY: 5, VALID: 6}
        if rank[status] < rank[out['status']]:
            out['status'] = status
        out['reasons'].append(reason)

    if not isinstance(answer, dict):
        fail(ERROR, 'not_an_object')
        return out
    status = answer.get('status')
    if status == 'unsupported':
        fail(UNSUPPORTED, 'service_unsupported')
    elif status not in (None, 'ok'):
        fail(ERROR, f'status:{str(status)[:40]}')
    if 'error' in answer:
        fail(ERROR, 'error_field')
    if req.get('require_schema') and answer.get('response_schema') != SCHEMA:
        fail(UNKNOWN, 'schema_missing' if answer.get('response_schema') is None else 'schema_unknown')
    # model identity
    wanted = req.get('model')
    if family(wanted) is None:
        fail(UNSUPPORTED, 'requested_model_not_in_catalog')
    actual = answer.get('model', answer.get('model_id'))
    if actual is None:
        fail(UNKNOWN, 'model_missing')
    elif not isinstance(wanted, str) or not isinstance(actual, str) or actual != wanted and CATALOG.get(actual, (None, None))[1] != CATALOG.get(wanted, (None, 0))[1]:
        fail(REJECTED, 'model_mismatch')
    else:
        out['model'] = wanted
        out['family'] = family(wanted)
    if req.get('revision') is not None:
        if answer.get('revision') is None:
            fail(UNKNOWN, 'revision_missing')
        elif answer.get('revision') != req['revision']:
            fail(REJECTED, 'revision_mismatch')
    elif req.get('require_revision'):
        fail(UNKNOWN, 'revision_unpinned')
    if req.get('role') is not None and answer.get('role') is None:
        fail(UNKNOWN, 'role_missing')
    elif req.get('role') is not None and answer['role'] != req['role']:
        fail(REJECTED, 'role_mismatch')

    device = answer.get('device')
    if req.get('device') is not None:
        if device is None:
            fail(UNKNOWN, 'device_missing')
        elif device != req['device']:
            fail(REJECTED, 'device_mismatch')
    out['device'] = device if device in DEVICES else None
    # audio
    if req.get('audio_sha256') is not None:
        sha = answer.get('source_sha256', answer.get('audio_sha256'))
        if sha is None:
            fail(UNKNOWN, 'audio_hash_missing')
        elif sha != req['audio_sha256']:
            fail(REJECTED, 'audio_hash_mismatch')
    if req.get('audio_bytes') is not None and answer.get('source_bytes') is None:
        fail(UNKNOWN, 'audio_bytes_missing')
    elif req.get('audio_bytes') is not None and answer['source_bytes'] != req['audio_bytes']:
        fail(REJECTED, 'audio_bytes_mismatch')
    for field in ('track', 'sample_rate', 'start_sample', 'end_sample', 'samples'):
        if req.get(field) is not None:
            if answer.get(field) is None:
                fail(UNKNOWN, f'{field}_missing')
            elif answer[field] != req[field]:
                fail(REJECTED, f'{field}_mismatch')
    if req.get('start_sample') is not None and req.get('end_sample') is not None and answer.get('samples') is not None \
            and answer['samples'] != req['end_sample'] - req['start_sample']:
        fail(REJECTED, 'samples_mismatch')
    # complete decoding
    if req.get('require_complete'):
        exhausted = answer.get('generator_exhausted')
        calls = answer.get('transcribe_calls')
        if (exhausted is not None and exhausted is not True) or (calls is not None and (type(calls) is not int or calls != 1)):
            fail(REJECTED, 'incomplete_decoding')
        elif exhausted is None or calls is None:
            fail(UNKNOWN, 'completion_unknown')
    # time source
    source = answer.get('time_source')
    if req.get('time_source') is not None:
        if source is None:
            fail(UNKNOWN, 'time_source_missing')
        elif source != req['time_source']:
            fail(REJECTED, 'time_source_mismatch')
    out['time_source'] = source if isinstance(source, str) else None
    # observed language
    observed = language_code(answer.get('language'))
    out['language'] = observed
    out['requested_language'] = req.get('language')
    if isinstance(wanted, str) and req.get('language') and req['language'] not in LANGUAGES.get(wanted, (req['language'],)):
        fail(REJECTED, 'language_outside_model')
    probability = answer.get('language_probability', answer.get('probability'))
    if probability is not None and (isinstance(probability, bool) or not isinstance(probability, (int, float))
                                    or not math.isfinite(probability) or not 0 <= probability <= 1):
        fail(REJECTED, 'language_probability_invalid')
    if out['status'] == VALID and wanted == 'large-v2' and req.get('language') and not observed:
        fail(UNKNOWN, 'observed_language_missing')
    if out['status'] == VALID and req.get('language') and observed and observed != req['language']:
        fail(CONFLICT, 'observed_language_differs')
    if req.get('role') == 'inventory':
        # A language map carries no transcript, so its emptiness says nothing about the speech.
        if not _text_empty(answer):
            fail(REJECTED, 'transcript_in_inventory')
        if not isinstance(answer.get('language_observations'), list):
            fail(UNKNOWN, 'language_observations_missing')
    elif out['status'] == VALID and _text_empty(answer) and any(k in answer for k in ('text', 'items', 'segments', 'words')):
        out['status'] = EMPTY
    return out


def may_store(verdict):
    return isinstance(verdict, dict) and verdict.get('status') in (VALID, EMPTY, CONFLICT)


def may_vote(verdict):
    return isinstance(verdict, dict) and verdict.get('status') == VALID


def may_support_correction(verdict):
    return isinstance(verdict, dict) and verdict.get('status') == VALID


def require(req, answer, message='Modellsvaret stämmer inte med begäran'):
    verdict = validate(req, answer)
    if not may_store(verdict):
        raise RuntimeError(f"{message}: {verdict['status']} ({', '.join(verdict['reasons'])}).")
    answer['validation'] = verdict
    return answer


def verdict_of(value):
    verdict = value.get('validation') if isinstance(value, dict) else None
    return verdict if isinstance(verdict, dict) and verdict.get('status') in STATUSES else None
