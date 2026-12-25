import http.client
import hashlib
import json
import urllib.request

from context_policy import CPU

# Digest of tokens, merges and token types in order, from this revision's GGUF.
VOCAB = '1bea7a0634e012523ae22330ca4f648179d0db88c43b8cfab447d63d2035e198'
MAX_BYTES = 128 * 1024
FIELDS = {'prompt', 'system', 'model', 'stream', 'format', 'think', 'keep_alive', 'options', 'truncate'}


def room(memory):
    return (all(type(memory.get(k)) is int for k in ('current', 'limit', 'available', 'oom', 'oom_kill'))
            and 0 <= memory['current'] <= memory['limit'] - (512 << 20)
            and memory['available'] >= 1 << 30 and memory['oom'] == memory['oom_kill'] == 0)


def compatible(counting, mode, env):
    return env.get('SUBSYNQ_VERIFY_INPUT') == '1' and (
        (counting == 'shadow' and mode == 'off') or (counting == 'exact' and mode == 'full'))


def render(request):
    if (request.get('model') != CPU.model or request.get('think', False) is not False
            or set(request) - FIELDS):
        return None
    prompt = request.get('prompt')
    system = request.get('system', '')
    if not isinstance(prompt, str) or not isinstance(system, str) or not prompt.strip():
        return None
    if len(prompt) + len(system) > MAX_BYTES:
        return None
    # Reject ambiguous media/special markers and differences in whitespace rules.
    for part in (prompt, system):
        if any(s in part for s in ('<|', '|>', '<bos>', '<eos>', '[img-', '\x00', '\x1c', '\x1d', '\x1e', '\x1f')):
            return None
    prefix = '<|turn>system\n' + system.strip() + '<turn|>\n' if system else ''
    return ('<bos>' + prefix + '<|turn>user\n' + prompt.strip() +
            '<turn|>\n<|turn>model\n<|channel>thought\n<channel|>')


def vocabulary(info):
    from tokenizers import Tokenizer, Regex, models, normalizers, pre_tokenizers
    if info.get('renderer') != 'gemma4-large' or info.get('template') != '{{ .Prompt }}':
        raise ValueError('renderer')
    meta = info['model_info']
    arrays = [meta['tokenizer.ggml.' + k] for k in ('tokens', 'merges', 'token_type')]
    digest = hashlib.sha256(json.dumps(arrays, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    if digest != VOCAB:
        raise ValueError('vocabulary')
    tokens, merges, types = arrays
    bpe = models.BPE(vocab={t: i for i, t in enumerate(tokens)},
                     merges=[tuple(m.split(' ')) for m in merges],
                     byte_fallback=True, unk_token='<unk>')
    tokenizer = Tokenizer(bpe)
    tokenizer.normalizer = normalizers.Replace(' ', '▁')
    tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(r'\n+'), behavior='isolated')
    tokenizer.add_special_tokens([t for t, kind in zip(tokens, types) if kind in (3, 4)])
    return tokenizer


def count(state, request, url):
    key = (state.job_id, getattr(state, 'attempt', None), url)
    try:
        text = render(request)
        if not text or len(text.encode()) > MAX_BYTES or not url.endswith('/api/generate'):
            return None
        if getattr(state, 'count_owner', None) != key:
            state.count_tokenizer = None
            state.count_owner = key
            body = json.dumps(dict(model=CPU.model, verbose=True)).encode()
            query = urllib.request.Request(url[:-8] + 'show', data=body, headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(query, timeout=20) as response:
                raw = response.read(16 * 1024**2 + 1)
            if len(raw) > 16 * 1024**2:
                return None
            state.count_tokenizer = vocabulary(json.loads(raw))
        if state.count_tokenizer is None:
            return None
        encoded = state.count_tokenizer.encode(text, add_special_tokens=False)
        return len(encoded.ids) if encoded.ids and 3 not in encoded.ids else None
    except (ImportError, http.client.HTTPException, OSError, KeyError, TypeError, ValueError, AttributeError, RuntimeError, OverflowError):
        return None


def clear(state):
    state.count_owner = state.count_tokenizer = None
