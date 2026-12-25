import hashlib
import json
import re
import socket
import ssl
import threading
from decimal import Decimal
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request

import cloud_gpu

VAST_LIST_API = 'https://console.vast.ai/api/v1'
API_VERSIONS = {'vast': 'v0+list-v1', 'runpod': 'rest-v1'}
CREATE_TIMEOUT = 30
READ_TIMEOUT = 15
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
LIST_PAGE = 25
MAX_LIST_PAGES = 200

# are left out: the order may have gone through.
REFUSAL_STATUSES = frozenset((400, 401, 402, 403, 404, 410, 422, 429))
_LABEL = re.compile(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,119}')
_API_KEY = re.compile(r'[\x21-\x7e]{1,512}')
_CODE = re.compile(r'[A-Za-z][A-Za-z0-9_]{0,63}')

# Servers this process has seen through a given key: only then does "not found" say anything about the server rather
# than about the key. Holds a digest, never the key.
_seen = set()
_seen_lock = threading.Lock()


class ProviderError(RuntimeError):

    def __init__(self, message, *, status=None, code=None, retry_after=None):
        super().__init__(message)
        self.status, self.code, self.retry_after = status, code, retry_after


class UnknownOutcome(ProviderError):
    pass


class Refused(ProviderError):
    pass


class NotSent(Refused):
    pass


class _Reply:
    def __init__(self, status, raw, retry_after=None):
        self.status, self.raw, self.retry_after = status, raw, retry_after
        try:
            self.body = json.loads(raw) if raw and raw.strip() else None
            self.is_json = self.body is not None
        except ValueError:
            self.body, self.is_json = None, False

    @property
    def ok(self):
        return 200 <= self.status < 300

    @property
    def code(self):
        for key in ('error', 'code'):
            value = self.body.get(key) if isinstance(self.body, dict) else None
            if isinstance(value, str) and _CODE.fullmatch(value):
                return value
        return None

    def error(self, provider, kind=ProviderError, what='gav inget användbart svar'):
        return kind(f'{provider} {what} (HTTP {self.status}).', status=self.status, code=self.code,
                    retry_after=self.retry_after)


def _call(provider, method, url, api_key, body=None, timeout=READ_TIMEOUT):
    if not isinstance(api_key, str) or not _API_KEY.fullmatch(api_key):
        raise NotSent(f'{provider}: API-nyckeln saknas eller är ogiltig.')
    request = Request(url, method=method, data=None if body is None else json.dumps(body).encode('utf-8'), headers={
        'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json', 'User-Agent': 'SubSynq/0.8.581'})
    try:
        with cloud_gpu.urlopen(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ProviderError(f'{provider} skickade ett för stort svar.', status=response.status)
            return _Reply(response.status, raw)
    except HTTPError as error:
        with error:
            try:
                raw = error.read(MAX_RESPONSE_BYTES)
            except Exception:       # the status alone never proves anything, so a lost body is simply an unknown one
                raw = b''
            wait = (error.headers.get('Retry-After') or '').strip() if error.headers else ''
            return _Reply(error.code, raw, int(wait) if re.fullmatch(r'[0-9]{1,6}', wait) else None)


def _read(provider, method, url, api_key, body=None, *, timeout=READ_TIMEOUT):
    try:
        return _call(provider, method, url, api_key, body, timeout)
    except ProviderError:
        raise
    except Exception as error:
        raise ProviderError(f'Kunde inte nå {provider} ({type(error).__name__}).') from None


def _check_provider(provider):
    if provider not in cloud_gpu.PROVIDERS_WITH_CHAIN:
        raise ValueError('Ogiltig leverantör.')


def _clean_id(provider, value):
    if provider == 'vast':
        if isinstance(value, str) and re.fullmatch(r'[0-9]{1,18}', value):
            value = int(value)
        return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None
    return value if isinstance(value, str) and re.fullmatch(r'[\x21-\x7e]{1,128}', value) else None


def _require_id(provider, value):
    _check_provider(provider)
    clean = _clean_id(provider, value)
    if clean is None:
        raise ValueError('Ogiltigt server-ID.')
    return clean


def _require_label(label):
    if not isinstance(label, str) or not _LABEL.fullmatch(label):
        raise ValueError('Ogiltig märkning.')
    return label


def _instance_url(provider, instance_id):
    if provider == 'vast':
        return f'{cloud_gpu.VAST_API}/instances/{instance_id}/'
    return f'{cloud_gpu.RUNPOD_API}/pods/{quote(instance_id, safe="")}'


def _seen_key(provider, api_key, instance_id):
    return provider, hashlib.sha256(api_key.encode('utf-8')).digest(), instance_id


def _remember(provider, api_key, instance_id):
    with _seen_lock:
        _seen.add(_seen_key(provider, api_key, instance_id))


def _was_seen(provider, api_key, instance_id):
    with _seen_lock:
        return _seen_key(provider, api_key, instance_id) in _seen


# --- Beställning ---

def _never_sent(error):
    return isinstance(error, URLError) and isinstance(
        error.reason, (socket.gaierror, ConnectionRefusedError, ssl.SSLCertVerificationError))


def _explicit_refusal(provider, reply):
    if reply.status == 401:         # by definition not carried out, whatever the body looks like
        return True
    body = reply.body
    if provider == 'runpod' and isinstance(body, list) and body and all(isinstance(row, dict) for row in body):
        body = body[0]              # field errors come as a list
    if not isinstance(body, dict) or 'new_contract' in body or 'id' in body:
        return False
    if provider == 'vast' and reply.status == 200:
        return body.get('success') is False and any(isinstance(body.get(key), str) and body[key]
                                                    for key in ('error', 'msg'))
    return (reply.status in REFUSAL_STATUSES and body.get('success') is not True
            and any(body.get(key) for key in ('error', 'msg', 'message', 'detail', 'title', 'problems')))


def create(provider, api_key, offer, onstart, *, device, label):
    try:
        _check_provider(provider)
        _require_label(label)
        if device not in cloud_gpu.CHAIN_DEVICES:
            raise ValueError('Ogiltig enhet.')
        if provider == 'vast':
            method, url = 'PUT', f'{cloud_gpu.VAST_API}/asks/{int(offer["id"])}/'
            body = cloud_gpu.vast_create_body(onstart, image=cloud_gpu.chain_image(device),
                                              disk_gb=cloud_gpu.CHAIN_DISK_GB, label=label)
        else:
            method, url = 'POST', f'{cloud_gpu.RUNPOD_API}/pods'
            body = cloud_gpu.runpod_create_body(offer['id'], onstart, device=device, label=label)
        json.dumps(body)
    except (KeyError, TypeError, ValueError) as error:
        raise NotSent(f'Beställningen var ogiltig och skickades inte ({type(error).__name__}).') from None
    try:
        reply = _call(provider, method, url, api_key, body, CREATE_TIMEOUT)
    except Refused:
        raise
    except Exception as error:
        if _never_sent(error):
            raise NotSent(f'Kunde inte ansluta till {provider}; beställningen skickades inte.') from None
        raise UnknownOutcome(f'Svaret på beställningen hos {provider} gick förlorat ({type(error).__name__}).') from None
    if reply.ok and isinstance(reply.body, dict):
        # An ID is kept even if the rest of the answer looks odd: a known server can be closed, a lost one cannot.
        instance_id = _clean_id(provider, reply.body.get('new_contract' if provider == 'vast' else 'id'))
        if instance_id is not None:
            _remember(provider, api_key, instance_id)
            cost = _decimal(offer.get('price') if provider == 'vast' else reply.body.get('costPerHr'))
            return instance_id, None if cost is None else float(cost)
    if _explicit_refusal(provider, reply):
        raise reply.error(provider, Refused, 'avvisade beställningen')
    raise reply.error(provider, UnknownOutcome, 'gav ett oklart svar på beställningen')


# --- Avstämning ---

def _list(provider, api_key):
    rows, token, tokens = {}, None, set()
    for _page in range(MAX_LIST_PAGES):
        if provider == 'vast':
            query = {'limit': LIST_PAGE, **({'after_token': token} if token else {})}
            url = f'{VAST_LIST_API}/instances/?{urlencode(query)}'
        else:
            url = f'{cloud_gpu.RUNPOD_API}/pods'
        reply = _read(provider, 'GET', url, api_key)
        page = reply.body
        if provider == 'vast':
            page = page.get('instances') if isinstance(page, dict) and page.get('success') is not False else None
        if reply.status != 200 or not isinstance(page, list):
            raise reply.error(provider, what='gav ingen giltig serverlista')
        for row in page:
            instance_id = _clean_id(provider, row.get('id')) if isinstance(row, dict) else None
            if instance_id is None:
                raise reply.error(provider, what='gav en trasig serverlista')
            rows[instance_id] = row
        if provider == 'runpod':        # REST v1 has no pages
            return rows
        if 'next_token' not in reply.body:
            total = reply.body.get('total_instances')
            if type(total) is int and total == len(rows):
                return rows
            raise reply.error(provider, what='gav en ofullständig serverlista')
        token = reply.body['next_token']
        if token is None or token == '':
            return rows
        if not isinstance(token, str) or token in tokens:
            break
        tokens.add(token)
    raise ProviderError(f'{provider}: serverlistan kunde inte läsas till slutet.')


def _label_of(provider, row):
    return row.get('label' if provider == 'vast' else 'name')


def discover(provider, api_key, label):
    _check_provider(provider)
    _require_label(label)
    found = [instance_id for instance_id, row in _list(provider, api_key).items() if _label_of(provider, row) == label]
    for instance_id in found:
        _remember(provider, api_key, instance_id)
    return found


def _show(provider, api_key, instance_id, *, timeout=READ_TIMEOUT):
    reply = _read(provider, 'GET', _instance_url(provider, instance_id), api_key, timeout=timeout)
    body = reply.body
    if reply.status == 404 and isinstance(body, dict):
        missing = 'pod not found' if provider == 'runpod' else 'no_such_instance'
        if body.get('error') == missing and all(
                _clean_id(provider, body[k]) == instance_id for k in ('id', 'instance_id') if k in body):
            return None
    elif reply.status == 200 and isinstance(body, dict) and body.get('success') is not False:
        if provider == 'vast' and 'instances' in body and body['instances'] in (None, [], {}):
            return None
        row = body.get('instances') if provider == 'vast' else body
        if isinstance(row, dict) and _clean_id(provider, row.get('id')) == instance_id:
            _remember(provider, api_key, instance_id)
            return row
    raise reply.error(provider, what='gav ingen säker serverstatus')


def verify(provider, api_key, raw_id, label):
    instance_id = _require_id(provider, raw_id)
    _require_label(label)
    row = _show(provider, api_key, instance_id)
    return row is not None and _label_of(provider, row) == label


def _decimal(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        return None
    if isinstance(value, str) and not re.fullmatch(r'[0-9]{1,9}(\.[0-9]{1,30})?', value):
        return None
    number = Decimal(str(value))
    return number if number.is_finite() and number > 0 else None


def rate(provider, instance):
    _check_provider(provider)
    return _decimal(instance.get('dph_total' if provider == 'vast' else 'costPerHr')) if isinstance(instance, dict) else None


# --- Borttagning ---

def _confirmed_removal(provider, reply, instance_id):
    if provider == 'runpod':
        return reply.status == 204
    body = reply.body
    return (reply.status == 200 and isinstance(body, dict) and body.get('success') is True
            and all(_clean_id('vast', body[key]) == instance_id for key in ('id', 'instance_id') if key in body))


def _is_gone(provider, api_key, instance_id):
    row = _show(provider, api_key, instance_id)
    if row is not None:
        return provider == 'runpod' and row.get('desiredStatus') == 'TERMINATED'
    return instance_id not in _list(provider, api_key)


def destroy(provider, api_key, raw_id, *, account_verified=False, expected_label=None):
    instance_id = _require_id(provider, raw_id)
    if expected_label is not None:
        # Never delete a recycled or foreign ID, even after restart with an old journal.
        row = instance_status(provider, api_key, instance_id, expected_label)
        if row is None:
            return account_verified and instance_id not in _list(provider, api_key)
    if not account_verified and not _was_seen(provider, api_key, instance_id):
        try:
            _show(provider, api_key, instance_id)       # remembers the server; must never hold up the removal itself
        except ProviderError:
            pass
    failure = None
    try:
        reply = _read(provider, 'DELETE', _instance_url(provider, instance_id), api_key)
        if _confirmed_removal(provider, reply, instance_id):
            return True
        if not reply.ok:
            failure = reply.error(provider, what='bekräftade inte borttagningen')
    except NotSent:
        raise
    except ProviderError as error:
        failure = error
    if failure is None or failure.status not in (401, 403, 429):
        if account_verified or _was_seen(provider, api_key, instance_id):
            try:
                if _is_gone(provider, api_key, instance_id):
                    return True
            except ProviderError as error:
                failure = failure or error
    if failure is not None:
        raise failure
    return False


def instance_status(provider, api_key, raw_id, label, *, timeout=READ_TIMEOUT):
    instance_id = _require_id(provider, raw_id)
    row = _show(provider, api_key, instance_id, timeout=timeout)
    if row is not None and _label_of(provider, row) != _require_label(label):
        raise ValueError('Serverns märkning stämmer inte med beställningen.')
    return row
