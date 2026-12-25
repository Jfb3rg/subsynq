"""Read-only marketplace catalog. No code path here can create a rental."""
import json
import math
import os
import re
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


PROVIDERS = {'vast': 'Vast.ai', 'runpod': 'Runpod'}
_cache = {}
_lock = threading.Lock()
_MAX_AGE = 300


def _credential_path(config):
    return Path(config) / 'cloud-api-keys.json'


def load_keys(config):
    try:
        data = json.loads(_credential_path(config).read_text(encoding='utf-8'))
        return {name: value for name, value in data.items()
                if name in PROVIDERS and isinstance(value, str) and value}
    except (OSError, ValueError, AttributeError):
        return {}


def _write_keys(path, keys):
    descriptor, temporary = tempfile.mkstemp(prefix='.cloud-api-keys-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as output:
            json.dump(keys, output)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def validate_key(provider, key):
    if provider not in PROVIDERS or not isinstance(key, str) or not 8 <= len(key) <= 512:
        raise ValueError('Ogiltig leverantör eller API-nyckel.')
    if any(ord(char) < 33 or ord(char) > 126 for char in key):
        raise ValueError('API-nyckeln får inte innehålla blanksteg eller kontrolltecken.')


def save_key(config, provider, key):
    validate_key(provider, key)
    path = _credential_path(config)
    keys = load_keys(config)
    keys[provider] = key
    _write_keys(path, keys)
    with _lock:
        for entry in list(_cache):
            if entry[0] == provider:
                del _cache[entry]


def remove_key(config, provider):
    if provider not in PROVIDERS:
        raise ValueError('Ogiltig leverantör.')
    path = _credential_path(config)
    keys = load_keys(config)
    keys.pop(provider, None)
    if keys:
        _write_keys(path, keys)
    else:
        path.unlink(missing_ok=True)
    with _lock:
        for entry in list(_cache):
            if entry[0] == provider:
                del _cache[entry]


def normalize_gpu_query(value):
    name = ' '.join(str(value).replace('_', ' ').strip().split())
    if name and not re.fullmatch(r'[A-Za-z0-9 -]{2,80}', name):
        raise ValueError('Sök med ett GPU-namn, till exempel RTX 5060 Ti.')
    if name.lower().startswith('rtx '):
        parts = name.split(' ')
        name = ' '.join('Ti' if part.lower() == 'ti' else
                        'RTX' if part.lower() == 'rtx' else part for part in parts)
    return name


# "auto" in the cloud-model settings picks the models from the rented card's VRAM. Only combinations that have run on
# real hardware are listed: (lowest VRAM in GiB, translation model, review model), largest first. The worker rents by
# these and the pages show them, so they live here.
# Measured 2026-10-15 on real German film trailers (see STATUS): with the 26B reviewer of the 24 GB class both films
# failed the final review; with the 31B reviewer (32 GB and up) both passed.
CLOUD_AUTO_MODEL_TIERS = (
    (31.0, 'gemma3:27b', 'gemma4:31b'),    # 32 GB card: ran on an RTX 5090, VRAM peak 29.8 of 31.8 GiB
    (23.0, 'gemma3:27b', 'gemma4:26b'),    # 24 GB card: ran on an RTX 4090, VRAM peak 23.2 of 24.0 GiB
)


def cloud_auto_models(vram_gb):
    """(translation, review) for a card with this much VRAM, or None when it only fits the usual models."""
    if isinstance(vram_gb, (int, float)) and not isinstance(vram_gb, bool):
        for lowest, translation, review in CLOUD_AUTO_MODEL_TIERS:
            if vram_gb >= lowest:
                return translation, review
    return None


def review_model_label(vram_gb):
    """Short text for the offer list: which reviewer the card gets under "auto"."""
    models = cloud_auto_models(vram_gb)
    who = 'översättare och granskare' if os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard' else 'granskare'
    return f'{who} {models[1].split(":")[1].upper()}' if models else ''


# Memory classes the market page can filter on, in MiB (what both providers
# report): a "16 GB" card is 16 or 20 GB, "24 GB" is 24 GB (a 23 GB card is
# near enough for the large Gemma models, see CLOUD_AUTO_MODEL_TIERS), "32 GB"
# is 32 GB, and "over 32 GB" is 40 GB and up.
VRAM_BANDS = (('16', 14848, 23552), ('24', 23552, 31744),
              ('32', 31744, 33280), ('over32', 33280, None))
VRAM_BAND_LABELS = {'16': '16 GB', '24': '24 GB', '32': '32 GB', 'over32': 'över 32 GB'}


def normalize_vram_bands(values):
    """The known classes in canonical order; anything else is ignored."""
    wanted = {str(value).strip() for value in (values or ())}
    return tuple(key for key, _low, _high in VRAM_BANDS if key in wanted)


def vram_request_range(bands):
    """Widest MiB range covering every chosen class, as (low, high or None)."""
    chosen = [(low, high) for key, low, high in VRAM_BANDS if key in bands]
    if not chosen:
        return None
    return (min(low for low, _high in chosen),
            None if any(high is None for _low, high in chosen) else max(high for _low, high in chosen))


def vram_matches(offer, bands):
    if not bands:
        return True
    megabytes = offer.get('vram_mb')
    if not isinstance(megabytes, (int, float)):
        return False
    return any(low <= megabytes and (high is None or megabytes < high)
               for key, low, high in VRAM_BANDS if key in bands)


# Where a rented server stands. Servers closer to Sweden answer faster and, in
# practice, the hosts in Europe and North America have been the dependable ones,
# so the market page lists Europe first, then the USA and Canada, then the rest.
EUROPE_CODES = frozenset((
    'SE NO DK FI IS EE LV LT PL DE NL BE LU GB IE FR CH AT CZ SK HU SI HR RS BA ME MK AL XK BG RO GR MT CY IT ES PT '
    'UA MD AD MC LI SM').split())
NORTH_AMERICA_CODES = frozenset(('US', 'CA'))
REGION_GROUPS = (('europe', 'Europa (närmast Sverige)'), ('north-america', 'USA och Kanada'),
                 ('world', 'Övriga världen'))
REGION_GROUP_RANK = {key: rank for rank, (key, _label) in enumerate(REGION_GROUPS)}


def country_from_geolocation(value):
    """Two-letter country code from Vast's "Texas, US" / "Norway, NO" text, else ''."""
    match = re.search(r'(?:^|,)\s*([A-Z]{2})\s*$', value) if isinstance(value, str) else None
    return match.group(1) if match else ''


def flag_emoji(country):
    if not re.fullmatch(r'[A-Z]{2}', country or ''):
        return ''
    return ''.join(chr(0x1F1E6 + ord(letter) - ord('A')) for letter in country)


def region_group(country):
    if country in EUROPE_CODES:
        return 'europe'
    if country in NORTH_AMERICA_CODES:
        return 'north-america'
    return 'world'


def order_offers_for_rental(offers, max_hourly, prefer_country='', prefer_machine=None):
    """Offers a rental may pick from: nothing above the user's price limit; the machine and then the
    country the user picked in the list first (the plan remembers them), then nearest region first
    (Europe, then the USA and Canada, then the rest), cheapest first within each group.
    Offers without a region (Runpod, CPU) keep their price order. Never reorders beyond the limit."""
    allowed = [offer for offer in offers
               if max_hourly is None or offer.get('price') is None or offer['price'] <= max_hourly]
    unknown = len(REGION_GROUPS)
    floor = min((_ranking_cost(offer) for offer in allowed), default=0)

    def wanted_country(offer):
        # A country is a preference, not worth a rental that costs much more than the cheapest one (traffic prices differ 40 times).
        # Only offers that carry a whole-job estimate are held to it; the others keep the country wish as before.
        if not prefer_country or offer.get('country') != prefer_country:
            return False
        if not isinstance(offer.get('estimated_job_cost'), (int, float)):
            return True
        return offer['estimated_job_cost'] <= floor * 1.5 + .05

    return sorted(allowed, key=lambda offer: (
        0 if prefer_machine is not None and offer.get('machine_id') == prefer_machine else 1,
        0 if wanted_country(offer) else 1,
        REGION_GROUP_RANK.get(offer.get('region'), unknown),
        _ranking_cost(offer)))


def _ranking_cost(offer):
    """What a rental is ranked by within a region: the estimated cost of a whole job where the offer carries it (a GPU
    chain rental: hour price plus download traffic), otherwise the hour price."""
    if isinstance(offer.get('estimated_job_cost'), (int, float)):
        return offer['estimated_job_cost']
    return offer['price'] if isinstance(offer.get('price'), (int, float)) else float('inf')


def _read_json(request):
    with urlopen(request, timeout=10) as response:
        return json.load(response)


# What a whole-chain GPU rental really costs: Vast bills the hour AND every gigabyte the server downloads, and the chain downloads
# a lot (Gemma 27B and 26B ~35 GB, Whisper v3 and v2 ~6 GB, Qwen ~5 GB, torch and other packages ~5 GB, Ollama ~1.5 GB: ~55 GB).
# The price per gigabyte differs 40 times between hosts (0.0007 to 0.027 USD/GB, offers 2026-10-18), so a host that looks cheap by the
# hour could cost 0.9 USD per job instead of 0.2 (measured on two Tamil jobs: 0.87 USD each, hourly price alone said 0.06-0.12).
CHAIN_JOB_HOURS = .5
CHAIN_DOWNLOAD_GB = 55
DEFAULT_DOWNLOAD_COST_PER_GB = .01      # a host that does not say what its traffic costs is assumed to be in the middle


def estimated_job_cost(price, download_cost_per_gb, *, hours=CHAIN_JOB_HOURS, download_gb=CHAIN_DOWNLOAD_GB):
    """USD for one whole-chain job on a host: the hour price for the hours plus the download traffic."""
    per_gb = DEFAULT_DOWNLOAD_COST_PER_GB if download_cost_per_gb is None else download_cost_per_gb
    return round(float(price) * hours + float(per_gb) * download_gb, 2)


def _price(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and 0 <= number <= 10000 else None


def normalize_vast(payload):
    offers = payload.get('offers') if isinstance(payload, dict) else None
    if not isinstance(offers, list):
        raise ValueError('Vast.ai skickade inget giltigt erbjudandesvar.')
    result = []
    for offer in offers:
        if not isinstance(offer, dict):
            continue
        offer_id, gpu, price = offer.get('id'), offer.get('gpu_name'), _price(offer.get('dph_total'))
        if not isinstance(offer_id, int) or not isinstance(gpu, str) or not 1 <= len(gpu) <= 80 or price is None:
            continue
        if offer.get('rentable') is False or offer.get('rented') is True or offer.get('num_gpus', 1) != 1:
            continue
        vram = offer.get('gpu_ram')
        known = isinstance(vram, (int, float)) and vram > 0
        location = offer.get('geolocation')
        location = location.strip()[:60] if isinstance(location, str) else ''
        country = country_from_geolocation(location)
        machine = offer.get('machine_id')
        traffic = _price(offer.get('inet_down_cost'))
        result.append({'id': str(offer_id), 'gpu': gpu, 'price': price, 'download_cost_per_gb': traffic,
                       'machine_id': machine if isinstance(machine, int) and not isinstance(machine, bool) else None,
                       'vram_gb': round(vram / 1024, 1) if known else None,
                       'vram_mb': vram if known else None,
                       'location': location, 'country': country,
                       'region': region_group(country) if country else '',
                       'detail': f"{offer.get('gpu_ram', 0) / 1024:.0f} GB VRAM" if isinstance(offer.get('gpu_ram'), (int, float)) else ''})
    return sorted(result, key=lambda item: (item['price'], item['gpu']))


# Lowest hardware a whole-chain CPU rental must have. Vast reports cpu_ram as 0
# for CPU-only offers, so memory cannot be filtered here; the rented service
# measures its own limit and refuses to start jobs if it is too small.
CPU_MIN_CORES = 16
CPU_MIN_DISK_GB = 80
CPU_MIN_DOWNLOAD_MBPS = 300
CPU_MIN_RELIABILITY = 0.95


def normalize_vast_cpu(payload):
    offers = payload.get('offers') if isinstance(payload, dict) else None
    if not isinstance(offers, list):
        raise ValueError('Vast.ai skickade inget giltigt erbjudandesvar.')
    result = []
    for offer in offers:
        if not isinstance(offer, dict):
            continue
        offer_id, price = offer.get('id'), _price(offer.get('dph_total'))
        cores, disk = offer.get('cpu_cores_effective'), offer.get('disk_space')
        if not isinstance(offer_id, int) or price is None or offer.get('num_gpus') != 0:
            continue
        if offer.get('rentable') is False or offer.get('rented') is True:
            continue
        if not isinstance(cores, (int, float)) or cores < CPU_MIN_CORES:
            continue
        if not isinstance(disk, (int, float)) or disk < CPU_MIN_DISK_GB:
            continue
        if (offer.get('inet_down') or 0) < CPU_MIN_DOWNLOAD_MBPS:
            continue
        if (offer.get('reliability') or 0) < CPU_MIN_RELIABILITY:
            continue
        name = str(offer.get('cpu_name') or 'CPU').strip()[:60]
        result.append({'id': str(offer_id), 'gpu': 'CPU', 'price': price,
                       'detail': f'{name} · {cores:g} kärnor · {disk:.0f} GB disk'})
    return sorted(result, key=lambda item: (item['price'], item['id']))


def fetch_cpu_offers(provider, key='', reader=_read_json):
    """Cheapest CPU-only Vast.ai offers that meet the minimum above."""
    if provider != 'vast':
        raise ValueError('Moln-CPU stöds bara hos Vast.ai.')
    query = {'limit': 300, 'type': 'on-demand', 'verified': {'eq': True},
             'rentable': {'eq': True}, 'rented': {'eq': False},
             'num_gpus': {'eq': 0}, 'cpu_cores_effective': {'gte': CPU_MIN_CORES},
             'disk_space': {'gte': CPU_MIN_DISK_GB}, 'order': [['dph_total', 'asc']]}
    headers = {'Content-Type': 'application/json', 'User-Agent': 'SubSynq/0.8.153'}
    if key:
        headers['Authorization'] = f'Bearer {key}'
    request = Request('https://console.vast.ai/api/v0/bundles/',
                      data=json.dumps(query).encode('utf-8'), headers=headers, method='POST')
    return normalize_vast_cpu(reader(request))


# A whole-chain GPU rental downloads ~40 GB onto the host, so the host's network decides how
# long the start takes (a measured Vast start spent 31 minutes just installing on a cheap host).
# Hosts are therefore chosen on download speed, not only on price: first >= 500 Mbit/s, then
# >= 300. Whatever GPU model the user picked (RTX 5060 Ti, 3090, 4090, ...) is kept; only the
# host changes. If no host of that model qualifies nothing is rented.
CHAIN_GPU_DOWNLOAD_TIERS = (500, 300)
CHAIN_GPU_MIN_RELIABILITY = 0.95
CHAIN_GPU_MIN_DISK_GB = 80


def fetch_vast_chain_gpu_offers(key, gpu_query, reader=_read_json):
    """Vast.ai offers of ONE GPU model for a whole-chain rental, cheapest first, restricted
    to hosts with a fast network (see CHAIN_GPU_DOWNLOAD_TIERS)."""
    gpu = normalize_gpu_query(gpu_query)
    if not gpu:
        raise ValueError('Ange en GPU-modell, till exempel RTX 3090.')
    headers = {'Content-Type': 'application/json', 'User-Agent': 'SubSynq/0.8.175'}
    if key:
        headers['Authorization'] = f'Bearer {key}'
    for min_download in CHAIN_GPU_DOWNLOAD_TIERS:
        query = {'limit': 400, 'type': 'on-demand', 'verified': {'eq': True},
                 'rentable': {'eq': True}, 'rented': {'eq': False}, 'num_gpus': {'eq': 1},
                 'gpu_name': {'eq': gpu}, 'inet_down': {'gte': min_download},
                 'reliability': {'gte': CHAIN_GPU_MIN_RELIABILITY},
                 'disk_space': {'gte': CHAIN_GPU_MIN_DISK_GB}, 'order': [['dph_total', 'asc']]}
        request = Request('https://console.vast.ai/api/v0/bundles/',
                          data=json.dumps(query).encode('utf-8'), headers=headers, method='POST')
        payload = reader(request)
        offers = payload.get('offers') if isinstance(payload, dict) else None
        if not isinstance(offers, list):
            raise ValueError('Vast.ai skickade inget giltigt erbjudandesvar.')
        # The filters are enforced here as well, never trusted to the server alone.
        good = [offer for offer in offers if isinstance(offer, dict)
                and (offer.get('inet_down') or 0) >= min_download
                and (offer.get('reliability') or 0) >= CHAIN_GPU_MIN_RELIABILITY
                and (offer.get('disk_space') or 0) >= CHAIN_GPU_MIN_DISK_GB]
        result = normalize_vast({'offers': good})
        speeds = {str(offer.get('id')): offer for offer in good}
        for item in result:
            raw = speeds.get(item['id']) or {}
            item['estimated_job_cost'] = estimated_job_cost(item['price'], item.get('download_cost_per_gb'))
            item['detail'] = (f"{item['detail']} · ner {int(raw.get('inet_down') or 0)} Mbit/s"
                              f" · tillförl. {raw.get('reliability', 0):.2f}"
                              f" · ca {item['estimated_job_cost']:.2f} USD per jobb"
                              + (f" · {item['location']}" if item.get('location') else ''))
            # Lets a rental that turned out slow skip the same machine's other offers.
            item['machine_id'] = raw.get('machine_id')
        if result:
            return result
    return []


def normalize_runpod(payload):
    if not isinstance(payload, dict) or payload.get('errors'):
        raise ValueError('Runpod avvisade katalogfrågan.')
    types = payload.get('data', {}).get('gpuTypes')
    if not isinstance(types, list):
        raise ValueError('Runpod skickade inget giltigt GPU-svar.')
    result = []
    for gpu in types:
        if not isinstance(gpu, dict):
            continue
        price_info = gpu.get('lowestPrice') or {}
        price = _price(price_info.get('uninterruptablePrice'))
        if price is None or price_info.get('stockStatus') not in ('High', 'Medium', 'Low'):
            continue
        available = price_info.get('availableGpuCounts')
        if isinstance(available, list) and 1 not in available:
            continue
        gpu_id = gpu.get('id')
        if not isinstance(gpu_id, str) or not gpu_id:
            continue
        display_name = gpu.get('displayName') or gpu_id
        if not isinstance(display_name, str) or not 1 <= len(display_name) <= 80:
            continue
        memory = gpu.get('memoryInGb')
        result.append({'id': gpu_id, 'gpu': display_name, 'price': price,
                       'vram_mb': memory * 1024 if isinstance(memory, (int, float)) and memory > 0 else None,
                       'detail': f"{gpu.get('memoryInGb')} GB VRAM · {price_info.get('stockStatus') or 'lager okänt'}"})
    return sorted(result, key=lambda item: (item['price'], item['gpu']))


# Runpod has no RTX 5060 Ti; a whole-chain GPU rental takes the cheapest
# in-stock NVIDIA card with enough VRAM for Gemma 12B (the gateway re-checks
# the real VRAM and refuses to start jobs on less). CPU pods are priced only
# when created, so the CPU "offer" is a fixed flavor and the price is read
# from the pod afterwards.
RUNPOD_MIN_VRAM_GB = 16
RUNPOD_CPU_FLAVOR = 'cpu3m'
RUNPOD_CPU_VCPUS = 8
RUNPOD_CHAIN_QUERY = ('query { gpuTypes { id displayName memoryInGb secureCloud '
                      'lowestPrice(input: {gpuCount: 1}) { stockStatus uninterruptablePrice '
                      'availableGpuCounts } } }')


def normalize_runpod_chain_gpus(payload):
    if not isinstance(payload, dict) or payload.get('errors'):
        raise ValueError('Runpod avvisade katalogfrågan.')
    types = payload.get('data', {}).get('gpuTypes')
    if not isinstance(types, list):
        raise ValueError('Runpod skickade inget giltigt GPU-svar.')
    result = []
    for gpu in types:
        if not isinstance(gpu, dict):
            continue
        gpu_id, memory = gpu.get('id'), gpu.get('memoryInGb')
        price_info = gpu.get('lowestPrice') or {}
        price = _price(price_info.get('uninterruptablePrice'))
        if not isinstance(gpu_id, str) or not gpu_id.startswith('NVIDIA ') or len(gpu_id) > 80:
            continue
        if not isinstance(memory, (int, float)) or memory < RUNPOD_MIN_VRAM_GB:
            continue
        if gpu.get('secureCloud') is not True or price is None:
            continue
        if price_info.get('stockStatus') not in ('High', 'Medium', 'Low'):
            continue
        counts = price_info.get('availableGpuCounts')
        if isinstance(counts, list) and 1 not in counts:
            continue
        name = str(gpu.get('displayName') or gpu_id)[:60]
        result.append({'id': gpu_id, 'gpu': name, 'price': price, 'vram_gb': float(memory),
                       'detail': f'{memory:g} GB VRAM · Secure Cloud'})
    return sorted(result, key=lambda item: (item['price'], item['gpu']))


def fetch_runpod_chain_offers(key, mode, reader=_read_json):
    """Offers for a whole-chain Runpod rental on 'cpu' or 'cuda'."""
    if mode == 'cpu':
        return [{'id': RUNPOD_CPU_FLAVOR, 'gpu': 'CPU', 'price': None,
                 'detail': f'{RUNPOD_CPU_FLAVOR} · {RUNPOD_CPU_VCPUS} vCPU · priset visas efter start'}]
    if mode != 'cuda':
        raise ValueError('Ogiltigt körsätt.')
    request = Request('https://api.runpod.io/graphql',
                      data=json.dumps({'query': RUNPOD_CHAIN_QUERY}).encode('utf-8'),
                      headers={'Content-Type': 'application/json', 'User-Agent': 'SubSynq/0.8.158',
                               'Authorization': f'Bearer {key}'}, method='POST')
    return normalize_runpod_chain_gpus(reader(request))


def fetch_offers(provider, key='', reader=_read_json, gpu_query='', vram_bands=()):
    vram_bands = normalize_vram_bands(vram_bands)
    offers = _fetch_offers(provider, key, reader, gpu_query, vram_bands)
    return [offer for offer in offers if vram_matches(offer, vram_bands)]


def _fetch_offers(provider, key, reader, gpu_query, vram_bands):
    if provider == 'vast':
        query = {'limit': 1000, 'type': 'on-demand', 'verified': {'eq': True},
                 'rentable': {'eq': True}, 'rented': {'eq': False},
                 'num_gpus': {'eq': 1}, 'order': [['dph_total', 'asc']]}
        if gpu_query:
            query['gpu_name'] = {'eq': normalize_gpu_query(gpu_query)}
        # Ask Vast for the chosen sizes so the 1000 cheapest offers are not
        # all small cards; the exact classes are enforced again in fetch_offers.
        span = vram_request_range(vram_bands)
        if span:
            query['gpu_ram'] = {'gte': span[0]} if span[1] is None else {'gte': span[0], 'lt': span[1]}
        headers = {'Content-Type': 'application/json', 'User-Agent': 'SubSynq/0.8.87'}
        if key:
            headers['Authorization'] = f'Bearer {key}'
        request = Request('https://console.vast.ai/api/v0/bundles/',
                          data=json.dumps(query).encode('utf-8'),
                          headers=headers,
                          method='POST')
        return normalize_vast(reader(request))
    if provider == 'runpod':
        query = ('query { gpuTypes { id displayName memoryInGb '
                 'lowestPrice(input: {gpuCount: 1}) { stockStatus uninterruptablePrice availableGpuCounts } } }')
        url = 'https://api.runpod.io/graphql'
        if key:
            url += '?api_key=' + quote(key, safe='')
        request = Request(url,
                          data=json.dumps({'query': query}).encode('utf-8'),
                          headers={'Content-Type': 'application/json',
                                   'User-Agent': 'SubSynq/0.8.87'}, method='POST')
        return normalize_runpod(reader(request))
    raise ValueError('Ogiltig leverantör.')


def catalog(config, provider, *, force=False, gpu_query='', vram_bands=()):
    gpu_query = normalize_gpu_query(gpu_query) if provider == 'vast' else ''
    vram_bands = normalize_vram_bands(vram_bands)
    now = time.monotonic()
    cache_key = (provider, gpu_query, vram_bands)
    with _lock:
        cached = _cache.get(cache_key)
        if not force and cached and now - cached['at'] < _MAX_AGE:
            return cached['result']
    try:
        offers = fetch_offers(provider, gpu_query=gpu_query, vram_bands=vram_bands)
        result = {'offers': offers, 'fetched_at': datetime.now(timezone.utc).isoformat(), 'error': None}
    except HTTPError as error:
        message = ('Leverantörens katalog nekade åtkomst.' if error.code in (401, 403)
                   else f'Leverantören svarade med felkod {error.code}.')
        result = {'offers': [], 'fetched_at': None, 'error': message}
    except (URLError, TimeoutError, OSError):
        result = {'offers': [], 'fetched_at': None, 'error': 'Det gick inte att nå leverantören just nu.'}
    except (ValueError, TypeError, KeyError):
        result = {'offers': [], 'fetched_at': None, 'error': 'Leverantörens svar kunde inte läsas.'}
    with _lock:
        _cache[cache_key] = {'at': now, 'result': result}
    return result
