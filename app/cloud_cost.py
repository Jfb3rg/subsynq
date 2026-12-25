"""Local, user-editable cloud GPU estimates; no provider billing or rentals."""
import json
import math
import os
import re
from html import escape

from cloud_market import (REGION_GROUP_RANK, REGION_GROUPS, VRAM_BAND_LABELS, VRAM_BANDS, cloud_auto_models,
                          flag_emoji, normalize_vram_bands, review_model_label)
from i18n import t


DEFAULT_PROFILE = {
    'provider': 'vast', 'gpu': 'RTX 5060 Ti', 'mode': 'test',
    'compute_hourly': None, 'storage_hourly': None,
    'transfer_per_gb': None, 'max_minutes': 60, 'currency': 'USD', 'max_hourly': 1.0,
    # Where the offer picked in the list stands (two-letter country, Vast's machine number): the rental
    # tries that machine and then that country first. Empty = nearest region first.
    'country': '', 'machine_id': None,
    # The memory of the card picked in the list (GB): decides which Gemma models "auto" rents with it.
    'vram_gb': None,
}


def _price(value):
    if value is None or str(value).strip() == '':
        return None
    price = float(value)
    if not math.isfinite(price) or not 0 <= price <= 10000:
        raise ValueError('Pris måste vara mellan 0 och 10 000.')
    return price


def parse_profile(form, *, allow_legacy_currency=False):
    def field(name, default=''):
        return form.get(name, [default])[0]
    provider = field('provider')
    mode = field('mode')
    currency = field('currency')
    gpu = ' '.join(field('gpu').split())
    if provider not in ('vast', 'runpod') or mode not in ('test', 'permanent'):
        raise ValueError('Ogiltig molnprofil.')
    valid_currencies = ('USD', 'SEK', 'EUR') if allow_legacy_currency else ('USD',)
    if currency not in valid_currencies or not 1 <= len(gpu) <= 80:
        raise ValueError('Ogiltig valuta eller GPU-modell.')
    try:
        minutes = int(field('max_minutes'))
    except ValueError as error:
        raise ValueError('Ange ett helt antal minuter.') from error
    if not 1 <= minutes <= 10080:
        raise ValueError('Maximal tid måste vara 1–10 080 minuter.')
    max_hourly = _price(field('max_hourly'))
    if max_hourly is not None and max_hourly <= 0:
        raise ValueError('Högsta pris per timme måste vara större än 0 (eller tomt).')
    country = str(field('country') or '').strip().upper()
    if country and not re.fullmatch(r'[A-Z]{2}', country):
        raise ValueError('Ogiltigt land.')
    machine_id = None
    if country:      # a machine is only remembered together with its country
        raw_machine = str(field('machine_id') or '').strip()
        if raw_machine:
            try:
                machine_id = int(raw_machine)
            except ValueError as error:
                raise ValueError('Ogiltigt maskinnummer.') from error
            if not 0 < machine_id < 2 ** 53:
                raise ValueError('Ogiltigt maskinnummer.')
    raw_vram = str(field('vram_gb') or '').strip()
    vram_gb = None
    if raw_vram:
        try:
            vram_gb = round(float(raw_vram), 1)
        except ValueError as error:
            raise ValueError('Ogiltigt minne.') from error
        if not math.isfinite(vram_gb) or not 0 < vram_gb <= 2000:
            raise ValueError('Ogiltigt minne.')
    return {
        'provider': provider, 'gpu': gpu, 'mode': mode,
        'compute_hourly': _price(field('compute_hourly')),
        'storage_hourly': _price(field('storage_hourly')),
        'transfer_per_gb': _price(field('transfer_per_gb')),
        'max_minutes': minutes, 'currency': currency, 'max_hourly': max_hourly,
        'country': country, 'machine_id': machine_id, 'vram_gb': vram_gb,
    }


def load_profile(raw):
    try:
        payload = json.loads(raw) if raw else {}
        if not isinstance(payload, dict):
            raise ValueError()
        return parse_profile({key: [payload.get(key, value)] for key, value in
                              DEFAULT_PROFILE.items()}, allow_legacy_currency=True)
    except (ValueError, TypeError, KeyError):
        return dict(DEFAULT_PROFILE)


def _text(key, lang, **values):
    return escape(t(f'cc_{key}', lang).format(**values))


def _band_label(band, lang):
    return _text('band_over32', lang) if band == 'over32' else VRAM_BAND_LABELS[band]


def _market_error(message, lang):
    message = str(message)
    known = {'Leverantörens katalog nekade åtkomst.': 'error_access', 'Det gick inte att nå leverantören just nu.': 'error_network',
             'Leverantörens svar kunde inte läsas.': 'error_answer'}
    code = re.fullmatch(r'Leverantören svarade med felkod (\d+)\.', message)
    if message in known:
        return _text(known[message], lang)
    return _text('error_code', lang, code=code[1]) if code else escape(message)


def cloud_models_note(vram, lang='sv'):
    if not vram:
        return ''
    models = cloud_auto_models(vram)
    who = t('cc_who_both' if os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard' else 'cc_who_reviewer', lang)
    key = 'models_small' if not models else 'models_31b' if models[1] == 'gemma4:31b' else 'models_26b'
    return f'<p class="muted">{_text(key, lang, vram=f"{vram:g}", who=who, model=models[1] if models else "")}</p>'


def render_cloud_cost(profile, token, saved=False, lang='sv'):
    def text(key, **values):
        return _text(key, lang, **values)
    profile = load_profile(json.dumps(profile))
    legacy_currency = profile['currency'] != 'USD'
    def selected(field, value):
        return ' selected' if profile[field] == value else ''
    def value(field):
        if legacy_currency and field in ('compute_hourly', 'storage_hourly', 'transfer_per_gb'):
            return ''
        entry = profile[field]
        return '' if entry is None else escape(str(entry), quote=True)
    def amount_field(key, field, minimum='0', step='0.0001'):
        return (f'<label for="cloud-{key}">{text("field_" + key.replace("-", "_"))}</label>'
                f'<input id="cloud-{key}" name="{field}" type="number" min="{minimum}" max="10000" step="{step}" value="{value(field)}">')
    compute = profile['compute_hourly']
    storage = profile['storage_hourly']
    if legacy_currency:
        estimate = text('estimate_legacy', currency=profile['currency'])
    elif compute is None:
        estimate = text('estimate_missing')
    else:
        amount = (compute + (storage or 0)) * profile['max_minutes'] / 60
        estimate = text('estimate_with_storage' if storage is not None else 'estimate_without_storage',
                        minutes=profile['max_minutes'], amount=f'{amount:.2f}', currency=profile['currency'])
    saved_notice = f'<p class="success" role="status">✓ {text("saved")}</p>' if saved else ''
    vram = profile['vram_gb']
    country = profile['country']
    if country:
        machine = profile['machine_id']
        place = (
            '<p><label class="vram-choice"><input type="checkbox" name="country" '
            f'value="{escape(country, quote=True)}" checked> {text("place_first")} '
            f'<strong>{flag_emoji(country)} {escape(country)}</strong></label>'
            + (f'<input type="hidden" name="machine_id" value="{machine}">' if machine else '')
            + f'</p><p class="muted">{text("place_note")}</p>')
    else:
        place = f'<p class="muted">{text("place_none")}</p>'
    return (
        f'<div class="card"><h2>{text("title")}</h2><p class="muted">{text("intro")}</p>'
        f'{saved_notice}<form action="/cloud-cost" method="post" class="cloud-cost-form">'
        f'<input type="hidden" name="token" value="{escape(token, quote=True)}">'
        f'<input type="hidden" name="provider" value="{value("provider")}">'
        f'<input type="hidden" name="gpu" value="{value("gpu")}">'
        + (f'<input type="hidden" name="vram_gb" value="{vram:g}">' if vram else '') +
        f'<p>{text("plan_model")}: <strong>{escape(profile["provider"].title())} · {escape(profile["gpu"])}</strong>. {text("plan_note")}</p>'
        + place + cloud_models_note(vram, lang) +
        f'<label for="cloud-mode">{text("mode")}</label>'
        f'<select id="cloud-mode" name="mode"><option value="test"{selected("mode", "test")}>{text("mode_test")}</option>'
        f'<option value="permanent"{selected("mode", "permanent")}>{text("mode_permanent")}</option></select>'
        f'<p class="muted">{text("usd_only")}</p>'
        + amount_field('compute', 'compute_hourly') + amount_field('storage', 'storage_hourly')
        + amount_field('transfer', 'transfer_per_gb') + amount_field('max-hourly', 'max_hourly', '0.01', '0.01') +
        f'<p class="muted">{text("max_hourly_note")}</p>'
        f'<label for="cloud-minutes">{text("minutes")}</label>'
        f'<input id="cloud-minutes" name="max_minutes" type="number" min="1" max="10080" value="{value("max_minutes")}" aria-describedby="cloud-minutes-note">'
        f'<p class="muted" id="cloud-minutes-note">{text("minutes_note")}</p>'
        '<input type="hidden" name="currency" value="USD">'
        f'<button type="submit">{text("save")}</button></form>'
        f'<p><strong>{estimate}</strong></p>'
        f'<p class="muted">{text("footer")}</p></div>'
    )


def _offer_option(item, lang='sv'):
    flag = flag_emoji(item.get('country', ''))
    where = ' '.join(part for part in (flag, escape(item.get('location') or '')) if part)
    detail, reviewer = str(item.get('detail') or ''), review_model_label(item.get('vram_gb'))
    if lang == 'en':
        detail = detail.replace('lager okänt', 'stock unknown')
        reviewer = reviewer.replace('översättare och granskare', 'translator and reviewer').replace('granskare', 'reviewer')
    return (f'<option value="{escape(item["id"], quote=True)}">'
            f'{(where + " · ") if where else ""}{escape(item["gpu"])} · {item["price"]:.4f} {_text("per_hour", lang)}'
            f'{(" · " + escape(detail)) if detail else ""}{(" · " + escape(reviewer)) if reviewer else ""}</option>')


def _offer_options(offers, lang='sv'):
    if not any(item.get('region') for item in offers):
        return ''.join(_offer_option(item, lang) for item in offers), False
    labels = {key: _text('region_' + key.replace('-', '_'), lang) for key in [*(name for name, _label in REGION_GROUPS), 'unknown']}
    rank = dict(REGION_GROUP_RANK, unknown=len(REGION_GROUPS))
    groups = {}
    for item in sorted(offers, key=lambda offer: (rank[offer.get('region') or 'unknown'], offer['price'], offer['gpu'])):
        groups.setdefault(item.get('region') or 'unknown', []).append(item)
    return ''.join(f'<optgroup label="{labels[key]}">' + ''.join(_offer_option(item, lang) for item in items) + '</optgroup>'
                   for key, items in groups.items()), True


def render_cloud_market(provider, connected, result, token, notice='', gpu_query='', vram_bands=(), lang='sv'):
    def text(key, **values):
        return _text(key, lang, **values)
    vram_bands = normalize_vram_bands(vram_bands)
    vram_hidden = ''.join(f'<input type="hidden" name="vram" value="{band}">' for band in vram_bands)
    if provider not in ('vast', 'runpod'):
        provider = 'vast'
    label = 'Vast.ai' if provider == 'vast' else 'Runpod'
    key_url = ('https://console.vast.ai/manage-keys/' if provider == 'vast'
               else 'https://www.console.runpod.io/user/settings')
    notice_html = f'<p class="success" role="status">{escape(notice)}</p>' if notice else ''
    vast_current = ' aria-current="page"' if provider == 'vast' else ''
    runpod_current = ' aria-current="page"' if provider == 'runpod' else ''
    links = (
        '<p class="settings-subnav">'
        f'<a href="/settings/cloud?provider=vast"{vast_current}>Vast.ai</a>'
        ' · '
        f'<a href="/settings/cloud?provider=runpod"{runpod_current}>Runpod</a></p>'
    )
    key_form = (
        f'<form action="/cloud-key" method="post"><input type="hidden" name="token" value="{escape(token, quote=True)}">'
        f'<input type="hidden" name="provider" value="{provider}">'
        f'<label for="api-key">{text("key")}</label>'
        '<input id="api-key" name="api_key" type="password" autocomplete="off" required minlength="8" maxlength="512" '
        f'placeholder="{text("key_placeholder")}">'
        f'<button type="submit">{text("key_replace" if connected else "key_save")}</button></form>'
    )
    remove_form = (
        f'<form action="/cloud-key/remove" method="post" onsubmit="return confirm(\'{text("key_confirm", label=label)}\')">'
        f'<input type="hidden" name="token" value="{escape(token, quote=True)}">'
        f'<input type="hidden" name="provider" value="{provider}">'
        f'<button class="small-button danger" type="submit">{text("key_remove")}</button></form>'
    ) if connected else ''
    offers = result.get('offers') or []
    vram_boxes = ''.join(
        f'<label class="vram-choice"><input type="checkbox" name="vram" value="{key}"'
        f'{" checked" if key in vram_bands else ""}> '
        f'{_band_label(key, lang)}</label>' for key, _low, _high in VRAM_BANDS)
    name_search = (
        f'<label for="gpu-query">{text("search_model")}</label>'
        f'<input id="gpu-query" name="gpu_query" value="{escape(gpu_query, quote=True)}" '
        f'placeholder="{text("search_example")}" maxlength="80">'
    ) if provider == 'vast' else ''
    # ONE form and ONE button: it fetches fresh prices from the provider (POST /cloud-refresh). Ticking a size
    # needs no button: the script in index.html swaps the list below in place (no reload, no jump to the top).
    search = (
        '<form action="/cloud-refresh" method="post" class="vram-filter" id="cloud-search">'
        f'<input type="hidden" name="token" value="{escape(token, quote=True)}">'
        f'<input type="hidden" name="provider" value="{provider}">'
        + name_search +
        f'<fieldset><legend>{text("memory_legend")}</legend>' + vram_boxes + '</fieldset>'
        f'<button type="submit">{text("search" if provider == "vast" else "refresh")}</button></form>'
        f'<p class="muted">{text("memory_note")}'
        + (' ' + text('search_note') if provider == 'vast' else '')
        + '</p>'
    )
    chosen_text = ', '.join(_band_label(key, lang) for key in vram_bands)
    if result.get('error'):
        catalog_html = f'<p class="job-message">{_market_error(result["error"], lang)}</p>'
    elif offers:
        options, grouped = _offer_options(offers, lang)
        where_hint = f'<p class="muted">{text("where_note")}</p>' if grouped else ''
        catalog_html = (
            f'<p class="muted">{text("fetched", time=result.get("fetched_at") or "")} '
            + (text('only_sizes', sizes=chosen_text, count=len(offers)) + ' ' if vram_bands else '') + text('prices_change') + '</p>'
            f'<form action="/cloud-offer" method="post"><input type="hidden" name="token" value="{escape(token, quote=True)}">'
            f'<input type="hidden" name="provider" value="{provider}">'
            f'<input type="hidden" name="gpu_query" value="{escape(gpu_query, quote=True)}">{vram_hidden}'
            f'<label for="live-offer">{text("offer", label=label)}</label>'
            f'<select id="live-offer" name="offer_id">{options}</select>'
            f'<button type="submit">{text("offer_use")}</button></form>'
            + where_hint + f'<p class="muted">{text("offer_note")}</p>'
        )
    else:
        catalog_html = ('<p class="muted">' + (text('none_sizes', sizes=chosen_text) if vram_bands else text('none')) + '</p>')
    return (
        f'<div class="card"><h2>{text("market_title")}</h2>' + links + notice_html
        + f'<p class="muted">{text("market_intro")}</p>'
        + search + '<div id="cloud-results">' + catalog_html + '</div>'
        + f'<details><summary>{text("account")}</summary>'
        + f'<p><a href="{key_url}" target="_blank" rel="noopener noreferrer">{text("key_link", label=label)} ↗</a></p>'
        + f'<p>{text("key_for", label=label)}: <strong>{text("key_saved" if connected else "key_none")}</strong></p>'
        + key_form + remove_form + '</details></div>'
    )
