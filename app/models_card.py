"""Model catalogue, storage actions and download status on the Models page."""
import json
import os
from datetime import datetime, timezone
from html import escape
import re

from i18n import t
from model_manager import read_only_models

STALE_SECONDS = 15 * 60


def load_status(config):
    try:
        from model_status import load
        status = load(config)
    except (ImportError, OSError, ValueError, TypeError, KeyError, AttributeError):
        return None
    if not isinstance(status, dict) or not isinstance(status.get('models'), list) or any(not isinstance(m, dict) for m in status['models']):
        return None
    if status.get('status_error') and not status['models']:
        # Nothing to show per model (missing or unreadable inventory): the public form stays as before, None, so the page says no status is available,
        # /api/models serves {} and no caller can mistake it for a list of usable models.
        return None
    return status


def _availability(model, status=None):
    from model_availability import decide
    return decide(model, status if isinstance(status, dict) else {}, 'cpu')


def _read_only(status=None):
    # Either source saying read-only locks the storage controls; neither can unlock what the other locks.
    return read_only_models() or bool(isinstance(status, dict) and status.get('read_only'))


def _blocked(model, status=None):
    from model_availability import UNKNOWN, UNSUPPORTED
    return _availability(model, status) in (UNKNOWN, UNSUPPORTED)


def needs_banner(status):
    return bool(status) and status.get("state") in ("downloading", "error")


def _age_seconds(status, now=None):
    try:
        stamp = datetime.fromisoformat(status["updated_at"])
    except (KeyError, ValueError, TypeError):
        return 0
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return ((now or datetime.now(timezone.utc)) - stamp).total_seconds()


def _state_text(model, lang):
    if model.get("status_unknown"):
        return t("models_state_unknown", lang)
    if model.get("inactive") and model.get("state") in ("present", "pending"):
        disk = t("models_on_disk" if model["state"] == "present" else "models_off_disk", lang)
        return (t("models_state_paused", lang) + " · " if model.get("paused") else "") + disk
    if model.get("paused") and not model.get("inactive"):
        return t("models_state_paused", lang)
    state = model.get("state")
    if state == "present":
        return t("models_state_present", lang)
    if state == "downloading":
        percent = model.get("percent")
        detail = model.get("detail") or ""
        return " · ".join(part for part in (f"{percent} %" if percent is not None else "", detail) if part) \
            or t("models_state_downloading", lang)
    if state == "error":
        return f"{t('models_state_error', lang)}: {model.get('detail') or ''}".rstrip(": ")
    return t("models_state_pending", lang)


def render_models_banner(status, lang="sv", now=None):
    if not needs_banner(status):
        return ""
    wanted = [m for m in status.get("models", []) if _wanted(m)]
    models = [m for m in wanted if m.get("state") != "present"]
    if not models and status.get("models"):
        return ""
    missing_gb = sum(m.get("size_gb", 0) for m in models)
    error = status.get("state") == "error"
    rows = []
    for model in models:
        percent = model.get("percent")
        width = max(0, min(100, percent or 0))
        colour = "var(--dg)" if model.get("state") == "error" else "var(--ac)"
        rows.append(
            f"<div class='model-progress' data-model='{escape(str(model.get('id', '')), quote=True)}'>"
            f"<strong>{escape(str(model.get('label', '')))}</strong>"
            f"<div class='meter-track'><div class='meter-fill' data-model-fill "
            f"style='width:{int(width)}%;background:{colour};'></div></div>"
            f"<span data-model-state>{escape(_state_text(model, lang))}</span></div>")
    stale = _age_seconds(status, now) > STALE_SECONDS
    notes = ""
    message = str(status.get("message") or "")
    repeated = any(m.get("detail") and m["detail"] in message for m in models)
    if message and (not rows or (error and not repeated)):
        notes += f"<p class='{'error' if error else 'muted'}'>{escape(str(status['message']))}</p>"
    if error:
        notes += f"<p class='muted'>{escape(t('models_retry', lang))}</p>"
    if stale:
        notes += f"<p class='error'>{escape(t('models_stale', lang))}</p>"
    title = t("models_title_error" if error else "models_title_downloading", lang)
    attributes = " ".join(
        f"data-t-{key}='{escape(t('models_state_' + key, lang), quote=True)}'"
        for key in ("present", "pending", "downloading", "error"))
    return (
        f"<div class='card models-card' data-models-card data-state='{escape(str(status.get('state')), quote=True)}' "
        f"{attributes}><h2>{escape(title)} · "
        f"{escape(t('models_count', lang).format(done=len(wanted) - len(models), total=len(wanted)))}</h2>"
        f"<p class='muted'>{escape(t('models_intro', lang).format(gb=round(missing_gb)))}</p>"
        f"{''.join(rows)}{notes}</div>")


_REQUEST_NOTICE = {"fetch": "models_fetch_requested", "pack": "models_pack_saved", "1": "models_remove_requested", "remove": "models_remove_requested",
                   "update": "models_update_requested", "check": "models_check_requested"}


def _version_text(model, lang):
    update = model.get("update") or ""
    if update == "available":
        return f"<span class='subtitle-status update'>{escape(t('models_version_available', lang))}</span>"
    if update == "current":
        return escape(t("models_version_current", lang))
    return f"<span class='muted'>{escape(t('models_version_unknown', lang))}</span>"


_PIPELINE_FUNCTIONS = {
    'whisper-large-v3': (0, 0, 'models_function_map'),
    'silero-vad': (0, 1, 'models_function_specialist_vad'),
    'parakeet-english-v2': (1, 0, 'models_function_english'),
    'whisper-kb-swedish': (1, 1, 'models_function_swedish'),
    'whisper-nb-norwegian': (1, 2, 'models_function_norwegian'),
    'whisper-french': (1, 3, 'models_function_french'),
    'whisper-german': (1, 4, 'models_function_german'),
    'whisper-spanish': (1, 5, 'models_function_spanish'),
    'kotoba-japanese': (1, 6, 'models_function_japanese'),
    'whisper-danish': (1, 7, 'models_function_danish'),
    'whisper-russian': (1, 8, 'models_function_russian'),
    'qwen3-tamil': (1, 9, 'models_function_tamil'),
    'whisper-hindi': (1, 10, 'models_function_hindi'),
    'sensevoice-chinese': (1, 11, 'models_function_chinese'),
    'whisper-italian': (1, 12, 'models_function_italian'),
    'ctc-spanish-mx': (1, 5.5, 'models_function_spanish_mx'),
    'ctc-tamil-aligner': (2, 1, 'models_function_tamil_aligner'),
    'qwen3-aligner': (2, 0, 'models_function_aligner'),
    'whisper-large-v2': (4, 0, 'models_function_second_reader'),
    'qwen3-asr': (0, 2, 'models_function_language_check'),
    'voxlingua107-lid': (0, 3, 'models_function_third_language_check'),
    'mrx-dialogue-check': (0, 4, 'models_function_music_check'),
    'translategemma-candidate': (6, 1, 'models_function_inactive'),
    'translategemma-translation': (6, 1, 'models_function_inactive'),
    'gemma-review': (3, 0, 'models_function_judge'),
}
_PIPELINE_GROUPS = ('audio', 'asr', 'timing', 'translation', 'review', 'other', 'inactive')
_PIPELINE_GROUP_HEADINGS = {'translation': 'models_group_translation_review'}


def _standard_group_heading(name):
    return _PIPELINE_GROUP_HEADINGS.get(name, 'models_group_' + name)


def _standard_function(model):
    if model.get('inactive'):
        return (6, 1, 'models_function_inactive')
    if model.get('inactive') is False and model.get('id') in ('translategemma-candidate', 'translategemma-translation'):
        return (3, 0, 'models_function_translate') if model.get('role') == 'translation' else (4, 3, 'models_function_candidate')
    if model.get('id') in _PIPELINE_FUNCTIONS:
        return _PIPELINE_FUNCTIONS[model['id']]
    return {'translation': (3, 0, 'models_function_translate'),
            'review': (4, 0, 'models_function_judge'),
            'candidate': (4, 3, 'models_function_candidate'),
            'alternative': (3, 1, 'models_function_alternative')}.get(
                model.get('role'), (5, 0, 'models_function_unknown'))


def _pause_button(model, token, lang, status=None):
    from model_availability import UNKNOWN, UNSUPPORTED
    state = _availability(model, status)
    if not model.get("id") or state == UNSUPPORTED:
        return ""
    # With an unknown status only the safe direction is offered: pausing never lets a model run, resuming could.
    resume = model.get("paused") is True and state != UNKNOWN
    value = "0" if resume else "1"
    label = t("models_resume" if resume else "models_pause", lang)
    return ("<form action='/models/pause' method='post' style='display:inline'>"
            f"<input type='hidden' name='token' value='{escape(token,quote=True)}'>"
            f"<input type='hidden' name='id' value='{escape(str(model['id']),quote=True)}'>"
            f"<input type='hidden' name='paused' value='{value}'>"
            f"<button class='small-button' type='submit'>{escape(label)}</button></form>")


def _locked_button(label, lang, danger=False):
    """Render a preview without a submit action, even when JavaScript is unavailable."""
    style = "danger " if danger else ""
    hint = escape(t("models_read_only", lang), quote=True)
    return (f"<button type='button' class='{style}small-button model-locked' disabled "
            f"title='{hint}' aria-describedby='model-lock-note'>{escape(t(label, lang))}</button>")


def _language_switch(model, token, lang, pack, status=None):
    if not model.get("optional") or not model.get("language"):
        return ""
    fields = (f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
              f"<input type='hidden' name='language' value='{escape(str(model['language']), quote=True)}'>")
    if any(_blocked(m, status) for m in [model, *pack]):
        # The whole pack is switched and removed together, so one uncertain member locks it (the row says why). Only the safe direction stays:
        # switching the language off keeps every file and never lets a model run; nothing is switched on, fetched or removed.
        return _pack_off_form(fields, lang)
    enabled = model.get("pack_enabled", model.get("enabled"))
    installed = [m for m in pack if m.get("state") == "present"]
    form = "<form action='/models/pack' method='post'>" + fields
    locked = _read_only(status)
    if not enabled:
        missing = [m for m in pack if m not in installed]
        confirm = ""
        if missing and not locked:
            gb = round(sum(float(m.get('size_gb') or 0) for m in missing), 1)
            prompt = escape(t("models_pack_enable_confirm", lang).format(gb=gb), quote=True)
            confirm = f' onclick="return confirm(this.dataset.prompt)" data-prompt="{prompt}"'
        label = t("models_download" if missing else "models_activate", lang)
        switch = (form + "<input type='hidden' name='enabled' value='1'>"
                  f"<button class='small-button' type='submit'{confirm}>{escape(label)}</button></form>")
        if missing and locked:
            switch = _locked_button("models_download", lang)
        if model not in installed:
            return switch
        return switch + _disk_button(model, token, lang, status)

    form += "<input type='hidden' name='enabled' value='0'>"
    if not installed:
        return form + f"<button type='submit' class='small-button'>{escape(t('models_pack_disable', lang))}</button></form>"
    names = "".join(f"<li>{escape(str(m.get('label', m.get('name', ''))))}</li>" for m in pack)
    keys = "".join(f"<input type='hidden' name='remove' value='{escape(str(m.get('kind', '')) + '|' + str(m.get('name', '')), quote=True)}'>"
                   for m in pack)
    title = escape(t("models_remove_pack", lang))
    if locked:
        remove = _locked_button("models_pack_remove", lang, danger=True)
        remove += f"<p class='model-lock-note'>{escape(t('models_read_only', lang))}</p>"
    else:
        remove = (form + keys + "<button class='small-button danger' name='confirm' value='remove' type='submit'>"
                  f"{escape(t('models_pack_remove', lang))}</button></form>")
    return (f"<button type='button' class='small-button mremove' data-remove-pack>{escape(t('models_remove', lang))}</button>"
            f"<dialog class='pack-dialog' aria-label='{title}'><h3>{title}</h3><ul>{names}</ul>"
            f"<p>{escape(t('models_remove_explain', lang))}</p>"
            f"<form method='dialog'><button class='small-button' autofocus>{escape(t('models_cancel', lang))}</button></form>"
            + form + f"<button class='small-button' type='submit'>{escape(t('models_keep', lang))}</button></form>"
            + remove + "</dialog>")


def _pack_off_form(fields, lang):
    return ("<form action='/models/pack' method='post'>" + fields + "<input type='hidden' name='enabled' value='0'>"
            f"<button type='submit' class='small-button'>{escape(t('models_pack_disable', lang))}</button></form>")


def _storage_action(model, token, lang, status=None):
    # Older, static inventories have no inactive field. Use their display group for previews only.
    preview = _read_only(status) and _standard_function(model)[2] == "models_function_inactive"
    if not (model.get("inactive") or preview) or model.get("state") not in ("present", "pending", "error"):
        return ""
    return _disk_button(model, token, lang, status)


def _disk_button(model, token, lang, status=None):
    if _blocked(model, status):
        return ""
    remove = model["state"] == "present"
    if _read_only(status):
        return _locked_button("models_pack_remove" if remove else "models_fetch", lang, danger=remove)
    action, field = ("remove", "key") if remove else ("update", "fetch")
    key = escape(model.get("kind", "") + "|" + model.get("name", ""), quote=True)
    label = t("models_pack_remove" if remove else "models_fetch", lang)
    confirm = t("models_remove_confirm" if remove else "models_fetch_confirm", lang)
    style = "danger small-button" if remove else "small-button"
    return (f"<form action='/models/{action}' method='post' style='display:inline'>"
            f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
            f"<input type='hidden' name='{field}' value='{key}'>"
            f"<button type='submit' class='{style}' onclick=\"return confirm('{escape(confirm, quote=True)}')\">"
            f"{escape(label)}</button></form>")


def _actions(model, token, lang, models, status=None):
    pack = [m for m in models if m.get('optional') and m.get('language') == model.get('language')]
    blocked = ''
    if _blocked(model, status) or (model.get('optional') and any(_blocked(m, status) for m in pack)):
        blocked = f"<small class='muted model-blocked'>{escape(t('models_actions_blocked', lang))}</small>"
    return (f"<div class='mactions'>{_pause_button(model, token, lang, status)}{_language_switch(model, token, lang, pack, status)}"
            f"{_storage_action(model, token, lang, status)}{blocked}</div>")


def _disk_text(model, lang):
    state = model.get("state")
    if state == "present":
        return t("models_on_disk", lang)
    if state == "downloading":
        percent = model.get("percent")
        return t("models_state_downloading", lang) + (f" {percent} %" if percent is not None else "")
    if state == "error":
        return t("models_download_error", lang)
    if state in ("pending", "missing", "absent"):
        return t("models_off_disk", lang)
    return ""


def _row_state(model, lang, status=None):
    from model_availability import READY, INSTALLING, PAUSED, UNKNOWN, UNSUPPORTED
    state = _availability(model, status)
    disk = _disk_text(model, lang)
    if state == READY:
        return t("models_state_present", lang)
    if state == INSTALLING:
        if _read_only(status) and model.get("state") != "downloading":
            return " · ".join(p for p in (t("models_reason_read_only_missing", lang), disk) if p)
        return _state_text(model, lang)
    if state == UNKNOWN:
        parts = [t("models_state_unknown", lang)]
    elif state == UNSUPPORTED:
        parts = [t("models_reason_unsupported", lang)]
    else:
        parts = [t("models_state_paused", lang)] if state == PAUSED else []
        if model.get("optional") and not model.get("pack_enabled", model.get("enabled")):
            parts.append(t("models_pack_off_disk" if model.get("state") == "present" else "models_pack_off", lang))
            disk = ""                   # the pack text already says whether the files are on the disk
        elif model.get("inactive"):
            if state != PAUSED:         # a paused inactive model keeps its function column and group as the role reason
                parts.append(t("models_reason_inactive", lang))
        elif not parts:
            parts.append(t("models_reason_disabled", lang))
    return " · ".join(p for p in (*parts, disk) if p)


def _model_table_body(models, lang, standard, token="", status=None):
    ordered = sorted(models, key=lambda model: _standard_function(model)[:2]) if standard else models
    rows, previous_group = [], None
    for model in ordered:
        if standard:
            group, _, function = _standard_function(model)
            if group != previous_group:
                if previous_group is not None:
                    rows.append('</tbody>')
                rows.append("<tbody><tr><th scope='rowgroup' colspan='5'>" +
                            escape(t(_standard_group_heading(_PIPELINE_GROUPS[group]), lang)) + '</th></tr>')
                previous_group = group
            purpose = t(function, lang)
        else:
            purpose = str(model.get('used_by', ''))
        rows.append(
            f"<tr><td>{escape(str(model.get('label', '')))}<br><small class='muted'>{escape(str(model.get('name', '')))}</small></td>"
            f"<td class='muted' data-tags='{_filters(model, status)}'>{escape(purpose)}</td>"
            f"<td>{escape(str(model.get('size_gb', '')))} GB</td><td data-model-state>{escape(_row_state(model, lang, status))}</td>"
            f"<td>{_version_text(model, lang)}{_actions(model, token, lang, models, status) if standard else ''}</td></tr>")
    body = ''.join(rows)
    return body + '</tbody>' if standard and models else '<tbody>' + body + '</tbody>'


def model_group(model):
    name = str(model.get("name", "")).lower()
    role = str(model.get("role", ""))
    if role == "review" or name.startswith("gemma4"):
        return "review"
    if role in ("translation", "candidate") or name.startswith(("gemma", "translategemma")):
        return "translation"
    if model.get("kind") in ("faster-whisper", "hf", "hf-files") or "whisper" in name or "qwen" in name:
        return "audio"
    return "other"


def _wanted(model):
    # A pause stops inference only. Storage still follows the worker's pack selection.
    return not model.get('inactive') and (not model.get('optional') or model.get('pack_enabled', model.get('enabled', True)))


def _filters(model, status=None):
    from model_availability import READY, INSTALLING, PAUSED, UNKNOWN, UNSUPPORTED
    state = _availability(model, status)
    tags = []
    if model.get('state') == 'present':
        tags.append('installed')
    if state == PAUSED:
        tags.append('paused')
    if state not in (READY, INSTALLING):
        tags.append('unavailable')
    if state in (UNKNOWN, UNSUPPORTED) or (state == INSTALLING and _read_only(status) and model.get('state') != 'downloading') \
            or (_wanted(model) and model.get('state') in ('error', 'pending', 'downloading')):
        tags.append('attention')
    return ' '.join(tags)


_FILTERS = ('all', 'installed', 'paused', 'unavailable', 'attention')


def _toolbar(lang):
    search = escape(t('models_search', lang), quote=True)
    filters = ''.join(
        f"<button type='button' data-filter='{key}' aria-pressed='{'true' if key == 'all' else 'false'}'>"
        f"{escape(t('models_' + key, lang))}</button>"
        for key in _FILTERS)
    return ("<div class='model-tools' data-model-tools>"
            f"<input type='search' aria-label='{search}' placeholder='{search}' autocomplete='off'>"
            f"<div class='model-tabs'>{filters}</div></div>"
            f"<p data-model-empty hidden>{escape(t('models_empty', lang))}</p>")


def _model_card(model, models, lang, standard, token, status=None):
    from model_availability import READY, INSTALLING, PAUSED, UNKNOWN, UNSUPPORTED
    label = escape(str(model.get('label', '')))
    language = escape(str(model.get('language', '')).upper()).replace('/', '/<wbr>')
    icon = language or ("<svg viewBox='0 0 24 24' width='20' height='20' fill='none' stroke='currentColor' "
                        "stroke-linecap='round' stroke-width='2'><path d='M4 10v4m4-8v12m4-15v18m4-14v10m4-7v4'/></svg>")
    purpose = t(_standard_function(model)[2], lang) if standard else str(model.get('used_by', ''))
    state = model.get('state')
    decided = _availability(model, status)
    text = _row_state(model, lang, status)          # the same words as the table row: cards and table never disagree
    tone = 'idle'
    if decided in (UNKNOWN, UNSUPPORTED):
        tone = 'error'
    elif decided == PAUSED:
        tone = 'paused'
    elif decided == READY:
        tone = 'ready'
    elif decided == INSTALLING:
        if state == 'error':
            tone, text = 'error', t('models_download_error', lang)
        elif state == 'downloading':
            tone, text = 'loading', t('models_state_downloading', lang)
    detail = escape(str(model.get('detail') or '')) if state == 'error' else ''
    version = _version_text(model, lang)
    actions = _actions(model, token, lang, models, status) if standard else ''
    size_gb = float(model.get('size_gb') or 0)
    size = f'{size_gb * 1000:g} MB' if size_gb < 1 else f'{size_gb:.3g} GB'
    if lang == 'sv':
        size = size.replace('.', ',')
    return ("<div class='mcard'>"
            f"<span class='msymbol' aria-hidden='true' data-tags='{_filters(model, status)}'>{icon}</span>"
            f"<details class='mname'><summary>{label}</summary>"
            f"<small class='muted'>{escape(str(model.get('name', '')))}</small> · {version}"
            f"<div class='error'>{detail}</div></details>"
            f"<span class='mpurpose'>{escape(purpose)}</span>"
            f"<span class='msize'>{size}</span>"
            f"<span class='mstate {tone}'>{escape(text)}</span>{actions}</div>")



def render_model_groups(models, lang="sv", standard=None, token="", status=None):
    if standard is None:
        standard = os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard'
    if standard:
        order = tuple((_standard_group_heading(name), name) for name in _PIPELINE_GROUPS)
        key_of = lambda model: _PIPELINE_GROUPS[_standard_function(model)[0]]
        members = sorted(models, key=lambda model: _standard_function(model)[:2])
    else:
        order = tuple(('models_group_' + name, name) for name in ("audio", "translation", "review", "other"))
        key_of = model_group
        members = list(models)
    groups = {name: [] for _label, name in order}
    for m in members:
        groups[key_of(m)].append(m)
    blocks = []
    for label_key, name in order:
        if not groups[name]:
            continue
        cards = "".join(_model_card(m, members, lang, standard, token, status) for m in groups[name])
        blocks.append(f"<div class='mgroup'><h3>{escape(t(label_key, lang))}</h3><div class='mgrid'>{cards}</div></div>")
    return f"<div class='model-groups'>{''.join(blocks)}</div>" if blocks else ""


def render_storage_summary(lang="sv"):
    from model_storage import used_bytes
    size=used_bytes()
    if size is None:
        value=escape(t('models_storage_unavailable',lang))
    else:
        number=f"{size/1_000_000_000:,.1f}".replace(',', ' ')
        if lang=='sv':number=number.replace('.',',')
        value=number+" <span>GB</span>"
    return ("<aside class='model-storage' aria-label='"+escape(t('models_storage_heading',lang),quote=True)+"'>"
            "<span class='model-storage-label'>"+escape(t('models_storage_heading',lang))+"</span>"
            "<strong class='model-storage-value'>"+value+"</strong>"
            "<span class='model-storage-note'>"+escape(t('models_storage_note',lang))+"</span></aside>")


def render_models_page(status, token, lang="sv", requested=""):
    """Settings > Models: what SubSynq uses, newer versions, and old models that can be removed.

    Nothing here happens by itself: updating and removing both need an explicit click.
    """
    if requested is True:
        requested = "1"
    heading = ("<div class='models-heading'>"
               f"<h2>{escape(t('models_page_heading', lang))}</h2>"+render_storage_summary(lang)+"</div>")
    if not status:
        return (f"<div class='card'>{heading}<p class='muted'>{escape(t('models_page_no_status', lang))}</p></div>")
    status_problem = _status_problem(status, lang)
    if status.get('status_error') and not status.get('models'):
        return (f"<div class='card'>{heading}{status_problem}"
                f"<p class='muted'>{escape(t('models_page_no_status', lang))}</p></div>")
    standard = os.getenv('SUBSYNQ_PIPELINE', 'standard') == 'standard'
    models = list(status.get("models", [])) if standard else [m for m in status.get("models", []) if not m.get("optional")]
    # Older saved catalogues may still contain the original experiment label.
    models = [dict(m, label=t("models_translation_label", lang))
              if m.get("id") == "translategemma-translation" and m.get("name") == "translategemma:12b"
              and re.fullmatch(r"TranslateGemma 12B \(\w+\.\d+ översättning\)", str(m.get("label", "")))
              else m for m in models]
    rows = _model_table_body(models, lang, standard, token, status)
    groups_html = render_model_groups(models, lang, standard, token, status)
    errors = status_problem + "".join(f"<p class='error'>{escape(t('models_catalogue_error', lang).format(error=e))}</p>"
                                      for e in status.get("catalogue_errors", []))
    notices = ""
    if requested in _REQUEST_NOTICE:
        notices += f"<p class='success' role='status'>{escape(t(_REQUEST_NOTICE[requested], lang))}</p>"
    if status.get("notice"):
        notices += f"<p class='success' role='status'>{escape(str(status['notice']))}</p>"
    footer = render_models_banner(status, lang)
    snapshot = escape(json.dumps(status_snapshot(status), separators=(',', ':'), ensure_ascii=False), quote=True)
    fields = escape(json.dumps(SNAPSHOT_FIELDS, separators=(',', ':')), quote=True)
    locked = _read_only(status)
    lock_note = (f"<p class='model-lock-note' id='model-lock-note'>{escape(t('models_read_only', lang))}</p>"
                 if locked else "")
    listed = (
        f"<div class='card model-library' data-model-library='{snapshot}' data-model-fields='{fields}'>{heading}"
        f"<details class='model-about'><summary>{escape(t('models_about', lang))}</summary>"
        f"<p class='muted'>{escape(t('models_standard_intro' if standard else 'models_page_intro', lang))}</p>"
        f"<p class='muted'>{escape(t('models_page_source', lang).format(path=status.get('source') or '–'))}</p>"
        f"</details>{lock_note}{errors}{notices}{_toolbar(lang)}"
        f"{groups_html}"
        f"<table class='models-table'><thead><tr><th>{escape(t('models_col_model', lang))}</th><th>{escape(t('models_col_function' if standard else 'models_col_used_by', lang))}"
        f"</th><th>{escape(t('models_col_size', lang))}</th><th>{escape(t('models_col_state', lang))}</th>"
        f"<th>{escape(t('models_col_version', lang))}</th></tr></thead>"
        f"{rows}</table></div>")

    # --- newer versions (never offered for a model whose status cannot be confirmed: an update replaces its files)
    available = [m for m in models if m.get("update") == "available" and not _blocked(m, status)]
    checked = status.get("update_checked_at") or ""
    token_field = f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
    check_form = ("<form action='/models/update' method='post' style='display:inline'>" + token_field
                  + "<input type='hidden' name='check' value='1'>"
                  f"<button type='submit' class='small-button'>{escape(t('models_check_button', lang))}</button></form>")
    if locked:
        check_form = _locked_button("models_check_button", lang)
    head = (f"<div class='card'><details class='model-about'><summary>{escape(t('models_update_heading', lang))}</summary>"
            f"<p class='muted'>{escape(t('models_update_intro', lang))}</p></details>"
            f"<p class='muted'>{escape(t('models_update_checked', lang).format(when=checked.replace('T', ' ')[:16] or t('models_update_never', lang)))}"
            f" {check_form}</p>")
    if not available:
        update = head + (f"<p class='muted'>{escape(t('models_update_none', lang))}</p>" if checked else "") + "</div>"
    else:
        boxes = "".join(
            f"<tr><td><input type='checkbox' name='key' value='{escape(str(m.get('kind', '')) + '|' + str(m.get('name', '')), quote=True)}' "
            f"aria-label='{escape(str(m.get('label', '')), quote=True)}'></td>"
            f"<td>{escape(str(m.get('label', '')))}<br><small class='muted'>{escape(str(m.get('name', '')))}</small></td>"
            f"<td class='muted'>{escape(str(m.get('installed', '')))} → {escape(str(m.get('latest', '')))}</td></tr>"
            for m in available)
        confirm = escape(t("models_update_confirm", lang), quote=True)
        ollama_note = (f"<p class='muted'>{escape(t('models_update_ollama_note', lang))}</p>"
                       if any(m.get("kind") == "ollama" for m in available) else "")
        update = (head + "<form action='/models/update' method='post'>" + token_field
                  + f"<table><tbody>{boxes}</tbody></table>{ollama_note}"
                  f"<p><button type='submit' class='small-button' onclick=\"return confirm('{confirm}')\">"
                  f"{escape(t('models_update_button', lang))}</button></p></form></div>")

    # --- old models
    obsolete = status.get("obsolete", [])
    if not obsolete:
        old = (f"<div class='card'><h2>{escape(t('models_obsolete_heading', lang))}</h2>"
               f"<p class='muted'>{escape(t('models_obsolete_none', lang))}</p></div>")
    else:
        gb = sum(float(m.get("size_gb", 0)) for m in obsolete)
        boxes = "".join(
            f"<tr><td><input type='checkbox' name='key' value='{escape(str(m.get('key', '')), quote=True)}' "
            f"aria-label='{escape(str(m.get('label', '')), quote=True)}'></td>"
            f"<td>{escape(str(m.get('label', '')))}<br><small class='muted'>{escape(str(m.get('name', '')))}</small></td>"
            f"<td>{escape(str(m.get('size_gb', '')))} GB</td></tr>" for m in obsolete)
        confirm = escape(t("models_remove_confirm", lang), quote=True)
        old = (f"<div class='card'><h2>{escape(t('models_obsolete_heading', lang))}</h2>"
               f"<p class='muted'>{escape(t('models_obsolete_intro', lang).format(gb=round(gb, 1)))}</p>"
               "<form action='/models/remove' method='post'>" + token_field
               + f"<table><tbody>{boxes}</tbody></table>"
               f"<p><button type='submit' class='danger small-button' onclick=\"return confirm('{confirm}')\">"
               f"{escape(t('models_remove_button', lang))}</button></p></form></div>")
    if locked or status.get("status_error"):
        # Keep all sections visible without providing any live storage controls (read-only storage, or a status that cannot be read).
        update = f"<fieldset class='model-preview' disabled>{update}</fieldset>"
        old = f"<fieldset class='model-preview' disabled>{old}</fieldset>"
    return listed + ('' if standard else render_language_packs(status, token, lang)) + update + old + footer


# What the page shows depends on these fields; the page script compares the same list from /api/models and reloads when any of them changes.
SNAPSHOT_FIELDS = ("id", "state", "update", "paused", "enabled", "pack_enabled", "inactive", "status_unknown", "unsupported")


def status_snapshot(status):
    status = status if isinstance(status, dict) else {}
    models = status.get("models") if isinstance(status.get("models"), list) else []
    return [status.get("state"), status.get("notice"), status.get("status_error"), status.get("read_only"),
            [[m.get(key) for key in SNAPSHOT_FIELDS] if isinstance(m, dict) else None for m in models]]


def _status_problem(status, lang):
    from model_availability import UNKNOWN
    if status.get("status_error"):
        causes = [t(key, lang) for flag, key in (("pause_error", "models_status_error_pauses"), ("packs_error", "models_status_error_packs"))
                  if status.get(flag)]
        return f"<p class='error' role='alert'>{escape(' '.join([*causes, t('models_status_error', lang)]))}</p>"
    html = ""
    unknown = sum(1 for m in status.get("models") or [] if isinstance(m, dict) and _availability(m, status) == UNKNOWN)
    if unknown:
        html += f"<p class='error' role='alert'>{escape(t('models_status_unknown_rows', lang).format(count=unknown))}</p>"
    missing = [str(name) for name in status.get("missing_ids") or [] if name]
    if missing:
        html += f"<p class='error'>{escape(t('models_status_missing', lang).format(names=', '.join(missing)))}</p>"
    return html


_LANGUAGE_NAMES = {
    "sv": {"sv": "Svenska", "en": "Swedish"}, "no": {"sv": "Norska", "en": "Norwegian"}, "en": {"sv": "Engelska", "en": "English"},
    "fr": {"sv": "Franska", "en": "French"}, "de": {"sv": "Tyska", "en": "German"}, "es": {"sv": "Spanska", "en": "Spanish"},
    "ja": {"sv": "Japanska", "en": "Japanese"}, "da": {"sv": "Danska", "en": "Danish"}, "ru": {"sv": "Ryska", "en": "Russian"},
    "ta": {"sv": "Tamil", "en": "Tamil"}, "hi": {"sv": "Hindi", "en": "Hindi"}, "zh/yue": {"sv": "Kinesiska (mandarin och kantonesiska)", "en": "Chinese (Mandarin and Cantonese)"},
}


def language_groups(status):
    groups = {}
    for model in (status or {}).get("models", []) or []:
        if isinstance(model, dict) and model.get("optional"):
            groups.setdefault(str(model.get("language", "")), []).append(model)
    return list(groups.items())


def render_language_packs(status, token, lang="sv"):
    groups = language_groups(status)
    if not groups:
        return ""
    token_field = f"<input type='hidden' name='token' value='{escape(token, quote=True)}'>"
    blocks = []
    locked = _read_only(status)
    for language, models in groups:
        size = round(sum(float(m.get("size_gb") or 0) for m in models), 1)
        # The pack switch itself; `enabled` is also false while a model is paused, and a pause is not a switched-off pack.
        enabled = all(m.get("pack_enabled", m.get("enabled")) for m in models)
        on_disk = [m for m in models if m.get("state") == "present"]
        name = _LANGUAGE_NAMES.get(language, {}).get(lang) or language
        listing = "".join(f"<li>{escape(str(m.get('label', '')))} <small class='muted'>{escape(str(m.get('name', '')))} · "
                          f"{escape(str(m.get('size_gb', '')))} GB</small></li>" for m in models)
        if any(_blocked(m, status) for m in models):
            # Neither switched nor removed on an uncertain basis; the local disk stays visible.
            state = t("models_state_unknown", lang) + (" · " + t("models_on_disk", lang) if on_disk else "")
            blocks.append(f"<div class='language-pack' style='padding:12px 0;border-top:1px solid var(--bd)'>"
                          f"<strong>{escape(name)}</strong> <small class='muted'>{escape(str(size))} GB · <span data-pack-state>{escape(state)}</span></small>"
                          f"<ul class='muted' style='margin:4px 0 10px;padding-left:18px'>{listing}</ul>"
                          f"<p class='muted'>{escape(t('models_actions_blocked', lang))}</p>"
                          + _pack_off_form(token_field + f"<input type='hidden' name='language' value='{escape(language, quote=True)}'>", lang)
                          + "</div>")
            continue
        if enabled:
            state = (_state_text(models[0], lang) if len(models) == 1 else
                     _state_text(next((m for m in models if m.get("state") != "present"), models[0]), lang))
            toggle, button = "0", f"<button type='submit' class='small-button'>{escape(t('models_pack_disable', lang))}</button>"
        else:
            state = t("models_pack_off_disk", lang) if on_disk else t("models_pack_off", lang)
            confirm = escape(t("models_pack_enable_confirm", lang).format(gb=size), quote=True)
            toggle, button = "1", (f"<button type='submit' class='small-button' onclick=\"return confirm('{confirm}')\">"
                                   f"{escape(t('models_pack_enable', lang))}</button>")
        switch = ("<form action='/models/pack' method='post' style='display:inline'>" + token_field
                  + f"<input type='hidden' name='language' value='{escape(language, quote=True)}'>"
                  f"<input type='hidden' name='enabled' value='{toggle}'>{button}</form>")
        remove = ""
        if not enabled and on_disk:
            confirm = escape(t("models_remove_confirm", lang), quote=True)
            keys = "".join(f"<input type='hidden' name='key' value='{escape(str(m.get('kind', '')) + '|' + str(m.get('name', '')), quote=True)}'>" for m in on_disk)
            remove = ("<form action='/models/remove' method='post' style='display:inline'>" + token_field + keys
                      + f"<button type='submit' class='danger small-button' onclick=\"return confirm('{confirm}')\">"
                      f"{escape(t('models_pack_remove', lang))}</button></form>")
        if locked and not enabled:
            if len(on_disk) < len(models):
                switch = _locked_button("models_pack_enable", lang)
            if on_disk:
                remove = _locked_button("models_pack_remove", lang, danger=True)

        blocks.append(f"<div class='language-pack' style='padding:12px 0;border-top:1px solid var(--bd)'>"
                      f"<strong>{escape(name)}</strong> <small class='muted'>{escape(str(size))} GB · <span data-pack-state>{escape(state)}</span></small>"
                      f"<ul class='muted' style='margin:4px 0 10px;padding-left:18px'>{listing}</ul>"
                      f"<div style='display:flex;flex-wrap:wrap;gap:8px'>{switch}{remove}</div></div>")
    return (f"<div class='card'><h2>{escape(t('models_packs_heading', lang))}</h2>"
            f"<p class='muted'>{escape(t('models_packs_intro', lang))}</p>{''.join(blocks)}</div>")
