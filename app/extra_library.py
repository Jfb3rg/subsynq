"""Shared library presentation using only the library snapshot and existing job information."""
import hashlib
import json
import re
from collections import Counter
from html import escape
from pathlib import Path
from i18n import t
from library import is_image_subtitle
from presentation import format_file_size, format_bit_rate


STYLE = Path(__file__).with_name('extra.css').read_text(encoding='utf-8')
SCRIPT = Path(__file__).with_name('extra.js').read_text(encoding='utf-8')
for _module in ('extra_views', 'artwork', 'extra_visible', 'series_browser'):
    SCRIPT = SCRIPT.replace('// ' + _module, Path(__file__).with_name(_module + '.js').read_text(encoding='utf-8'))
FILTERS = ('all', 'missing', 'available', 'working')
SORTS = ('name', 'size', 'language', 'resolution', 'status', 'added')


def remember_additions(items, previous, now_ms):
    """Preserve first discovery per path. An old scan without a timestamp remains undated."""
    previous_dates = {m['path']: m.get('extra_added_ms') for m in previous if m.get('kind') in ('media', 'movie', 'episode')}
    for item in items:
        if item.get('kind') not in ('media', 'movie', 'episode'):
            continue
        stamp = previous_dates.get(item['path'], now_ms)
        if stamp is not None:
            item['extra_added_ms'] = stamp


def overview(counts, current, lang, kind='media'):
    icons = {
        'all': 'M3 5h18v14H3z M7 5v14 M17 5v14 M3 10h4 M3 14h4 M17 10h4 M17 14h4',
        'missing': 'M12 3a9 9 0 1 1 0 18 9 9 0 1 1 0-18 M12 8v5 M12 16v.2',
        'available': 'M12 3a9 9 0 1 1 0 18 9 9 0 1 1 0-18 M8 12l3 3 5-6',
        'working': 'M12 3a9 9 0 1 1 0 18 9 9 0 1 1 0-18 M12 7v5l3 2',
    }
    links = []
    for key in FILTERS:
        href = f'/library?kind={kind}' + ('' if key == 'all' else '&amp;show=' + key)
        active = " aria-current='page'" if key == current else ""
        links.append(f"<a href='{href}' class='extra-stat {key}'{active}>"
                     f"<svg viewBox='0 0 24 24' aria-hidden='true'><path d='{icons[key]}'/></svg>"
                     f"<span>{escape(t('extra_' + key, lang))}</span><strong>{counts[key]}</strong></a>")
    return (f"<nav class='extra-stats' aria-label='{escape(t('filter_label', lang))}'>"
            + ''.join(links) + "</nav>")


def sort_controls(lang, has_legacy, kind='media'):
    label = escape(t('extra_sort', lang))
    sorts = ('episode', *SORTS) if kind == 'episode' else SORTS
    options = ''.join(f"<option value='{key}'>{escape(t('extra_sort_' + key, lang))}</option>" for key in sorts)
    note = (f"<small data-extra-date-note hidden>{escape(t('extra_old_dates', lang))}</small>"
            if has_legacy else "")
    return (f"<div class='extra-sort'><label>{label} <select data-extra-sort>{options}</select></label>"
            f"<button type='button' data-extra-direction data-asc='{escape(t('extra_asc', lang))}' "
            f"data-desc='{escape(t('extra_desc', lang))}' aria-label='{label}'>↑</button></div>{note}")


# Display common track tags in a consistent short form. Keep unknown codes visible.
_AUDIO = {code: short for short, codes in {
    'SV': 'swe', 'EN': 'eng', 'NO': 'nor nob nno', 'DA': 'dan', 'FI': 'fin', 'IS': 'ice isl',
    'DE': 'deu ger', 'FR': 'fra fre', 'IT': 'ita', 'ES': 'spa', 'PT': 'por', 'NL': 'nld dut',
    'JA': 'jpn', 'KO': 'kor', 'ZH': 'zho chi', 'HI': 'hin', 'TA': 'tam', 'PL': 'pol',
    'RU': 'rus', 'UK': 'ukr', 'AR': 'ara', 'TR': 'tur',
}.items() for code in codes.split()}


# Only strip an anchored sequence of well-known release tags. Dots in ordinary names
# (e.g. WALL.E) and numbers in the title aren't sufficient evidence by themselves.
_RELEASE = re.compile(
    r'(?:[ ._-]+(?:2160p|1080[pi]|720p|480p|4320p|4k|8k|uhd|web[ ._-]?dl|webrip|'
    r'bluray|bdrip|remux|[hx]\.?26[45]|hevc|avc|av1|hdr10\+?|hdr|sdr|dolby[ ._-]?vision|'
    r'dovi|atmos|truehd|dts(?:-hd)?|aac|ac3|eac3|ddp|10bit))+$', re.I)
_YEAR = re.compile(r'^(.*?)[ ._-]+[\[(]?((?:19|20)\d{2})[\])]?$')


def display_title(name):
    stem = Path(name).stem
    clean = _RELEASE.sub('', stem)
    if clean == stem:
        return stem
    year = _YEAR.fullmatch(clean)
    title = year[1] if year else clean
    if len(title.strip()) < 3 or not any(c.isalpha() for c in title):
        return stem
    title = re.sub(r'[._ ]+', ' ', title).strip()
    return f'{title} ({year[2]})' if year else title


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]


def media_key(path):
    return _digest(path)


def category(item):
    """Only explicit release tags and folder names count. No title-only guesses."""
    path = Path(item['path'])
    stem = _RELEASE.sub('', path.stem)
    tags = ('extras', 'bonus', 'featurette', 'featurettes', 'interview', 'interviews',
            'deleted scenes', 'behind the scenes', 'bloopers', 'extramaterial', 'making of')
    folder = path.parent.name.casefold().replace('-', ' ').replace('_', ' ')
    if folder in ('trailer', 'trailers', 'teasers') or re.search(
            r'(?:^|[ ._\[-])(?:trailer|teaser)(?:[ ._-]*\d+)?[\]]?$', stem, re.I):
        return 'trailers'
    if folder in tags or re.search(
            r'(?:^|[ ._\[-])(?:extras?|bonus|featurette|interview|deleted[ ._-]scenes|behind[ ._-]the[ ._-]scenes|bloopers|making[ ._-]of)(?:[ ._-]*\d+)?[\]]?$', stem, re.I):
        return 'bonus'
    if folder in ('versions', 'versioner') or re.search(
            r"(?:^|[ ._\[-])(?:director['’]?s[ ._-]cut|extended(?:[ ._-](?:edition|cut))?|theatrical[ ._-]cut|alternate[ ._-]cut|unrated|version[ ._-]*\d+)[\]]?$", stem, re.I):
        return 'versions'
    return 'other'


def row_revision(item, title, job, ignore):
    return _digest((item, title, job, ignore))


def snapshot(items, jobs, ignore_existing, show, active, needs_text):
    """Use one classification for initial HTML and subsequent updates, independent of title."""
    counts = dict.fromkeys(FILTERS, 0)
    counts['all'] = len(items)
    titles = [display_title(m['name']) for m in items]
    duplicates = Counter(title.casefold() for title in titles)
    visible = []
    for item, title in zip(items, titles):
        job = jobs.get(item['path']) or {}
        if job.get('status') in active:
            group = 'working'
        else:
            group = 'missing' if needs_text(item, ignore_existing) else 'available'
        counts[group] += 1
        if show not in ('all', group):
            continue
        if duplicates[title.casefold()] > 1:
            title = item['name']
        visible.append(dict(item, _title=title, _id=media_key(item['path']),
                            _rev=row_revision(item, title, job, ignore_existing)))
    # This measures actual coverage even if the user requests recreation of embedded text.
    coverage = sum(not needs_text(m, False) for m in items)
    return counts, coverage, visible


def view_controls(lang, compact):
    def label(key):
        return escape(t('extra_' + key, lang))

    return (f"<div class='view-line'><div class='view-switch'>"
            f"<button type='button' data-layout-mode='list' aria-pressed='true'>"
            f"<svg viewBox='0 0 16 16' aria-hidden='true'><path d='M1 3h14M1 8h14M1 13h14'/></svg>{label('list')}</button>"
            f"<button type='button' data-layout-mode='cards' aria-pressed='false'>"
            f"<svg viewBox='0 0 16 16' aria-hidden='true'><path d='M2 2h4v4H2zM10 2h4v4h-4zM2 10h4v4H2zM10 10h4v4h-4z'/></svg>"
            f"{label('cards')}</button>{compact}</div>"
            f"<button type='button' data-group aria-pressed='false'>{label('group')}</button>"
            f"<button type='button' data-views aria-haspopup='dialog'>{label('views')}</button></div>")


def dialogs(lang):
    def label(key):
        return escape(t('extra_' + key, lang))

    close = f"<button type='button' data-close aria-label='{label('close')}'>×</button>"
    return (f"<dialog class='extra-drawer' aria-labelledby='drawer-title'><header>"
            f"<small>{label('details')}</small>{close}</header><h2 id='drawer-title'></h2>"
            f"<div data-art-info></div><div data-file></div><h3>{label('history')}</h3><div data-history aria-live='polite'></div></dialog>"
            f"<dialog class='view-dialog' aria-labelledby='view-title'><header>"
            f"<h2 id='view-title'>{label('views')}</h2>{close}</header><div data-saved></div>"
            f"<form data-save><label>{label('view_name')}<input maxlength='40' required autocomplete='off'></label>"
            f"<button>{label('save')}</button></form><p data-notice role='status'></p>"
            f"<button type='button' data-reset>{label('reset')}</button></dialog>")


def toolbar(lang):
    def label(key):
        return escape(t('extra_' + key, lang))

    filters = ''.join(
        f"<label>{label(key)}<select data-facet='{key}'><option value=''>{label('any')}</option></select></label>"
        for key in ('quality', 'language', 'format', 'source'))
    return (f"<details class='extra-filters'><summary>{label('filters')} <span data-filter-count></span></summary>"
            f"<div class='facet-grid'>{filters}<label class='only-errors'><input type='checkbox' data-errors> "
            f"{label('failed')}</label><button type='button' data-clear>{label('clear')}</button></div></details>"
            f"<small data-hits role='status' hidden></small>")


def _language(track):
    code = str(track.get('language') or '').lower().replace('_', '-').split('-')[0]
    return '' if code in ('', 'und', 'unknown') else _AUDIO.get(code, code.upper())


def _quality(w, h):
    if not w or not h:
        return ''
    # A cropped scope picture can be 1920 × 800. Retain the exact raster in details.
    if w >= 7680:
        return '8K'
    if w >= 3840:
        return '4K'
    if w == 1920 and h <= 1080:
        return '1080p'
    if w == 1280 and h <= 720:
        return '720p'
    return f'{h}p'


def _sources(item):
    return [key for key, field in (('ai', 'ai_sv_exists'), ('embedded', 'embedded_sv_exists'),
                                   ('opensub', 'opensub_sv_exists')) if item.get(field)]


def _codec(track):
    codec = str(track.get('codec') or '').upper()
    return {'EAC3': 'DD+', 'AC3': 'Dolby Digital', 'TRUEHD': 'TrueHD', 'H265': 'HEVC',
            'H264': 'H.264', 'UNKNOWN': ''}.get(codec, codec)


def search_fields(item):
    """Same facet values in the compact season index and in the full row."""
    probe = item.get('probe') or {}
    video = next(iter(probe.get('video') or []), {})
    w, h = int(video.get('width') or 0), int(video.get('height') or 0)
    codes = list(dict.fromkeys(_language(a) for a in probe.get('audio') or []))
    return dict(quality=_quality(w, h), language=' / '.join(filter(None, codes)),
                format=Path(item['name']).suffix[1:].upper(), source=' '.join(_sources(item)) or 'none',
                unknown='' in codes or not codes)


def season_index(episodes, jobs):
    # No paths, report contents or forms in the lightweight search index.
    records = []
    for item in episodes:
        fields = search_fields(item)
        failed = (jobs.get(item['path']) or {}).get('status') in ('failed', 'quality_failed')
        records.append([item['_id'], item['name'], item.get('episode_code') or '', fields['quality'],
                        fields['language'], fields['format'], fields['source'], fields['unknown'], failed])
    return escape(json.dumps(records, ensure_ascii=False, separators=(',', ':')), quote=True)


def _metadata(item, lang):
    probe = item.get('probe') or {}
    video = next(iter(probe.get('video') or []), {})
    w, h = int(video.get('width') or 0), int(video.get('height') or 0)
    audio = probe.get('audio') or []
    fields = search_fields(item)
    languages = fields['language']
    name = item['name']
    suffix = fields['format']
    title = item.get('_title') or display_title(name)
    quality = fields['quality']
    audio_codes = ' / '.join(dict.fromkeys(_codec(a) for a in audio if _codec(a)))
    parts = [('format', suffix), ('resolution', quality), ('hdr', video.get('hdr')),
             ('codec', _codec(video)), ('audio', audio_codes), ('language', languages)]
    tags = ''.join(f"<span class='tag-{key}'>{escape(str(value))}</span>" for key, value in parts if value)
    size = int(item.get('size_bytes') or 0)
    size_text = format_file_size(size)
    if lang == 'sv':
        size_text = size_text.replace('.', ',')
    added = int(item.get('extra_added_ms') or 0) or int(item.get('mtime_ns') or 0) // 1_000_000
    attrs = (f"data-name='{escape(name)}' data-size='{size}' data-language='{escape(languages)}' "
             f"data-format='{escape(suffix)}' data-quality='{escape(quality)}' "
             f"data-source='{fields['source']}' "
             f"data-key='{item.get('_id', '')}' data-rev='{item.get('_rev', '')}' "
             f"data-resolution='{w*h}' data-added='{added}'")
    if not item.get('extra_added_ms'):
        attrs += ' data-legacy'
    if fields['unknown']:
        attrs += ' data-unknown'
    date_key = 'extra_added' if item.get('extra_added_ms') else 'extra_modified'
    date_label = escape(t(date_key, lang))
    date = f"<small data-extra-date hidden>{date_label} </small>" if added else ""
    attrs += f" data-category='{category(item)}' data-stamp='{_digest((size, item.get('mtime_ns')))}'"
    code = str(item.get('episode_code') or '') if item.get('kind') == 'episode' else ''
    number = item.get('episode_number') if code else None
    attrs += f" data-episode='{number if type(number) is int else ''}' data-code='{escape(code)}'"
    prefix = f"<span class='episode-code'>{escape(code)}</span>" if code else ''
    if code:
        title = re.sub(r'^.*?' + re.escape(code) + r'[ ._–-]+(?=\S)', '', title, flags=re.I) or title
    return attrs, (f"<button type='button' class='extra-title' data-open aria-haspopup='dialog'>"
                   f"{prefix}<strong class='extra-name' title='{escape(name)}'>{escape(title)}</strong></button>"
                   f"<div class='extra-tags'>{tags}<small>{escape(size_text)}</small>{date}</div>")


def _tracks(item, lang):
    probe = item.get('probe') or {}
    def label(key):
        return escape(t('extra_' + key, lang))

    def column(heading, lines):
        entries = ''.join('<li>' + escape(line) + '</li>' for line in lines)
        return f"<section><h3>{heading}</h3><ul>{entries or '<li>—</li>'}</ul></section>"

    videos = []
    for track in probe.get('video') or []:
        parts = [_codec(track), track.get('profile'), track.get('hdr')]
        if track.get('width') and track.get('height'):
            parts.insert(0, f"{track['width']}×{track['height']}")
        if track.get('fps'):
            parts.append(f"{track['fps']:g} fps")
        if track.get('bit_depth'):
            parts.append(f"{track['bit_depth']}-bit")
        if track.get('bit_rate'):
            parts.append(format_bit_rate(track['bit_rate']))
        videos.append(' · '.join(filter(None, parts)))
    if probe.get('bit_rate'):
        videos.append(label('total') + ' ' + format_bit_rate(probe['bit_rate']))

    def track_line(track):
        parts = [f"#{track.get('index', '–')}", _language(track) or t('extra_unknown', lang), _codec(track)]
        if track.get('channel_layout'):
            parts.append(track['channel_layout'])
        elif track.get('channels'):
            parts.append(f"{track['channels']} ch")
        parts.extend(t('extra_' + key, lang) for key in ('default', 'forced', 'hearing_impaired', 'commentary',
                                                         'visual_impaired') if track.get(key))
        if is_image_subtitle(track):
            parts.append(t('extra_image', lang))
        parts.append(track.get('title'))
        return ' · '.join(filter(None, parts))

    audio = [track_line(track) for track in probe.get('audio') or []]
    subs = [track_line(track) for track in probe.get('subtitle') or []]
    for key in _sources(item):
        if key != 'embedded' or not subs:
            subs.append(t('extra_' + key, lang) + ' · SV')
    if item.get('ai_en_exists'):
        subs.append('AI · EN')
    note = ''
    if probe.get('status') != 'ok':
        note = '<p>' + escape(probe.get('message') or t('extra_unscanned', lang)) + '</p>'
    return (f"<div class='track-details'><strong>{escape(item['name'])}</strong>{note}<div class='track-grid'>"
            + column('Video', videos) + column(label('tracks'), audio) + column(label('captions'), subs)
            + '</div></div>')


def _live(job, status):
    value = max(0, min(100, int(job.get('progress') or 0)))
    model = str(job.get('model') or '') if job.get('status') in ('transcribing', 'translating', 'verifying') else ''
    details = f"<small class='live-model'>{escape(model)}</small>" if model else ''
    message = str(job.get('message') or '')
    match = re.search(r'^(.*?) · (del|fönster) (\d+) av (\d+)\b', message)
    if match and job.get('status') in ('transcribing', 'translating') and job.get('updated_at'):
        stage = _digest([job.get('id'), job['status'], model, match[1], match[2], match[4]])
        details += (f"<small class='live-eta' data-stage='{stage}' data-done='{match[3]}' "
                    f"data-total='{match[4]}' data-at='{escape(job['updated_at'])}' hidden></small>")
    return (f"<progress max='100' value='{value}' aria-label='{escape(status)}'></progress>" + details)


def row(item, lang, bulk_box, status, status_class, job, primary, menu):
    attrs, filename = _metadata(item, lang)
    label = escape(t('extra_more', lang) + ' · ' + item['name'])
    job = job or {}
    attrs += f" data-job='{int(job.get('id') or 0)}'"
    progress = _live(job, status) if status_class == 'working' else ''
    if job.get('status') in ('failed', 'quality_failed'):
        attrs += ' data-failed'
    icon = ("<svg class='extra-video' width='21' height='21' viewBox='0 0 24 24' fill='none' "
            "stroke='currentColor' stroke-width='1.6' aria-hidden='true'>"
            "<rect x='2' y='4' width='20' height='16' rx='4'/><path d='M10 9l5 3-5 3z'/></svg>")
    preview = (f"<button class='extra-preview' data-open type='button' aria-label='{escape(item['name'])}' "
               f"aria-haspopup='dialog' tabindex='-1'>{icon}</button>")
    review = ''
    if job.get('status') == 'completed' and item.get('ai_sv_exists'):
        review = "<button type='button' data-open class='review-label' hidden></button>"
    if job.get('status') in ('failed', 'quality_failed'):
        reason = escape((job.get('message') or t('extra_error', lang))[:240])
        review = f"<button type='button' data-open class='row-error'>{reason}</button>"
    return (f"<tr {attrs} data-status='{escape(status_class)}'>"
            f"<td class='filename'><div class='extra-file'>{bulk_box}{preview}<div>{filename}</div></div></td>"
            f"<td><div class='extra-actions'><div class='extra-state'>"
            f"<span class='subtitle-status {status_class}'>{escape(status)}</span>{progress}{review}</div>"
            f"<div class='extra-primary'>{primary}</div>"
            f"<details class='extra-more'><summary aria-label='{label}' title='{label}'>"
            "<svg width='20' height='20' viewBox='0 0 20 20' fill='currentColor' aria-hidden='true'>"
            "<circle cx='4' cy='10' r='1.7'/><circle cx='10' cy='10' r='1.7'/><circle cx='16' cy='10' r='1.7'/>"
            "</svg></summary>"
            f"<div class='extra-options'>{menu}{_tracks(item, lang)}</div></details></div></td></tr>")
