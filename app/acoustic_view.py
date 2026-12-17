import math
from datetime import datetime
from html import escape

from i18n import STRINGS, t

NOT_READ = ('short', 'limited', 'overlap')
HIDDEN = ('clear',) + NOT_READ
COUNT_ORDER = ('clear', 'possible', 'review', 'variant_candidate', 'uncertain', 'baseline', 'neighbour', 'repeat',
               'variant_no_extra', 'variant_disagreement', 'variant_uncertain', 'variant_baseline', 'variant_veto',
               'untestable', 'short', 'limited', 'overlap')
SECTIONS = (
    ('possible', ('possible',)),
    ('weak', ('variant_candidate', 'review')),
    ('words', ('uncertain', 'variant_uncertain', 'variant_disagreement', 'variant_no_extra', 'untestable')),
    ('other', None),  # Everything else, e.g. neighbour, repeat, baseline, variant_veto and unknown statuses.
)


def _text(value):
    return '' if value is None else str(value)


def _known(key):
    return key in STRINGS


def _label(prefix, value, lang):
    key = f'{prefix}{value}'
    return t(key, lang) if _known(key) else _text(value)


def _words(value):
    items = [value] if isinstance(value, str) else value if isinstance(value, (list, tuple)) else []
    return [_text(item) for item in items if _text(item)]


def _count(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _clock(seconds):
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        return ''
    millis = round(seconds * 1000)
    hours, millis = divmod(millis, 3600000)
    minutes, millis = divmod(millis, 60000)
    rest = f'{minutes:02d}:{millis / 1000:06.3f}'
    return f'{hours}:{rest}' if hours else rest


def _created(value):
    text = _text(value)
    try:
        return datetime.fromisoformat(text.replace('Z', '+00:00')).strftime('%Y-%m-%d %H:%M')
    except ValueError:
        return text


def _card(body, lang):
    return (f"<div class='card' style='overflow-wrap:anywhere'><h2>{escape(t('acoustic_heading', lang))}</h2>{body}"
            f"<p><a href='/queue'>{escape(t('acoustic_back', lang))}</a></p></div>")


def unavailable(lang='sv'):
    return _card(f"<p class='muted'>{escape(t('acoustic_unavailable', lang))}</p>", lang)


def _missing(lang):
    return _card(f"<p class='muted'>{escape(t('acoustic_missing', lang))}</p>", lang)


def _shown(finding):
    if not isinstance(finding, dict):
        return False
    status = _text(finding.get('status'))
    if not status or status in HIDDEN:
        return False
    return status != 'untestable' or bool(finding.get('context'))


def _section(status):
    for name, members in SECTIONS:
        if members is None or status in members:
            return name
    return 'other'


def _sort_key(finding):
    def number(value):
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else math.inf
    return (number(finding.get('srt')), number(finding.get('id')), 0 if finding.get('side') == 'left' else 1)


def _finding(finding, lang):
    status = _text(finding.get('status'))
    side = finding.get('side')
    side_label = t(f'acoustic_side_{side}', lang) if side in ('left', 'right') else _text(side)
    line = t('acoustic_line', lang).format(srt=_text(finding.get('srt')), id=_text(finding.get('id')))
    start, end = _clock(finding.get('start')), _clock(finding.get('end'))
    alternatives = _words(finding.get('alternatives'))
    notes = []
    signal, context = _text(finding.get('signal')), _text(finding.get('context'))
    if signal:
        notes.append(_label('acoustic_signal_', signal, lang))
    if context:
        notes.append(_label('acoustic_context_', context, lang))
        if finding.get('phrase'):
            notes.append('“' + _text(finding['phrase']) + '”')
    if finding.get('risk') is True:
        notes.append(t('acoustic_risk', lang))
    reason_key = 'acoustic_why_' + status
    reason = t(reason_key, lang) if _known(reason_key) else ''
    return (
        "<div class='doubtful-row acoustic-finding' style='overflow-wrap:anywhere'>"
        f"<div class='dr-time'><strong>{escape(start)}</strong>" + (f"<br><small>{escape(end)}</small>" if end else '') + "</div>"
        f"<p><strong>{escape(line)}</strong> · {escape(side_label)}<br>{escape(_label('acoustic_status_', status, lang))}</p>"
        + (f"<p><small class='muted'>{escape(t('acoustic_alternatives', lang))}</small><br>"
           f"{escape(' · '.join(alternatives))}</p>" if alternatives else '<p></p>')
        + (f"<p><small class='muted'>{escape(t('acoustic_explanation', lang))}</small><br>"
           f"{'<br>'.join(escape(note) for note in notes)}</p>" if notes else '<p></p>')
        + (f"<p class='dr-wide'><small class='muted'>{escape(t('acoustic_reason', lang))}: {escape(reason)}</small></p>"
           if reason else '')
        + "</div>")


def _coverage(counts, lang):
    counts = counts if isinstance(counts, dict) else {}
    valid = {}
    for status, number in counts.items():
        if _count(number) is not None:
            valid[_text(status)] = valid.get(_text(status), 0) + number
    total = sum(valid.values())
    heading = f"<h2>{escape(t('acoustic_coverage_heading', lang))}</h2>"
    if not total:
        return heading + f"<p class='muted'>{escape(t('acoustic_coverage_none', lang))}</p>"
    unread = sum(valid.get(status, 0) for status in NOT_READ + ('untestable',))
    summary = t('acoustic_coverage', lang).format(checked=total - unread, total=total)
    order = [s for s in COUNT_ORDER if s in valid]
    order += sorted(s for s in valid if s not in COUNT_ORDER)
    lines = [t('acoustic_count', lang).format(label=_label('acoustic_status_', status, lang), count=valid[status], total=total)
             for status in order if valid[status]]
    return (heading + f"<p>{escape(summary)}</p>"
            f"<p class='muted'>{'<br>'.join(escape(line) for line in lines)}</p>")


def render(report, lang='sv'):
    if not isinstance(report, dict):
        return _missing(lang)
    models = ', '.join(_words(report.get('models')))
    meta = t('acoustic_meta', lang).format(
        job=_text(report.get('job_id')), track=_text(report.get('track')), created=_created(report.get('created_at')))
    wav = t('acoustic_wav_verified' if report.get('wav_verified') is True else 'acoustic_wav_unverified', lang)
    head = (f"<p class='muted'>{escape(meta)}</p>"
            + (f"<p class='muted'>{escape(t('acoustic_models', lang).format(models=models))}</p>" if models else '')
            + f"<p class='muted'>{escape(wav)} {escape(t('acoustic_chain', lang))}</p>")
    seen, grouped = set(), {name: [] for name, _ in SECTIONS}
    findings = report.get('findings') if isinstance(report.get('findings'), list) else []
    for finding in sorted((f for f in findings if _shown(f)), key=_sort_key):
        edge = (_text(finding.get('id')), _text(finding.get('side')))
        if edge in seen:
            continue
        seen.add(edge)
        grouped[_section(_text(finding.get('status')))].append(_finding(finding, lang))
    if seen:
        body = f"<p class='muted'>{escape(t('acoustic_srt_note', lang))}</p>" + ''.join(
            f"<h2>{escape(t(f'acoustic_{name}_heading', lang))}</h2>"
            f"<p class='muted'>{escape(t(f'acoustic_{name}_intro', lang))}</p>{''.join(rows)}"
            for name, rows in grouped.items() if rows)
    else:
        body = f"<p>{escape(t('acoustic_no_findings', lang))}</p>"
    return _card(head + body + _coverage(report.get('counts'), lang), lang)
