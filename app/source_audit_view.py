from html import escape

from i18n import STRINGS, t as _t
import source_audit_report as report_io

KINDS_SHOWN = 4


def _label(prefix, code, lang):
    key = prefix + str(code)
    return _t(key, lang) if key in STRINGS else str(code)


def _counted(counts, prefix, lang, limit=KINDS_SHOWN):
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    shown = [f'{_label(prefix, code, lang)} {number}' for code, number in items[:limit]]
    if len(items) > limit:
        shown.append('…')
    return ', '.join(shown)


def summary(report, job=None, lang='sv'):
    limit, counts = report['limit'], report['counts']
    parts = []
    if limit['decided']:
        parts.append(_t('source_audit_rows', lang).format(u=limit['unresolved'], n=limit['denominator']))
        parts.append(_t('source_audit_refused' if limit['refused'] else 'source_audit_within', lang))
    elif limit['review_paused']:
        parts.append(_t('source_audit_paused', lang))
    elif limit['empty_source']:
        parts.append(_t('source_audit_empty', lang))
    else:
        parts.append(_t('source_audit_undecided', lang))
    if report['complete'] and not limit['review_paused']:
        parts.append(_t('source_audit_outcome_' + report['outcome'], lang))
    if counts['findings_total']:
        text = _t('source_audit_findings', lang).format(n=counts['findings_total'], k=counts['finding_ids'])
        kinds = _counted(counts['by_kind'], 'source_audit_kind_', lang)
        parts.append(f'{text}: {kinds}' if kinds else text)
    missing = {code: n for code, n in counts['by_reason'].items() if code in report_io.MISSING_SUPPORT}
    if missing:
        parts.append(f"{_t('source_audit_reasons', lang)}: {_counted(missing, 'source_audit_reason_', lang, 6)}")
    if counts['read_again']:
        parts.append(_t('source_audit_reread', lang).format(n=counts['read_again']))
    if counts['readers']:
        parts.append(f"{_t('source_audit_readers', lang)}: {_counted(counts['readers'], 'source_audit_reader_', lang, 6)}")
    if counts['cache_hits']:
        parts.append(_t('source_audit_cache', lang).format(n=counts['cache_hits']))
    state = report_io.current(job, report)
    if state == 'incomplete':
        parts.append(_t('source_audit_incomplete', lang))
    elif state == 'previous':
        parts.append(_t('source_audit_previous', lang))
    if any(report['omitted'].get(k) for k in ('findings', 'rows', 'readers')):
        parts.append(_t('source_audit_omitted', lang))
    if report['attempt'] > 1 or report['sequence'] > 1:
        parts.append(_t('source_audit_run', lang).format(a=report['attempt'], s=report['sequence']))
    return f"{_t('source_audit_title', lang)}: " + ' · '.join(parts)


def render(report, job=None, lang='sv'):
    if report is None:
        return ''
    return f"<br><small class='muted source-audit'>{escape(summary(report, job, lang))}</small>"


def unavailable(lang='sv'):
    return f"<br><small class='muted source-audit'>{escape(_t('source_audit_unavailable', lang))}</small>"


def queue_summary(config, job, instance, lang='sv'):
    if not report_io.enabled() or not isinstance(job, dict):
        return ''
    try:
        report = report_io.load(config, job, instance)
        if report and report['stage'] in ('claimed', 'begin'):
            return ''
        return render(report, job, lang)
    except Exception:
        return unavailable(lang)
