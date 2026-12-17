"""The rows a finished subtitle keeps although the final review still doubted them (written by the worker, listed in the GUI)."""
import json
import math
import re
from html import escape
from pathlib import Path

from i18n import t
from asr_consensus import compare_transcripts, normalized
from language_map import MIN_LANGUAGE_PROBABILITY, number
from language_gaps import QWEN_TO_WHISPER


def report_path(config_dir, job_id):
    return Path(config_dir) / 'doubtful-lines' / f'job-{int(job_id)}.json'


ENGLISH_GAP_EVIDENCE = 'strict_vad'
MIN_LOCAL_SPEECH_SECONDS = .18  # Strict Silero also requires at least 180 ms of speech.
LEGACY_ENGLISH_NOTE = re.compile(
    r"\d+ (?:engelska talpartier saknar undertext efter Parakeets omläsning|"
    r"engelsk(?:t ljudparti|a ljudpartier) med talstöd gav ingen användbar replik vid omläsning|"
    r"ljudpartier med möjlig engelska gav ingen användbar replik vid omläsning) \(se rapporten\)"
)
GAP_WORD_NOTE = re.compile(r'\d+ möjlig(?:a|t) ord i luckor \(se rapporten\)')
UNVERIFIED_DIALOGUE_NOTE = re.compile(r'\d+ ljudpartier där dialog inte kunde bekräftas \(se rapporten\)')
GENERALIST_REASON = ('Språket kunde inte fastställas säkert här; raden är läst av Whisper large-v3 (generalisten) med talet runt omkring som sammanhang.')
LEGACY_FALLBACK_REASONS = (
    GENERALIST_REASON,
    GENERALIST_REASON + ' Lyssna på stället och kontrollera ord och språk.',
)
LEGACY_MISSING_READER_REASON = re.compile(
    r'(?:Specialist för [^.]+ saknas|Språkpaketet för [^.]+ är inte påslaget, är pausat eller saknas på disken)\. '
    r'Raden lästes av Whisper large-v3\.'
)


def english_gaps_with_speech(gaps, routing):
    spans = routing.get('strict_speech') or []
    return [{**gap, 'speech_evidence': ENGLISH_GAP_EVIDENCE} for gap in gaps
            if any(min(gap['end'], span['end']) - max(gap['start'], span['start']) >= MIN_LOCAL_SPEECH_SECONDS
                   for span in spans)]


def timed_span(entry):
    if not isinstance(entry, dict):
        return None
    start, end = entry.get('start'), entry.get('end')
    if all(isinstance(point, (int, float)) and math.isfinite(point) for point in (start, end)) and 0 <= start < end:
        return start, end
    return None


def overlaps(first, second):
    return max(first[0], second[0]) < min(first[1], second[1])


def reviewed_dialogue_gaps(clips, routing):
    from language_evidence import NO_SPEECH_LIMIT
    from language_regions import UNVERIFIED_DIALOGUE

    if routing.get('status') != 'complete' or routing.get('whole_track_exhausted') is not True:
        return clips
    speech = []
    for key in ('speech', 'strict_speech'):
        spans = routing.get(key)
        if not isinstance(spans, list) or any(timed_span(span) is None for span in spans):
            return clips
        speech.extend(map(timed_span, spans))
    units = {timed_span(unit): unit for unit in routing.get('units') or []}

    def unsupported(clip):
        bounds = timed_span(clip)
        if clip.get('kind') != 'unverified_dialogue' or not bounds:
            return False
        unit = units.get(bounds) or {}
        if (unit.get('status') == 'no_identified_speech' and unit.get('basis') == UNVERIFIED_DIALOGUE
                and timed_span(unit.get('music_evidence')) == bounds):
            return True
        qwen = unit.get('qwen') or {}
        probability = number((unit.get('whisper') or {}).get('probability'))
        if (not qwen.get('source_sha256') or qwen.get('language') or any(overlaps(bounds, span) for span in speech)
                or probability is None or not 0 <= probability < MIN_LANGUAGE_PROBABILITY
                or any((obs.get('language_probability') or 0) >= MIN_LANGUAGE_PROBABILITY
                       for obs in unit.get('native_observations') or [])):
            return False
        heard = clip.get('heard') or {}
        if heard.get('qwen'):
            return False
        if unit.get('basis') == 'gap_language_not_confirmed':
            return not heard.get('v2')
        witness = (unit.get('word_evidence') or {}).get('witness') or {}
        absence = witness.get('v2_no_speech_prob')
        return (not witness.get('error') and witness.get('qwen') == ''
                and isinstance(absence, (int, float)) and NO_SPEECH_LIMIT <= absence <= 1)

    return [clip for clip in clips if not unsupported(clip)]


def gap_words_for_report(checks, routing, source_rows):
    checks = [check for check in checks if check.get('words')]
    if not isinstance(routing, dict) or routing.get('status') != 'complete':
        return checks
    speech = []
    for key in ('speech', 'strict_speech'):
        spans = routing.get(key)
        if not isinstance(spans, list) or any(timed_span(span) is None for span in spans):
            return checks
        speech.extend(map(timed_span, spans))
    timed_rows = [(bounds, row) for row in source_rows if (bounds := timed_span(row))]
    visible = []
    for check in checks:
        gap = timed_span(check)
        qwen = check.get('qwen') or {}
        clip = timed_span(qwen)
        language = check.get('language')
        items = qwen.get('items') if isinstance(qwen, dict) else None
        if (not gap or not clip or not language or not isinstance(items, list)
                or not clip[0] <= gap[0] < gap[1] <= clip[1]
                or QWEN_TO_WHISPER.get(str(qwen.get('language', '')).lower()) != language
                or any(overlaps(gap, span) for span in speech)):
            visible.append(check)
            continue
        if any(timed_span(item) is None or timed_span(item)[1] > clip[1] - clip[0] + .001 for item in items):
            visible.append(check)
            continue
        left = max(((span, row) for span, row in timed_rows if span[1] <= gap[0]), key=lambda pair: pair[0][1], default=None)
        right = min(((span, row) for span, row in timed_rows if span[0] >= gap[1]), key=lambda pair: pair[0][0], default=None)
        already_timed = {}
        for neighbor in (left, right):
            if not neighbor:
                continue
            span, row = neighbor
            if row.get('source_language') != language or not overlaps(span, clip):
                continue
            source = f" {normalized(row.get('source') or '')} "
            for item in row.get('asr_words') or []:
                word_span = timed_span(item)
                if word_span and span[0] - .001 <= word_span[0] < word_span[1] <= span[1] + .001:
                    token = normalized(item.get('text') or '')
                    if token and f' {token} ' in source:
                        already_timed.setdefault(token, []).append(word_span)
        witnessed = {}
        for item in items:
            token = normalized(item.get('text') or '')
            witnessed.setdefault(token, []).append((clip[0] + item['start'], clip[0] + item['end']))
        keep = []
        for candidate in check['words']:
            token = normalized(candidate.get('text') or '')
            candidate_span = timed_span(candidate)
            sightings = witnessed.get(token, [])
            if (not token or not candidate_span or not overlaps(gap, candidate_span) or not sightings or not all(
                    not overlaps(gap, span) and any(overlaps(span, existing) for existing in already_timed.get(token, []))
                    for span in sightings)):
                keep.append(candidate)
        if keep:
            visible.append({**check, 'words': keep})
    return visible


def load_report(config_dir, job_id):
    try:
        data = json.loads(report_path(config_dir, job_id).read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get('rows'), list):
        return None
    clips = data.get('no_speech_clips') or []
    legacy = [clip for clip in clips if clip.get('kind') == 'english_unread'
              and clip.get('speech_evidence') != ENGLISH_GAP_EVIDENCE]
    gap_checks = data.get('gap_word_checks') or []
    trace = {}
    if legacy or gap_checks or any(clip.get('kind') == 'unverified_dialogue' for clip in clips):
        path = Path(config_dir) / 'source-transcripts' / f'job-{int(job_id)}.asr-trace.json'
        try:
            trace = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            trace = {}
        if not isinstance(trace, dict):
            trace = {}
    if legacy:
        try:
            supported = english_gaps_with_speech(legacy, trace.get('language_routing') or {})
        except (ValueError, TypeError, KeyError, AttributeError):
            supported = []
        data['no_speech_clips'] = [clip for clip in clips if clip not in legacy] + supported
    if gap_checks and trace.get('job_id') == int(job_id):
        data['gap_word_checks'] = gap_words_for_report(gap_checks, trace.get('language_routing') or {}, trace.get('final') or [])
    if clips and trace.get('job_id') == int(job_id):
        data['no_speech_clips'] = reviewed_dialogue_gaps(data.get('no_speech_clips') or [], trace.get('language_routing') or {})
    return data


def english_gap_note(count):
    label = '1 engelskt ljudparti' if count == 1 else f'{count} engelska ljudpartier'
    return f'{label} med möjligt tal gav ingen användbar replik vid omläsning (se rapporten)'


def gap_word_note(count):
    label = '1 möjligt ord' if count == 1 else f'{count} möjliga ord'
    return f'{label} i luckor (se rapporten)'


def unverified_dialogue_note(count):
    return f'{count} ljudpartier där dialog inte kunde bekräftas (se rapporten)'


def job_message(config_dir, job):
    message = job.get('message') or ''
    parts = message.split(' · ')
    if not any(LEGACY_ENGLISH_NOTE.fullmatch(part) or GAP_WORD_NOTE.fullmatch(part)
               or UNVERIFIED_DIALOGUE_NOTE.fullmatch(part) for part in parts):
        return message
    report = load_report(config_dir, job.get('id')) or {}
    updated = []
    for part in parts:
        if LEGACY_ENGLISH_NOTE.fullmatch(part):
            count = sum(clip.get('kind') == 'english_unread' for clip in report.get('no_speech_clips', []))
            if count:
                updated.append(english_gap_note(count))
        elif GAP_WORD_NOTE.fullmatch(part) and 'gap_word_checks' in report:
            count = sum(len(check['words']) for check in report['gap_word_checks'])
            if count:
                updated.append(gap_word_note(count))
        elif UNVERIFIED_DIALOGUE_NOTE.fullmatch(part) and 'no_speech_clips' in report:
            count = sum(clip.get('kind') == 'unverified_dialogue' for clip in report['no_speech_clips'])
            if count:
                updated.append(unverified_dialogue_note(count))
        else:
            updated.append(part)
    return ' · '.join(updated)


def has_report(config_dir, job_id):
    try:
        return report_path(config_dir, job_id).is_file()
    except (OSError, ValueError, TypeError):
        return False


def clock(seconds):
    try:
        total = max(0, int(float(seconds)))
    except (TypeError, ValueError):
        return ''
    return f'{total // 60:02d}:{total % 60:02d}'


def report_link(job_id, lang='sv', *, job_report=False):
    key = 'switch_report_link' if job_report else 'doubtful_link'
    return f"<a href='/report?job={int(job_id)}'>{escape(t(key, lang))}</a>"


def word_clock(seconds):
    mins, millis = divmod(round(seconds*1000), 60000)
    return f'{mins:02d}:{millis/1000:06.3f}'


def switch_rows(report, rows):
    checks = []
    for check in report['checks']:
        if check['status'] != 'proposed':
            checks.append(check)
            continue
        boundary = check['time']
        nearby = [row for row in rows if check['start'] <= (row['start']+row['end'])/2 < check['end']]
        nearby = [{key: row[key] for key in ('id', 'start', 'end', 'source') if key in row} for row in nearby]
        left, right = check['sides']
        checks.append({**check, 'sides': [
            {**left, 'rows': [r for r in nearby if left['start'] <= (r['start']+r['end'])/2 and r['end'] <= boundary]},
            {**right, 'rows': [r for r in nearby if r['start'] >= boundary and (r['start']+r['end'])/2 < right['end']]},
        ], 'crossing_rows': [r for r in nearby if r['start'] < boundary < r['end']]})
    return {**report, 'checks': checks}


def render_switch_report(report, lang):
    if not report:
        return ''
    heading = escape(t('switch_report_heading', lang))
    info = t('switch_report_unavailable', lang) if report['status'] == 'unavailable' else t(
        'switch_report_intro', lang).format(checked=len(report['checks']), total=report['available_scopes'])
    elapsed = t('switch_report_elapsed', lang).format(seconds=report['elapsed_seconds'])
    parts = [f"<h2>{heading}</h2><p class='muted'>{escape(info)} {escape(elapsed)}</p>"]

    def show_rows(rows):
        return ''.join(f"<p><small>{word_clock(r['start'])}–{word_clock(r['end'])}</small><br>"
                       f"{escape(str(r.get('source', '')))}</p>" for r in rows)

    for check in report['checks']:
        scope = f"{word_clock(check['start'])}–{word_clock(check['end'])}"
        word_result = check.get('word_check_result')
        detail = ''
        if check.get('used_for_routing') and word_result == 'timed':
            detail = t('switch_report_word_times', lang)
        elif word_result == 'timed':
            detail = t('switch_report_exact_languages_unclear', lang)
        elif word_result == 'unclear':
            detail = t('switch_report_word_times_unclear', lang)
        if check['status'] != 'proposed':
            message = escape(' '.join(filter(None, (t('switch_report_unclear', lang), detail))))
            parts.append(f"<div class='doubtful-row'><p><strong>{scope}</strong><br>{message}</p></div>")
            continue
        message = 'switch_report_applied' if check.get('used_for_routing') else 'switch_report_candidate'
        summary = t(message, lang).format(at=word_clock(check['time']))
        if check.get('current_boundary') is not None:
            summary += ' · ' + t('switch_report_current', lang).format(at=word_clock(check['current_boundary']))
        if check['method'] == 'overlapping_windows':
            summary += ' · ' + (detail or t('switch_report_overlapping_windows', lang))
        sides = ''.join(
            f"<div><p><strong>{escape(side['reader'])}</strong><br>"
            f"<small>{word_clock(side['start'])}–{word_clock(side['end'])}</small></p>"
            f"{show_rows(side.get('rows', []))}</div>" for side in check['sides'])
        crossing = check.get('crossing_rows') or []
        if crossing:
            sides += f"<div><p>{escape(t('switch_report_crossing', lang))}</p>{show_rows(crossing)}</div>"
        parts.append(f"<div class='doubtful-row'><p class='dr-wide'>{escape(summary)}</p>"
                     f"<div class='dr-wide switch-report-sides'>{sides}</div></div>")
    return ''.join(parts)


def line_section(row):
    reason = str(row.get('reason') or '')
    if row.get('source_dispute_job_id') or reason.startswith((
        'Två avlyssningar av repliken skiljer sig på ett ord',
        'Läsarna är oense om ett kort ord',
        'Läsarna hörde olika negation',
    )):
        return 'reading_conflict'
    source = row.get('source') or ''
    for key in ('second_reading', 'qwen_reading'):
        reading = (row.get(key) or {}).get('text')
        if source and reading:
            comparison = compare_transcripts(source, reading)
            if comparison['status'] in {'word_difference', 'meaningful_difference'}:
                return 'reading_conflict'
    fallback = (row.get('reader_fallback') is True or reason in LEGACY_FALLBACK_REASONS
                or LEGACY_MISSING_READER_REASON.fullmatch(reason))
    if fallback and not row.get('source_cut_off'):
        return 'reader_fallback'
    return 'review'


def quality_section(report, lang):
    labels = {
        'division': ('Omdelning','Reflow'),
        'speaker_unknown': ('Talaren okänd','Unknown speaker'),
        'speaker_change': ('Talarbyte','Speaker change'),
        'sentence_end': ('Avslutad mening','Sentence boundary'),
        'pause': ('Paus','Pause'),
        'no_word_times': ('Säkra ordtider saknas','Unverified word times'),
        'no_better_division': ('Ingen bättre delning','No better division'),
        'redivided': ('Ny delning','Reflowed'),
        'kept': ('Oförändrad','Unchanged'),
        'grammar': ('Svensk böjning','Swedish inflection'),
        'protected': ('Skyddad replik', 'Protected cue'),
        'witness_device_mismatch': ('Fel enhet för kontroll', 'Witness device mismatch'),
        'timing_or_source_invalid': ('Ogiltig källa eller tid', 'Invalid source or time'),
        'grammar_declined': ('Originalet behölls','Original retained'),
        'gap': ('Tom specialistläsning','Empty specialist reading'),
        'no_speech_support': ('Tal saknar bekräftelse','Speech unconfirmed'),
        'placement_unverified': ('Osäker placering','Unverified placement'),
        'boundary_margin': ('Otillräcklig tidsmarginal','Insufficient time margin'),
        'no_reader': ('Läsare saknas','Reader unavailable'),
        'witness_unavailable': ('Kontrolläsare saknas','Witness unavailable'),
        'piano_disabled': ('Norsk extrakontroll av','Norwegian check disabled'),
        'piano_device': ('Norsk kontroll ej verifierad på enheten','Norwegian check unverified on this device'),
        'piano_missing': ('Norsk modell saknas','Norwegian model absent'),
        'piano_memory': ('Otillräcklig minnesmarginal','Insufficient memory headroom'),
        'piano_failed': ('Norsk kontroll misslyckades','Norwegian check failed'),
        'piano_timeout': ('Norsk kontroll överskred tidsgränsen','Norwegian check timed out'),
        'language_change': ('Språkbyte ej verifierat','Unverified language change'),
        'phrase_change': ('Flera ord eller osäker tid','Multiple words or uncertain timing'),
        'timing': ('Osäker ordtid','Uncertain word time'),
        'semantic_hazard': ('Risk för ändrad betydelse','Risk of meaning change'),
        'music': ('Möjlig sång','Possible singing'),
        'no_language_witness': ('Oberoende språkstöd saknas','No independent language support'),
        'budget_exhausted': ('Kontrollgräns nådd','Check limit reached'),
        'weak': ('Möjligt svagt tal', 'Possible faint speech'),
        'word': ('Ord och språk', 'Words and language'),
        'reading': ('Begränsad lästid', 'Limited reading time'),
        'candidate': ('Förslag, ingen ändring', 'Candidate, unchanged'),
        'applied': ('Införd', 'Applied'),
        'unsupported': ('Oberoende språkstöd saknas', 'No independent language support'),
        'unavailable': ('Kontroll ej tillgänglig', 'Check unavailable'),
        'paused': ('Modell pausad', 'Model paused'),
        'short': ('Kort visning', 'Short display'),
        'fast': ('Hög läshastighet', 'High reading speed'),
        'next_cue': ('Nästa replik', 'Next cue'),
        'next_voice': ('Nästa röst', 'Next voice'),
        'max_duration': ('Maximal visningstid', 'Maximum duration'),
        'media_end': ('Mediets slut', 'Media end'),
        'hold_cap': ('Maximal förlängning', 'Maximum extension'),
        'too_short_to_split': ('För kort för delning', 'Too short to split'),
        'no_speech_evidence': ('Talstöd saknas', 'No voice evidence'),
        'layout_split': ('Delad replik', 'Split cue'),
        'source_overlap': ('Överlapp i källan', 'Source overlap'),
        'supported_report': ('Stöd i ljudet, ingen ändring', 'Supported, unchanged'),
        'confirmed': ('Bekräftad', 'Confirmed'),
        'skipped': ('Överhoppad', 'Skipped'),
        'gpu_reader_unverified': ('GPU-läsaren kunde inte verifieras', 'GPU reader unverified'),
        'gpu_witness_unverified': ('Oberoende GPU-läsare kunde inte verifieras', 'Independent GPU reader unverified'),
        'gpu_release_unconfirmed': ('GPU-avlastning ej bekräftad', 'GPU release unconfirmed'),
        'device_unsupported': ('Enheten saknar stöd', 'Unsupported device'),
        'missing_spans': ('Talintervall saknas', 'Missing speech intervals'),
        'missing_duration': ('Medielängd saknas', 'Missing media duration'),
        'no_independent_reader': ('Oberoende läsare saknas', 'No independent reader'),
        'no_specialist_words': ('Inga ord hittades', 'No words found'),
        'specialist_unstable': ('Läsningarna skiljer sig', 'Readings disagree'),
        'music': ('Möjlig musik', 'Possible music'),
        'budget': ('Provgräns nådd', 'Check limit reached'),
        'reply': ('Svar på tilltal', 'Reply to an address'),
        'isolated': ('Isolerad replik', 'Isolated cue'),
        'conflict': ('Motstridiga läsningar', 'Conflicting readings'),
        'unconfirmed': ('Ej bekräftad', 'Unconfirmed'),
        'joined_fragments': ('Sammanfogade fragment', 'Joined fragments'),
        'not_extended': ('Ingen förlängning', 'No extension'),
        'unexplained': ('Orsak okänd', 'Unknown reason'),
        'overlap': ('Överlapp', 'Overlap'),
        'source_past_media_end': ('Källtid efter mediets slut', 'Source past media end'),
        'audio_mismatch': ('Ljudet stämmer inte', 'Audio mismatch'),
        'no_voice_support': ('Otillräckligt talstöd', 'Insufficient voice evidence'),
        'already_checked': ('Redan kontrollerat', 'Already checked'),
        'timing_or_language_invalid': ('Osäkert språk eller tid', 'Uncertain language or timing'),
        'check_failed': ('Kontrollen misslyckades', 'Check failed'),
        'model_unavailable': ('Modell ej tillgänglig', 'Model unavailable'),
        'unresolved': ('Oklart', 'Unresolved'),
        'empty_target': ('Tom översättning', 'Empty translation'),
        'manual_check': ('Kräver manuell avlyssning', 'Listen manually'),
        'disagreement': ('Läsarna är oense', 'Readers disagree'),
        'music_or_song': ('Musik eller sång', 'Music or singing'),
        'music_speech_uncertain': ('Oklart om musik eller tal', 'Uncertain music or speech'),
        'language_conflict': ('Motstridiga språk', 'Conflicting languages'),
        'no_free_space': ('Ingen ledig tid', 'No room'),
        'witness_language': ('Språket fick inget stöd', 'Language unconfirmed'),
        'neighbour_repeat': ('Upprepar grannreplik', 'Repeats adjacent cue'),
        'cloud_unavailable': ('Molnet är otillgängligt', 'Cloud unavailable'),
        'timing_uncertain': ('Samma ord, osäkra ordtider', 'Matching words, uncertain timing'),
        'unstable': ('Omläsningen varierar', 'Inconsistent reread'),
        'varying_language': ('Olika språk i utsnitten', 'Language varies between clips'),
        'unstable_language_change': ('Båda utsnitten avviker från källspråket och ger olika ord',
                                     'Both clips differ from the source language and give different words'),
        'varying_words': ('Olika ord i utsnitten', 'Words vary between clips'),
        'word_bounds': ('Ordtider överlappar eller ligger utanför raden', 'Overlapping or out-of-range word times'),
        'word_times_missing': ('Ordtider saknas', 'Missing word times'),
        'word_confidence': ('Låg ordsäkerhet', 'Low word confidence'),
        'times_incomplete': ('Ofullständig oberoende tidsättning', 'Incomplete independent timing'),
        'times_disagree': ('Ordtiderna stämmer inte överens', 'Word times disagree'),
        'aligner_paused': ('Tidsättaren är pausad', 'Aligner paused'),
        'matched_times_low_confidence': ('Ordtiderna bekräftade men låg ordsäkerhet',
                                         'Timing corroborated but low word confidence'),
        'not_read': ('Ej avläst', 'Not read'),
        'not_applied': ('Förslag ej infört', 'Proposal not applied'),
        'unknown': ('Ej bekräftad', 'Unconfirmed')}
    lines = []
    entries = report.get('quality_checks')
    for item in entries[:128] if isinstance(entries, list) else ():
        if not isinstance(item, dict) or item.get('kind') not in ('weak', 'word', 'reading', 'grammar', 'division'):
            continue
        if item['kind'] == 'reading' and item.get('reason') in ('missing_spans', 'missing_duration'):
            index = int(lang == 'en')
            lines.append(f"<p>{labels['reading'][index]} · {labels[item['reason']][index]}</p>")
            continue
        a, b = item.get('start'), item.get('end')
        if not all(type(v) in (float, int) for v in (a,b)) or not 0 <= a < b < 10**8:
            continue
        index = int(lang == 'en')
        status = labels.get(str(item.get('status')), labels['unknown'])[index]
        reason = labels.get(str(item.get('reason')))
        if item.get('status') == 'timing_uncertain' and item.get('reason') == 'matched_times_low_confidence':
            status = ('Samma ord, manuell kontroll', 'Matching words, manual review')[index]
        if reason and reason[index] != status:
            status += ' · ' + reason[index]
        omitted = item.get('omitted')
        if type(omitted) is int and 0 < omitted < 10**8:
            status += f' · {omitted} ' + ('more omitted' if index else 'ytterligare visas inte')
        left, right = item.get('conflict_start'), item.get('conflict_end')
        if (item['kind'] == 'weak' and item.get('status') == 'unresolved'
                and type(left) in (float, int) and type(right) in (float, int)
                and 0 <= left < right < 10**8 and left < b and right > a):
            status += ' · ' + ('Listen at ' if index else 'Lyssna vid ') + word_clock(left) + '–' + word_clock(right)
        for key,tag in (('srt','SRT'),('id','id')):
            number = item.get(key)
            if type(number) is int and int(key=='srt') <= number < 10**7:
                status += f' · {tag} {number}'
        lines.append(f"<p>{word_clock(a)}–{word_clock(b)} · {labels[item['kind']][index]} · {status}</p>")
    title = 'Quality checks' if lang == 'en' else 'Kvalitetskontroller'
    return f"<h2>{title}</h2>" + ''.join(lines) if lines else ''


def render_report_content(report, lang='sv'):
    """Stacked blocks (not a table), so every row reads the same on a phone as on a screen."""
    if not report:
        return f"<div class='card'><h2>{escape(t('doubtful_heading', lang))}</h2><p class='muted'>{escape(t('doubtful_missing', lang))}</p></div>"
    row_sections = {'reading_conflict': [], 'review': [], 'reader_fallback': []}
    for row in report['rows']:
        row_sections[line_section(row)].append(
            "<div class='doubtful-row' style='overflow-wrap:anywhere'>"
            f"<div class='dr-time'><strong>{escape(clock(row.get('start')))}</strong> <small class='muted'>#{escape(str(row.get('id', '')))}</small></div>"
            f"<p><small class='muted'>{escape(t('doubtful_source', lang))}</small><br>{escape(str(row.get('source', '')))}</p>"
            f"<p><small class='muted'>{escape(t('doubtful_swedish', lang))}</small><br>{escape(str(row.get('sv', '')))}</p>"
            f"<p><small class='muted'>{escape(t('doubtful_remark', lang))}</small><br>{escape(str(row.get('reason', '')))}</p>"
            + ((f"<p><small class='muted'>{escape(t('doubtful_qwen_reading', lang))}</small><br>{escape(str(row['qwen_reading'].get('text', '')))}</p>")
               if (row.get('qwen_reading') or {}).get('text') else '')
            + ((f"<p><small class='muted'>{escape(t('doubtful_second_reading', lang))}</small><br>{escape(str(row['second_reading'].get('text', '')))}<br>"
                f"<small class='muted'>{escape(t('doubtful_second_note', lang))}</small></p>") if (row.get('second_reading') or {}).get('text') else '')
            + (f"<p class='dr-wide'><small class='muted'>{escape(t('doubtful_cut_off', lang))}</small></p>" if row.get('source_cut_off') else '')
            + "</div>")
    sections = {'no_speech': [], 'unreadable': [], 'unverified_dialogue': [], 'english_unread': [], 'specialist_unread': []}
    for clip in report.get('no_speech_clips') or []:
        heard = [text for text in ((clip.get('heard') or {}).get(key) for key in ('qwen', 'v2')) if text]
        sections.get(clip.get('kind'), sections['no_speech']).append(
            "<div class='doubtful-row' style='overflow-wrap:anywhere'>"
            f"<div class='dr-time'><strong>{escape(clock(clip.get('start')))}</strong>&ndash;{escape(clock(clip.get('end')))}</div>"
            + (f"<p>{escape(str(clip['reader']))}</p>" if clip.get('reader') else '')
            + (f"<p><small class='muted'>{escape(t('doubtful_no_speech_heard', lang))}</small><br>{escape(' · '.join(heard))}</p>" if heard else '')
            + "</div>")
    gap_checks = report.get('gap_word_checks') or []
    gaps_part = ''
    if gap_checks:
        heading = escape(t('doubtful_gap_words_heading', lang))
        intro = escape(t('doubtful_gap_words_intro', lang))
        parts = [f"<h2>{heading}</h2><p class='muted'>{intro}</p>"]
        for check in gap_checks:
            words = ''.join(f"<p><strong>{escape(word['text'])}</strong> "
                            f"<small>{word_clock(word['start'])}–{word_clock(word['end'])}</small></p>"
                            for word in check['words'])
            qwen = (check.get('qwen') or {}).get('text') or t('doubtful_gap_words_qwen_missing', lang)
            parts.append(f"<div class='doubtful-row'><p class='muted'>{escape(check['reader'])}</p>{words}"
                         f"<p><small class='muted'>{escape(t('doubtful_qwen_reading', lang))}</small><br>{escape(qwen)}</p></div>")
        gaps_part = ''.join(parts)
    switches = render_switch_report(report.get('switch_report'), lang)
    checks = quality_section(report, lang)
    quiet = any(sections.values()) or bool(gap_checks or switches or checks)
    media = f"<p class='muted'>{escape(str(report.get('media_name', '')))}</p>"
    quiet_part = ''.join(f"<h2>{escape(t(f'doubtful_{key}_heading', lang))}</h2>"
                         f"<p class='muted'>{escape(t(f'doubtful_{key}_intro', lang).format(count=len(listed)))}</p>{''.join(listed)}"
                         for key, listed in sections.items() if listed)
    if quiet and not report['rows']:
        head = media
    else:
        headings = {'reading_conflict': 'doubtful_reading_conflict_heading',
                    'review': 'doubtful_heading', 'reader_fallback': 'doubtful_reader_fallback_heading'}
        head = media + ''.join(f"<h2>{escape(t(headings[key], lang))}</h2>{''.join(blocks)}"
                               for key, blocks in row_sections.items() if blocks)
        if not report['rows']:
            head += f"<p class='muted'>{escape(t('doubtful_empty', lang))}</p>"
    return (f"<div class='card'>{head}{checks}{quiet_part}{gaps_part}{switches}"
            f"<p><a href='/queue'>{escape(t('doubtful_back', lang))}</a></p></div>")
