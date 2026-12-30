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
    from target_outcome import lookup
    data['live_outcomes'] = _with_stops(lookup(config_dir, job_id), data.get('target_outcomes'))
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
        if item['kind'] == 'reading':
            ms = round(b*1000)-round(a*1000)
            if ms > 0:
                status += f' · {ms} ms'
                chars = item.get('chars')
                if type(chars) is int and 0 < chars < 10**6:
                    speed = f'{chars * 1000 / ms:.1f}'
                    status += ' · ' + (speed+' chars/s' if index else speed.replace('.', ',')+' tecken/s')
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


def coverage_section(report, lang):
    labels = {
        'empty': ('Tomt läsarsvar', 'Empty reading'),
        'no_timed_words': ('Inga tidsatta ord', 'No timed words'),
        'target_missing': ('Avskrift utan måltext', 'Transcript without target text'),
        'not_read': ('Ingen bekräftad läsning', 'No confirmed reading'),
        'budget': ('Gräns för omläsningar nådd', 'Reread limit reached'),
        'rejected': ('Läsningen underkänd', 'Reading rejected'),
        'unavailable': ('Modellstöd saknas eller är pausat', 'Reader unavailable or paused'),
        'shifted_duplicate': ('Möjlig tidsförskjuten dubblett', 'Possible time-shifted duplicate'),
        'invalid_evidence': ('Ogiltigt ord- eller tidsunderlag', 'Invalid words or timing'),
        'no_speech_support': ('Talstöd saknas för orden', 'Words lack speech evidence'),
        'music_without_strict_speech': ('Musik utan tydligt talstöd', 'Music without clear speech evidence'),
        'overlap': ('Befintlig replik överlappar', 'Overlapping cue'),
        'missing_speech_support': ('Tillräckligt talstöd saknas', 'Insufficient speech evidence'),
        'export_failed': ('Exporten misslyckades', 'Export failed')}
    blocks = []
    en = int(lang == 'en')
    captions = {
        'overlap': labels['overlap'], 'missing_speech_support': labels['missing_speech_support'],
        'already_recovered': ('Redan återfunnen', 'Already recovered'),
        'budget': ('Försöksgräns', 'Limit reached'), 'paused': ('Pausad', 'Paused'),
        'unsupported_language': ('Språkstöd saknas', 'Unsupported language'),
        'witness_unavailable': ('Kontrolläsare saknas', 'Witness unavailable'),
        'timed': ('Tidsatt', 'Timed'), 'skipped': ('Överhoppad', 'Skipped'),
        'recovered': ('Återfunnen', 'Recovered'), 'empty': ('Tomt svar', 'Empty result'),
        'unavailable': ('Otillgänglig', 'Unavailable'), 'rejected': ('Underkänd', 'Rejected')}

    def caption(code):
        return captions.get(code, (code, code))[en]

    budgets = report.get('review_budgets') or {}
    if budgets:
        title = ('Kontroller av ljudet', 'Audio checks')[en]
        headings = ('Möjliga · valda · utförda · återvunna', 'Possible · selected · performed · recovered')[en]
        names = {'short': ('Korta luckor', 'Short gaps'), 'music': ('Musik', 'Music'),
                 'unread': ('Oläst tal', 'Unread speech'), 'weak': ('Svagt tal', 'Faint speech'),
                 'unread_language': ('Språkbyte', 'Language switch'), 'short_timing': ('Ordtider', 'Word times'),
                 'cue_tails': ('Slutord', 'Final words')}
        entries = []
        for name, stats in budgets.items():
            counts = ' · '.join(str(stats.get(k, 0)) for k in ('possible','selected','performed','recovered'))
            label = names.get(name, (name,name))[en]
            reasons = {}
            for item in [*stats.get('excluded', []), *stats.get('skipped', [])]:
                reason = item.get('reason') or 'unknown'
                reasons[reason] = reasons.get(reason, 0) + 1
            if stats.get('reason') and stats.get('selected', 0) > stats.get('performed', 0):
                reasons[stats['reason']] = stats['selected'] - stats['performed']
            detail = ', '.join(f'{caption(reason)} ({n})' for reason,n in reasons.items())
            entries.append(f"<li>{escape(label)} · {escape(counts)} <small>{escape(detail)}</small></li>")
        blocks.append(f"<details><summary>{title}</summary><p>{headings}</p><ul>{''.join(entries)}</ul></details>")
    for key, result in (report.get('speech_coverage') or {}).items():
        gaps = result.get('gaps') or []
        if not gaps:
            continue
        heading = ('Möjligt tal utan tidsatta ord', 'Possible speech without timed words')[en]
        intro = ('Detektorn kan även ta med pauser och musik.', 'Detections may include pauses and music.')[en]
        entries = []
        for gap in gaps:
            reason = labels.get(gap['reason'], ('Okänd orsak', 'Unknown reason'))[en]
            identity = ' · '.join(str(v) for v in (gap.get('language'), gap.get('speaker')) if v is not None)
            history = (result['attempts'][i] for i in gap['attempts'])
            attempts = ', '.join(f"{r.get('reader') or r['stage']} ({caption(r['status'])})" for r in history)
            entries.append(f"<li>{word_clock(gap['start'])}–{word_clock(gap['end'])} · {escape(identity)} "
                           f"{reason} <small>{escape(attempts)}</small></li>")
        blocks.append(f"<details><summary>{heading} · {escape(key.upper())} ({len(entries)})</summary>"
                      f"<p>{intro}</p><ul>{''.join(entries)}</ul></details>")
    return ''.join(blocks)


def _gap_label(code, lang):
    labels = {'review_budget': ('gräns för omförsök nådd','retry limit reached'),
              'review_budget_unavailable': ('kvot otillgänglig','budget unavailable'),
              'context_limit': ('för lång fråga eller svar','input or response too long'),
              'COVERAGE': ('ofullständigt svar','incomplete answer'),
              'QUOTE': ('ogiltigt citat','invalid quotation'),
              'transport': ('avbruten anslutning','connection interrupted')}
    return labels.get(code, ('utan giltigt svar','without a valid answer'))[lang=='en']


def review_lines(counts, lang):
    states = {'complete': ('Fullständig', 'Complete'), 'partial': ('Delvis utförd', 'Partial'),
              'source_checked': ('Även källkontroll', 'Includes source checks'),
              'not_reviewed': ('Utebliven', 'Not performed'), 'off': ('Avstängd', 'Off')}
    for target, info in (counts if isinstance(counts, dict) else {}).items():
        if not isinstance(info, dict) or info.get('state') not in states:
            continue
        label = states[info['state']][lang == 'en']
        if info.get('state') == 'complete' and 'current' in info and info['current'] != info.get('planned'):
            label = 'First pass complete' if lang=='en' else 'Första granskningen klar'
        n, total = info.get('reviewed', 0), info.get('planned', 0)
        changed, left = info.get('changed', 0), info.get('remaining', 0)
        text = (f'{target.upper()} · Review · {label} · {n} of {total} source rows · {changed} changed · {left} findings left'
                if lang == 'en' else
                f'{target.upper()} · Granskning · {label} · {n} av {total} källrader · {changed} ändrade · {left} kvarstående fynd')
        if info['state'] == 'off':
            yield escape(text)
            continue
        if 'source_checked' in info:
            for key, sv, en in (('source_checked','källkontrollerade','source checked'),
                                ('overlap','med flera kontroller','checked more than once'),
                                ('missing','utan kontroll','unchecked')):
                if key in info:
                    text += f" · {info[key]} {en if lang == 'en' else sv}"
        for key, sv, en in (('source_only','enbart källkontroll','source only'),
                            ('extra_requests','extra frågor','extra requests'),
                            ('shape_warnings','formvarningar','shape warnings'),
                            ('restored','återställda','restored')):
            if info.get(key):
                text += f" · {info[key]} {en if lang=='en' else sv}"
        if 'current' in info:
            current, stale = info['current'], info.get('stale_context',0)
            text += (f" · {current} current comparisons · {stale} with changed context" if lang=='en'
                     else f" · {current} aktuella jämförelser · {stale} med ändrat sammanhang")
        if info.get('trial_invalid'):
            text += ' · Invalid source check' if lang == 'en' else ' · Ogiltig källkontroll'
        if info.get('missing_reasons'):
            text += ' · ' + ', '.join(f"{n} {_gap_label(code,lang)}" for code,n in info['missing_reasons'].items())
        if info.get('reason') and (lang != 'en' or not info.get('missing_reasons')):
            text += ' · ' + str(info['reason'])
        yield escape(text)


def _with_stops(verified, reported):

    combined = dict(verified)
    if isinstance(reported, dict):
        for key, entry in reported.items():
            if key in ('sv', 'en') and isinstance(entry, dict) and entry.get('grade') == 'rejected':
                combined.setdefault(key, entry)
    return combined


def outcome_lines(outcomes, lang):
    from target_outcome import LABELS
    for target, result in outcomes.items():
        labels = LABELS.get(result.get('grade'))
        if labels:
            yield escape(f"{target.upper()} · {labels[lang == 'en']}")


def queue_review(config_dir, job_id, lang):
    from target_outcome import lookup
    outcomes = lookup(config_dir, job_id)
    lines = []
    # The first member is a small summary. Avoid loading transcripts on queue refresh.
    try:
        with report_path(config_dir, job_id).open(encoding='utf-8') as stream:
            prefix = stream.read(8192)
        match = re.match(r'\{\s*"review_counts"\s*:\s*', prefix)
        if match:
            counts, end = json.JSONDecoder().raw_decode(prefix, match.end())
            lines.extend(review_lines(counts, lang))
            summary = re.compile(r'\s*,\s*"target_outcomes"\s*:\s*').match(prefix, end)
            if summary:
                reported, _ = json.JSONDecoder().raw_decode(prefix, summary.end())
                outcomes = _with_stops(outcomes, reported)
    except (OSError, ValueError, TypeError):
        pass
    lines[:0] = outcome_lines(outcomes, lang)
    return ''.join(f"<br><small class='muted'>{line}</small>" for line in lines)


def audio_review_lines(report, lang):
    en = lang == 'en'
    risk = report.get('speech_risks') or {}
    lines = []
    lost = report.get('untimed_words')
    if type(lost) is int and lost > 0:
        lines.append(('Words without measured duration ' if en else 'Ord utan uppmätt längd ') + str(lost))
    forced = report.get('forced_language') or {}
    if isinstance(forced, dict) and forced:
        labels = (('checked', 'kontrollerade', 'checked'), ('confirmed', 'bekräftade', 'confirmed'),
                  ('unconfirmed', 'obekräftade', 'unconfirmed'), ('conflict', 'språkkonflikter', 'language conflicts'),
                  ('skipped', 'överhoppade', 'skipped'), ('unavailable', 'ej tillgänglig', 'unavailable'))
        fields = [f'{english if en else sv} {forced[k]}' for k, sv, english in labels if type(forced.get(k)) is int]
        if fields:
            lines.append(' · '.join(['Local language checks' if en else 'Lokala språkkontroller', *fields]))
    if isinstance(risk, dict):
        labels = {
            'witness_outside_gap': ('kontrollord utanför luckan', 'witness outside gap'),
            'witness_window_edge': ('kontrollord vid fönstergränsen', 'witness at window boundary'),
            'mixed_row': ('del av replik i annat språk', 'part of a line in another language'),
            'partial_replacement': ('ofullständig ersättning', 'incomplete replacement'),
            'language_check_unavailable': ('språkkontroll saknas', 'language check unavailable'),
            'unknown_language': ('okänt språk', 'unknown language'),
            'budget_exhausted': ('kontrollgräns nådd', 'check limit reached'),
            'unsupported_words': ('ord utan stöd', 'unsupported words'),
            'no_independent_witness': ('oberoende stöd saknas', 'no independent witness'),
            'invalid_witness_times': ('ogiltiga kontrolltider', 'invalid witness times'),
            'unverified_witness': ('obekräftad kontrolläsning', 'unverified witness'),
            'disagreement': ('olika läsningar', 'readers disagree'),
        }
        counts = risk.get('statuses')
        if isinstance(counts, dict):
            fields = [f'{names[en]} {counts[k]}' for k, names in labels.items()
                      if type(counts.get(k)) is int and counts[k] > 0]
            if fields:
                lines.append(' · '.join(['Speech check' if en else 'Talkontroll', *fields]))
        parts = risk.get('parts')
        for index, part in enumerate(parts[:3] if isinstance(parts, list) else [], 1):
            if not isinstance(part, dict) or not all(type(part.get(k)) is int for k in ('selected', 'possible')):
                continue
            seconds = part.get('remaining_seconds')
            if not part['possible'] or type(seconds) not in (int, float):
                continue
            ratio = f"{part['selected']}/{part['possible']}"
            duration = f'{seconds:g}' if en else f'{seconds:g}'.replace('.', ',')
            lines.append(f'Third {index} · {ratio} selected · {duration} s not selected' if en else
                         f'Tredjedel {index} · {ratio} valda · {duration} s utanför urvalet')
    return [f'<p>{escape(line)}</p>' for line in lines]


def review_section(report, lang):
    lines = [f'<p><strong>{line}</strong></p>' for line in outcome_lines(report.get('live_outcomes', {}), lang)]
    lines.extend(audio_review_lines(report, lang))
    for target, state in (report.get('file_outcomes') or {}).items():
        label = {'saved': ('Fil sparad','File saved'), 'blocked': ('Export stoppad','Export blocked'),
                 'remarks': ('Fil sparad med anmärkningar','File saved with remarks')}.get(state)
        if label:
            lines.append(f"<p><strong>{escape(target.upper())} · {label[lang=='en']}</strong></p>")
    lines.extend(f'<p><strong>{line}</strong></p>' for line in review_lines(report.get('review_counts'), lang))
    for target, summary in (report.get('translation_blocked') or {}).items():
        heading = 'Translation unavailable' if lang=='en' else 'Översättning saknas'
        for row in summary.get('rows', ()):
            label = f"{target.upper()} · {heading} · #{row.get('id')} · {row.get('source') or '?'}"
            lines.append('<p>' + escape(label) + '</p>')
    rejected = report.get('rejected_segments') or []
    if rejected:
        heading = 'Discarded readings' if lang=='en' else 'Förkastade läsningar'
        lines.append(f'<details><summary>{heading} ({len(rejected)})</summary>')
        for item in rejected:
            detail = f"{item.get('start')}–{item.get('end')} s · {item.get('reason')}"
            lines.append('<p>' + escape(detail) + '</p>')
        lines.append('</details>')
    for target, gaps in (report.get('review_gaps') or {}).items():
        if not gaps:
            continue
        title = 'Without review' if lang=='en' else 'Utan granskning'
        lines.append(f'<details><summary>{escape(target.upper())} · {title} ({len(gaps)})</summary>')
        for item in gaps:
            cues = ', '.join(map(str,item.get('cues', ())))
            interval = '–'.join(f'{v:.2f}' for v in (item.get('start'),item.get('end')) if type(v) in (float,int))
            label = f"#{item.get('id')} · {interval} s · {_gap_label(item.get('reason'),lang)}"
            lines.append('<p>' + escape(label + (' · SRT ' + cues if cues else '')) + '</p>')
        lines.append('</details>')
    for target, decisions in (report.get('review_decisions') or {}).items():
        if not isinstance(decisions,dict):
            continue
        ledger = decisions.get('ledger')
        if isinstance(ledger, dict):
            for source, terms in (
                (ledger, [('total', 'förslag', 'proposals'), ('omitted', 'utelämnade i detaljlistan', 'omitted from details')]),
                (ledger.get('outcomes'), [('adopted', 'antagna', 'adopted'), ('kept', 'avvisade', 'declined'),
                                         ('superseded', 'ersatta', 'superseded'), ('reverted', 'återställda', 'reverted')]),
                (ledger.get('file'), [('verified', 'verifierade i fil', 'verified in file'),
                                      ('unverified', 'utan säker koppling', 'unverified'),
                                      ('blocked', 'stoppade', 'blocked'), ('changed', 'ändrade i fil', 'changed in file'),
                                      ('not_written', 'ej skrivna', 'not written')])):
                if isinstance(source, dict):
                    values = [f"{source[k]} {en if lang=='en' else sv}" for k, sv, en in terms
                              if type(source.get(k)) is int and source[k] > 0]
                    if values:
                        lines.append('<p>'+escape(' · '.join([target.upper()] + values))+'</p>')
        batch = decisions.get('repair_batch')
        if isinstance(batch, dict):
            title = 'Grouped repairs' if lang == 'en' else 'Grupperad rättning'
            terms = [('rows','rader','rows'), ('requests','anrop','requests'), ('retries','omförsök','retries'),
                     ('accepted','godtagna svar','accepted answers'), ('changed','ändrade rader','changed rows')]
            values = [f"{batch[k]} {en if lang=='en' else sv}" for k, sv, en in terms if type(batch.get(k)) is int]
            lines.append('<p>'+escape(' · '.join([target.upper(), title] + values))+'</p>')
        codes = {'QUOTE':('citat','quote'), 'COVERAGE':('täckning','coverage'),
                 'REASON':('motivering','reason'), 'CONTRADICTION':('motsägelse','contradiction'),
                 'REPETITION':('upprepning','repetition'), 'FORMAT':('format','format')}
        refusals = decisions.get('refusals') or {}
        if isinstance(refusals,dict) and refusals:
            parts = [f"{label[lang=='en']} {refusals[k]}" for k,label in codes.items() if type(refusals.get(k)) is int]
            heading = 'Rejected reviews' if lang=='en' else 'Underkända granskningssvar'
            lines.append(f"<p>{escape(target.upper())} · {heading} · {' · '.join(parts)}</p>")
        traffic = decisions.get('comparison_traffic')
        if traffic:
            heading = 'Comparison requests' if lang=='en' else 'Jämförelser'
            terms = [('questions','frågor','questions'),('dispatches','utskick','dispatches'),
                     ('answers','svar','answers'),('errors','fel','errors')]
            values = [f"{traffic[k]} {en if lang=='en' else sv}" for k,sv,en in terms if k in traffic]
            lines.append('<p>'+escape(' · '.join([target.upper(),heading,*values]))+'</p>')
        outcomes = decisions.get('outcomes')
        if isinstance(outcomes,dict) and outcomes and all(type(n) is int for n in outcomes.values()):
            adopted = sum(v for k,v in outcomes.items() if k.startswith('adopted_'))
            heading = 'Accepted after comparison' if lang=='en' else 'Antagna efter jämförelse'
            lines.append(f"<p>{escape(target.upper())} · {heading} · {adopted}/{sum(outcomes.values())}</p>")
    counts = report.get('edge_counts')
    if isinstance(counts,dict) and any(type(v) is int and v>0 for v in counts.values()):
        labels = {'covered_by_neighbor':('Täckt av granne','Covered by neighbour'),
                  'acoustic_confirmed':('Bekräftad i ljud','Confirmed in audio'),
                  'supported_completion':('Kompletterad','Completed'),
                  'still_unclear':('Fortsatt oklar','Still unclear'),
                  'unplaced':('Saknar entydig rad','No unique owner')}
        lines.append('<p>'+('Speech boundaries' if lang=='en' else 'Replikgränser')+' · '+
                     ' · '.join(f"{names[lang=='en']} {counts[k]}" for k,names in labels.items()
                                if type(counts.get(k)) is int)+'</p>')
    for target, check in (report.get('export_checks') or {}).items():
        if not isinstance(check, dict):
            continue
        facts = check.get('facts')
        if isinstance(facts, dict):
            terms = [('uncertain','osäker betydelse','uncertain meaning'),
                     ('unmapped','oklar radkoppling','unclear row mapping'),
                     ('unverified','osäker källa','uncertain source'),
                     ('unsupported','språkstöd saknas','unsupported language')]
            for field, sv, en in terms:
                reasons = facts.get(field)
                if isinstance(reasons, dict):
                    n = sum(value for value in reasons.values() if type(value) is int and value > 0)
                    if n:
                        lines.append(f"<p>{escape(target.upper())} · {en if lang=='en' else sv} · {n}</p>")
        if check.get('reason') in ('fact_contradiction', 'amount_contradiction'):
            title = 'Conflict with source' if lang == 'en' else 'Motsäger källan'
            for conflict in (check.get('conflicts') or [])[:64]:
                if isinstance(conflict, dict) and type(conflict.get('cue')) is int:
                    details = ' · '.join(str(conflict.get(k) or '')[:96] for k in ('fact','reason'))
                    lines.append(f"<p>{title} · SRT {conflict['cue']} · {escape(details)}</p>")
        if not (check.get('blocked') or check.get('extreme')):
            continue
        label = (('Export blocked' if lang == 'en' else 'Export stoppad') if check.get('blocked')
                 else ('Very short subtitle' if lang == 'en' else 'Extremt kort visning'))
        lines.append(f'<p><strong>{escape(target.upper())} · {label}</strong></p>')
        if type(check.get('extreme')) is int:
            lines.append(f"<p>{check['extreme']} &lt; 200 ms</p>")
        for event in (check.get('events') or [])[:64]:
            if isinstance(event,dict) and all(type(event.get(k)) is int for k in ('cue','start_ms','end_ms')):
                reason = {'extreme_sequence': ('Flera korta i följd', 'Short sequence'),
                          'extrem_kort': ('Styrkt kort replik', 'Verified short cue'),
                          'unsupported_time': ('Osäkra ordtider', 'Uncertain word times')}.get(event.get('reason'))
                if reason:
                    lines.append(f"<p>SRT {event['cue']} · {event['start_ms']}–{event['end_ms']} ms · {reason[lang == 'en']}</p>")
        if type(check.get('omitted')) is int and check['omitted'] > 0:
            lines.append(f"<p>+{check['omitted']}</p>")
    for target, stats in (report.get('reading_budget') or {}).items():
        if not isinstance(stats, dict) or not all(type(stats.get(key)) is int for key in ('requested','changed','unchanged')):
            continue
        label = (f"Short forms · {stats['requested']} requested · {stats['changed']} changed · {stats['unchanged']} unchanged"
                 if lang == 'en' else
                 f"Kortformer · {stats['requested']} begärda · {stats['changed']} ändrade · {stats['unchanged']} oförändrade")
        terms = [('questions', 'frågor', 'questions'), ('accepted', 'godtagna', 'accepted'),
                 ('reused', 'återanvända', 'reused'), ('gained_ms', 'ms vunna', 'ms gained')]
        values = [f"{stats[k]} {en if lang == 'en' else sv}" for k, sv, en in terms if type(stats.get(k)) is int]
        lines.append('<p>' + escape(' · '.join([target.upper(), label] + values)) + '</p>')
    for target, audit in (report.get('reading_576') or {}).items():
        joining = audit.get('joining') if isinstance(audit, dict) else None
        if isinstance(joining, dict) and all(type(joining.get(k)) is int for k in ('joined','considered','gained_ms')):
            count, total, gain = (joining[k] for k in ('joined','considered','gained_ms'))
            label = (f'{count} of {total} pairs joined · {gain} ms gained' if lang == 'en' else
                     f'{count} av {total} par sammanfogade · {gain} ms vunna')
            lines.append(f"<p>{escape(target.upper())} · {label}</p>")
    for target, stats in (report.get('reading_summary') or {}).items():
        if not isinstance(stats, dict) or not all(type(stats.get(key)) is int for key in
                ('missing_ms','worst_ms','under_one_second','short','fast','very_fast')):
            continue
        summary = (('Reading time deficit', 'total', 'worst', 'under', 'over', 'chars/s') if lang == 'en'
                   else ('Lästidsbrist', 'totalt', 'som mest', 'under', 'över', 'tecken/s'))
        title, total, worst, under, over, cps = summary
        label = (f"{target.upper()} · {title} · {stats['missing_ms']} ms {total} · {stats['worst_ms']} ms {worst}"
                 f" · {stats['under_one_second']} {under} 1 s · {stats['short']} {under} {('1.2' if lang == 'en' else '1,2')} s"
                 f" · {stats['fast']} {over} 16 {cps} · {stats['very_fast']} {over} 20 {cps}")
        lines.append(f"<p>{escape(label)}</p>")
    bounds = {'next_cue': ('nästa text','next cue'), 'next_voice': ('nästa röst','next voice'),
              'hold_cap': ('förlängningsgräns','hold limit'), 'max_duration': ('maximal visningstid','duration limit'),
              'media_end': ('medieslut','media end'), 'layout_split': ('delad text','split cue'),
              'joined_fragments': ('sammanfogning','joined fragments'), 'no_speech_evidence': ('talstöd saknas','no speech evidence')}
    for target, findings in report.get('review_findings', {}).items():
        for flag in findings:
            cues = ', '.join(map(str, flag.get('cues', [])))
            source = 'Source' if lang == 'en' else 'Källrad'
            label = f"{target.upper()} · {source} #{flag['id']}" + (f' · SRT {cues}' if cues else '')
            lines.append(f"<p>{escape(label)} · {escape(str(flag.get('reason', '')))}</p>")
    for target, items in report.get('reading_shortages', {}).items():
        for item in items:
            reason = 'more reading time needed' if lang == 'en' else 'längre lästid behövs'
            bound = bounds.get(item.get('reason'))
            if bound:
                reason += ' · ' + bound[lang == 'en']
            lines.append(f"<p>{escape(target.upper())} · SRT {int(item['cue'])} · {int(item['missing_ms'])} ms {reason}</p>")
    return ''.join(lines)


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
    coverage = coverage_section(report, lang)
    review = review_section(report, lang)
    quiet = bool(review) or bool(coverage) or any(sections.values()) or bool(gap_checks or switches or checks)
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
    return (f"<div class='card'>{head}{review}{checks}{coverage}{quiet_part}{gaps_part}{switches}"
            f"<p><a href='/queue'>{escape(t('doubtful_back', lang))}</a></p></div>")
