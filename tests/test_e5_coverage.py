import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import unread_speech
from language_readers import GENERALIST
import doubtful_report
import language_regions
from speech_coverage import audit, for_target, internal_speech
from speech_intervals import subtract, union
import worker


def span(a, b, **kw):
    return dict(start=a, end=b, **kw)


def cue(a, b, language='fr', **kw):
    return span(a, b, source='Bonjour.', source_language=language, asr_words=[span(a, b, text='Bonjour.')], **kw)


class Trace(unittest.TestCase):
    def test_overlap_with_margin_is_only_2300_ms(self):
        unit = span(0, 10, status='candidate', language='da')
        rows = [cue(0.2, 1.2, 'da'), cue(1.25, 2.2, 'da')]
        self.assertAlmostEqual(
            sum(b - a for a, b in union([(r['start'] - 0.15, r['end'] + 0.15) for r in rows])), 2.30
        )
        self.assertEqual(len(language_regions.unread_speech_regions([unit], rows, 12)), 1)
        result = audit(dict(strict_speech=[unit]), {}, rows)
        self.assertEqual(result['intervals'][0]['transcript'], [(0.2, 1.2), (1.25, 2.2)])
        self.assertEqual(len(result['gaps']), 2)
        self.assertEqual(result['intervals'][0]['between_words'], [(1.2, 1.25)])

    def test_nested_duplicate_and_touching_spans(self):
        self.assertEqual(list(subtract([(0, 3), (4, 7)], union([(1, 2), (2, 5), (2, 3)]))), [(0, 1), (5, 7)])

    def test_ownership_alone_is_not_an_attempt_at_either_boundary(self):
        for length in (0.399, 0.4, 0.45, 0.49, 0.5, 0.501):
            gap = span(5.6, 5.6 + length)
            regions = [span(0, 5.6), span(gap['end'], 9)]
            available = language_regions.uncovered_intervals(regions, 9, minimum=0.4)
            self.assertEqual(bool(available), length >= 0.4)
            routing = dict(strict_speech=[gap], unconfirmed_observations=[gap])
            report = audit(routing, dict(regions=regions), [])
            (missing,) = report['gaps']
            self.assertEqual(missing['reason'], 'not_read')
            self.assertFalse(missing['attempts'])
            self.assertAlmostEqual(missing['end'] - missing['start'], length)

    def test_a_merged_region_does_not_consume_speech_between_observations(self):
        for gap in (8.0, 8.1):
            for lang in ('sv', 'fr', 'da', 'en', 'de'):
                units = [span(a, b, language=lang, status='candidate') for a, b in [(0, 2), (2 + gap, 4 + gap)]]
                routing = dict(units=units, strict_speech=[span(4.5, 7.5)])
                primary = language_regions.regions(units, 14)
                inside = list(internal_speech(routing, primary))
                self.assertEqual(bool(inside), gap == 8)
                if inside:
                    (retry,) = language_regions.unread_speech_regions(inside, [], 14)
                    self.assertEqual((retry['owner_start'], retry['owner_end']), (4.5, 7.5))
                else:
                    self.assertTrue(
                        any(
                            a <= 4.5 and b >= 7.5
                            for a, b in language_regions.uncovered_intervals(
                                [span(r['owner_start'], r['owner_end']) for r in primary], 14
                            )
                        )
                    )
                (missing,) = audit(routing, {}, [cue(0, 2, lang), cue(2 + gap, 4 + gap, lang)])['gaps']
                self.assertEqual((missing['start'], missing['end']), (4.5, 7.5))

    def test_parallel_speakers_and_languages_are_separate(self):
        routing = dict(
            strict_speech=[
                span(1, 2, language=lang, speaker=s) for lang, s in [('fr', 'A'), ('fr', 'B'), ('de', 'A')]
            ]
        )
        gaps = audit(routing, {}, [cue(1, 2, speaker='A')])['gaps']
        self.assertEqual({(g['language'], g['speaker']) for g in gaps}, {('fr', 'B'), ('de', 'A')})

    def test_empty_generalist_and_specialist_keep_the_same_timed_reason(self):
        for device in ('cpu', 'nvidia-cuda', 'cloud-gpu'):
            for fallback in (False, True):
                plan = dict(
                    readings=[],
                    regions=[dict(language='fr', missing_pack='fr', reader=GENERALIST, generalist=True)]
                    if fallback
                    else [],
                )
                unit = span(2, 3, language='fr', status='candidate')
                w = Mock(SourceQualityError=ValueError)
                w.read_language_region.return_value = dict(text='', items=[])
                result = unread_speech.read_unread_speech(
                    w, {'id': 1}, None, Mock(), device, None, [unit], [], plan, Path('/tmp'), 8
                )
                self.assertEqual(len(result['specialist_unread']), 1)
                (missing,) = audit(dict(strict_speech=[unit]), plan, [])['gaps']
                self.assertEqual(missing['reason'], 'empty')
                self.assertEqual(len(missing['attempts']), w.read_language_region.call_count)
                self.assertTrue(all(c.args[3] == device for c in w.read_language_region.call_args_list))

    def test_written_targets_are_independent_and_extra_display_time_is_not_speech(self):
        source = [cue(1, 2, id=0), cue(2.5, 3, id=1)]
        job = dict(id=19, language_routing=dict(strict_speech=[span(1, 3)]), _coverage_source=source)
        for_target(job, 'sv', [dict(source[0], end=3.0, sv='Hej'), dict(source[1], sv='')])
        for_target(job, 'en', [dict(row, en='Hello') for row in source])
        sv, en = [job['speech_coverage'][k] for k in ('sv', 'en')]
        self.assertEqual(sv['gaps'][0]['start'], 2)
        self.assertEqual(sv['gaps'][0]['reason'], 'target_missing')
        self.assertEqual(en['gaps'][0]['end'], 2.5)
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(worker, 'DOUBTFUL_REPORTS', Path(d) / 'doubtful-lines'),
        ):
            worker.save_doubtful_report(job, Path('sample'), [])
            report = doubtful_report.load_report(d, 19)
            html = doubtful_report.render_report_content(report)
            self.assertIn('Avskrift utan måltext', html)
            self.assertIn('00:02.500', html)
            self.assertEqual(set(report['speech_coverage']), {'en', 'sv'})
            json.dumps(report, allow_nan=False)

    def test_missing_export_and_html_escaping(self):
        job = dict(language_routing=dict(strict_speech=[span(0, 0.15, speaker='<b>')]))
        for_target(job, 'en', [], unavailable='export_failed')
        html = doubtful_report.coverage_section(job, 'en')
        self.assertIn('&lt;b&gt;', html)
        self.assertIn('Export failed', html)

    def test_inventory_recovers_internal_speech_on_all_routes(self):
        import speech_inventory
        import wave

        for device in ('cpu', 'nvidia-cuda', 'cloud-vast'):
            with self.subTest(device=device), tempfile.TemporaryDirectory() as d:
                audio = Path(d) / 'audio.wav'
                with wave.open(str(audio), 'wb') as out:
                    out.setparams((1, 2, 16000, 0, 'NONE', ''))
                    out.writeframes(bytes(14 * 32000))
                units = [
                    span(0, 2, language='fr', status='candidate'),
                    span(10, 12, language='fr', status='candidate'),
                ]
                direct = dict(method=speech_inventory.DIRECT_METHOD, units=units)
                speech = [span(0, 2), span(4.5, 7.5), span(10, 12)]
                job = dict(id=-1, language_routing=direct)
                models = Mock()
                reads = []

                def recover(*args, **kwargs):
                    job['language_routing'] = dict(strict_speech=speech, speech=speech, units=[])
                    return [], audio

                def read(job, media, models, actual, region, clip, *, pcm_source):
                    self.assertEqual((actual, pcm_source), (device, audio))
                    clip.write_bytes(b'abc')
                    reads.append((region['owner_start'], region['owner_end']))
                    words = (
                        [('Salut.', 0.0, 2.0), ('Bonsoir.', 10.0, 12.0)]
                        if len(reads) == 1
                        else [('Bonjour.', 0.5, 3.5)]
                    )
                    return dict(
                        text=' '.join(t for t, a, b in words), items=[span(a, b, text=t) for t, a, b in words]
                    )

                with (
                    patch.object(
                        speech_inventory, 'route', return_value=(language_regions.regions(units, 14), audio)
                    ),
                    patch.object(speech_inventory, 'recover_routing', side_effect=recover),
                    patch.object(worker, 'UNREAD_SPEECH_ENABLED', True),
                    patch.object(worker, 'STANDARD_PIPELINE', False),
                    patch.object(worker, 'read_language_region', side_effect=read),
                    patch.object(worker, 'save_asr_trace'),
                    patch.object(worker, 'update_job'),
                    patch.object(worker, 'check_cancelled'),
                    patch.object(worker, 'release_cloud_gpu_memory'),
                    patch('language_switch_report.collect') as dormant,
                ):
                    rows = speech_inventory.read_inventory(
                        worker,
                        job,
                        Path('synthetic'),
                        models,
                        device,
                        dict(duration_seconds=14.0, audio_sha256='fixture'),
                        d,
                    )
                    dormant.assert_not_called()
                self.assertEqual(reads, [(0.0, 14.0), (4.5, 7.5)])
                self.assertEqual([r['source'] for r in rows], ['Salut.', 'Bonjour.', 'Bonsoir.'])
                self.assertEqual(job['language_reader_plan']['speech_coverage']['gaps'], [])

    def test_gap_check_and_missing_word_times_are_not_silently_discarded(self):
        item = span(5, 5.25, language='es', status='candidate')
        result = audit(dict(gap_check=dict(units=[item])), {}, [dict(item, source='Sí', asr_words=[])])
        self.assertEqual(result['gaps'][0]['reason'], 'not_read')

    def test_subword_spaces_keep_attempts_without_turning_into_missing_dialogue(self):
        r = span(1, 2, language='fr', status='candidate')
        plan = dict(readings=[dict(r, reader=dict(id='fr'), status='timed', reading=dict(text='test'), rows=[{}])])
        result = audit(dict(strict_speech=[r]), plan, [cue(1, 1.3), cue(1.38, 2)])
        self.assertFalse(result['gaps'])
        self.assertEqual(result['intervals'][0]['between_words'], [(1.3, 1.38)])
        self.assertEqual(result['attempts'][result['intervals'][0]['attempts'][0]]['reader'], 'fr')
