"""Synthetic disagreement after a timed primary pass. Never read a real media file or load a model."""
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import cloud_runtime
import region_routing
import doubtful_report
import language_evidence as evidence
import language_inventory
import language_regions
from model_checks import Checks, RequiredCheckFailed


def label(language, source_sha256='a'*64, **kwargs):
    return dict(language=language, source_sha256=source_sha256, validation=dict(status='valid'), **kwargs)


def witness():
    return dict(qwen='Un autre chemin', v2='La luna sale', v2_language='es',
                v2_language_probability=.52, v2_no_speech_prob=.15)


def weak(start=12., end=13., lang='fr'):
    unit = dict(start=start, end=end, vad_speech=False, strict_vad_speech=False,
                native_observations=[dict(start=start, end=end, language=lang, language_probability=.55)])
    first = language_regions.decide(unit, label(lang), label(lang, probability=.44))
    second = language_regions.decide(unit, label(lang), label(lang, probability=.48))
    third = language_regions.decide_third(dict(second, previous_evidence=first), label('de', probability=.63))
    return evidence.decide_evidence(third, {}, witness())


def primary():
    return [dict(status='timed', language='fr', rows=[dict(start=1., end=2.)])]


def checks_for(units):
    info = {}
    checks = Checks(info, 'cpu')
    for unit in units:
        for model in ('qwen3-asr', 'whisper-large-v2'):
            checks.record(unit, model, 'completed', cached=True)
    return info


class DialogueGaps(TestCase):
    def test_decision_is_delayed_until_final_recovery_and_does_not_change_source(self):
        for lang in ('fr', 'ko', 'sv', 'ar'):
            with self.subTest(lang=lang):
                unit = weak(lang=lang)
                self.assertEqual(unit['basis'], 'unconfirmed_dialogue_words')
                self.assertEqual(unit['status'], 'unresolved')
                with self.assertRaises(ValueError):
                    language_regions.regions([unit], 80., allow_empty=True)
                info = checks_for([unit])
                result = evidence.withhold_dialogue_gaps([unit], 80., info, primary())
                self.assertEqual(result, [dict(unit, status='unconfirmed_gap')])
                self.assertIsNone(result[0]['language'])
                self.assertIs(unit['confirmed_source_words'], False)
                self.assertEqual(unit['status'], 'unresolved')
                self.assertEqual(info['withheld_dialogue_seconds'], 1.)
                self.assertEqual(language_regions.regions(result, 80., allow_empty=True), [])

    def test_noisy_second_witness_does_not_make_silence_or_approve_text(self):
        unit = weak()
        noisy = dict(witness(), v2='Encore ' * 60, v2_no_speech_prob=.79, v2_language_probability=.69)
        unit = evidence.decide_evidence(unit, {}, noisy)
        quiet = dict(start=2., end=10., status='no_identified_speech', basis=evidence.NO_SPEECH_BASIS)
        units = [quiet, unit]
        result = evidence.withhold_dialogue_gaps(units, 50., checks_for([unit]), primary())
        self.assertIs(result[0], quiet)
        self.assertEqual(result[1], dict(unit, status='unconfirmed_gap'))
        self.assertEqual([c['kind'] for c in evidence.no_speech_clips(result)], ['no_speech', 'unverified_dialogue'])

    def test_cannot_join_neighbours_across_gap(self):
        unit = weak()
        gap, = evidence.withhold_dialogue_gaps([unit], 80., checks_for([unit]), primary())
        left = dict(start=10., end=11.9, status='candidate', language='en')
        right = dict(left, start=13.1, end=15.)
        a, b = language_regions.regions([left, gap, right], 80.)
        self.assertLessEqual(a['end'], gap['start'])
        self.assertGreaterEqual(b['start'], gap['end'])

    def test_rejects_missing_or_unsuccessful_checks_and_missing_primary(self):
        units = [weak()]
        info = checks_for(units)
        for readings in ([], [dict(primary()[0], rows=[])], [dict(primary()[0], alternative_only=True)]):
            self.assertIs(evidence.withhold_dialogue_gaps(units, 80., info, readings), units)
        for changes in (dict(failed=1), dict(skipped_checks=1), dict(skipped='disabled'), dict(completed=1),
                        dict(checks=info['checks'][:1]), dict(checks=checks_for([weak(14., 15.)])['checks'])):
            self.assertIs(evidence.withhold_dialogue_gaps(units, 80., dict(info, **changes), primary()), units)

    def test_speech_agreement_conflict_or_missing_data_keeps_the_stop(self):
        unit = weak()
        record = unit['word_evidence']
        for changes in (dict(vad_speech=True), dict(strict_vad_speech=True), dict(previous_evidence=None),
                        dict(whisper=label('fr', probability=.85)), dict(third=label('fr', probability=.6)),
                        dict(third=label('de', probability=.95)), dict(qwen={'validation': {'status': 'invalid'}}),
                        dict(native_observations=[dict(language='de', language_probability=.94)]),
                        dict(native_observations=[dict(language='fr', language_probability=.75)]),
                        dict(qwen=label('fr', source_sha256='b'*64)),
                        dict(word_evidence=dict(record, split_attempt=[{}])), dict(basis='other'),
                        *(dict(word_evidence=dict(record, witness=dict(witness(), **edit))) for edit in (
                            dict(error='missing'), dict(v2=None), dict(v2=witness()['qwen']),
                            dict(v2_no_speech_prob=None), dict(v2_language_probability=.9)))):
            with self.subTest(changes=changes):
                units = [dict(unit, **changes)]
                self.assertIs(evidence.withhold_dialogue_gaps(units, 80., checks_for(units), primary()), units)

    def test_combined_budget_and_adjacent_or_long_clips(self):
        for total, units in [(10., [weak(3., 4.)]), (200., [weak(5., 10.)]),
                             (200., [weak(5., 7.), weak(7., 10.)]),
                             (500., [weak(i, i+4.) for i in (10., 20., 30., 40.)]),
                             (50., [weak(), dict(start=2., end=5.1, status='generalist')]),
                             (50., [weak(), dict(start=2., end=5.1, status='unconfirmed_gap')])]:
            with self.subTest(total=total, count=len(units)):
                self.assertIs(evidence.withhold_dialogue_gaps(units, total, checks_for(units), primary()), units)

    def recover(self, device, fail=False, *, cache_dir=None, identity=None, observe=None):
        worker, models = Mock(), Mock()
        worker.STANDARD_PIPELINE = worker.GENERALIST_FALLBACK_ENABLED = True
        worker.MODEL_JOB = None
        worker.LANGUAGE_UNIT_CACHE_DIR = cache_dir
        worker.audio_map.return_value = '0:1'
        worker.cloud_label_identity.return_value = identity
        worker.QWEN_LANGUAGE_HINTS = worker.QWEN_TO_WHISPER = {}
        worker.routing_speech_spans.return_value = []

        def whisper(m, actual, paths, **kwargs):
            if not actual.startswith('cloud-'):
                return [label('fr', region_routing.clip_sha256(path), probability=.4) for path in paths]
            labels = []
            for path in paths:
                with wave.open(str(path)) as clip:
                    duration = clip.getnframes()/clip.getframerate()
                labels.append(dict(language='fr', probability=.4, source_sha256=region_routing.clip_sha256(path),
                                   duration=duration, source_bytes=path.stat().st_size))
            response = dict(status='ok', model='large-v3', device='cuda', languages=labels)
            with patch.object(cloud_runtime, 'request', return_value=response):
                return cloud_runtime.identify_language_batch('fixture', paths)

        worker.qwen_language_batch.side_effect = lambda paths, actual: [
            label('fr', region_routing.clip_sha256(path)) for path in paths]
        worker.whisper_language_batch.side_effect = whisper
        worker.lid_language_batch.side_effect = lambda paths, actual: [
            label('de', region_routing.clip_sha256(path), probability=.67) for path in paths]
        models.qwen.side_effect = lambda call, *args: call(*args)
        job = dict(id=-1, language_reader_plan=dict(readings=primary()))
        mapped = dict(method=language_inventory.METHOD, status='complete', generator_exhausted=True, transcribe_calls=1,
                      input_scope='entire_selected_audio_track', duration_seconds=90.,
                      language_observations=[weak(a, b)['native_observations'][0] for a, b in [(8., 8.8), (31., 33.5)]])

        def gather(w, j, m, models, actual, audio, entries, cache, clipper, progress, checks):
            self.assertEqual(actual, device)
            for entry in entries:
                entry['saved']['witness'] = witness()
                checks.record(entry['item'], 'qwen3-asr', 'completed')
                if fail:
                    checks.record(entry['item'], 'whisper-large-v2', 'failed', 'invalid_response')
                else:
                    checks.record(entry['item'], 'whisper-large-v2', 'completed')

        folder = self.enterContext(TemporaryDirectory())
        audio = Path(folder)/'synthetic.wav'
        with wave.open(str(audio), 'wb') as output:
            output.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            output.writeframes(bytes(90*16000*2))
        with patch('region_routing.selected_pcm', return_value=(audio, 90., 'a'*64 if cache_dir else 'fixture')), \
                patch('region_routing.cache_conditions', return_value={'unverified': None} if cache_dir else {}), \
                patch('reader_language_evidence.skipped', return_value=None), \
                patch('reader_language_evidence.split_by_pauses', return_value=[]), \
                patch('reader_language_evidence.gather', side_effect=gather):
            regions, _ = region_routing.route(worker, job, None, models, device, mapped, folder,
                                                   primary=[dict(owner_start=0., owner_end=5.)])
        self.assertEqual(regions, [])
        if observe:
            observe(worker)
        return job['language_routing']

    def test_real_route_and_report_on_each_device_with_simulated_responses(self):
        for device in ('cpu', 'nvidia-cuda', 'cloud-gpu'):
            with self.subTest(device=device):
                state = self.recover(device)
                self.assertEqual(state['status'], 'complete')
                self.assertEqual(state['word_evidence']['withheld_dialogue_clips'], 2)
                self.assertEqual(state['word_evidence']['withheld_dialogue_seconds'], 3.3)
                clips = doubtful_report.reviewed_dialogue_gaps(evidence.no_speech_clips(state['units']), state)
                self.assertEqual([(c['kind'], c['start'], c['end']) for c in clips],
                                 [('unverified_dialogue', 8., 8.8), ('unverified_dialogue', 31., 33.5)])

    def test_failed_witness_still_stops_the_route(self):
        for device in ('cpu', 'nvidia-cuda', 'cloud-gpu'):
            with self.subTest(device=device), self.assertRaises(RequiredCheckFailed):
                self.recover(device, fail=True)
