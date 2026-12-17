from contextlib import redirect_stderr
import copy
import io
import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import wave

sys.path[:0] = ['/app', '/ai']
import weak_speech
from asr_windows import validate_episode_segments
from cloud_runtime import CloudRequestError
from language_readers import reader_for
from model_pause import ModelPaused

TOTAL = 10.
WORDS = [('Det', 3.6, 3.9), ('här', 3.95, 4.2), ('är', 4.22, 4.3), ('inte', 4.32, 4.5), ('vår', 4.52, 4.62),
         ('kamp.', 4.64, 4.78)]


def reading(region, words=WORDS):
    items = [{'text': t, 'start': round(a - region['start'], 4), 'end': round(b - region['start'], 4)}
             for t, a, b in words if region['start'] <= a and b <= region['end']]
    return {'text': ' '.join(i['text'] for i in items), 'items': items}


def witness_for(region, words=WORDS, language='Swedish'):
    return {'language': language, **reading(region, words)}


class Fake:

    def __init__(self, folder, *, language='sv', probability=.93, device='cpu', vad_reads=None,
                 no_vad_reads=None, witness_words=WORDS, cloud_url='https://cloud.example', observations=None,
                 rows=None, total=TOTAL):
        self.folder = Path(folder)
        self.audio = self.folder / 'whole-selected-track.wav'
        with wave.open(str(self.audio), 'wb') as handle:
            handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            handle.writeframes(b'\x11\x22' * int(total * 16000))
        digest = hashlib.sha256(self.audio.read_bytes()).hexdigest()
        self.device, self.total = device, total
        self.rows = rows if rows is not None else [
            {'start': 1., 'end': 2., 'source': 'Hej där.', 'source_language': language},
            {'start': 6., 'end': 7., 'source': 'Vi ses.', 'source_language': language}]
        reader = reader_for(language)
        self.plan = {'audio_sha256': digest, 'windows': [], 'readings': [
            {'start': 0., 'end': total, 'owner_start': 0., 'owner_end': total, 'language': language,
             'reader': dict(reader), 'status': 'timed', 'rows': list(self.rows)}]}
        self.job = {'id': 7, 'language_map': {'audio_sha256': digest, 'language_observations': observations or [
            {'start': 3.5, 'end': 4.8, 'language': language, 'language_probability': probability}]}}
        self.routing = {'speech': [], 'strict_speech': [], 'units': [], 'audio_sha256': digest}
        self.reads, self.witness_calls, self.clips = [], [], {}
        self.vad_reads = vad_reads if vad_reads is not None else (lambda region: [])
        self.no_vad_reads = no_vad_reads if no_vad_reads is not None else (lambda region: WORDS)
        self.witness_words = witness_words
        self.models = Mock()
        self.models.remote = object() if device.startswith('cloud-') else None
        self.models.qwen.side_effect = lambda function, *args: function(*args)

        class JobCancelled(RuntimeError):
            pass

        class SourceQualityError(RuntimeError):
            pass

        self.worker = SimpleNamespace(
            JobCancelled=JobCancelled, SourceQualityError=SourceQualityError,
            check_cancelled=Mock(), update_job=Mock(), release_cloud_gpu_memory=Mock(),
            validate_episode_segments=validate_episode_segments,
            cloud_base_url=lambda: cloud_url, is_cloud_cpu=lambda device: device == 'cloud-cpu',
            read_language_region=self.read, qwen_transcribe=self.witness)

    def read(self, job, media, models, device, region, clip, *, pcm_source):
        self.reads.append({**region, 'device': device, 'pcm_source': pcm_source})
        self.clips[Path(clip).name] = region
        from region_routing import pcm_clip
        pcm_clip(pcm_source, clip, region['start'], region['end'])
        words = (self.no_vad_reads if region.get('no_vad') else self.vad_reads)(region)
        return reading(region, words)

    def witness(self, clip, language=None):
        self.witness_calls.append((Path(clip).name, language))
        with wave.open(str(clip)) as handle:
            length = handle.getnframes() / 16000
        region = self.clips[Path(clip).name]
        assert abs(region['end'] - region['start'] - length) < 1e-6
        return witness_for(region, self.witness_words)

    def run(self, mode='apply', **kwargs):
        return weak_speech.recover(self.worker, self.job, Path('media'), self.models, self.device, self.audio,
                                 self.routing, self.rows, self.plan, self.folder, self.total, mode=mode, **kwargs)


class WeakSpeechTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = directory.name

    def test_mode_is_read_once_and_invalid_values_are_off(self):
        self.assertIn(weak_speech.MODE, weak_speech.MODES)
        for value, expected in ((None, 'off'), ('', 'off'), ('0', 'off'), ('report', 'report'),
                                (' APPLY ', 'apply'), ('1', 'off'), ('yes', 'off')):
            with self.subTest(value=value):
                with redirect_stderr(io.StringIO()) as warning:
                    self.assertEqual(weak_speech.configured_mode(value), expected)
                self.assertEqual(bool(warning.getvalue()), value in ('1', 'yes'))

    def test_off_mode_reads_nothing_and_leaves_plan_and_rows(self):
        fake = Fake(self.folder)
        rows, plan, job = copy.deepcopy(fake.rows), copy.deepcopy(fake.plan), copy.deepcopy(fake.job)
        self.assertEqual(fake.run('off'), [])
        self.assertEqual((fake.rows, fake.plan, fake.job), (rows, plan, job))
        self.assertEqual(fake.reads, [])

    def test_apply_adds_only_an_independently_confirmed_row_on_cpu_and_cloud_gpu(self):
        for device in ('cpu', 'cloud-vast'):
            with self.subTest(device=device), tempfile.TemporaryDirectory() as folder:
                fake = Fake(folder, device=device)
                before = [dict(r) for r in fake.rows]
                checks = fake.run('apply')
                check, = checks
                self.assertEqual((check['status'], check['reason']), ('applied', 'independent_agreement'))
                self.assertEqual((check['start'], check['end']), (3.5, 4.8))
                self.assertEqual([(r['start'], r['end'], bool(r.get('no_vad'))) for r in fake.reads],
                                 [(3.2, 5.1, False), (3.2, 5.1, True)])
                self.assertTrue(all(r['device'] == device and r['pcm_source'] == fake.audio for r in fake.reads))
                self.assertEqual(fake.witness_calls, [('weak-0-1.wav', None)])
                self.assertEqual(fake.rows[:2], before)
                new = fake.rows[2]
                self.assertEqual(new['source'], 'Det här är inte vår kamp.')
                self.assertEqual((new['start'], new['end']), (3.6, 4.78))
                self.assertTrue(new['weak_speech_recovered'])
                self.assertEqual(new['source_reader'], reader_for('sv')['id'])
                self.assertEqual(fake.plan['windows'][-1]['start'], 3.2)
                self.assertEqual(fake.job['_extra_checks'], 1)
                self.assertEqual(check['assigned'], {'start': 0., 'end': TOTAL, 'reader': 'kb-swedish', 'empty': True})
                summary = fake.plan['weak_speech']
                self.assertEqual((summary['applied'], summary['model_reads']), (1, 3))
                self.assertGreaterEqual(fake.models.release_whisper.call_count, 1)
                self.assertGreaterEqual(fake.models.release_qwen.call_count, 1)

    def test_mild_silero_hit_is_not_read_twice_when_empty(self):
        fake = Fake(self.folder, no_vad_reads=lambda r: [])
        def mild(*args, **kwargs):
            args[4]['no_vad'] = True
            return fake.read(*args, **kwargs)
        fake.worker.read_language_region = mild
        fake.run('report')
        checks = fake.plan['weak_checks'][0]['reads']
        self.assertEqual(len(checks),2)
        self.assertNotEqual(checks[0]['start'],checks[1]['start'])
        self.assertFalse(any(c['vad'] for c in checks))

    def test_report_mode_never_changes_rows_or_counts_as_corrected(self):
        fake = Fake(self.folder)
        before = copy.deepcopy(fake.rows)
        check, = fake.run('report')
        self.assertEqual(check['status'], 'supported_report')
        self.assertEqual(fake.rows, before)
        self.assertEqual(fake.plan['windows'], [])
        self.assertEqual(fake.plan['weak_speech']['applied'], 0)

    def test_negation_or_word_difference_stays_unresolved(self):
        cases = ((['Det', 'här', 'är', 'vår', 'kamp.'], 'manual_check'),
                 ([('Det', 3.6, 3.9), ('här', 3.95, 4.2), ('är', 4.22, 4.3), ('inte', 4.32, 4.5),
                   ('min', 4.52, 4.62), ('kamp.', 4.64, 4.78)], 'disagreement'))
        for words, reason in cases:
            if isinstance(words[0], str):
                words = [w for w in WORDS if w[0] in words]
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as folder:
                fake = Fake(folder, witness_words=words)
                before = copy.deepcopy(fake.rows)
                check, = fake.run('apply')
                self.assertEqual((check['status'], check['reason']), ('unresolved', reason))
                self.assertEqual(fake.rows, before)
                self.assertEqual(fake.plan['weak_evidence'][0]['index'], 0)

    def test_witness_must_hear_the_language_and_match_word_times(self):
        late = [(t, a + .4, b + .4) for t, a, b in WORDS]
        for kwargs, reason in (({'witness_words': WORDS}, 'witness_language'),
                               ({'witness_words': late}, 'disagreement')):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as folder:
                fake = Fake(folder, **kwargs)
                if reason == 'witness_language':
                    fake.worker.qwen_transcribe = lambda clip, language=None: witness_for(
                        fake.clips[Path(clip).name], WORDS, 'Norwegian')
                check, = fake.run('apply')
                self.assertEqual((check['status'], check['reason']), ('unresolved', reason))
                self.assertEqual(len(fake.rows), 2)

    def test_language_without_independent_family_stays_in_review(self):
        nb = [('Jeg', 3.6, 3.9), ('har', 3.95, 4.2), ('blitt', 4.22, 4.5), ('lærer.', 4.52, 4.78)]
        fake = Fake(self.folder, language='no', no_vad_reads=lambda region: nb)
        check, = fake.run('apply')
        self.assertEqual((check['status'], check['reason']), ('unresolved', 'no_independent_reader'))
        self.assertEqual(fake.witness_calls, [])
        self.assertEqual(len(fake.rows), 2)
        self.assertEqual(fake.plan['weak_evidence'], [{'index': 0, 'specialist': 'Jeg har blitt lærer.'}])

    def test_single_word_is_not_applied(self):
        fake = Fake(self.folder, no_vad_reads=lambda region: [('Kom.', 3.7, 4.1)])
        check, = fake.run('apply')
        self.assertEqual(check['reason'], 'single_word')
        self.assertEqual(fake.witness_calls, [])

    def test_two_windows_of_the_same_reader_must_agree(self):
        def wide(region):
            return WORDS if region['start'] > 3. else [('Det', 3.6, 3.9), ('här', 3.95, 4.2), ('var', 4.22, 4.6)]
        fake = Fake(self.folder, vad_reads=wide)
        check, = fake.run('apply')
        self.assertEqual([(r['start'], r['end'], bool(r.get('no_vad'))) for r in fake.reads],
                         [(3.2, 5.1, False), (2.6, 5.7, False)])
        self.assertEqual((check['status'], check['reason']), ('unresolved', 'specialist_unstable'))
        stable = Fake(tempfile.mkdtemp(dir=self.folder), vad_reads=lambda region: WORDS)
        check, = stable.run('apply')
        self.assertEqual(check['status'], 'applied')
        self.assertEqual(len(stable.reads), 2)

    def test_no_read_without_vad_unless_short_window_has_extra_support(self):
        fake = Fake(self.folder, probability=.85)
        check, = fake.run('apply')
        self.assertFalse(any(r.get('no_vad') for r in fake.reads))
        self.assertEqual(len(fake.reads), 2)
        self.assertEqual(check['reason'], 'no_specialist_words')
        supported = Fake(tempfile.mkdtemp(dir=self.folder), probability=.85)
        supported.routing['speech'] = [{'start': 3.7, 'end': 4.4}]
        check, = supported.run('apply')
        self.assertEqual(check['status'], 'applied')
        self.assertTrue(supported.reads[1]['no_vad'])
        long = Fake(tempfile.mkdtemp(dir=self.folder), rows=[{'start': .5, 'end': 1., 'source': 'Hej.'}],
                    observations=[{'start': 2., 'end': 5.9, 'language': 'sv', 'language_probability': .97}])
        long.run('apply')
        self.assertFalse(any(r.get('no_vad') for r in long.reads))
        english = Fake(tempfile.mkdtemp(dir=self.folder), language='en')
        english.run('apply')
        self.assertFalse(any(r.get('no_vad') for r in english.reads))

    def test_weak_language_without_measured_speech_is_noise(self):
        fake = Fake(self.folder, probability=.75)
        check, = fake.run('apply')
        self.assertEqual((check['status'], check['reason']), ('skipped', 'no_voice_support'))
        self.assertEqual(fake.reads, [])

    def test_music_and_song_are_protected(self):
        for windows, reason in (([{'music': .9, 'dialogue_db': -45.}, {'music': .8, 'dialogue_db': -50.}], 'music_or_song'),
                                ([{'music': .9, 'dialogue_db': -20.}, {'music': .2, 'dialogue_db': -30.}],
                                 'music_speech_uncertain')):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as folder:
                fake = Fake(folder)
                fake.routing['music_evidence'] = {'checked': [{'start': 3., 'end': 5., 'windows': windows}]}
                check, = fake.run('apply')
                self.assertEqual((check['status'], check['reason']), ('skipped', reason))
                self.assertEqual(fake.reads, [])
        fake = Fake(tempfile.mkdtemp(dir=self.folder))
        fake.routing['units'] = [{'start': 3., 'end': 5., 'status': 'no_identified_speech', 'music_evidence': {}}]
        fake.routing['units'][0]['music_evidence'] = {'start': 3., 'end': 5.}
        self.assertEqual(fake.run('apply')[0]['reason'], 'music_or_song')

    def test_covered_conflicting_or_already_checked_gaps_are_not_read(self):
        covered = Fake(self.folder, rows=[{'start': 3., 'end': 4., 'source': 'Ja.'}])
        self.assertEqual(covered.run('apply'), [])
        conflict = Fake(tempfile.mkdtemp(dir=self.folder), observations=[
            {'start': 3.5, 'end': 4.8, 'language': 'sv', 'language_probability': .93},
            {'start': 4., 'end': 4.6, 'language': 'en', 'language_probability': .85}])
        self.assertEqual([c['reason'] for c in conflict.run('apply')], ['language_conflict'])
        checked = Fake(tempfile.mkdtemp(dir=self.folder))
        checked.plan['unread_language_checks'] = [{'owner_start': 3.4, 'owner_end': 4.9, 'status': 'unconfirmed'}]
        self.assertEqual(checked.run('apply')[0]['reason'], 'already_checked')
        other = Fake(tempfile.mkdtemp(dir=self.folder))
        other.plan['readings'][0]['rows'].append({'start': 4., 'end': 4.5})
        self.assertEqual(other.run('apply'), [])
        second = Fake(tempfile.mkdtemp(dir=self.folder))
        second.plan['readings'][0]['second_reading'] = True
        self.assertEqual(second.run('apply'), [])
        self.assertEqual(sum(len(f.reads) for f in (covered, conflict, checked, other, second)), 0)

    def test_windows_stay_inside_free_owned_audio_and_identical_crops_count_once(self):
        rows = [{'start': 1., 'end': 3.3, 'source': 'Hej där.'}, {'start': 5.05, 'end': 7., 'source': 'Vi ses.'}]
        fake = Fake(self.folder, rows=copy.deepcopy(rows), probability=.85)
        fake.routing['strict_speech'] = [{'start': 3.6, 'end': 4.4}]
        check, = fake.run('apply')
        self.assertEqual((check['owner_start'], check['owner_end']), (3.38, 4.97))
        self.assertEqual({(r['start'], r['end']) for r in fake.reads}, {(3.38, 4.97)})
        self.assertEqual([bool(r.get('no_vad')) for r in fake.reads], [False, True])
        self.assertEqual(check['status'], 'applied')
        once = Fake(tempfile.mkdtemp(dir=self.folder), rows=copy.deepcopy(rows), probability=.85)
        once.run('apply')
        self.assertEqual(len(once.reads), 1)

    def test_words_repeating_a_neighbour_are_not_added(self):
        fake = Fake(self.folder, no_vad_reads=lambda region: [('Vi', 3.7, 3.9), ('ses.', 4., 4.3)])
        check, = fake.run('apply')
        self.assertEqual(check['reason'], 'neighbour_repeat')
        self.assertEqual(fake.witness_calls, [])

    def test_budget_is_shared_per_job_and_per_started_three_minutes(self):
        observations = [{'start': s, 'end': s + .9, 'language': 'sv', 'language_probability': .95 - i / 100}
                        for i, s in enumerate((2.4, 4.1, 5.8, 7.5))]
        rows = [{'start': .5, 'end': 1., 'source': 'Hej.'}, {'start': 9., 'end': 9.5, 'source': 'Hejdå.'}]
        fake = Fake(self.folder, observations=observations, rows=rows, no_vad_reads=lambda region: [])
        checks = fake.run('apply')
        self.assertEqual([c['reason'] for c in checks].count('budget'), 2)
        self.assertEqual(fake.job['_extra_checks'], 2)
        self.assertEqual(checks[0]['start'], 2.4)
        shared = Fake(tempfile.mkdtemp(dir=self.folder), observations=observations, rows=copy.deepcopy(rows),
                      no_vad_reads=lambda region: [], total=400.)
        shared.job['_extra_checks'] = 7
        checks = shared.run('apply')
        self.assertEqual([c['status'] for c in checks].count('unresolved'), 1)
        self.assertEqual(shared.job['_extra_checks'], 8)
        for value in ('7', True, -1):
            with self.subTest(value=value):
                bad = Fake(tempfile.mkdtemp(dir=self.folder))
                bad.job['_extra_checks'] = value
                self.assertEqual(bad.run('apply')[0]['reason'], 'invalid_budget')
                self.assertEqual(bad.reads, [])

    def test_cloud_without_its_session_and_other_devices_read_nothing(self):
        for device, url, reason in (('cloud-vast', None, 'cloud_unavailable'), ('cloud-cpu', 'https://x', 'device_unsupported'),
                                    ('cuda', 'https://x', 'device_unsupported')):
            with self.subTest(device=device), tempfile.TemporaryDirectory() as folder:
                fake = Fake(folder, device=device, cloud_url=url)
                check, = fake.run('apply')
                self.assertEqual((check['status'], check['reason']), ('skipped', reason))
                self.assertEqual(fake.reads, [])
                self.assertNotIn('_extra_checks', fake.job)

    def test_audio_hash_must_match_the_language_map(self):
        fake = Fake(self.folder)
        fake.plan['audio_sha256'] = 'other'
        self.assertEqual(fake.run('apply')[0]['reason'], 'audio_mismatch')
        changed = Fake(tempfile.mkdtemp(dir=self.folder))
        with wave.open(str(changed.audio), 'wb') as handle:
            handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            handle.writeframes(b'\x00\x00' * int(TOTAL * 16000))
        self.assertEqual(changed.run('apply')[0]['reason'], 'audio_mismatch')
        self.assertEqual(fake.reads + changed.reads, [])

    def test_cancel_and_cloud_failures_propagate_after_release(self):
        for error in ('cancel', 'cloud'):
            with self.subTest(error=error), tempfile.TemporaryDirectory() as folder:
                fake = Fake(folder, device='cloud-vast')
                exception = fake.worker.JobCancelled() if error == 'cancel' else CloudRequestError('x')

                def fail(*args, **kwargs):
                    raise exception
                fake.worker.qwen_transcribe = fail
                with self.assertRaises(type(exception)):
                    fake.run('apply')
                self.assertEqual(len(fake.rows), 2)
                fake.models.release_whisper.assert_called()
                fake.models.release_qwen.assert_called()
                fake.worker.release_cloud_gpu_memory.assert_called()

    def test_paused_model_stops_further_reads_and_invalid_timing_is_contained(self):
        observations = [{'start': 3.5, 'end': 4.8, 'language': 'sv', 'language_probability': .95},
                        {'start': 7.5, 'end': 8.5, 'language': 'sv', 'language_probability': .94}]
        rows = [{'start': 1., 'end': 2., 'source': 'Hej.'}]
        fake = Fake(self.folder, observations=observations, rows=rows)

        def paused(*args, **kwargs):
            raise ModelPaused('paus')
        fake.worker.read_language_region = paused
        self.assertEqual([c['reason'] for c in fake.run('apply')], ['model_unavailable', 'model_unavailable'])
        self.assertEqual(fake.job['_extra_checks'], 1)
        broken = Fake(tempfile.mkdtemp(dir=self.folder),
                      no_vad_reads=lambda region: [('Det', 3.9, 3.6), ('här', 3.95, 4.2)])
        check, = broken.run('apply')
        self.assertEqual(check['reason'], 'timing_or_source_invalid')
        self.assertEqual(len(broken.rows), 2)


if __name__ == '__main__':
    unittest.main()
