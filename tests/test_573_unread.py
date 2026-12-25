import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import cpu_performance
import reader_reuse
import unread_speech
import job_performance
import language_regions
import unread_reuse
import worker
from language_readers import reader_for
from model_pause import ModelPaused

JOB = 4321
BOTH = frozenset({'reuse', 'shadow'})
REUSE = frozenset({'reuse'})
SHADOW = frozenset({'shadow'})
OFF = frozenset()
NAMES = ('alfa', 'bravo', 'charlie', 'delta', 'ekko', 'foxtrot', 'golf', 'hotell')
GIB = 1024 ** 3


class Weights:

    def __init__(self):
        self.events = []

    def __call__(self, path, **kwargs):
        self.events.append(('load', path))
        model = Mock()
        model.model.device = kwargs.get('device')
        model.model.unload_model.side_effect = lambda: self.events.append(('unload', path))
        model.model.load_model.side_effect = lambda: self.events.append(('reload', path))
        model.transcribe.return_value = ([], None)
        return model

    def loads(self):
        return sum(kind in ('load', 'reload') for kind, _ in self.events)

    def most_resident(self):
        resident = most = 0
        for kind, _ in self.events:
            resident += kind in ('load', 'reload')
            resident -= kind == 'unload'
            most = max(most, resident)
        return most


class FakeRemote:

    def __init__(self):
        self.runtime_state = {}
        self.instance, self.uses, self.loads, self.releases = 0, 0, 0, 0
        self.resident = False

    def with_model(self, name):
        remote = self

        class Model:
            def transcribe(self, *args, **kwargs):
                loaded = not remote.resident
                if loaded:
                    remote.instance += 1
                    remote.uses = 0
                    remote.loads += 1
                remote.resident = True
                remote.uses += 1
                remote.runtime_state['last_clip'] = {
                    'name': name, 'precision': 'float16', 'loaded': loaded, 'uses': remote.uses,
                    'instance': f'{remote.instance:032x}', 'measured': monotonic(),
                    'memory': {'cuda': {'device_free_bytes': 8 * GIB, 'device_total_bytes': 24 * GIB},
                               'cgroup_after': {'current_bytes': 2 * GIB, 'limit_bytes': 16 * GIB,
                                                'available_bytes': 20 * GIB, 'anon_bytes': GIB,
                                                'file_bytes': GIB // 2, 'inactive_file_bytes': GIB // 8,
                                                'oom': 0, 'oom_kill': 0}}}
                return [], None
        return Model()

    def release(self):
        self.releases += 1
        self.resident = False


def units_for(language='no', count=8, length=2.):
    return [{'start': i * 10. + 2., 'end': i * 10. + 2. + length, 'language': language, 'status': 'candidate'}
            for i in range(count)]


def answer(region, texts):
    items, at = [], region['owner_start'] + .3 - region['start']
    for text in texts:
        items.append({'text': text, 'start': round(at, 3), 'end': round(at + .3, 3)})
        at += .35
    return {'text': ' '.join(texts), 'items': items}


class Reader:

    def __init__(self, texts=None, fail=None):
        self.texts = texts or (lambda region: None)
        self.fail = fail
        self.calls = []

    def __call__(self, job, media, models, device, region, clip, *, pcm_source=None):
        if self.fail:
            self.fail(len(self.calls), region, models)
        reader = region['reader']
        if reader['kind'] == 'whisper':
            if models.remote is not None:
                active = models.create_whisper(reader['name'])
            else:
                cuda = device != 'cpu'
                active = models.create_whisper(reader.get('local_path', reader['name']), device='cuda' if cuda else 'cpu',
                                               compute_type='float16' if cuda else 'int8', cpu_threads=6,
                                               download_root='/models', local_files_only=True, reuse=True)
            Path(clip).write_bytes(b'pcm')
            active.transcribe(str(clip))
        self.calls.append((region['start'], region['end'], reader['id'], bool(region.get('extended_context'))))
        texts = self.texts(region)
        return answer(region, texts) if texts else {'text': '', 'items': []}


def per_region(region):
    if region.get('extended_context'):
        return None
    return ('Svar', 'nummer', NAMES[int(region['owner_start'] // 10)] + '.')


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.weights = Weights()
        self.metrics = []
        self.memory = {'current': 2 * GIB, 'peak': 3 * GIB, 'limit': 16 * GIB}
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(reader_reuse, 'budget_ok', side_effect=lambda extra=0: True))
        stack.enter_context(patch.object(reader_reuse, 'pressure', return_value=(0, 0)))
        stack.enter_context(patch.object(reader_reuse, 'revision', return_value='a' * 40))
        stack.enter_context(patch.object(worker, 'WhisperModel', self.weights))
        stack.enter_context(patch.object(worker, 'qwen_unload'))
        stack.enter_context(patch.object(cpu_performance, 'memory', side_effect=lambda: dict(self.memory)))
        stack.enter_context(patch.object(cpu_performance, 'add', side_effect=lambda k, v=1: self.metrics.append((k, v))))
        import parakeet_process
        stack.enter_context(patch.object(parakeet_process, 'whisper_cuda_memory',
                                         return_value={'device_free_bytes': 8 * GIB, 'device_total_bytes': 24 * GIB}))

    def metric(self, name):
        return sum(v for k, v in self.metrics if k == name)

    def unread_metrics(self):
        return {k for k, _ in self.metrics if k.startswith('unread')}

    def run_pass(self, mode, *, texts=per_region, units=None, rows=None, device='cpu', remote=None, fail=None,
                 job_id=JOB, model_job=None, cancel=None, plan=None, aligned=False):
        read = Reader(texts, fail)
        model = None
        if remote is not None:
            model = Mock(spec=worker.RemoteCloudWhisperModel)
            model.runtime_state, model.with_model = remote.runtime_state, remote.with_model
        models = worker.SequentialASRModels(model)
        release = Mock(side_effect=remote.release if remote else None)
        calls = {'checks': 0}

        def check_cancelled(_):
            calls['checks'] += 1
            if cancel and cancel(calls['checks']):
                raise worker.JobCancelled('Avbruten av användaren')
        fake = Mock(read_language_region=read, check_cancelled=check_cancelled, JobCancelled=worker.JobCancelled,
                    SourceQualityError=worker.SourceQualityError, release_cloud_gpu_memory=release,
                    validate_episode_segments=worker.validate_episode_segments,
                    MODEL_JOB=model_job or SimpleNamespace(job_id=JOB, attempt=1))
        rows = [] if rows is None else rows
        plan = {'readings': []} if plan is None else plan
        units = units_for() if units is None else units
        align = (lambda *a: {**a[-1]}) if aligned else unread_speech.align_result
        with patch.object(unread_reuse, 'MODE', mode), patch.object(unread_speech, 'align_result', align):
            summary = unread_speech.read_unread_speech(fake, {'id': job_id}, Path('m'), models, device,
                                                            Path('whole.wav'), units, rows, plan, self.folder, 90.)
        return SimpleNamespace(summary=summary, plan=plan, rows=rows, read=read, models=models, release=release)

    def clean(self, result):
        self.assertIsNone(result.models.active)
        self.assertEqual(reader_reuse._claims, set())
        self.assertEqual(reader_reuse._windows, {})
        self.assertLessEqual(self.weights.most_resident(), 1)
        self.assertLessEqual(self.unread_metrics(), set(unread_reuse.METRICS))


class SwitchTests(unittest.TestCase):
    def test_values_and_invalid_values_keep_the_ordinary_path(self):
        import io
        for value, expected in ((None, OFF), ('', OFF), ('0', OFF), ('1', BOTH), (' 1 ', BOTH),
                                ('reuse', REUSE), ('Shadow', SHADOW)):
            self.assertEqual(unread_reuse.parse(value), expected)
        for value in ('2', 'yes', 'both', 'on', 'retry'):
            output = io.StringIO()
            with contextlib.redirect_stderr(output):
                self.assertEqual(unread_reuse.parse(value), OFF)
            self.assertIn('SUBSYNQ_REUSE_UNREAD', output.getvalue())

    def test_the_switch_is_read_once_and_is_separate_from_the_older_one(self):
        path = os.pathsep.join([str(Path(unread_reuse.__file__).parent), str(Path(language_regions.__file__).parent)])
        for env, expected in (({'SUBSYNQ_REUSE_UNREAD': '1'}, "['reuse', 'shadow'] []"),
                              ({'SUBSYNQ_REUSE_MODELS': 'both'}, "[] ['gap', 'retry']"),
                              ({}, '[] []')):
            clean = {k: v for k, v in os.environ.items() if not k.startswith('SUBSYNQ_REUSE')}
            result = subprocess.run([sys.executable, '-B', '-c', 'import os, unread_reuse, reader_reuse;'
                                     'os.environ["SUBSYNQ_REUSE_UNREAD"]="0";'
                                     'print(sorted(unread_reuse.MODE), sorted(reader_reuse.MODE))'],
                                    env={**clean, **env, 'PYTHONPATH': path}, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.stdout.strip(), expected, result.stderr)

    def test_metric_names_are_a_fixed_list_of_report_codes(self):
        self.assertEqual(len(unread_reuse.METRICS), len(set(unread_reuse.METRICS)))
        for name in unread_reuse.METRICS:
            self.assertTrue(name.startswith('unread_'), name)
            self.assertTrue(job_performance.CODE.fullmatch(name), name)
        added = []
        with patch.object(cpu_performance, 'add', side_effect=lambda k, v=1: added.append(k)):
            unread_reuse.add('unread_not_a_listed_code')
        self.assertEqual(added, ['unread_unknown_code'])


class OrdinaryPathTests(Base):
    def test_off_releases_after_every_attempt_and_writes_nothing_new(self):
        result = self.run_pass(OFF)
        self.assertNotIn('unread_reuse', result.plan)
        self.assertEqual(len(result.read.calls), 8)
        self.assertEqual(self.weights.loads(), 8)
        self.assertEqual(result.release.call_count, 8)
        self.assertEqual(self.unread_metrics(), set())
        self.clean(result)

    def test_rows_and_reads_are_identical_with_and_without_the_trial(self):
        def mixed(region):
            index = int(region['owner_start'] // 10)
            if index in (2, 5) and not region.get('extended_context'):
                return None
            return ('Svar', NAMES[index] + '.')
        outcomes = []
        for mode in (OFF, SHADOW, REUSE, BOTH):
            self.weights.events.clear()
            result = self.run_pass(mode, texts=mixed)
            outcomes.append((json.dumps(result.rows, sort_keys=True), result.read.calls,
                             {k: v for k, v in result.summary.items() if k != 'boundary'}))
            self.clean(result)
        self.assertTrue(all(o == outcomes[0] for o in outcomes))


class HandoffTests(Base):
    def test_eight_requests_with_one_specialist_need_one_start_on_every_local_route(self):
        for device in ('cpu', 'nvidia-cuda'):
            with self.subTest(device=device):
                self.weights.events.clear()
                self.metrics.clear()
                result = self.run_pass(REUSE, device=device)
                self.assertEqual([c[2] for c in result.read.calls], ['nb-norwegian'] * 8)
                self.assertEqual(self.weights.loads(), 1)
                self.assertEqual(self.metric('unread_reuse_done'), 7)
                self.assertEqual(self.metric('unread_reuse_verified'), 7)
                self.assertEqual(self.metric('unread_reuse_reads'), 8)
                self.assertEqual(self.metric('unread_reuse_release_no_receiver'), 1)
                # every answer is bound to its own audio: eight rows, eight names, each inside its own region
                self.assertEqual([r['source'].split()[-1] for r in result.rows], [n + '.' for n in NAMES])
                for row, unit in zip(result.rows, units_for()):
                    self.assertTrue(unit['start'] <= row['start'] < row['end'] <= unit['end'])
                record = result.plan['unread_reuse']['handoff']
                self.assertEqual((record['holds'], record['offered'], record['done']), (8, 7, 7))
                self.clean(result)

    def test_remote_cuda_owner_hands_over_and_defers_its_release(self):
        remote = FakeRemote()
        result = self.run_pass(REUSE, device='cloud-gpu', remote=remote)
        self.assertEqual(remote.loads, 1)
        self.assertEqual(self.metric('unread_reuse_done'), 7)
        self.assertEqual(result.release.call_count, 1)          # the ordinary path releases eight times
        self.assertFalse(remote.resident)
        self.assertEqual(reader_reuse._claims, set())

    def test_a_cloud_cpu_or_unknown_route_keeps_the_ordinary_path(self):
        remote = FakeRemote()
        result = self.run_pass(REUSE, device='cloud-cpu-vast', remote=remote)
        self.assertEqual(result.plan['unread_reuse']['handoff']['reason'], 'unsupported')
        self.assertEqual((remote.loads, result.release.call_count), (8, 8))
        self.assertEqual(self.weights.loads(), 0)

    def test_a_denied_handoff_mid_sequence_releases_and_reloads(self):
        reading = {'index': None}

        def track(index, region, models):
            reading['index'] = index
        with patch.object(reader_reuse, 'budget_ok', side_effect=lambda extra=0: reading['index'] != 3):
            result = self.run_pass(REUSE, fail=track)
        self.assertEqual(self.weights.loads(), 2)
        self.assertEqual(self.metric('unread_reuse_done'), 6)
        self.assertEqual(self.metric('unread_reuse_release_budget'), 1)
        self.assertEqual(len(result.rows), 8)
        self.clean(result)

    def test_memory_without_a_measured_profile_or_peak_gives_no_handoff(self):
        self.memory.pop('peak')
        result = self.run_pass(REUSE)
        self.assertEqual(self.weights.loads(), 8)
        self.assertEqual(self.metric('unread_reuse_release_profile_missing'), 7)
        self.clean(result)

    def test_a_larger_next_clip_is_never_extrapolated_from_a_smaller_one(self):
        # Empty short reads: each region's longer attempt is larger than anything measured before it.
        result = self.run_pass(REUSE, texts=lambda region: None)
        calls = result.read.calls
        self.assertEqual(len(calls), 16)
        self.assertGreaterEqual(self.metric('unread_reuse_release_profile_missing'), 1)
        self.assertEqual(self.weights.loads(), 16 - self.metric('unread_reuse_done'))
        self.clean(result)

    def test_settings_or_language_change_with_the_same_weights_releases(self):
        units = units_for(count=2)
        units[1]['speaker'] = 'B'
        units[0]['speaker'] = 'A'
        with patch.object(unread_reuse, 'decode', side_effect=lambda a: (a.get('language'), a.get('speaker'))):
            result = self.run_pass(REUSE, units=units)
        self.assertEqual(self.weights.loads(), 2)
        self.assertEqual(self.metric('unread_reuse_release_settings_changed'), 1)
        self.clean(result)

    def test_a_different_reader_or_kind_breaks_the_chain(self):
        units = units_for('no', 2) + [dict(u, start=u['start'] + 20, end=u['end'] + 20, language='en')
                                      for u in units_for('en', 2)]
        result = self.run_pass(REUSE, units=units,
                               texts=lambda r: None if r.get('extended_context') else ('Svar', 'nummer', 'ett.'))
        self.assertEqual(self.metric('unread_reuse_release_other_reader'), 1)
        self.assertEqual(self.metric('unread_reuse_ineligible_kind'), 2)       # Parakeet stays on its own service path
        self.clean(result)

    def test_a_separate_aligner_in_between_breaks_the_chain(self):
        result = self.run_pass(REUSE, aligned=True)
        self.assertEqual(self.weights.loads(), 8)
        self.assertEqual(self.metric('unread_reuse_release_aligned'), 8)
        self.assertEqual(self.metric('unread_reuse_holds'), 0)
        self.clean(result)

    def test_job_attempt_must_match_at_hold_and_receipt(self):
        for model_job in (SimpleNamespace(job_id=JOB, attempt=2), SimpleNamespace(job_id=99, attempt=1),
                          SimpleNamespace()):
            with self.subTest(model_job=vars(model_job)):
                self.weights.events.clear()
                self.metrics.clear()
                result = self.run_pass(REUSE, model_job=model_job)
                self.assertEqual(self.weights.loads(), 8)
                self.assertEqual(self.metric('unread_reuse_holds'), 0)
                self.clean(result)
        state = SimpleNamespace(job_id=JOB, attempt=1)

        def change_attempt(index, region, models):
            if index == 3:
                state.attempt = 2
        result = self.run_pass(REUSE, model_job=state, fail=change_attempt)
        self.assertEqual(self.metric('unread_reuse_done'), 2)
        self.assertEqual(result.plan['unread_reuse']['handoff'].get('reason'), 'attempt_changed')
        self.clean(result)

    def test_a_new_instance_before_receipt_is_never_counted_as_reuse(self):
        def replace(index, region, models):
            if index == 4:
                models.release_whisper()
        result = self.run_pass(REUSE, fail=replace)
        self.assertEqual(self.weights.loads(), 2)
        self.assertEqual(self.metric('unread_reuse_done'), 6)
        self.assertEqual(len(result.rows), 8)
        self.clean(result)

    def test_late_pause_cancel_and_error_release_at_once(self):
        for error, reason in ((ModelPaused('pausad', model_id='nb-norwegian'), 'paused'),
                              (RuntimeError('anslutningen bröts efter skickad begäran'), 'error')):
            with self.subTest(reason=reason):
                self.weights.events.clear()

                def fail(index, region, models, error=error):
                    if index == 5:
                        raise error
                with self.assertRaises(type(error)):
                    self.run_pass(REUSE, fail=fail, plan=(plan := {'readings': []}))
                self.assertEqual(plan['unread_reuse']['interrupted'], reason)
                self.assertNotIn(('load', 'x'), self.weights.events)
                self.assertEqual(self.weights.loads(), 1)
                self.assertEqual(sum(k == 'unload' for k, _ in self.weights.events), 1)
                self.assertEqual(reader_reuse._claims, set())
        self.weights.events.clear()
        with self.assertRaises(worker.JobCancelled):
            self.run_pass(REUSE, cancel=lambda n: n == 4, plan=(plan := {'readings': []}))
        self.assertEqual(plan['unread_reuse']['interrupted'], 'cancelled')
        self.assertEqual(self.weights.loads() - sum(k == 'unload' for k, _ in self.weights.events), 0)
        self.assertEqual(reader_reuse._claims, set())

    def test_the_next_job_in_the_same_process_starts_from_nothing(self):
        first = self.run_pass(REUSE)
        second = self.run_pass(REUSE, job_id=JOB + 1, model_job=SimpleNamespace(job_id=JOB + 1, attempt=1))
        self.assertEqual(self.weights.loads(), 2)
        self.clean(first)
        self.clean(second)

    def test_no_window_inside_the_sequence_and_no_sequence_inside_a_window(self):
        models = worker.SequentialASRModels(None)
        plan = {}
        with patch.object(reader_reuse, 'MODE', frozenset({'gap'})), reader_reuse.window(models, 'gap', {'id': 1}, 'cpu', plan):
            with patch.object(unread_reuse, 'MODE', REUSE), unread_reuse.unread_pass(
                    Mock(), models, {'id': 1}, 'cpu', plan, [], []) as run:
                self.assertIsInstance(run.sequence, unread_reuse._Plain)
        self.assertEqual(plan['unread_reuse']['handoff']['reason'], 'nested')
        reader_reuse._claims.add(id(models))
        try:
            with patch.object(reader_reuse, 'MODE', frozenset({'gap'})), reader_reuse.window(models, 'gap', {'id': 1}, 'cpu', plan):
                pass
        finally:
            reader_reuse._claims.discard(id(models))
        self.assertEqual(plan['model_reuse']['transitions'][-1]['reason'], 'nested')


class ShadowTests(Base):
    def overlap_case(self):
        rows = [{'start': 1.0, 'end': 4.6, 'source': 'Hei der.', 'source_language': 'no',
                 'asr_words': [{'text': 'Hei', 'start': 1.0, 'end': 1.3}, {'text': 'der.', 'start': 1.35, 'end': 1.6}]}]
        units = [{'start': 2.0, 'end': 4.0, 'language': 'no', 'status': 'candidate'}]
        return rows, units

    def test_an_overlapped_selection_is_predicted_and_confirmed_as_no_new_speech(self):
        rows, units = self.overlap_case()
        result = self.run_pass(SHADOW, rows=rows, units=units, texts=lambda r: ('Ja', 'visst.'))
        self.assertEqual(result.summary['rows'], 0)
        self.assertGreater(result.summary['dropped_overlapping'], 0)
        store = result.plan['unread_reuse']
        self.assertTrue(all(e['prediction'] == 'skip' for e in store['attempts']))
        self.assertEqual(store['shadow']['verdict'], 'agrees')
        self.assertEqual(store['shadow']['skip_ok'], len(store['attempts']))
        self.assertGreater(store['shadow']['overlapping'], 0)
        self.assertEqual(len(result.read.calls), len(store['attempts']))        # nothing was skipped
        self.assertEqual(unread_reuse.replay(result.plan), {k: v for k, v in store['shadow'].items()
                                                            if k not in ('planned', 'edge_new', 'edge_remaining', 'errors')})
        self.assertTrue(self.metric('unread_verdict_agrees'))

    def test_one_lost_word_rejects_the_proposal(self):
        rows, units = self.overlap_case()
        shadow = unread_reuse._Shadow({'readings': []}, units, [], {})
        region = {'start': 1.5, 'end': 4.5, 'owner_start': 2.0, 'owner_end': 4.0, 'language': 'no',
                  'reader': reader_for('no')}
        entry = shadow.predict(0, region, region, rows)
        self.assertEqual(entry['prediction'], 'skip')
        new = {'start': 4.7, 'end': 4.9, 'source': 'Ja.', 'source_language': 'no',
               'asr_words': [{'text': 'Ja.', 'start': 4.7, 'end': 4.9}]}
        shadow.observe(entry, 'timed', decoded=[new], kept=[new])
        shadow.finish()
        self.assertEqual(entry['verdict'], 'skip_lost')
        self.assertEqual((entry['lost'], entry['words_added']), (['words'], 1))
        self.assertEqual(shadow.store['shadow']['verdict'], 'rejected')

    def test_language_switch_fragment_edge_and_finding_each_count_as_lost(self):
        rows, units = self.overlap_case()
        region = {'start': 1.5, 'end': 4.5, 'owner_start': 2.0, 'owner_end': 4.0, 'language': 'no',
                  'reader': reader_for('no')}
        for outcome, lost in (({'reading': {'language_observations': [{'language': 'sv'}]}}, 'language_switch'),
                              ({'fragment': True}, 'fragment'),
                              ({'edges': {'prefix': [{'text': 'og'}]}}, 'edge'),
                              ({}, 'finding')):
            with self.subTest(lost=lost):
                shadow = unread_reuse._Shadow({'readings': []}, units, [], {})
                entry = shadow.predict(0, region, region, rows)
                shadow.observe(entry, 'rejected' if lost == 'finding' else 'timed', **outcome)
                self.assertEqual((entry['lost'], entry['verdict']), ([lost], 'skip_lost'))

    def test_reasons_to_read_are_language_independent_evidence(self):
        rows, units = self.overlap_case()
        region = {'start': 1.5, 'end': 4.5, 'owner_start': 2.0, 'owner_end': 4.0, 'language': 'no',
                  'reader': reader_for('no')}
        cases = (
            ('free_speech', [dict(rows[0], end=3.0)], units, {}),
            ('cut_word', [dict(rows[0], source='og så')], units, {}),
            ('other_voice', rows, units + [{'start': 3.0, 'end': 3.5, 'language': 'sv', 'status': 'candidate'}], {}),
            ('other_voice', rows, [dict(units[0], speaker=0)], {}),
            ('uncertain_edge', rows, units, {'boundary_findings': [{'id': 'x', 'status': 'unresolved',
                                                                    'start': 4.4, 'end': 4.6}]}),
        )
        for reason, rows_, units_, plan in cases:
            with self.subTest(reason=reason):
                shadow = unread_reuse._Shadow({'readings': [], **plan}, units_, [], {})
                self.assertIn(reason, shadow.predict(0, dict(region, speaker=1) if units_[0].get('speaker') == 0
                                                      else region, region, rows_)['reasons'])

    def test_identical_audio_and_overlapping_audio_are_kept_apart(self):
        rows, units = self.overlap_case()
        region = {'start': 1.5, 'end': 4.5, 'owner_start': 2.0, 'owner_end': 4.0, 'language': 'no',
                  'reader': reader_for('no')}
        for earlier, audio in (({**region}, 'same_task'), ({**region, 'reader': reader_for('sv')}, 'other_task'),
                               ({**region, 'no_vad': True}, 'other_task'),
                               ({**region, 'start': 4.0, 'end': 6.0}, 'overlap'),
                               ({**region, 'start': 8.0, 'end': 9.0}, 'new')):
            with self.subTest(audio=audio):
                shadow = unread_reuse._Shadow({'readings': [earlier]}, units, [], {})
                self.assertEqual(shadow.predict(0, region, region, rows)['audio'], audio)

    def test_the_record_holds_codes_and_numbers_only_and_survives_json(self):
        result = self.run_pass(BOTH)
        text = json.dumps(result.plan['unread_reuse'])
        for name in NAMES + ('Svar', 'whole.wav', str(self.folder)):
            self.assertNotIn(name, text)
        for entry in result.plan['unread_reuse']['attempts']:
            self.assertFalse({k for k in entry if k.startswith('_')})
        self.clean(result)

    def test_a_shadow_fault_never_changes_the_job(self):
        reference = self.run_pass(OFF)
        with patch.object(unread_reuse, 'subtract', side_effect=RuntimeError('fel')):
            result = self.run_pass(SHADOW)
        self.assertEqual(result.rows, reference.rows)
        self.assertGreater(result.plan['unread_reuse']['shadow']['errors'], 0)
        self.assertTrue(self.metric('unread_shadow_error'))

    def test_older_plans_replay_as_no_data(self):
        for plan in ({}, {'unread_reuse': {}}, {'unread_reuse': {'attempts': 'x'}}, None):
            self.assertEqual(unread_reuse.replay(plan)['verdict'], 'no_data')

    def test_every_route_gives_the_same_shadow_decisions(self):
        decisions = []
        for device in ('cpu', 'nvidia-cuda', 'cloud-gpu'):
            remote = None
            if device == 'cloud-gpu':
                remote = FakeRemote()
            result = self.run_pass(BOTH, device=device, remote=remote)
            decisions.append([(e['prediction'], e['verdict'], e['lost']) for e in result.plan['unread_reuse']['attempts']])
        self.assertEqual(decisions[0], decisions[1])
        self.assertEqual(decisions[0], decisions[2])


if __name__ == '__main__':
    unittest.main()
