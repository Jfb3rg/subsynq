import contextlib
import copy
import inspect
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import wave
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import cpu_performance
import gap_words
import speech_inventory
import region_routing
import reader_reuse as nb_reuse
import short_gaps
import reader_timing
import language_inventory
import worker
from language_readers import reader_for
from region_routing import DIRECT_METHOD
from specialist_retry import review
from model_pause import ModelPaused

RETRY = frozenset({'retry'})
GAP = frozenset({'gap'})
BOTH = frozenset({'retry', 'gap'})
OFF = frozenset()


class Weights:

    def __init__(self, failing=()):
        self.events = []
        self.failing = set(failing)

    def __call__(self, path, **kwargs):
        if path in self.failing:
            self.events.append(('failed', path))
            raise RuntimeError('load failed')
        self.events.append(('load', path))
        model = Mock()
        model.path = path
        model.model.unload_model.side_effect = lambda: self.events.append(('unload', path))
        model.model.load_model.side_effect = lambda: self.events.append(('reload', path))
        model.transcribe.return_value = ([], None)
        return model

    def loads(self, path=None):
        return sum(kind in ('load', 'reload') and (path is None or name == path) for kind, name in self.events)

    def most_resident(self):
        resident = most = 0
        for kind, _ in self.events:
            resident += kind in ('load', 'reload')
            resident -= kind == 'unload'
            most = max(most, resident)
        return most


def region(language, start, end, **extra):
    return {'start': start, 'end': end, 'owner_start': start, 'owner_end': end, 'language': language,
            'reader': reader_for(language), 'allow_empty_specialist': True, 'align_language': True,
            'independent_languages': False, **extra}


def words(region_, texts, at):
    items, cursor = [], at - region_['start']
    for text in texts:
        items.append({'text': text, 'start': round(cursor, 3), 'end': round(cursor + .3, 3)})
        cursor += .35
    return {'text': ' '.join(texts), 'items': items}


def retry_units():
    return [
        {'status': 'candidate', 'start': 22., 'end': 25., 'language': 'no'},
        {'status': 'unresolved', 'start': 29., 'end': 30., 'context_start': 26., 'context_end': 33.,
         'vad_speech': False, 'strict_vad_speech': False,
         'native_observations': [{'start': 29., 'end': 30., 'language': 'no', 'language_probability': .795}],
         'word_evidence': {'witness': {'v2_no_speech_prob': .15, 'v2_language': 'th', 'v2_language_probability': .28}}},
        {'status': 'candidate', 'start': 34., 'end': 38., 'language': 'no'},
    ]


class Reader:

    def __init__(self, texts=None, fail=None):
        self.texts = texts or {}
        self.fail = fail
        self.windows = []

    def __call__(self, job, media, models, device, region_, clip, *, pcm_source=None):
        if self.fail:
            self.fail(region_)
        reader = region_['reader']
        active = models.create_whisper(reader.get('local_path', reader['name']), device='cpu', compute_type='int8',
                                       cpu_threads=6, download_root='/models', local_files_only=True, reuse=True)
        Path(clip).write_bytes(b'pcm')
        active.transcribe(str(clip))
        self.windows.append((region_['start'], region_['end'], reader['id'], bool(region_.get('no_vad'))))
        for (start, end), (texts, at) in self.texts.items():
            if start <= region_['start'] and region_['end'] <= end:
                return words(region_, texts, at)
        return {'text': '', 'items': []}


def silent_track(folder, seconds):
    path = Path(folder) / 'whole-selected-track.wav'
    with wave.open(str(path), 'wb') as audio:
        audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        audio.writeframes(b'\0\0' * int(seconds * 16000))
    return path


def fake_worker(read, cancel=lambda: False, qwen=None):
    def check_cancelled(job_id):
        if cancel():
            raise worker.JobCancelled('Avbruten av användaren')
    return Mock(read_language_region=read, check_cancelled=check_cancelled,
                JobCancelled=worker.JobCancelled, SourceQualityError=worker.SourceQualityError,
                qwen_identify=qwen or (lambda clip: {'language': 'norwegian', 'text': 'Ja'}))


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.weights = Weights()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(nb_reuse, 'budget_ok', return_value=True))
        stack.enter_context(patch.object(nb_reuse, 'pressure', return_value=(0, 0)))
        stack.enter_context(patch.object(nb_reuse, 'revision', return_value='a' * 40))
        stack.enter_context(patch.object(worker, 'WhisperModel', self.weights))
        stack.enter_context(patch.object(worker, 'qwen_unload'))
        self.models = worker.SequentialASRModels(None)

    def clean(self):
        self.assertEqual(nb_reuse._windows, {})
        self.assertIsNone(self.models.active)
        self.assertLessEqual(self.weights.most_resident(), 1)


class SwitchTests(unittest.TestCase):
    def test_values_and_invalid_values_turn_reuse_off_with_a_warning(self):
        for value, expected in ((None, OFF), ('', OFF), ('0', OFF), ('retry', RETRY), ('gap', GAP),
                                ('both', BOTH), (' Both ', BOTH)):
            self.assertEqual(nb_reuse.parse(value), expected)
        for value in ('1', 'yes', 'retry,gap', 'on'):
            output = io.StringIO()
            with contextlib.redirect_stderr(output):
                self.assertEqual(nb_reuse.parse(value), OFF)
            self.assertIn('SUBSYNQ_REUSE_MODELS', output.getvalue())

    def test_the_switch_is_read_once_at_import(self):
        for value, expected in (('gap', "['gap']"), ('both', "['gap', 'retry']"), ('nej', '[]'), (None, '[]')):
            env = {key: item for key, item in os.environ.items() if key != 'SUBSYNQ_REUSE_MODELS'}
            env['PYTHONPATH'] = os.pathsep.join(['/app', '/ai'])
            if value is not None:
                env['SUBSYNQ_REUSE_MODELS'] = value
            result = subprocess.run([sys.executable, '-B', '-c', 'import os, reader_reuse;'
                                     'os.environ["SUBSYNQ_REUSE_MODELS"]="both";print(sorted(reader_reuse.MODE))'],
                                    env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.stdout.strip(), expected, result.stderr)

    def test_report_keys_are_fixed_codes(self):
        import job_performance
        for transition in nb_reuse.TRANSITIONS:
            for key in ('holds', 'offered', 'done', 'rejected', 'held_ms', *(
                    'release_' + reason for reason in ('next_attempt', 'qwen', 'language_check', 'lid', 'other_reader',
                                                        'no_receiver', 'receiver_failed', 'released_elsewhere',
                                                        'error', 'cancelled', 'paused', 'interrupted'))):
                self.assertTrue(job_performance.CODE.fullmatch(f'nb_reuse_{transition}_{key}'), key)

    def test_every_model_call_between_retry_and_read_batch_releases_held_weights_first(self):
        lines = inspect.getsource(region_routing.route).splitlines()
        calls = [i for i, line in enumerate(lines)
                 if re.search(r'=models\.qwen\(|=worker\.whisper_language_batch\(', line)]
        self.assertEqual(len(calls), 3)
        for i in calls:
            self.assertIn('model_reuse.release_held(models,', lines[i - 1])


class RetryTransitionTests(Base):

    def run_inventory(self, mode, *, extra=('no',), between=None, recovery_error=None, fail=None, cancel_receiver=False):
        job = {'id': 4321}
        audio = silent_track(self.folder, 38.)
        texts = {(0., 18.): (('Hei', 'der'), 2.), (26., 33.): (('Vil', 'ha', 'hevn'), 29.),
                 (20., 38.): (('Ja', 'takk'), 22.), (18., 20.): (('Hej', 'du'), 18.5)}
        read = Reader(texts, fail)
        state = {'recovered': False}

        def route(worker_, job_, media, models, device, inventory, folder):
            job_['language_routing'] = {'status': 'complete', 'method': DIRECT_METHOD, 'units': []}
            return [region('no', 0., 18.)], audio

        def recover(worker_, job_, media, models, device, inventory, folder, *, primary):
            review(worker_, job_, media, models, device, audio, retry_units(), folder)
            if between:
                between(models)
            if recovery_error:
                raise recovery_error
            state['recovered'] = True
            spans = {'no': (20., 38.), 'sv': (20., 38.), 'da': (18., 20.)}
            return [region(language, *spans[language]) for language in extra], audio

        def cancelled(job_id):
            if cancel_receiver and state['recovered']:
                raise worker.JobCancelled('Avbruten av användaren')

        inventory = {'method': language_inventory.METHOD, 'status': 'complete', 'generator_exhausted': True,
                     'transcribe_calls': 1, 'input_scope': 'entire_selected_audio_track', 'duration_seconds': 38.,
                     'languages': ['no'], 'audio_sha256': '0' * 64}
        with patch.object(nb_reuse, 'MODE', mode), patch.object(speech_inventory, 'route', route), \
                patch.object(speech_inventory, 'recover_routing', recover), \
                patch.object(worker, 'UNREAD_SPEECH_ENABLED', True), \
                patch.object(worker, 'check_cancelled', cancelled), patch.object(worker, 'update_job'), \
                patch.object(worker, 'save_asr_trace'), patch.object(worker, 'release_cloud_gpu_memory'), \
                patch.object(worker, 'read_language_region', read), \
                patch.object(reader_timing, 'align_result', side_effect=lambda *args: args[-1]), \
                patch('language_packs.load', return_value={}), patch('language_packs.reader_ready', return_value=True):
            rows = speech_inventory.read_inventory(worker, job, Path('original'), self.models, 'cpu', inventory,
                                                 self.folder)
        return rows, job['language_reader_plan'], read.windows

    def outcome(self, plan):
        record, = plan['model_reuse']['transitions'][:1]
        return record

    def test_cached_language_check_keeps_only_pending_retry(self):
        def cached(models):
            nb_reuse.finish_language_check(models, [])
        _, plan, _ = self.run_inventory(RETRY, between=cached)
        self.assertEqual(self.outcome(plan)['outcome'], 'done')
        models = Mock()
        nb_reuse.finish_language_check(models, [])
        models.release_whisper.assert_called_once()

    def test_changed_settings_cannot_survive_a_cache_hit(self):
        def changed(models):
            args, settings = models.active_settings
            models.active_settings = (args, dict(settings, cpu_threads=91))
            nb_reuse.finish_language_check(models, [])
            self.assertIsNone(models.active)
        _, plan, _ = self.run_inventory(RETRY, between=changed)
        self.assertEqual(self.outcome(plan)['reason'], 'released_elsewhere')
        self.clean()

    def test_off_retry_gap_and_both_give_identical_rows_and_windows(self):
        results = {}
        for name, mode in (('off', OFF), ('retry', RETRY), ('gap', GAP), ('both', BOTH)):
            with self.subTest(mode=name):
                self.weights.events.clear()
                rows, plan, windows = self.run_inventory(mode)
                results[name] = (rows, windows, plan['readings'], plan['regions'])
                nb = self.weights.loads()
                self.assertEqual(nb, 2 if 'retry' in mode else 3)
                self.assertEqual(self.weights.most_resident(), 1)
                self.clean()
                if mode:
                    retry = [r for r in plan['model_reuse']['transitions'] if r['transition'] == 'retry']
                    if 'retry' in mode:
                        self.assertEqual(retry[0]['outcome'], 'done')
                        self.assertEqual((retry[0]['holds'], retry[0]['offered'], retry[0]['model']),
                                         (1, 1, 'nb-norwegian'))
                        self.assertIsInstance(retry[0]['held_ms'], int)
                    else:
                        self.assertEqual(retry, [])
                else:
                    self.assertNotIn('model_reuse', plan)
        for name in ('retry', 'gap', 'both'):
            self.assertEqual(results[name], results['off'])

    def test_skipped_or_different_next_group_releases_before_anything_else_loads(self):
        for extra, reason in (((), 'no_receiver'), (('sv',), 'other_reader'), (('da', 'no'), 'other_reader')):
            with self.subTest(extra=extra):
                self.weights.events.clear()
                _, plan, _ = self.run_inventory(RETRY, extra=extra)
                record = self.outcome(plan)
                self.assertEqual((record['outcome'], record['reason']), ('not_offered', reason))
                self.assertEqual(self.weights.loads('NbAiLab/nb-whisper-large'), 2 + ('no' in extra))
                self.assertEqual(self.weights.events[3], ('unload', 'NbAiLab/nb-whisper-large'))
                self.clean()

    def test_qwen_or_another_whisper_between_releases_the_held_weights(self):
        def qwen(models):
            nb_reuse.release_held(models, 'qwen')
            models.qwen(lambda: {'language': 'no'})

        def direct_qwen(models):
            models.qwen(lambda: {'language': 'no'})

        def large_v3(models):
            nb_reuse.release_held(models, 'language_check')
            models.create_whisper('large-v3', device='cpu', compute_type='int8', cpu_threads=6,
                                  download_root='/models', local_files_only=True)
            models.release_whisper()

        for between, reason in ((qwen, 'qwen'), (direct_qwen, 'released_elsewhere'), (large_v3, 'language_check')):
            with self.subTest(reason=reason):
                self.weights.events.clear()
                _, plan, _ = self.run_inventory(RETRY, between=between)
                record = self.outcome(plan)
                self.assertEqual((record['outcome'], record['reason']), ('not_offered', reason))
                self.assertEqual(self.weights.loads('NbAiLab/nb-whisper-large'), 3)
                self.clean()

    def test_errors_cancellation_and_pause_release_at_once(self):
        def pause_receiver(region_):
            if region_['start'] == 20.:
                raise ModelPaused('NB-Whisper är pausad')

        def fail_after_first(region_):
            if region_['start'] == 18.:
                raise RuntimeError('fel efter första läsningen')

        cases = (
            ({'recovery_error': RuntimeError('fel i kontrollen')}, RuntimeError, 'not_offered', 'error'),
            ({'recovery_error': KeyboardInterrupt()}, KeyboardInterrupt, 'not_offered', 'interrupted'),
            ({'cancel_receiver': True}, worker.JobCancelled, 'rejected', 'cancelled'),
            ({'fail': pause_receiver}, ModelPaused, 'rejected', 'paused'),
            ({'fail': fail_after_first, 'extra': ('no', 'da')}, RuntimeError, 'done', None),
        )
        for options, error, outcome, reason in cases:
            with self.subTest(error=error.__name__, reason=reason):
                self.weights.events.clear()
                job_plan = {}
                original = speech_inventory.read_inventory

                def keep_plan(worker_, job, *args):
                    try:
                        return original(worker_, job, *args)
                    finally:
                        job_plan.update(job.get('language_reader_plan') or {})

                with patch.object(speech_inventory, 'read_inventory', keep_plan), self.assertRaises(error):
                    self.run_inventory(RETRY, **options)
                record = self.outcome(job_plan)
                self.assertEqual((record['outcome'], record.get('reason')), (outcome, reason))
                self.clean()

    # Keep the effective settings distinct even on a two-core test runner.
    @patch.object(worker, 'cpu_budget', lambda ceiling: min(6, ceiling))
    def test_failed_load_with_other_settings_leaves_nothing_loaded(self):
        def other_threads(job, media, models, device, region_, clip, *, pcm_source=None):
            if region_['start'] != 20.:
                return reader(job, media, models, device, region_, clip, pcm_source=pcm_source)
            self.weights.failing.add('NbAiLab/nb-whisper-large')
            models.create_whisper('NbAiLab/nb-whisper-large', device='cpu', compute_type='int8', cpu_threads=4,
                                  download_root='/models', local_files_only=True, reuse=True)

        reader = Reader({(0., 18.): (('Hei', 'der'), 2.), (26., 33.): (('Vil', 'ha', 'hevn'), 29.)})
        plan = {}
        job = {'id': 7}
        with patch.object(nb_reuse, 'MODE', RETRY), self.assertRaisesRegex(RuntimeError, 'load failed'):
            with nb_reuse.window(self.models, 'retry', job, 'cpu', plan):
                with patch('language_packs.load', return_value={}), \
                        patch('language_packs.reader_ready', return_value=True):
                    review(fake_worker(reader), job, Path('media'), self.models, 'cpu', Path('a.wav'),
                           retry_units(), self.folder)
                nb_reuse.offer(self.models, 'retry', reader_for('no'))
                other_threads(job, None, self.models, 'cpu', region('no', 20., 38.), self.folder / 'c.wav')
        record, = plan['model_reuse']['transitions']
        self.assertEqual((record['outcome'], record['reason']), ('rejected', 'error'))
        self.assertEqual(self.weights.events[-2:], [('unload', 'NbAiLab/nb-whisper-large'),
                                                    ('failed', 'NbAiLab/nb-whisper-large')])
        self.clean()

    def test_performance_counters_and_release_reasons(self):
        with patch.object(cpu_performance, 'add') as add, patch.object(cpu_performance, 'release') as release:
            self.run_inventory(RETRY)
            keys = {call.args[0] for call in add.call_args_list}
            self.assertTrue({'nb_reuse_retry_holds', 'nb_reuse_retry_offered', 'nb_reuse_retry_done',
                             'nb_reuse_retry_held_ms'} <= keys)
            add.reset_mock()
            self.run_inventory(RETRY, extra=('sv',))
            self.assertIn('nb_reuse_retry_release_other_reader', {call.args[0] for call in add.call_args_list})
            self.assertIn('model_reuse_other_reader', {call.args[0] for call in release.call_args_list})


class GapTransitionTests(Base):

    def run_gaps(self, mode, *, runs=1, gap_reader='no', gaps=True, single_word=False, fail=None,
                 cancel_gap=False, device='cpu', job_id=99):
        audio = silent_track(self.folder, 60.)
        observations = [{'start': 5., 'end': 7., 'language': 'no', 'language_probability': .9},
                        {'start': 15., 'end': 17., 'language': 'no', 'language_probability': .9}][:runs]
        routing = {'duration_seconds': 60., 'units': [
            {'status': 'candidate', 'language': 'sv', 'strict_vad_speech': True, 'start': 0., 'end': 24.,
             'native_observations': observations}],
            'strict_speech': [{'start': 4., 'end': 8.}, {'start': 14., 'end': 18.}]}
        spoken = ('Ja',) if single_word else ('Det', 'er', 'bra')
        read = Reader({(3.5, 8.5): (spoken, 5.3), (13.5, 18.5): (spoken, 15.3)}, fail)
        state = {'gap': False}
        fw = fake_worker(read, cancel=lambda: cancel_gap and state['gap'])
        plan = {'regions': [region(gap_reader, 25., 30.), region(gap_reader, 31., 36.)]}
        rows = []
        job = {'id': 99}
        gap_units = [{'status': 'unconfirmed_gap', 'start': 30., 'end': 31.}] if gaps else []
        with patch.object(nb_reuse, 'MODE', mode):
            with nb_reuse.window(self.models, 'gap', {'id': job_id}, device, plan):
                short_gaps.recover_unread_language(fw, job, Path('media'), self.models, device, audio,
                                                        routing, rows, plan, self.folder)
                self.after_unread = self.models.active
                state['gap'] = True
                gap_words.check_gap_words(fw, job, Path('media'), self.models, device, audio, gap_units,
                                               plan, self.folder)
        return rows, plan, read.windows

    def record(self, plan):
        record, = plan['model_reuse']['transitions']
        return record

    def test_off_gap_retry_and_both_give_identical_rows_and_checks(self):
        results = {}
        for runs in (1, 2):
            for name, mode in (('off', OFF), ('gap', GAP), ('retry', RETRY), ('both', BOTH)):
                with self.subTest(runs=runs, mode=name):
                    self.weights.events.clear()
                    rows, plan, windows = self.run_gaps(mode, runs=runs)
                    self.assertEqual(len(rows), runs)
                    results[runs, name] = (rows, windows, plan['unread_language_checks'], plan['gap_word_checks'])
                    self.assertEqual(self.weights.loads(), runs + ('gap' not in mode))
                    self.clean()
                    if 'gap' in mode:
                        record = self.record(plan)
                        self.assertEqual((record['outcome'], record['holds'], record['offered']), ('done', runs, 1))
                        self.assertEqual(record.get('releases', {}), {'next_attempt': 1} if runs == 2 else {})
                    else:
                        self.assertNotIn('model_reuse', plan)
            for name in ('gap', 'retry', 'both'):
                self.assertEqual(results[runs, name], results[runs, 'off'])

    def test_missing_or_other_receiver_releases_at_once(self):
        for options, reason, loads in (({'gaps': False}, 'no_receiver', 1), ({'gap_reader': 'sv'}, 'other_reader', 2)):
            with self.subTest(reason=reason):
                self.weights.events.clear()
                _, plan, _ = self.run_gaps(GAP, **options)
                record = self.record(plan)
                self.assertEqual((record['outcome'], record['reason']), ('not_offered', reason))
                self.assertEqual(self.weights.loads(), loads)
                self.assertEqual(self.weights.events[1], ('unload', 'NbAiLab/nb-whisper-large'))
                self.clean()

    def test_one_norwegian_word_loads_no_qwen_and_is_reported_not_added(self):
        # E4/A12: Qwen3-ASR cannot name Norwegian, so it is never loaded for the one-word check; no equivalent check exists,
        # the word is reported and not added, and the held NB reader goes on to the gap check as for any other last check.
        rows, plan, _ = self.run_gaps(GAP, single_word=True)
        check, = plan['unread_language_checks'][0]['single_word_checks']
        self.assertEqual((check['status'], check['confirmed'], check['reasons']),
                         ('equivalent_check_missing', False, ['qwen_cannot_name_language']))
        self.assertEqual(rows, [])
        record = self.record(plan)
        self.assertEqual((record['outcome'], record['holds']), ('done', 1))
        self.assertEqual(self.weights.loads(), 1)
        self.clean()

    def test_a_failed_check_releases_immediately(self):
        def invalid(region_):
            if region_['start'] == 3.5:
                raise ValueError('ogiltiga ordtider')

        _, plan, _ = self.run_gaps(GAP, fail=invalid)
        self.assertEqual(plan['unread_language_checks'][0]['status'], 'unavailable_or_invalid')
        self.assertIsNone(self.after_unread)
        self.assertEqual(self.record(plan)['holds'], 0)
        self.assertEqual(self.weights.loads(), 2)
        self.clean()

    def test_cancellation_and_pause_in_the_receiver_release(self):
        with self.assertRaises(worker.JobCancelled):
            self.run_gaps(GAP, cancel_gap=True)
        self.clean()

        def paused(region_):
            if region_['start'] == 25.:
                raise ModelPaused('NB-Whisper är pausad')

        self.weights.events.clear()
        _, plan, _ = self.run_gaps(GAP, fail=paused)
        self.assertIn('diagnostic_error', plan['gap_word_checks'][0])
        record = self.record(plan)
        self.assertEqual((record['outcome'], record['reason']), ('rejected', 'receiver_failed'))
        self.clean()

    def test_missing_remote_mismatched_cpu_weights_and_other_job_are_excluded(self):
        for options, reason in (({'device': 'cloud-vast'}, 'unsupported'),
                                ({'device': worker.native_whisper.DEVICE_ID}, None),
                                ({'job_id': 100}, None)):
            with self.subTest(options=options):
                self.weights.events.clear()
                _, plan, _ = self.run_gaps(GAP, **options)
                record = self.record(plan)
                self.assertEqual(record['holds'], 0)
                if reason:
                    self.assertEqual((record['outcome'], record['reason']), ('ineligible', reason))
                self.assertEqual(self.weights.loads(), 2)
                self.clean()
        remote = Mock(spec=worker.RemoteCloudWhisperModel)
        models = worker.SequentialASRModels(remote)
        plan = {}
        with patch.object(nb_reuse, 'MODE', BOTH), nb_reuse.window(models, 'gap', {'id': 1}, 'cpu', plan):
            self.assertEqual(nb_reuse._windows, {})
        self.assertEqual(plan['model_reuse']['transitions'][0]['reason'], 'unsupported')

    def test_read_inventory_window_releases_when_no_rows_remain(self):
        audio = silent_track(self.folder, 38.)
        read = Reader({(0., 18.): (('Hei', 'der'), 2.), (3.5, 8.5): (('Det', 'er', 'bra'), 5.3)})

        def unread(worker_, job, media, models, device, audio_, routing, rows, plan, folder):
            with nb_reuse.attempt(models, 'gap', job, reader_for('no')):
                read(job, media, models, device, region('no', 3.5, 8.5), Path(folder) / 'u.wav')
            rows.clear()

        inventory = {'method': language_inventory.METHOD, 'status': 'complete', 'generator_exhausted': True,
                     'transcribe_calls': 1, 'input_scope': 'entire_selected_audio_track', 'duration_seconds': 38.,
                     'languages': ['no'], 'audio_sha256': '0' * 64}
        job = {'id': 5}
        with patch.object(nb_reuse, 'MODE', GAP), \
                patch.object(speech_inventory, 'route', return_value=([region('no', 0., 18.)], audio)), \
                patch.object(short_gaps, 'recover_unread_language', unread), \
                patch.object(worker, 'UNREAD_SPEECH_ENABLED', True), patch.object(worker, 'check_cancelled'), \
                patch.object(worker, 'update_job'), patch.object(worker, 'save_asr_trace'), \
                patch.object(worker, 'release_cloud_gpu_memory'), patch.object(worker, 'read_language_region', read), \
                patch.object(reader_timing, 'align_result', side_effect=lambda *args: args[-1]), \
                self.assertRaisesRegex(ValueError, 'ingen tidsatt avskrift'):
            speech_inventory.read_inventory(worker, job, Path('original'), self.models, 'cpu', inventory, self.folder)
        record, = job['language_reader_plan']['model_reuse']['transitions']
        self.assertEqual((record['transition'], record['outcome'], record['reason']), ('gap', 'not_offered', 'error'))
        self.clean()


class StateTests(Base):
    def test_next_job_starts_clean_after_every_exit(self):
        for error in (None, RuntimeError('x'), worker.JobCancelled('y')):
            with self.subTest(error=error):
                plan = {}
                with patch.object(nb_reuse, 'MODE', GAP), contextlib.suppress(Exception):
                    with nb_reuse.window(self.models, 'gap', {'id': 1}, 'cpu', plan):
                        with nb_reuse.attempt(self.models, 'gap', {'id': 1}, reader_for('no')):
                            self.models.create_whisper('NbAiLab/nb-whisper-large', device='cpu', compute_type='int8',
                                                       cpu_threads=6, download_root='/models',
                                                       local_files_only=True, reuse=True)
                        self.assertIsNotNone(self.models.active)
                        if error:
                            raise error
                self.clean()

    def test_off_calls_release_exactly_as_before(self):
        models = Mock()
        with patch.object(nb_reuse, 'MODE', OFF):
            with nb_reuse.window(models, 'gap', {'id': 1}, 'cpu', {}):
                with nb_reuse.attempt(models, 'gap', {'id': 1}, reader_for('no')):
                    pass
                with self.assertRaises(ValueError), nb_reuse.attempt(models, 'gap', {'id': 1}, reader_for('no')):
                    raise ValueError
                nb_reuse.offer(models, 'gap', reader_for('no'))
                nb_reuse.received(models)
                nb_reuse.release_held(models, 'qwen')
        self.assertEqual([str(c) for c in models.method_calls], ['call.release_whisper()'] * 2)

    def test_catalogue_whisper_without_external_aligner_is_eligible(self):
        self.assertTrue(nb_reuse.eligible(reader_for('sv')))
        self.assertFalse(nb_reuse.eligible(dict(reader_for('no'), language='sv')))
        for language in ('ja', 'en'):
            reader = reader_for(language)
            self.assertFalse(nb_reuse.eligible(reader), language)
        self.assertTrue(nb_reuse.eligible(reader_for('no')))
        self.assertTrue(nb_reuse.eligible(reader_for('nn')))


if __name__ == '__main__':
    unittest.main()
