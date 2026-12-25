import contextlib
import io
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'app'), str(ROOT / 'ai')]
import cpu_performance
import gap_words
import reader_reuse
import unread_speech
import gap_ledger
import handoff_memory
import job_performance
import language_regions
import unread_reuse
from language_readers import reader_for
from speech_intervals import Index

GIB = 1024 ** 3
NAMES = ('alfa', 'bravo', 'charlie', 'delta', 'ekko', 'foxtrot')


class Collect:
    def __init__(self):
        self.metrics = []

    def __call__(self, key, value=1):
        self.metrics.append((key, value))

    def total(self, key):
        return sum(v for k, v in self.metrics if k == key)

    def keys(self):
        return {k for k, _ in self.metrics}


class SwitchTests(unittest.TestCase):
    def test_default_and_values(self):
        for value, expected in ((None, False), ('', False), ('0', False), (' 1 ', True)):
            self.assertIs(gap_ledger.parse(value), expected)
        for value in ('2', 'yes', 'on', 'shadow'):
            output = io.StringIO()
            with contextlib.redirect_stderr(output):
                self.assertIs(gap_ledger.parse(value), False)
            self.assertIn('SUBSYNQ_GAP_INDEX', output.getvalue())

    def test_read_once_at_import_and_off_by_default(self):
        path = os.pathsep.join([str(ROOT / 'app'), str(ROOT / 'ai')])
        clean = {k: v for k, v in os.environ.items() if not k.startswith('SUBSYNQ_')}
        for env, expected in (({}, 'False'), ({'SUBSYNQ_GAP_INDEX': '1'}, 'True'),
                              ({'SUBSYNQ_REUSE_UNREAD': '1'}, 'False')):
            result = subprocess.run([sys.executable, '-B', '-c', 'import os, gap_ledger;'
                                     'os.environ["SUBSYNQ_GAP_INDEX"]="0"; print(gap_ledger.INDEX)'],
                                    env={**clean, **env, 'PYTHONPATH': path}, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.stdout.strip(), expected, result.stderr)

    def test_metric_names_are_report_codes(self):
        names = gap_ledger.METRICS + handoff_memory.METRICS
        self.assertEqual(len(names), len(set(names)))
        for name in names:
            self.assertTrue(job_performance.CODE.fullmatch(name), name)
            self.assertFalse(name.startswith('unread'), name)
        collect = Collect()
        with patch.object(cpu_performance, 'add', collect):
            gap_ledger.add('gap_not_listed', 3)
        self.assertEqual(collect.metrics, [])


class AudioClassTests(unittest.TestCase):
    def test_classes(self):
        seen = [((0, 16000), 'task-a', 'pcm1')]
        cls = language_regions.audio_class
        self.assertEqual(cls((0, 16000), 'task-a', 'pcm1', seen), ('identical', 16000))
        self.assertEqual(cls((0, 16000), 'task-b', 'pcm1', seen), ('same_audio_other_task', 16000))
        self.assertEqual(cls((8000, 24000), 'task-a', 'pcm1', seen), ('partial_overlap', 8000))
        self.assertEqual(cls((16000, 32000), 'task-a', 'pcm1', seen), ('new', 0))
        self.assertEqual(cls((0, 32000), 'task-a', 'pcm1', seen, extended=True), ('extended', 16000))

    def test_changed_or_unknown_audio_on_the_same_time_code_never_matches(self):
        seen = [((0, 16000), 'task-a', 'pcm1')]
        self.assertEqual(language_regions.audio_class((0, 16000), 'task-a', 'pcm2', seen), ('new', 0))
        self.assertEqual(language_regions.audio_class((0, 16000), 'task-a', None, seen), ('new', 0))
        self.assertEqual(language_regions.audio_class((0, 16000), 'task-a', None, [((0, 16000), 'task-a', None)]),
                         ('new', 0))

    def test_span_rejects_bool_nan_and_inverted(self):
        span = language_regions.audio_span
        self.assertEqual(span({'start': .5, 'end': 1.}), (8000, 16000))
        for bad in ({'start': True, 'end': 1.}, {'start': float('nan'), 'end': 1.}, {'start': 2., 'end': 1.},
                    {'start': 0., 'end': float('inf')}, {}, None):
            self.assertIsNone(span(bad), bad)

    def test_source_identity_follows_track_and_pcm(self):
        a = gap_ledger.source_identity({'audio_sha256': 'x' * 64})
        self.assertEqual(a, gap_ledger.source_identity({'audio_sha256': 'x' * 64}))
        self.assertNotEqual(a, gap_ledger.source_identity({'audio_sha256': 'y' * 64}))
        self.assertNotEqual(a, gap_ledger.source_identity({'audio_sha256': 'x' * 64, 'channel': 1}))
        self.assertIsNone(gap_ledger.source_identity({}))
        self.assertIsNone(gap_ledger.source_identity({'channel': 1, 'sample_rate': 16000}))

    def test_failed_call_does_not_claim_a_decode(self):
        ledger = gap_ledger.Ledger({'audio_sha256':'p'*64})
        clip = dict(start=1.,end=2.)
        ledger.end(ledger.begin('gap_words',clip),error=True)
        self.assertEqual(ledger.store['totals']['gap_words']['decoded_ms'],0)
        self.assertEqual(ledger.begin('gap_words',clip)['class'],'new')

    def test_task_identity_separates_reader_revision_settings_and_context(self):
        base = {'start': 1., 'end': 2., 'language': 'no', 'reader': {'id': 'r', 'revision': 'a', 'name': 'm'}}
        key = gap_ledger.task_identity(base, 'unread')
        self.assertEqual(key, gap_ledger.task_identity(dict(base), 'unread'))
        for change in ({'reader': {'id': 'r', 'revision': 'b', 'name': 'm'}}, {'no_vad': True}, {'language': 'sv'},
                       {'context_start': .5, 'context_end': 2.5}, {'speaker': 1}):
            self.assertNotEqual(key, gap_ledger.task_identity({**base, **change}, 'unread'), change)
        self.assertNotEqual(key, gap_ledger.task_identity(base, 'gap_words'))


def random_items(seed, count=40, words=True):
    rng = random.Random(seed)
    items, at = [], 0.
    for i in range(count):
        at += rng.uniform(-1, 3)
        at = max(0., at)
        length = rng.uniform(.2, 4)
        item = {'start': round(at, 4), 'end': round(at + length, 4), 'status': rng.choice(('candidate', 'unconfirmed_gap', 'unresolved')),
                'language': rng.choice(('no', 'sv', None)), 'source_language': 'no', 'source': NAMES[i % 6]}
        if words:
            item['asr_words'] = [{'text': 'x', 'start': item['start'], 'end': item['start'] + length / 2}]
        items.append(item)
    return items


class IndexTests(unittest.TestCase):
    def test_same_answers_as_a_full_scan(self):
        for seed in range(30):
            items = random_items(seed)
            index = language_regions.IntervalCache(('pcm', 'x')).index(items, 'units')
            rng = random.Random(seed + 99)
            for _ in range(50):
                a = rng.uniform(0, 80)
                b = a + rng.uniform(.01, 10)
                scan = [u for u in items if u['start'] < b and u['end'] > a]
                self.assertEqual(sorted(map(id, index.overlapping(a, b))), sorted(map(id, scan)))

    def test_hit_only_for_identical_inputs_and_rebuild_on_any_change(self):
        items = random_items(1)
        cache = language_regions.IntervalCache(('pcm', 1))
        first = cache.index(items, 'rows')
        self.assertIs(cache.index(items, 'rows'), first)
        self.assertEqual((cache.builds, cache.hits), (1, 1))
        changes = (('start', items[3]['start'] + 1 / 16000), ('language', 'de'), ('speaker', 2),
                   ('vad_speech', True), ('source', 'annan'), ('status', 'generalist'))
        for key, value in changes:
            changed = [dict(i) for i in items]
            changed[3][key] = value
            self.assertIsNot(cache.index(changed, 'rows'), first, key)
        moved = [dict(i) for i in items]
        moved[2]['asr_words'] = [{'text': 'x', 'start': moved[2]['start'] + .01, 'end': moved[2]['end']}]
        self.assertIsNot(cache.index(moved, 'rows'), first)
        # Same rows on other audio (track, channel, rate or PCM) never hit.
        self.assertIsNot(language_regions.IntervalCache(('pcm', 2)).index(items, 'rows'), first)
        self.assertLessEqual(len(cache.entries), cache.LIMIT)
        cache.clear()
        self.assertEqual(cache.entries, {})

    def test_unkeyable_or_invalid_items_fall_back(self):
        cache = language_regions.IntervalCache()
        self.assertIsNone(cache.index([{'start': 1., 'end': 1.}], 'units'))
        self.assertIsNone(cache.index([{'start': 0., 'end': 1., 'speaker': object()}], 'units'))
        self.assertEqual(cache.unkeyed, 2)

    def test_phase_is_bounded_and_cleared_on_interruption(self):
        with gap_ledger.phase(enabled=False) as cache:
            self.assertIsNone(cache)
        kept = []
        with self.assertRaises(KeyboardInterrupt):
            with gap_ledger.phase(('pcm',), enabled=True) as cache:
                cache.index(random_items(2), 'rows')
                kept.append(cache)
                raise KeyboardInterrupt
        self.assertEqual(kept[0].entries, {})


def unit(start, end, status='candidate', language='no'):
    return {'start': start, 'end': end, 'status': status, 'language': language}


def region(start, end, language='no'):
    return {'start': start - 1, 'end': end + 1, 'owner_start': start, 'owner_end': end, 'language': language,
            'reader': dict(reader_for(language))}


class GapWindowTests(unittest.TestCase):
    def test_repeated_gap_queries_reuse_one_tree_in_the_actual_phase(self):
        units=[unit(i+.1,i+.9,'unconfirmed_gap',None) for i in (2,5,8)]
        regions=[region(i,i+2,'sv') for i in (0,3,6,9)]
        collect = Collect()
        with patch.object(cpu_performance,'add',collect), gap_ledger.phase(('pcm',),enabled=True) as cache:
            expected = list(gap_words.gap_windows(units,regions))
            self.assertEqual(len(expected),3)
            self.assertEqual(list(gap_words.gap_windows(units,regions,cache)),expected)
        self.assertEqual(collect.total('gap_index_builds'),1)
        self.assertEqual(collect.total('gap_index_hits'),2)

    def test_identical_windows_with_and_without_index(self):
        for seed in range(25):
            rng = random.Random(seed)
            units, regions, at = [], [], 0.
            for i in range(12):
                a = at + rng.uniform(0, .5)
                b = a + rng.uniform(.5, 3)
                regions.append(region(a, b, rng.choice(('no', 'no', 'sv'))))
                units.append(unit(a, b, language=regions[-1]['language']))
                gap = b + rng.uniform(.1, 2.5)
                units.append(unit(b + .05, gap - .05, 'unconfirmed_gap', None))
                if rng.random() < .3:
                    units.append(unit(b + .1, b + .3, rng.choice(('unresolved', 'candidate')), 'sv'))
                at = gap
            plain = list(gap_words.gap_windows(units, regions))
            cache = language_regions.IntervalCache(('pcm',))
            indexed = list(gap_words.gap_windows(units, regions, cache))
            self.assertEqual(plain, indexed)

    def test_unread_regions_identical_with_and_without_index(self):
        units = [unit(i * 10. + 2, i * 10. + 4.5) for i in range(6)]
        rows = [{'start': 2.1, 'end': 3.0, 'source_language': 'no', 'source': 'a',
                 'asr_words': [{'text': 'a', 'start': 2.1, 'end': 2.5}]}]
        a = language_regions.unread_speech_regions(units, rows, 70., stats={})
        b = language_regions.unread_speech_regions(units, rows, 70., stats={},
                                                   index_cache=language_regions.IntervalCache(('pcm',)))
        self.assertEqual(a, b)
        self.assertTrue(a)


def answer(region, texts):
    items, at = [], region['owner_start'] + .3 - region['start']
    for text in texts:
        items.append({'text': text, 'start': round(at, 3), 'end': round(at + .3, 3)})
        at += .35
    return {'text': ' '.join(texts), 'items': items}


class FakeWorker:
    class JobCancelled(Exception):
        pass

    class SourceQualityError(Exception):
        pass

    def __init__(self, texts):
        self.texts, self.calls = texts, []
        self.release_cloud_gpu_memory = Mock()
        self.MODEL_JOB = SimpleNamespace(job_id=1, attempt=1)

    def read_language_region(self, job, media, models, device, region, clip, *, pcm_source=None):
        self.calls.append((region['start'], region['end'], bool(region.get('extended_context'))))
        texts = self.texts(region)
        return answer(region, texts) if texts else {'text': '', 'items': []}

    def check_cancelled(self, job_id):
        pass

    def update_job(self, *args, **kwargs):
        pass

    def validate_episode_segments(self, rows):
        pass


def per_region(region):
    if region.get('extended_context'):
        return None
    index = int(region['owner_start'] // 10)
    return None if index in (2, 4) else ('Svar', 'nummer', NAMES[index] + '.')


class UnreadPassTests(unittest.TestCase):
    def run_pass(self, index):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        worker = FakeWorker(per_region)
        models = Mock(remote=None, active=None)
        collect = Collect()
        plan = {'readings': [{'start': 0., 'end': 15., 'reader': dict(reader_for('no'))}], 'audio_sha256': 'p' * 64}
        rows = []
        units = [unit(i * 10. + 2, i * 10. + 4) for i in range(6)]
        with patch.object(unread_reuse, 'MODE', frozenset()), patch.object(gap_ledger, 'INDEX', index), \
                patch.object(unread_speech, 'align_result', lambda *a: {**a[-1]}), \
                patch.object(cpu_performance, 'add', collect):
            summary = unread_speech.read_unread_speech(worker, {'id': 1}, Path('m'), models, 'cpu', Path('a.wav'),
                                                            units, rows, plan, Path(folder.name), 70.)
        return SimpleNamespace(summary=summary, plan=plan, rows=rows, calls=worker.calls, metrics=collect)

    def test_accounting_never_steers_and_the_index_changes_nothing(self):
        off, on = self.run_pass(False), self.run_pass(True)
        self.assertEqual(off.rows, on.rows)
        self.assertEqual(off.calls, on.calls)
        self.assertEqual(off.summary, on.summary)
        self.assertNotIn('unread_reuse', off.plan)
        self.assertFalse({k for k in off.metrics.keys() if k.startswith('unread')})
        self.assertNotIn('gap_index_builds', off.metrics.keys())
        self.assertGreaterEqual(on.metrics.total('gap_index_builds'), 1)

    def test_totals_per_class_decoded_audio_words_and_findings(self):
        result = self.run_pass(False)
        store = result.plan['gap_accounting']
        totals = store['totals']['unread']
        self.assertEqual(totals['calls'], len(result.calls))
        self.assertEqual(totals['extended'], sum(1 for c in result.calls if c[2]))
        self.assertGreaterEqual(totals['partial_overlap'], 1)       # region 0 lies inside the primary reading
        self.assertEqual(totals['decoded_ms'], sum(round((b - a) * 16000) // 16 for a, b, _ in result.calls))
        self.assertLess(totals['unique_ms'], totals['decoded_ms'])
        self.assertEqual(totals['words'], 3 * len(result.rows))
        self.assertEqual(totals['empty'], sum(1 for c in result.calls if c[2]) + 2)
        self.assertEqual(store['findings_remaining']['unread'], 2)
        self.assertEqual(store['selection']['regions'], 6)
        self.assertEqual(result.metrics.total('gap_unread_calls'), totals['calls'])
        self.assertEqual(result.metrics.total('gap_unread_findings'), 2)
        text = repr(store)
        for name in NAMES:
            self.assertNotIn(name, text)            # fixed codes and numbers only, never words


class GapWordTests(unittest.TestCase):
    def test_gap_reads_are_measured_as_overlap_with_fixed_codes(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        worker = FakeWorker(lambda region: None)
        regions = [region(2., 4.), region(5., 7.)]
        units = [unit(2., 4.), unit(4.1, 4.9, 'unconfirmed_gap', None), unit(5., 7.)]
        plan = {'regions': regions, 'readings': [dict(r) for r in regions], 'audio_sha256': 'p' * 64}
        collect = Collect()
        models = Mock(remote=None, active=None)
        with patch.object(cpu_performance, 'add', collect), patch.object(gap_words, 'require', Mock()):
            gap_words.check_gap_words(worker, {'id': 1}, Path('m'), models, 'cpu', Path('a.wav'), units, plan,
                                           Path(folder.name))
        totals = plan['gap_accounting']['totals']['gap_words']
        self.assertEqual(totals['calls'], 2)
        self.assertEqual(totals['partial_overlap'], 2)
        self.assertEqual(totals['empty'], 2)
        self.assertEqual(totals['words'], 0)
        self.assertEqual(plan['gap_accounting']['findings_remaining']['gap_words'], 1)
        self.assertEqual(collect.total('gap_gap_words_calls'), 2)
        self.assertEqual(len(plan['gap_word_checks']), 1)


# ---- part 4 -------------------------------------------------------------------------------------------
class Counters:
    def __init__(self):
        self.value = {'current': 2 * GIB, 'peak': 3 * GIB, 'limit': 16 * GIB, 'anon': GIB, 'file': GIB // 2,
                      'inactive_file': GIB // 8, 'available': 20 * GIB, 'oom': 0, 'oom_kill': 0}

    def __call__(self):
        return dict(self.value)


class FakeMeter:
    def __init__(self):
        self.lock = threading.RLock()
        self.a = {'metrics': {}}
        self.serial = True

    def add(self, key, value=1):
        self.a['metrics'][key] = self.a['metrics'].get(key, 0) + value


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.counters = Counters()
        self.meter = FakeMeter()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(cpu_performance, 'memory', self.counters))
        stack.enter_context(patch.object(cpu_performance, '_active', self.meter))

    def metrics(self):
        return self.meter.a['metrics']

    def test_points_extremes_alternative_and_unload(self):
        record = {}
        trace = handoff_memory.Trace(record)
        trace.point('before_load')
        self.counters.value.update(current=5 * GIB, peak=6 * GIB, available=18 * GIB)
        trace.point('loaded')
        self.counters.value.update(current=4 * GIB)
        trace.point('after_compute')
        self.counters.value.update(current=2 * GIB, oom_kill=1)
        trace.point('released', models=SimpleNamespace(remote=None, active=None))
        trace.point('released', models=SimpleNamespace(remote=None, active=object()))
        points = record['memory']['points']
        self.assertEqual([p['point'] for p in points], ['before_load', 'loaded', 'after_compute', 'released', 'released'])
        self.assertEqual(points[2]['alternative_peak_growth'], 4 * GIB)   # separate from measured levels
        self.assertNotIn('alternative_peak_growth', points[1])
        m = self.metrics()
        self.assertEqual(m['handoff_mem_loaded_max_bytes'], 5 * GIB)
        self.assertEqual(m['handoff_mem_before_load_max_bytes'], 2 * GIB)
        self.assertEqual(m['handoff_mem_host_min_available_bytes'], 18 * GIB)
        self.assertEqual(m['handoff_mem_alternative_peak_delta_max_bytes'], 4 * GIB)
        self.assertEqual(m['handoff_mem_unload_verified'], 1)
        self.assertEqual(m['handoff_mem_unload_unverified'], 1)
        self.assertEqual(m['handoff_mem_oom_events'], 1)
        self.assertEqual(points[3]['oom_events'], 1)

    def test_missing_meter_is_counted_never_invented(self):
        record = {}
        with patch.object(cpu_performance, 'memory', lambda: {}):
            trace = handoff_memory.Trace(record)
            self.assertIsNone(trace.point('before_load'))
            trace.start_compute()
            time.sleep(.05)
            trace.stop_compute()
        self.assertEqual(record['memory']['points'], [])
        self.assertEqual(record['memory']['missing'], 2)
        self.assertEqual(self.metrics()['handoff_mem_missing'], 2)
        with patch.object(cpu_performance, 'memory', Mock(side_effect=OSError)):
            self.assertIsNone(handoff_memory.Trace({}).point('loaded'))

    def test_sampler_measures_during_compute_and_always_stops(self):
        record = {}
        trace = handoff_memory.Trace(record)
        with patch.object(handoff_memory, 'SAMPLE_SECONDS', .01):
            trace.start_compute()
            sampler = trace.sampler
            self.counters.value.update(current=9 * GIB, available=10 * GIB)
            time.sleep(.08)
            trace.stop_compute()
        self.assertFalse(sampler.is_alive())
        compute = record['memory']['points'][-1]
        self.assertEqual(compute['point'], 'compute')
        self.assertEqual(compute['current'], 9 * GIB)
        self.assertGreater(compute['samples'], 1)
        self.assertEqual(self.metrics()['handoff_mem_compute_max_bytes'], 9 * GIB)
        trace.stop_compute()        # idempotent

    def test_highest_and_lowest_only_for_bytes(self):
        cpu_performance.highest('x_bytes', 5)
        cpu_performance.highest('x_bytes', 3)
        cpu_performance.lowest('y_bytes', 5)
        cpu_performance.lowest('y_bytes', 3)
        cpu_performance.highest('z_ms', 5)
        cpu_performance.highest('x_bytes', True)
        self.assertEqual(self.metrics(), {'x_bytes': 5, 'y_bytes': 3})

    def test_pressure_codes(self):
        record = {}
        trace = handoff_memory.Trace(record)
        for reason in ('pressure_changed', 'pressure_unknown', None, 'budget'):
            trace.pressure(reason)
        self.assertEqual(record['memory']['pressure_changed'], 1)
        self.assertEqual(record['memory']['pressure_unknown'], 1)

    def test_executor_table_is_bounded_and_coded(self):
        record = {}
        for i in range(40):
            handoff_memory.executor(record, f'Reader/{i}', 'cpu', 'budget' if i % 2 else None, 'released')
        table = record['executors']
        self.assertLessEqual(len(table), 17)
        for key, row in table.items():
            self.assertTrue(all(job_performance.CODE.fullmatch(part) for part in key.split(':')), key)
            for name in row:
                self.assertTrue(job_performance.CODE.fullmatch(name), name)


class WindowTests(MemoryTests):

    def models(self):
        reader = reader_for('no')
        released = []
        models = SimpleNamespace(remote=None, active=object(), attempt=1,
                                 active_settings=((reader.get('local_path', reader['name']),), {'device': 'cpu', 'compute_type': 'int8'}))

        def release(reason=None):
            released.append(reason)
            models.active = None
        models.release_whisper = release
        return models, reader, released

    def test_hold_offer_receive_and_drop(self):
        models, reader, released = self.models()
        record = {'transition': 'gap', 'phase': 'gaps', 'model': None, 'outcome': 'none', 'holds': 0, 'offered': 0}
        with patch.object(reader_reuse, 'pressure', return_value=(0, 0)), \
                patch.object(reader_reuse, 'revision', return_value='a' * 40), \
                patch.object(reader_reuse, 'budget_ok', return_value=True):
            window = reader_reuse._Window(models, 'gap', 7, record, 'cpu')
            window.hold(reader)
            window.offer(reader)
            window.received(True)
            window.hold(reader)
            window.offer({**reader, 'id': 'other'})
        key = f"{handoff_memory.code(reader['id'])}:cpu"
        row = record['executors'][key]
        self.assertEqual(row['held'], 2)
        self.assertEqual(row['offered'], 1)
        self.assertEqual(row['received'], 1)
        self.assertEqual(row['released_other_reader'], 1)
        self.assertEqual(released, ['model_reuse_other_reader'])
        points = [p['point'] for p in record['memory']['points']]
        self.assertEqual(points, ['loaded', 'loaded', 'released'])
        self.assertTrue(record['memory']['points'][-1]['unload_verified'])

    def test_budget_rejection_is_reported_per_executor(self):
        models, reader, released = self.models()
        record = {'transition': 'gap', 'phase': 'gaps', 'model': None, 'outcome': 'none', 'holds': 0, 'offered': 0}
        with patch.object(reader_reuse, 'pressure', return_value=(0, 0)), \
                patch.object(reader_reuse, 'revision', return_value='a' * 40), \
                patch.object(reader_reuse, 'budget_ok', return_value=False):
            window = reader_reuse._Window(models, 'gap', 7, record, 'cpu')
            window.hold(reader)
            window.offer(reader)
        row = record['executors'][f"{handoff_memory.code(reader['id'])}:cpu"]
        self.assertEqual(row['released_budget'], 1)
        self.assertNotIn('offered', row)
        self.assertIsNone(models.active)


class ReportTests(unittest.TestCase):
    def test_remote_memory_is_never_inferred_from_worker(self):
        trace = handoff_memory.Trace({}, remote=True)
        with patch.object(handoff_memory,'_snapshot') as sample:
            trace.point('before_load')
            trace.start_compute()
            trace.stop_compute()
            sample.assert_not_called()
        self.assertEqual(trace.store['missing'],1)
        self.assertEqual(trace.store['points'],[])

    def test_new_metrics_validate_in_a_report(self):
        metrics = {name: 1 for name in gap_ledger.METRICS + handoff_memory.METRICS}
        self.assertLessEqual(len(metrics), job_performance.MAX_METRICS)
        job_performance._counts(metrics, None, 'metrics', job_performance.MAX_METRICS)


class SafetyTests(WindowTests):
    def test_owner_without_precision_is_never_offered(self):
        models, reader, released = self.models()
        models.active_settings = (models.active_settings[0], {'device': 'cpu'})
        record = {'transition': 'gap', 'phase': 'gaps', 'model': None, 'outcome': 'none', 'holds': 0, 'offered': 0}
        with patch.object(reader_reuse, 'pressure', return_value=(0, 0)), \
                patch.object(reader_reuse, 'revision', return_value='a' * 40), \
                patch.object(reader_reuse, 'budget_ok', return_value=True):
            window = reader_reuse._Window(models, 'gap', 7, record, 'cpu')
            window.hold(reader)
            window.offer(reader)
        self.assertEqual(record['reason'], 'owner_changed')
        self.assertIsNone(models.active)


if __name__ == '__main__':
    unittest.main()
