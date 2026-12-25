import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path[:0] = ['/app', '/ai']
import cpu_performance
import e7_performance as e7
import job_performance
import worker


class GroupTests(unittest.TestCase):
    def test_300_rows_give_2_or_300_groups_and_never_model_starts(self):
        result = e7.groups(300)
        cases = result['cases']
        self.assertEqual(cases['monolingual_sv']['groups'], 2)
        self.assertEqual(cases['alternating_sv_da']['groups'], 300)
        self.assertTrue(all(result['checks'].values()))
        self.assertTrue(all(case['model_starts'] is None for case in cases.values()))
        self.assertEqual(result['kind'], 'proxy')

    def test_counted_chunks_are_identical_to_plain_chunks(self):
        rows = [{'id': i} for i in range(1, 8)]
        context = {'base_language': 'sv', 'verified_local_languages': {'3': 'da', '4': 'da'}}
        added = {}
        with patch.object(cpu_performance, 'add', lambda k, v=1: added.__setitem__(k, added.get(k, 0) + v)):
            counted = worker.counted_audit_chunks(rows, context)
        self.assertEqual(counted, worker.source_audit_chunks(rows, context))
        self.assertEqual(added, {'source_audit_groups': 3, 'source_audit_rows': 7, 'source_audit_edges': 2})

    def test_second_pass_and_short_checks_are_independent(self):
        rows = [{"id": n, "source": "Example"} for n in range(4)]
        counters = {}
        def add(key, value=1):
            counters[key] = counters.get(key, 0) + value
        with patch.object(cpu_performance, "add", add), patch.object(worker, "filename_language_hint", return_value="en"), \
                patch.object(worker, "_audit_source_chunk", return_value=([], False, "")), \
                patch.object(worker, "_audit_short_source_chunk", return_value=([], "")):
            for second in (False, True):
                worker.assess_source_quality(rows, lenient=second)
        for phase in ("source_audit", "short_audit", "source_recheck", "short_recheck"):
            self.assertEqual(counters[phase + "_groups"], 1)
            self.assertEqual(counters[phase + "_rows"], 4)

    def test_counters_are_inert_without_an_active_report(self):
        with patch.object(cpu_performance, '_active', None):
            self.assertEqual(len(worker.counted_audit_chunks([{'id': 1}], None)), 1)

    def test_report_view_labels_the_new_metrics(self):
        for key in ('source_audit_groups', 'source_audit_rows', 'source_audit_edges'):
            self.assertIn(key, job_performance.METRICS)
            for lang in ("sv", "en"):
                self.assertNotIn(key, job_performance._label("perf_metric_", key, lang))
            self.assertTrue(job_performance.CODE.fullmatch(key))


class MatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = e7.matrix(repeat=2)

    def test_default_is_off_and_no_invariant_fails(self):
        self.assertTrue(self.result['checks']['default_off'], self.result['default'])
        self.assertEqual(self.result['failures'], [])

    def test_reuse_never_changes_rows_reads_or_adds_a_start(self):
        for case in self.result['cases']:
            ref = case.get('vs_reference')
            if ref:
                with self.subTest(path=case['path'], variant=case['variant'], runs=case['runs'], mode=case['mode']):
                    self.assertTrue(ref['same_rows'] and ref['same_reads'] and ref['same_windows'])
                    self.assertGreaterEqual(ref['starts_saved'], 0)

    def test_map_hit_saves_one_start_map_miss_saves_none(self):
        def saved(variant, mode):
            case, = [c for c in self.result['cases'] if c['path'] == 'retry' and c['variant'] == variant
                     and c['mode'] == mode]
            return case['vs_reference']['starts_saved']
        self.assertEqual(saved('map_hit', 'retry'), 1)
        self.assertEqual(saved('map_miss', 'retry'), 0)
        self.assertEqual(saved('map_hit', 'gap'), 0)  # one setting at a time

    def test_every_end_releases_weights(self):
        for case in self.result['cases']:
            self.assertFalse(case['resident_after'])
            self.assertEqual(case['open_windows_after'], 0)
            self.assertLessEqual(case['most_resident'], 1)
        cancelled = [c for c in self.result['cases'] if c['variant'] == 'cancelled' and c['mode'] != '0']
        self.assertTrue(any(c['reuse_counters'] for c in cancelled))

    def test_legacy_norwegian_counters_counted_once(self):
        nb = [c for c in self.result['cases'] if c['legacy_nb_keys'] and 'done' in
              c['reuse_counters'].get(c['path'], {})]
        self.assertTrue(nb)
        for case in nb:
            self.assertEqual(case['reuse_counters'][case['path']]['done'], 1)


class PathTests(unittest.TestCase):
    def test_supported_paths_and_gpu_margin(self):
        result = e7.paths()
        self.assertTrue(all(result['checks'].values()), result)


class SummaryTests(unittest.TestCase):
    def test_model_reuse_wins_over_legacy_nb_alias(self):
        self.assertEqual(e7.reuse_summary({'model_reuse_gap_done': 1, 'nb_reuse_gap_done': 1})['gap']['done'], 1)
        old = e7.reuse_summary({'nb_reuse_retry_done': 2})['retry']
        self.assertEqual((old['done'], old['legacy_nb_only']), (2, True))

    def test_real_reports_are_labelled_and_aggregated(self):
        report = {'schema': 2, 'job_id': 5, 'version': 'x', 'attempts': [
            {'number': 1, 'device': 'cpu', 'outcome': 'completed', 'elapsed_ms': 120000, 'queue_ms': 5,
             'metrics': {'ml_whisper_starts': 3, 'model_reuse_gap_done': 1, 'nb_reuse_gap_done': 1,
                         'source_audit_groups': 2},
             'memory': {'peak': 10, 'after_release': 4}},
            {'number': 2, 'device': 'cpu', 'outcome': 'cancelled', 'elapsed_ms': 1, 'metrics': {}, 'memory': {}}]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'job-5.json'
            path.write_text(json.dumps(report))
            result = e7.real([path, path], media_seconds=60)
            self.assertEqual(len(result['reports']), 1)
            with self.assertRaises(ValueError):
                e7.real([path, Path(folder) / 'missing.json'], media_seconds=60)
            missing = e7.real([Path(folder) / 'missing.json'])
        self.assertEqual(result['kind'], 'real')
        first = result['reports'][0]['attempts'][0]
        self.assertEqual(first['ms_per_media_minute'], 120000)
        self.assertEqual(first['reuse']['gap']['done'], 1)
        self.assertEqual(first['memory']['after_release'], 4)
        self.assertEqual(first['memory']['cgroup_lifetime_peak_bytes'], 10)
        self.assertEqual(result['aggregate']['elapsed_ms']['n'], 1)  # cancelled attempt excluded
        self.assertEqual(missing['reports'][0]['error'], 'FileNotFoundError')

    def test_media_length_from_report_gives_time_ratio_without_argument(self):
        attempt = {'outcome': 'completed', 'device': 'cpu', 'elapsed_ms': 90000,
                   'metrics': {'media_track_ms': 60000, 'media_container_ms': 61000, 'unique_audio_ms': 5000}}
        row = e7.real_attempt(attempt)
        self.assertEqual((row['media_ms'], row['realtime_factor'], row['ms_per_media_minute']), (60000, 1.5, 90000))
        self.assertIn('PCM', row['media_source'])
        attempt['metrics'] = {'unique_audio_ms': 5000}  # read windows are never media length
        row = e7.real_attempt(attempt)
        self.assertEqual((row['media_ms'], row['realtime_factor']), ('okänd', None))
        self.assertIn('ms_per_media_minute_reason', row)

    def test_lifetime_cgroup_peak_is_kept_apart_from_attempt_peak(self):
        row = e7.real_attempt({'outcome': 'completed', 'metrics': {},
                               'memory': {'peak': 30, 'observed': 12}})['memory']
        self.assertEqual((row['attempt_observed_peak_bytes'], row['cgroup_lifetime_peak_bytes']), (12, 30))
        self.assertTrue(row['lifetime_exceeds_attempt'])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'job-1.json'
            path.write_text(json.dumps({'attempts': [{'outcome': 'completed', 'metrics': {},
                                                      'memory': {'peak': 30, 'observed': 12}}]}))
            aggregate = e7.real([path])['aggregate']
        self.assertEqual(aggregate['attempt_observed_peak_bytes']['median'], 12)
        self.assertNotIn('memory_peak_bytes', aggregate)

    def test_vram_per_model_and_service_unknown_when_missing(self):
        metrics = {'ml_qwen_starts': 1, 'ml_qwen_reserved_bytes': 50, 'svc_qwen_cuda': 2,
                   'svc_qwen_allocated_bytes': 40, 'svc_qwen_outside_ms': 7, 'ml_whisper_starts': 1}
        row = e7.real_attempt({'outcome': 'completed', 'device': 'cuda', 'metrics': metrics})
        self.assertEqual(row['vram']['qwen'], {'reserved_bytes': 50})
        self.assertEqual(row['vram']['svc_qwen'], {'allocated_bytes': 40})
        self.assertEqual(row['models']['whisper']['vram_bytes'], 'okänd')
        self.assertEqual(row['models']['whisper']['load_wait_ms'], 'okänd')  # started, no load time
        self.assertEqual((row['services']['qwen']['calls'], row['services']['qwen']['wait_outside_service_ms']), (2, 7))
        self.assertEqual(row['models']['qwen']['process'], 'qwen-asr')
        cpu = e7.real_attempt({'outcome': 'completed', 'device': 'cpu', 'metrics': {}})
        self.assertEqual(cpu['vram'], 'okänd')

    def test_cold_and_warm_weight_cache(self):
        cache = lambda fields: e7.weight_cache(fields)['state']
        self.assertEqual(cache({'starts': 1, 'read_bytes': 3 * 1024 ** 3, 'majflt': 0}), 'kall')
        self.assertEqual(cache({'starts': 1, 'read_bytes': 0, 'majflt': 0}), 'varm')
        self.assertEqual(cache({'starts': 2, 'read_bytes': 3 * 1024 ** 3}), 'blandad_eller_delvis')
        self.assertEqual(cache({'starts': 1}), 'okänd')
        self.assertEqual(cache({'reused': 3}), 'ingen_start')

    def test_calls_per_model_and_breakdown_not_double_counted(self):
        stages = e7.per_stage_model({'large_v3_decode_calls': 1, 'large_v3_decode_ms': 9,
                                     'large_v3_language_map_decode_ms': 9, 'whisper_french_decode_ms': 4,
                                     'unique_audio_ms': 3, 'llm_review_load_ms': 1})
        self.assertEqual(set(stages), {'large_v3', 'whisper_french'})
        self.assertEqual(stages['large_v3']['decode_calls'], 1)
        self.assertEqual(stages['whisper_french']['decode_calls'], 'okänd')

    def test_incomplete_measurement_cannot_confirm_handoff_or_gemma_start_time(self):
        metrics = {'metrics_dropped': 1, 'events_dropped': 20, 'model_reuse_gap_done': 1, 'model_reuse_gap_verified': 1,
                   'model_reuse_gap_offered': 1, 'model_reuse_gap_holds': 1,
                   'ml_gemma_reused': 1, 'ml_gemma_load_ms': 4, 'qwen_decode_calls': 2}
        report = e7.real_attempt({'outcome': 'failed', 'metrics': metrics})
        self.assertTrue(report['integrity']['truncated'])
        self.assertFalse(report['integrity']['serial_load_confirmed'])
        self.assertFalse(report['release']['after_interruption'])
        self.assertEqual(report['models']['gemma']['load_wait_ms'], e7.UNKNOWN)
        self.assertEqual(report['models']['gemma']['starts'], e7.UNKNOWN)
        self.assertEqual(report['stage_models']['qwen']['decode_calls'], 2)
        self.assertEqual(report['reuse']['gap']['confirmed_next_read'], e7.UNKNOWN)
        self.assertEqual(e7.weight_cache({'starts': 1, 'majflt': 0})['state'], e7.UNKNOWN)
        del metrics['metrics_dropped']
        self.assertEqual(e7.reuse_summary(metrics)['gap']['confirmed_next_read'], 1)

    def test_release_after_interruption_is_reported_and_unknown_when_unproven(self):
        attempt = {'outcome': 'cancelled', 'device': 'cpu', 'cleanup': 'unknown',
                   'metrics': {'ml_nb_starts': 1, 'ml_nb_release_error': 1, 'model_reuse_gap_holds': 1,
                               'model_reuse_gap_release_no_receiver': 1, 'model_reuse_gap_released_held_ms': 15},
                   'memory': {'before_release': 8, 'after_release': None}}
        row = e7.real_attempt(attempt)
        release = row['release']
        self.assertTrue(release['after_interruption'])
        self.assertEqual(release['ollama_unloaded'], 'okänd')
        self.assertEqual(release['memory_after_release_bytes'], 'okänd')
        self.assertEqual(release['model_releases'], {'nb': {'error': 1}})
        self.assertEqual(release['reuse_releases'], {'gap': {'no_receiver': 1}})
        self.assertEqual(row['reuse']['gap']['released_held_ms'], 15)
        attempt.update(cleanup='confirmed', memory={'before_release': 8, 'after_release': 2})
        self.assertEqual((e7.real_attempt(attempt)['release']['ollama_unloaded'],
                          e7.real_attempt(attempt)['release']['freed_bytes']), ('bekräftad', 6))


class MeasurementTests(unittest.TestCase):
    def meter(self):
        meter = type('M', (), {})()
        meter.a = {'metrics': {}}
        meter.lock = __import__('threading').RLock()
        return meter

    def test_media_length_is_first_value_only_and_bounded(self):
        meter = self.meter()
        with patch.object(cpu_performance, '_active', meter):
            cpu_performance.media('media_track_ms', 61.5)
            cpu_performance.media('media_track_ms', 99)
            cpu_performance.media('media_container_ms', None)
            cpu_performance.media('media_container_ms', -1)
            cpu_performance.media('other_ms', 5)
        self.assertEqual(meter.a['metrics'], {'media_track_ms': 61500})
        with patch.object(cpu_performance, '_active', None):
            cpu_performance.media('media_track_ms', 5)  # inert, no error

    def test_decode_stage_counts_every_call_per_model(self):
        added = {}
        meter = type('M', (), {'a': {'phase': 'asr'}, 'owner': None, 'event': lambda *a, **k: None})()
        with patch.object(cpu_performance, '_active', meter), \
                patch.object(cpu_performance, 'change', lambda *a, **k: None), \
                patch.object(cpu_performance, 'label', lambda model: 'whisper_french' if model else ''), \
                patch.object(cpu_performance, 'add', lambda k, v=1: added.__setitem__(k, added.get(k, 0) + v)):
            with cpu_performance.stage('decode', 'fr'):
                pass
            with self.assertRaises(RuntimeError), cpu_performance.stage('decode', 'fr'):
                raise RuntimeError
        self.assertEqual(added['whisper_french_decode_calls'], 2)
        self.assertNotIn('whisper_french_audio_ms', added)

    def test_new_keys_pass_report_validation_pattern(self):
        for key in ('media_track_ms', 'media_container_ms', 'sensevoice_chinese_decode_calls',
                    'model_reuse_retry_released_held_ms'):
            self.assertTrue(job_performance.CODE.fullmatch(key), key)


if __name__ == '__main__':
    unittest.main()
