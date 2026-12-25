from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import tempfile
import threading
import unittest
import wave
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'app'), str(ROOT / 'ai')]
import cpu_performance as p
import chinese_reader
import reader_timing
import job_performance as view
from i18n import LANGUAGES, STRINGS, t

PERF = 'subsynq.service_perf/1'


def reply(route, *, event=None, load_ms=None, service=100):
    data = dict(schema=PERF, service='qwen-asr', device='cpu', route=route, ms=dict(service=service))
    if event:
        data['models'] = [dict(model='qwen3_aligner' if route.endswith('/align') else 'qwen3_asr', event=event,
                               **({'load_ms': load_ms} if load_ms is not None else {}))]
    return data


class JobCancelled(Exception):
    pass


class FakeModels:
    def __init__(self, replies=None):
        self.replies = replies or {}

    def qwen(self, request, *args):
        with p.service_stage():
            return request(*args)


def http(route, data=None, attempts=1, fail=None):
    with p.service_call(route):
        for _ in range(attempts):
            p.service_attempt()
        if fail:
            raise fail
        p.service_result(data if data is not None else reply(route), 0)
        return {'status': 'ok'}


class Base(unittest.TestCase):
    device = 'cpu'

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.m = p.Meter(self.root / 'job-1.json', 'test', {'id': 1}, 1, '0.8.572', self.device)
        self.enterContext(patch.object(p, '_active', self.m))

    @property
    def metrics(self):
        return self.m.a['metrics']

    def ops(self, field):
        return {op: self.metrics[f'op_{op}_{field}'] for op in p.OPERATIONS if f'op_{op}_{field}' in self.metrics}

    def assertClean(self):
        self.assertIsNone(getattr(self.m.local, 'frame', None))
        self.assertEqual(getattr(self.m.local, 'ops', []), [])


class ControlCases(Base):
    def test_one_decode_two_alignments_two_identical_reviews(self):
        region = {'start': 10.0, 'end': 14.0}
        with p.stage('decode', 'large-v3', audio=region, operation='asr'):
            pass
        for _ in range(2):
            with p.operation('align', model='Qwen/Qwen3-ForcedAligner-0.6B', audio=region):
                FakeModels().qwen(http, '/qwen/align')
        cache = {}
        for _ in range(2):
            with p.operation('review', model='gemma4:12b'):
                if 'q' in cache:
                    p.cache_hit()
                    continue
                with p.service_call('llm', model='gemma4:12b'):
                    p.service_attempt()
                    p.ollama({'weights_loaded': True, 'load_duration': 2_000_000}, 'gemma4:12b')
                cache['q'] = True
        self.assertEqual(self.ops('calls'), {'asr': 1, 'align': 2, 'review': 1})
        self.assertEqual(self.ops('cache'), {'review': 1})
        self.assertEqual(self.metrics['cache_hits'], 1)
        self.assertEqual(self.metrics['op_review_loads'], 1)
        # Repeated timing of the same interval is repeated audio, not new audio.
        self.assertEqual(self.metrics['op_align_audio_ms'], 8000)
        self.assertEqual(self.metrics['op_align_unique_audio_ms'], 4000)
        self.assertEqual(self.metrics['op_align_repeat_audio_ms'], 4000)
        # Older counters are unchanged by the new split.
        self.assertEqual(self.metrics['qwen'], 2)
        self.assertEqual(self.metrics['large_v3_decode_calls'], 1)
        self.assertEqual(self.metrics['large_v3_audio_ms'], 4000)
        self.assertClean()

    def test_six_decodes_and_ten_alignments_are_sixteen_service_calls_with_reuse(self):
        first = True
        for i in range(6):
            with p.service_window('parakeet', {'start': i * 5.0, 'end': i * 5.0 + 4}, operation='asr'):
                FakeModels().qwen(http, '/qwen/specialist/parakeet-en-v2',
                                  reply('/specialist/parakeet-en-v2', event='load' if first else 'reuse',
                                        load_ms=900))
            first = False
        for i in range(10):
            with p.operation('align', model='Qwen/Qwen3-ForcedAligner-0.6B', audio={'start': i * 3.0, 'end': i * 3.0 + 2}):
                FakeModels().qwen(http, '/qwen/align', reply('/align', event='reuse'))
        self.assertEqual(sum(self.ops('calls').values()), 16)
        self.assertEqual(self.ops('calls'), {'asr': 6, 'align': 10})
        self.assertEqual(sum(self.ops('requests').values()), 16)
        self.assertEqual(self.metrics['op_asr_loads'], 1)
        self.assertEqual(self.metrics['op_asr_load_ms'], 900)
        self.assertEqual(self.metrics['op_asr_reuses'], 5)
        self.assertEqual(self.metrics['op_align_reuses'], 10)
        self.assertEqual(self.metrics['qwen'], 16)
        self.assertEqual(self.metrics['op_asr_by_parakeet'], 6)
        self.assertEqual(self.metrics['op_align_by_qwen3_aligner'], 10)


class Counting(Base):
    def test_direct_call_outside_models_qwen_is_counted_once(self):
        with p.operation('lid', model='speechbrain/lang-id-voxlingua107-ecapa'):
            http('/qwen/languages')
        self.assertEqual(self.ops('calls'), {'lid': 1})
        self.assertEqual(self.metrics['op_lid_by_voxlingua'], 1)
        # Nested wrappers around one physical request still count once.
        with p.service_window('x', {'start': 0, 'end': 1}, operation='asr'):
            with p.service_call('/a'):
                FakeModels().qwen(http, '/qwen/transcribe')
        self.assertEqual(self.metrics['op_asr_calls'], 1)
        self.assertEqual(self.metrics['op_asr_requests'], 1)
        self.assertEqual(self.metrics['qwen'], 1)
        self.assertClean()

    def test_unwrapped_direct_reply_is_counted_once_and_never_twice(self):
        # A direct worker call that does not yet open a frame: the reply counts it.
        p.service_result(reply('/identify'), 0)
        self.assertEqual(self.ops('calls'), {'combined': 1})
        # The same reply inside a frame belongs to that frame only.
        http('/qwen/identify')
        self.assertEqual(self.ops('calls'), {'combined': 2})
        # Without client_start (older callers, tests) nothing is counted.
        p.service_result(reply('/identify'))
        self.assertEqual(self.ops('calls'), {'combined': 2})
        # Still one call after the attempt hook is known, and one request each.
        p.service_result(reply('/identify'), 0)
        self.assertEqual(self.ops('calls'), {'combined': 3})
        self.assertEqual(self.ops('requests'), {'combined': 3})
        self.assertNotIn('op_combined_unsent', self.metrics)

    def test_innermost_declaration_refines_the_window(self):
        with p.service_window('sensevoice-chinese', {'start': 0, 'end': 9}):
            with p.operation('asr', audio={'start': 1, 'end': 3}):
                FakeModels().qwen(http, '/qwen/align')
            with p.operation('align', model='Qwen/Qwen3-ForcedAligner-0.6B', audio={'start': 1, 'end': 2}):
                FakeModels().qwen(http, '/qwen/align')
        self.assertEqual(self.ops('calls'), {'asr': 1, 'align': 1})
        self.assertEqual(self.metrics['op_asr_audio_ms'], 2000)
        self.assertEqual(self.metrics['op_align_audio_ms'], 1000)
        self.assertEqual(self.metrics['op_asr_by_sensevoice_chinese'], 1)

    def test_inner_refinement_after_the_frame_opened(self):
        def request():
            with p.operation('align', model='Qwen/Qwen3-ForcedAligner-0.6B', audio={'start': 4, 'end': 5}):
                return http('/qwen/align')
        with p.service_window('outer', {'start': 0, 'end': 9}):
            FakeModels().qwen(request)
        self.assertEqual(self.ops('calls'), {'align': 1})
        self.assertEqual(self.metrics['op_align_audio_ms'], 1000)

    def test_two_different_steps_in_one_request_are_combined(self):
        def request():
            with p.operation('asr'):
                pass
            with p.operation('align'):
                pass
            return http('/qwen/align')
        FakeModels().qwen(request)
        self.assertEqual(self.ops('calls'), {'combined': 1})

    def test_route_fallbacks_and_housekeeping(self):
        for route in ('/qwen/transcribe', '/qwen/languages', '/qwen/specialist/parakeet-en-v2', '/qwen/align'):
            http(route)
        with p.operation('align'):
            http('/qwen/unload')            # never a model operation, never inherits one
        self.assertEqual(self.ops('calls'), {'asr': 1, 'lid': 1, 'unknown': 1, 'combined': 1})

    def test_translation_llm_calls_stay_out_of_the_operations(self):
        with p.service_call('llm', model='translategemma'):
            p.service_attempt()
        self.assertEqual(self.ops('calls'), {})

    def test_retries_and_unsent_requests(self):
        http('/qwen/languages', attempts=3)
        self.assertEqual(self.metrics['op_lid_calls'], 1)
        self.assertEqual(self.metrics['op_lid_requests'], 3)
        with p.operation('asr'), p.service_call('/qwen/transcribe'):
            pass                             # stopped before the first attempt
        self.assertEqual(self.metrics['op_asr_unsent'], 1)
        self.assertNotIn('op_asr_calls', self.metrics)

    def test_failures_and_stops_are_recorded_and_contexts_restored(self):
        with self.assertRaisesRegex(RuntimeError, 'down'):
            with p.operation('align'):
                FakeModels().qwen(http, '/qwen/align', None, 1, RuntimeError('down'))
        self.assertClean()
        with self.assertRaises(JobCancelled):
            with p.operation('asr'):
                with p.stage('decode', 'large-v3', audio={'start': 0, 'end': 1}):
                    raise JobCancelled()
        self.assertClean()
        self.assertEqual(self.metrics['op_align_failed'], 1)
        self.assertEqual(self.metrics['op_asr_cancelled'], 1)
        self.assertNotIn('op_align_completed', self.metrics)
        self.assertEqual(self.m.a['phase'], 'setup')

    def test_language_map_decode_defaults_to_language_identification(self):
        with p.stage('language_map'):
            with p.stage('decode', 'large-v3', audio={'start': 0, 'end': 60}):
                pass
        self.assertEqual(self.metrics['op_lid_calls'], 1)
        self.assertEqual(self.metrics['op_lid_in_language_map'], 1)
        self.assertEqual(self.metrics['op_lid_worker'], 1)

    def test_load_observations_require_the_engine(self):
        http('/qwen/transcribe', reply('/transcribe', event='load', load_ms=1200))
        http('/qwen/languages', {'status': 'no perf'})
        self.assertEqual(self.metrics['op_combined_loads'], 1)
        self.assertEqual(self.metrics['op_combined_load_ms'], 1200)
        self.assertNotIn('op_combined_load_unknown', self.metrics)
        self.assertEqual(self.metrics['op_lid_load_unknown'], 1)
        self.assertNotIn('op_lid_loads', self.metrics)

    def test_measurement_errors_never_change_the_call(self):
        with patch.object(p, '_record', side_effect=RuntimeError('meter broke')):
            self.assertEqual(http('/qwen/align'), {'status': 'ok'})
            with self.assertRaisesRegex(ValueError, 'job'):
                with p.operation('align'), p.service_call('/qwen/align'):
                    raise ValueError('job error')
        self.assertClean()
        with patch.object(p, '_active', None):
            with p.operation('asr'), p.service_call('/x'), p.stage('decode', 'large-v3'):
                p.service_attempt()
                p.cache_hit()

    def test_no_new_events_are_added(self):
        FakeModels().qwen(http, '/qwen/align')
        self.assertEqual([e['kind'] for e in self.m.a['events']], ['qwen'])


class Places(Base):
    device = 'cloud_gpu'

    def test_remote_and_local_are_kept_apart(self):
        http('/qwen/align')
        with p.service_call('llm', remote=False, operation='review'):
            p.service_attempt()
        with p.stage('decode', 'large-v3', audio={'start': 0, 'end': 1}):
            pass                             # remote Whisper on a rented server
        self.assertEqual(self.metrics['op_unknown_cloud'], 1)
        self.assertEqual(self.metrics['op_review_service'], 1)
        self.assertEqual(self.metrics['op_asr_cloud'], 1)
        self.assertNotIn('op_asr_worker', self.metrics)


class Concurrency(Base):
    def test_simultaneous_calls_on_two_threads_never_join(self):
        barrier = threading.Barrier(2)

        def run(op):
            with p.operation(op, audio={'start': 0, 'end': 1}), p.service_call('/qwen/align'):
                p.service_attempt()
                barrier.wait(5)              # both frames are open at the same time
        threads = [threading.Thread(target=run, args=(op,)) for op in ('asr', 'align')]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual(self.ops('calls'), {'asr': 1, 'align': 1})
        self.assertEqual(self.ops('unique_audio_ms'), {'asr': 1000, 'align': 1000})


class Limits(Base):
    def test_totals_survive_when_details_no_longer_fit(self):
        for i in range(500):
            self.m.add(f'filler_{i}')
        for i in range(30):
            with p.operation('align', model=f'model-{i}', audio={'start': i, 'end': i + 1}):
                FakeModels().qwen(http, '/qwen/align')
        self.assertEqual(self.metrics['op_align_calls'], 30)
        self.assertEqual(self.metrics['op_align_completed'], 30)
        self.assertEqual(self.metrics['op_align_audio_ms'], 30000)
        self.assertNotIn('op_align_in_setup', self.metrics)          # detail dropped, openly
        self.assertGreater(self.metrics['metrics_dropped'], 0)
        self.assertLessEqual(len(self.metrics), view.MAX_METRICS)
        view.validate(self.m.data)
        html = view.render(self.m.data, lang='sv')
        self.assertIn(t('perf_ops_partial', 'sv'), html)

    def test_many_unique_intervals_stay_bounded(self):
        self.m.op_spans[('', 'asr')] = [(i * 10, i * 10 + 1) for i in range(50000)]
        with p.operation('asr', audio={'start': 9000, 'end': 9001}), p.service_call('/qwen/transcribe'):
            p.service_attempt()
        self.assertEqual(self.metrics['op_asr_untracked_audio_ms'], 1000)
        self.assertNotIn('op_asr_unique_audio_ms', self.metrics)


class Callers(Base):
    def test_reader_timing_declares_each_alignment_with_its_region(self):
        class Worker:
            def qwen_forced_align(self, clip, text, device, language):
                http('/qwen/align')
                return {'items': [dict(text=w, start=i * .5, end=i * .5 + .4) for i, w in enumerate(text.split())]}

            def ctc_align_tamil(self, clip, text, device):
                return self.qwen_forced_align(clip, text, device, 'ta')
        worker = Worker()
        region = {'start': 20.0, 'end': 23.5, 'language': 'en'}
        for _ in range(2):
            reader_timing._measure(worker, FakeModels(), 'cpu', region, 'clip', {'text': 'a b'}, {})
        reader_timing._measure(worker, FakeModels(), 'cpu', dict(region, language='ta'), 'clip', {'text': 'a'}, {})
        self.assertEqual(self.metrics['op_align_calls'], 3)
        self.assertEqual(self.metrics['op_align_by_qwen3_aligner'], 2)
        self.assertEqual(self.metrics['op_align_by_ctc_tamil'], 1)
        self.assertEqual(self.metrics['op_align_unique_audio_ms'], 3500)
        self.assertEqual(self.metrics['op_align_repeat_audio_ms'], 7000)

    def test_chinese_reader_reads_spans_and_times_each_subclip(self):
        clip = self.root / 'clip.wav'
        with wave.open(str(clip), 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b'\0\0' * 32000)
        spans = [{'start': 1600, 'end': 9600}, {'start': 16000, 'end': 30400}]
        answer = {'segments': [dict(start=s['start'], end=s['end'], language='zh', text='你好') for s in spans]}
        test = self

        class Worker:
            VadOptions = staticmethod(lambda **k: k)

            def get_speech_timestamps(self, samples, options):
                return [dict(s) for s in spans]

            def release_cloud_gpu_memory(self):
                pass

            def check_cancelled(self, job_id):
                pass

            def qwen_forced_align(self, subclip, text, device, language):
                http('/qwen/align')
                return {'items': [{'text': text, 'start': 0.0, 'end': 0.4}]}

        class Models(FakeModels):
            def release_whisper(self):
                pass

            def release_qwen(self):
                http('/qwen/unload')

            def qwen(self, request, *args):
                if request is chinese_reader.request:
                    with p.service_stage():
                        http('/qwen/align')
                        return answer
                return super().qwen(request, *args)

        region = {'start': 100.0, 'end': 102.0, 'language': 'zh', 'reader': {'id': 'sensevoice-chinese'}}
        with patch('aligned_source.source_items', lambda text, items, **k: items), \
                patch('language_readers.timed_rows', lambda timed, region: []):
            with p.service_window('sensevoice-chinese', region):
                result = chinese_reader.read(Worker(), {'id': 1}, Models(), 'cpu', region, clip)
        test.assertEqual(len(result['items']), 2)
        self.assertEqual(self.ops('calls'), {'asr': 1, 'align': 2})
        self.assertEqual(self.metrics['op_asr_audio_ms'], 500 + 900)
        self.assertEqual(self.metrics['op_align_audio_ms'], 500 + 900)
        self.assertEqual(self.metrics['op_asr_by_sensevoice_chinese'], 1)
        self.assertEqual(self.metrics['op_align_by_qwen3_aligner'], 2)
        self.assertNotIn('op_unknown_calls', self.metrics)
        self.assertClean()


class View(unittest.TestCase):
    def report(self, outcome='failed', **metrics):
        attempt = dict(number=1, device='cpu', started_at='2026-12-20T10:00:00+00:00',
                       updated_at='2026-12-20T10:05:00+00:00', outcome=outcome, phase='asr', elapsed_ms=300000,
                       queue_ms=0, cleanup='confirmed', metrics=metrics, phases={'asr': 200000}, memory={},
                       peaks={}, dropped=0, events=[])
        return dict(schema=2, job_id=7, instance='inst', version='0.8.572', attempts=[attempt])

    def text(self, html):
        return re.sub(r'<[^>]+>', ' ', html)

    def test_breakdown_is_shown_for_a_failed_job(self):
        report = self.report(op_split=1, op_asr_calls=2, op_asr_completed=1, op_asr_failed=1, op_asr_ms=4000,
                             op_asr_audio_ms=6000, op_asr_unique_audio_ms=4000, op_asr_repeat_audio_ms=2000,
                             op_asr_in_reread=2, op_asr_in_reread_ms=4000, op_asr_by_parakeet=2,
                             op_review_calls=1, op_review_cache=1, op_combined_calls=1, op_combined_load_unknown=1,
                             qwen=3)
        view.validate(report)
        for lang in LANGUAGES:
            html = self.text(view.render(report, {'id': 7, 'status': 'failed'}, lang))
            self.assertIn(t('perf_ops_heading', lang), html)
            self.assertIn(t('perf_op_asr', lang), html)
            self.assertIn(t('perf_ops_calls', lang).format(calls=2, completed=1, failed=1, cancelled=0), html)
            self.assertIn(t('perf_ops_logical', lang).format(count=2, calls=1, cache=1), html)
            self.assertIn(t('perf_ops_combined_note', lang), html)
            self.assertIn(t('perf_ops_no_sum', lang), html)
        # Operation keys are never repeated as raw generic metrics.
        self.assertNotIn('op_asr_calls', view.render(report, lang='sv'))

    def test_older_report_shows_combined_totals_without_split(self):
        report = self.report(outcome='completed', qwen=4, qwen_ms=9000, svc_qwen_service_ms=8000)
        report['schema'] = 1
        html = self.text(view.render(report, lang='sv'))
        self.assertIn(t('perf_ops_legacy', 'sv'), html)
        self.assertNotIn(t('perf_ops_calls', 'sv').split(':')[0], html)
        self.assertNotIn(t('perf_ops_heading', 'sv'), self.text(view.render(self.report(outcome='completed'))))

    def test_marked_attempt_without_operations(self):
        html = self.text(view.render(self.report(op_split=1), lang='en'))
        self.assertIn(t('perf_ops_none', 'en'), html)

    def test_meter_report_round_trip(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        folder = Path(root.name) / 'job-performance'
        folder.mkdir()
        meter = p.Meter(folder / 'job-7.json', 'inst', {'id': 7}, 1, '0.8.572', 'cpu')
        with patch.object(p, '_active', meter):
            with p.operation('align', audio={'start': 0, 'end': 2}):
                FakeModels().qwen(http, '/qwen/align')
            meter.tick(save=True)
        with patch.dict('os.environ', SUBSYNQ_PIPELINE='standard', SUBSYNQ_JOB_PERFORMANCE='1'):
            loaded = view.load(Path(root.name), {'id': 7}, 'inst')
        self.assertEqual(loaded['attempts'][0]['metrics']['op_align_calls'], 1)
        self.assertIn(t('perf_op_align', 'sv'), view.render(loaded, lang='sv'))
        self.assertTrue(all(view.CODE.fullmatch(k) for k in loaded['attempts'][0]['metrics']))

    def test_strings_exist_in_both_languages(self):
        for key in [k for k in STRINGS if k.startswith(('perf_ops_', 'perf_op_'))]:
            for lang in LANGUAGES:
                self.assertTrue(STRINGS[key].get(lang, '').strip(), key)
        for op in view.OPERATIONS:
            self.assertIn('perf_op_' + op, STRINGS)
        self.assertEqual(view.OPERATIONS, p.OPERATIONS)
        self.assertEqual(set(view.OP_FIELDS), set(p.OP_FIELDS))
        self.assertEqual(set(view.PHASES), p.PHASE_CODES)
        for field in p.OP_FIELDS:
            self.assertTrue(view.OP_KEY.fullmatch(f'op_combined_{field}'))


if __name__ == '__main__':
    unittest.main()
